"""Score archived Gemini and both checkpointed app revisions on frozen image IDs."""
import argparse
import ast
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from benchmark_constructionsite10k import EVALUATOR, GEMINI, LABELS, OUT, REF, load, save, sha, test_images


from inference_graph import DETECTIONS, SCREENING, report_path, report_paths
from migrate_inference_reports import replace_legacy_report


def normalize_archive():
    """Use the reference preprocessing function without its online metric dependencies."""
    tree = ast.parse(EVALUATOR.read_text(encoding="utf-8"))
    selected = [node for node in tree.body if
                isinstance(node, ast.Assign) and any(isinstance(key, ast.Name) and key.id.startswith("negative_words")
                                                    for key in node.targets)
                or isinstance(node, ast.FunctionDef) and node.name in ("contains_keywords", "contains_negative_words")]
    evaluator = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VQAEvaluator")
    selected.append(next(n for n in evaluator.body if isinstance(n, ast.FunctionDef) and n.name == "answer_preprocess"))
    scope = {"ast": ast, "re": re, "json": json}
    import os
    with open(os.devnull, "w") as quiet, redirect_stdout(quiet):
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(EVALUATOR), "exec"), scope)
        return scope["answer_preprocess"](None, GEMINI)


def evaluate_variant(variant, checkpoint, *, destination_root=OUT):
    sys.path.insert(0, str(checkpoint))
    from screening_run import finish_screening
    dest = destination_root / variant
    for row in load(OUT / "holdout.json")["rows"]:
        key = row["id"]
        destination = dest / key
        if report_path(destination, SCREENING).is_file():
            continue
        source = OUT / "detections" / key
        if not source.is_dir():
            continue
        detection = report_path(source, DETECTIONS)
        failure = source / "failure.json"
        if not detection.exists() and not failure.exists():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        finish_screening(OUT / "input" / f"{key}.jpg", f"{key}.jpg", "YOLO11n", "Scene-graph rules",
                         destination, load(detection) if detection.is_file() else None,
                         detection_error=load(failure)["error"] if failure.is_file() else None)
        legacy_report = (destination / SCREENING).with_suffix(".json")
        if legacy_report.is_file():
            replace_legacy_report(legacy_report)


def app_predictions(report):
    states = {"1": "unclear", "2": "unavailable", "3": "unavailable", "4": "unclear"}
    regions = {}
    if report.get("detection_error"):
        states.update({"1": "failure", "4": "failure"})
        return states, regions
    graph = report["scene_graph"]
    nodes = {n["object_id"]: n for n in graph["nodes"]}
    size = graph["image_dimensions"]
    findings = report["safety_assessment"]["findings"]
    helmets = [row for row in report["worker_ppe"] if row["item"] == "helmet"]
    hats = [f for f in findings if f.get("item") == "helmet"]
    if hats:
        states["1"] = "alert"
        regions["1"] = [
            [v / (size["width"] if i % 2 == 0 else size["height"]) for i, v in enumerate(
                nodes[f["source_object_ids"][0]]["box_xyxy"])]
            for f in hats
        ]
    elif helmets and all(row["status"] == "present" for row in helmets):
        states["1"] = "clear"
    # Neither scene-graph revision can prove excavator operation, occupancy, or a blind spot.
    # Genuine localization alone is reported separately from reference Rule 4.
    return states, regions


def boxes(value):
    if not isinstance(value, list):
        return []
    if len(value) == 4 and all(type(v) in (float, int) for v in value):
        value = [value]
    return [box for box in value if isinstance(box, list) and len(box) == 4
            and all(type(v) in (float, int) and 0 <= v <= 1 for v in box)
            and box[0] < box[2] and box[1] < box[3]]


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union


def excavator_regions(report):
    graph = report.get("scene_graph", {})
    dimensions = graph.get("image_dimensions")
    if not dimensions:
        return []
    identities = report.get("identity_checks", {})
    return [
        [v / dimensions["width" if i % 2 == 0 else "height"] for i, v in enumerate(node["box_xyxy"])]
        for node in graph["nodes"] if node["class_name"].casefold() == "excavator"
        and identities.get(node["object_id"], "identified") == "identified"
    ]


def match_regions(predicted, reference):
    candidates = sorted(((iou(a, b), i, j) for i, a in enumerate(predicted)
                         for j, b in enumerate(reference)), reverse=True)
    used_pred, used_ref = set(), set()
    for overlap, i, j in candidates:
        if overlap < 0.5:
            break
        if i not in used_pred and j not in used_ref:
            used_pred.add(i)
            used_ref.add(j)
    return len(used_ref)


def metrics(rows):
    tp = sum(truth and state == "alert" for _, truth, state in rows)
    fp = sum(not truth and state == "alert" for _, truth, state in rows)
    positives = sum(truth for _, truth, _ in rows)
    fn = positives - tp
    tn = sum(not truth and state == "clear" for _, truth, state in rows)
    clear_misses = sum(truth and state == "clear" for _, truth, state in rows)
    decided = tp + fp + tn + clear_misses
    return {"images": len(rows), "reference_positive": positives, "correct_alerts": tp, "false_alerts": fp,
            "missed_concerns": fn, "unclear": sum(state == "unclear" for _, _, state in rows),
            "unclear_positive": sum(truth and state == "unclear" for _, truth, state in rows),
            "unclear_negative": sum(not truth and state == "unclear" for _, truth, state in rows),
            "failures": sum(state == "failure" for _, _, state in rows),
            "unavailable": sum(state == "unavailable" for _, _, state in rows),
            "coverage": decided / len(rows) if rows else None,
            "decided_accuracy": (tp + tn) / decided if decided else None,
            "precision": tp / (tp+fp) if tp+fp else None, "recall": tp / positives if positives else None,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def score(allow_partial, priority=False, *, upgraded_root=OUT, destination_root=OUT):
    manifest = load(OUT / "holdout.json")
    if any(sha(path) != manifest[field] for path, field in ((LABELS, "reference_sha256"), (GEMINI, "archive_sha256"),
                                                          (EVALUATOR, "evaluator_sha256"))):
        raise ValueError("Frozen reference files changed.")
    archive, labels = normalize_archive(), load(LABELS)
    rules = "1234"
    background = {rule: metrics([(key, rule in label, "alert" if rule in archive[key] else "clear")
                                 for key, label in labels.items()]) for rule in rules}
    files = {
        variant: {p.parent.name: p for p in report_paths(root / variant, SCREENING)}
        for variant, root in (("current", OUT), ("upgraded", upgraded_root))
    }
    expected = manifest["rows"]
    if priority:
        shortlist = set(load(OUT / "priority_manifest.json")["ids"])
        expected = [row for row in expected if row["id"] in shortlist]
    matched = [row for row in expected if all(row["id"] in variant for variant in files.values())]
    if len(matched) != len(expected) and not allow_partial:
        raise RuntimeError(f"Waiting for {len(expected)-len(matched)} paired app reports.")
    refs = {rule: load(REF / "Annotations" / f"vqa_rule{rule}_bbox_references.json") for rule in rules}
    reference_machines = load(REF / "Annotations" / "excavator.json")
    machine_counts = {method: {"predicted_regions": 0, "reference_regions": 0, "matched_iou_50": 0}
                      for method in files}
    predictions = {m: {rule: [] for rule in rules} for m in ("current", "upgraded", "archived Gemini")}
    attribution = {m: {rule: [] for rule in rules} for m in predictions}
    for row in matched:
        key = row["id"]
        reports = {method: load(paths[key]) for method, paths in files.items()}
        models = {method: app_predictions(report) for method, report in reports.items()}
        actual_machines = boxes(reference_machines.get(key, {}).get("normalized_scale"))
        for method, report in reports.items():
            predicted = excavator_regions(report)
            counts = machine_counts[method]
            counts["predicted_regions"] += len(predicted)
            counts["reference_regions"] += len(actual_machines)
            counts["matched_iou_50"] += match_regions(predicted, actual_machines)
        models["archived Gemini"] = (
            {rule: "alert" if rule in archive[key] else "clear" for rule in rules},
            {rule: boxes(archive[key][rule].get("bounding_box", [])) for rule in rules
             if isinstance(archive[key].get(rule), dict)},
        )
        for method, (states, regions) in models.items():
            for rule in rules:
                state, truth = states[rule], rule in row["reference"]
                predictions[method][rule].append((key, truth, state))
                reference_regions = refs[rule].get(key, {}).get("normalized_scale", [])
                if truth and state == "alert" and reference_regions:
                    overlap = [max((iou(a, b) for a in regions.get(rule, [])), default=None) for b in reference_regions]
                    attribution[method][rule].append({"id": key, "reference_best_ious": overlap})
    result = {"matched_photos": len(matched), "eligible_photos": len(expected),
              "scopes": {"1": "App tests the hard-hat component against the broader Rule 1 reference.",
                         "2": "Optional fall check evaluated separately.", "3": "Optional edge check evaluated separately.",
                         "4": "App proximity alerts are insufficient to assert the reference excavator rule."},
              "archive_background_3004": background,
              "metrics": {m: {r: metrics(data) for r, data in by_rule.items()} for m, by_rule in predictions.items()},
              "archive_runtime_failures": None,
              "attribution": attribution, "excavator_region_counts": machine_counts,
              "per_image": predictions}
    fall_paths = {p.parent.name: p for p in (OUT / "fall_edge").glob("*/fall_edge.json")}
    fall_manifest = OUT / "fall_edge_manifest.json"
    fall_ids = manifest.get("fall_edge_ids") or (load(fall_manifest)["ids"] if fall_manifest.is_file() else [])
    result["fall_edge"] = {
        "planned_ids": fall_ids, "completed_ids": sorted(fall_paths),
        "method": "Qwen3-VL on a frozen, reference-stratified subset",
    }
    if fall_ids and all(key in fall_paths for key in fall_ids):
        records = {key: load(fall_paths[key]) for key in fall_ids}
        result["fall_edge"]["metrics"] = {
            rule: {
                "upgraded": metrics([
                    (key, rule in labels[key], records[key]["states"][rule]
                     if records[key]["status"] == "COMPLETED" else "failure") for key in fall_ids]),
                "archived Gemini": metrics([
                    (key, rule in labels[key], "alert" if rule in archive[key] else "clear") for key in fall_ids]),
            } for rule in ("2", "3")
        }
        result["fall_edge"]["localization"] = {
            method: {rule: [
                {"id": key, "reference_best_ious": [max((iou(region, ref) for region in pred), default=None)
                                                    for ref in refs[rule][key]["normalized_scale"]]}
                for key in fall_ids if key in refs[rule]
                for pred in [(boxes(archive[key].get(rule, {}).get("bounding_box"))
                              if isinstance(archive[key].get(rule), dict) else []) if method == "archived Gemini"
                             else [f["worker_region"] if rule == "2" else f["region"]
                                   for f in records[key]["findings"] if f["rule"] == rule]]
                if pred
            ] for rule in ("2", "3")} for method in ("upgraded", "archived Gemini")
        }
    path = "priority_results.json" if priority else "results.json" if len(matched) == len(expected) else "partial_results.json"
    save(destination_root / path, result)
    print(json.dumps({k: result[k] for k in ("matched_photos", "eligible_photos", "metrics")}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run-apps", "current", "upgraded", "score", "latest"])
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--priority", action="store_true")
    parser.add_argument("--output", type=Path, help="Separate results directory required for the latest app.")
    args = parser.parse_args()
    sources = {"current": "pre_upgrade_app", "upgraded": "upgraded_app"}
    if args.stage == "latest":
        if args.output is None or args.output.resolve() == OUT.resolve() or args.priority or args.partial:
            parser.error("The latest stage requires a separate --output and scores the full holdout.")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        from run_four_combination_batch import SOURCE_FILES
        from benchmark_constructionsite10k import ROOT
        settings = {"holdout_sha256": sha(OUT / "holdout.json"),
                    "app_source_sha256": {name: sha(ROOT / name) for name in SOURCE_FILES}}
        settings_path = output / "settings.json"
        if settings_path.exists():
            if load(settings_path) != settings:
                raise ValueError("The app or holdout changed. Choose a new --output.")
        elif any(output.iterdir()):
            raise ValueError("The output directory already contains files without matching settings.")
        else:
            save(settings_path, settings)
        evaluate_variant("upgraded", ROOT, destination_root=output)
        score(False, upgraded_root=output, destination_root=output)
    elif args.stage == "score":
        score(args.partial, args.priority)
    elif args.stage == "run-apps":
        if sha(OUT / "pre_upgrade_app.zip") != load(OUT / "pre_upgrade_settings.json")["archive_sha256"]:
            raise ValueError("Checkpoint changed after being frozen.")
        if sha(OUT / "upgraded_app.zip") != load(OUT / "upgraded_settings.json")["archive_sha256"]:
            raise ValueError("Upgraded checkpoint changed after being frozen.")
        for variant, source in sources.items():
            checkpoint = OUT / source
            checkpoint.mkdir(exist_ok=True)
            with zipfile.ZipFile(OUT / f"{source}.zip") as archive:
                archive.extractall(checkpoint)
            subprocess.run([sys.executable, __file__, variant], check=True)
    else:
        evaluate_variant(args.stage, OUT / sources[args.stage])


if __name__ == "__main__":
    main()
