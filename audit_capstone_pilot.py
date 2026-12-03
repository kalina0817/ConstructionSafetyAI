"""Audit the archived capstone pilot without invoking models or changing its files."""

import csv
from statistics import median

from benchmark_constructionsite10k import LABELS, OUT, ROOT, VISUAL_PILOT_MANIFEST, load, save, sha
from inference_graph import SCREENING, report_path
from score_constructionsite10k import app_predictions, metrics
from screening_assessment import screen_scene

PILOT = ROOT / "reports" / "batch_11_fixed_full"
OUTPUT = ROOT / "reports" / "capstone_pilot_audit.json"
# Manual coding of the Rule 1 reference explanations. 0000019 ends with an
# explicit missing hard-hat claim despite mentioning a black hard hat earlier.
ANNOTATED_HARD_HAT_CONCERNS = {"0000007", "0000019", "0000039", "0000424", "0004235"}


def read_rows(name):
    with (PILOT / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def audit():
    cases = read_rows("progress.csv")
    references = {}
    for row in read_rows("reference_scores.csv"):
        key = row["image_id"], row["rule"]
        truth = row["reference_positive"] == "1"
        if references.setdefault(key, truth) != truth:
            raise ValueError(f"Conflicting reference for {key}")
    manifest = load(VISUAL_PILOT_MANIFEST)
    expected = {(image, detector, reasoner) for image in manifest["images"]
                for detector in manifest["detectors"] for reasoner in manifest["reasoners"]}
    actual = {(row["image_id"], row["detector"], row["reasoner"]) for row in cases}
    if actual != expected or len(cases) != len(expected) or any(row["status"] != "COMPLETED" for row in cases):
        raise ValueError("Expected exactly one completed report per frozen pilot case.")

    assessment = {}
    fall_checks = []
    runtimes = {}
    matched_graphs = {}
    for row in cases:
        image, detector, reasoner = (row[key] for key in ("image_id", "detector", "reasoner"))
        path = PILOT / row["report"]
        report = load(path)
        graph = report["scene_graph"]
        graph_key = image, detector
        if graph_key not in matched_graphs:
            matched_graphs[graph_key] = graph
            rules, _ = app_predictions({"scene_graph": graph, **screen_scene(graph)})
            for rule, state in (("1", rules["1"]), ("2", "unavailable"), ("3", "unavailable")):
                assessment.setdefault((detector, "Scene-graph rules", rule), []).append(
                    (image, references[image, rule], state))
        elif matched_graphs[graph_key] != graph:
            raise ValueError(f"Unmatched detections in {image} / {detector}")
        ppe, _ = app_predictions(report)
        fall = report["fall_edge"]
        for rule, state in {"1": ppe["1"], **fall["states"]}.items():
            truth = references[image, rule]
            assessment.setdefault((detector, reasoner, rule), []).append((image, truth, state))
            if rule != "1":
                raw = fall["parsed"].get(rule, {})
                fall_checks.append({"image": image, "detector": detector, "reasoner": reasoner,
                                    "rule": rule, "reference_positive": truth, "state": state,
                                    "raw_status": raw.get("status"), "surface": raw.get("surface"),
                                    "evidence": raw.get("evidence"), "source": row["report"]})
        visual = report.get("visual_reasoning") or {}
        attempts = sorted(path.parent.parent.glob("attempt-*/attempt.json"))
        failures = []
        for marker in attempts:
            data = load(marker)
            if data["status"] != "RUNTIME_FAILURE":
                continue
            prior = report_path(marker.parent, SCREENING)
            issues = ((load(prior).get("visual_reasoning") or {}).get("view_issues", {})
                      if prior.is_file() else {})
            failures.append({"attempt": str(marker.relative_to(PILOT)), "error": data.get("error"),
                             "view_issues": issues})
        views = (visual.get("metadata") or {}).get("views", {})
        runtimes.setdefault(reasoner, []).append({
            "image": image, "detector": detector, "reasoning_seconds": report["reasoning_seconds"],
            "fall_seconds": fall["metadata"]["elapsed_seconds"], "worker_requests": len(visual.get("sent_views", {})),
            "extra_worker_requests": sum("_" in key.removeprefix("object_") for key in visual.get("sent_views", {})),
            "worker_prompt_tokens": [view["prompt_eval_count"] for view in views.values()
                                     if view.get("prompt_eval_count") is not None],
            "fall_prompt_tokens": fall["metadata"].get("prompt_eval_count"), "prior_failures": failures,
        })

    holdout_file = OUT / "holdout.json"
    holdout = load(holdout_file)
    pilot_hashes = {image["sha256"] for image in manifest["images"].values()}
    overlap_ids = [row["id"] for row in holdout["rows"]
                   if row["id"] in manifest["images"] or row["sha256"] in pilot_hashes]
    if overlap_ids:
        raise ValueError(f"Visual pilot overlap in the holdout: {overlap_ids}")
    reference_hash = sha(LABELS)
    if reference_hash != holdout["reference_sha256"]:
        raise ValueError("The ConstructionSite-10k reference file changed.")
    labels = load(LABELS)
    if any(truth != (rule in labels[image]) for (image, rule), truth in references.items()):
        raise ValueError("The archived pilot scores disagree with the frozen references.")
    return {
        "pilot_manifest_sha256": sha(VISUAL_PILOT_MANIFEST),
        "holdout_manifest_sha256": sha(holdout_file),
        "holdout_rows": len(holdout["rows"]),
        "pilot_overlap_ids": overlap_ids,
        "hard_hat_reference_sha256": reference_hash,
        "pilot_rule_1_explanations": {
            image: labels[image].get("1") for image in manifest["images"]
        },
        "annotated_hard_hat_concern_ids": sorted(ANNOTATED_HARD_HAT_CONCERNS),
        "hard_hat_metrics": [
            {"detector": detector, "reasoner": reasoner,
             **metrics([(image, image in ANNOTATED_HARD_HAT_CONCERNS, state) for image, _, state in rows])}
            for (detector, reasoner, rule), rows in sorted(assessment.items()) if rule == "1"
        ],
        "metrics": [{"detector": detector, "reasoner": reasoner, "rule": rule, **metrics(rows)}
                    for (detector, reasoner, rule), rows in sorted(assessment.items())],
        "predictions": [
            {"detector": detector, "reasoner": reasoner, "rule": rule, "image": image,
             "reference_positive": truth, "state": state}
            for (detector, reasoner, rule), rows in sorted(assessment.items()) for image, truth, state in rows
        ],
        "fall_checks": fall_checks,
        "timing": {reasoner: {
            "median_reasoning_seconds": median(row["reasoning_seconds"] for row in rows),
            "median_fall_seconds": median(row["fall_seconds"] for row in rows),
            "worker_requests": sum(row["worker_requests"] for row in rows),
            "extra_worker_requests": sum(row["extra_worker_requests"] for row in rows),
            "cases": rows,
        } for reasoner, rows in runtimes.items()},
    }


if __name__ == "__main__":
    save(OUTPUT, audit())
    print(OUTPUT)
