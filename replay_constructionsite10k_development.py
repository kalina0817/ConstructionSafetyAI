"""Replay the saved development observations through both decision engines."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from benchmark_constructionsite10k import OUT, REF, ROOT, load, save


from inference_graph import SCREENING, report_paths


def parse_saved(graph, raw):
    from vision_language_reasoning import read_worker_observations

    observations = {"worker_ppe": [], "worker_context": [], "machinery_assessments": {}, "ppe_diagnostics": {}}
    for node in graph["nodes"]:
        worker = node["object_id"]
        if node["object_category"] != "person" or worker not in raw:
            continue
        view = worker
        text = raw[view]
        parsed, context = read_worker_observations(text, worker, list(json.loads(text).get("machinery", {})))
        retry = worker + "_original_view"
        if retry in raw:
            text = raw[retry]
            revised, revised_context = read_worker_observations(text, worker, list(json.loads(text).get("machinery", {})))
            if revised_context["subject"] == "person":
                parsed, context, view = revised, revised_context, retry
        detail_view = worker + "_head_detail"
        if detail_view in raw and context["subject"] == "person":
            detail, _ = read_worker_observations(
                json.dumps({"subject": "person", "headwear": json.loads(raw[detail_view])}), worker, []
            )
            if detail["worker_ppe"] and detail["worker_ppe"][0]["status"] != "unassessable":
                parsed["worker_ppe"] = [row for row in parsed["worker_ppe"] if row["item"] != "helmet"]
                parsed["worker_ppe"].append(detail["worker_ppe"][0])
                parsed["ppe_diagnostics"]["helmet"] = {**detail["ppe_diagnostics"]["helmet"], "view": detail_view}
        observations["worker_ppe"].extend(parsed["worker_ppe"])
        observations["worker_context"].append(context)
        observations["machinery_assessments"].update(parsed["machinery_assessments"])
        observations["ppe_diagnostics"][worker] = {
            item: {"view": view, **value} for item, value in parsed["ppe_diagnostics"].items()
        }
    return observations


def replay():
    old = OUT / "pre_upgrade_app"
    if not (old / "screening_assessment.py").is_file():
        with zipfile.ZipFile(OUT / "pre_upgrade_app.zip") as archive:
            archive.extractall(old)
    from screening_assessment import screen_scene
    sources = {load(path)["original_photo_name"].split(".")[0]: path
               for path in report_paths(ROOT / "reports/screening_runs_v2", SCREENING)}
    listing = load(OUT / "holdout.json")["development_ids"]
    summary = []
    for key in listing:
        source = sources[key]
        report = load(source)
        original = REF / "10k_images" / f"{key}.jpg"
        assert original.read_bytes() == Path(report["original_photo_path"]).read_bytes()
        graph = report["scene_graph"]
        raw = report.get("visual_reasoning", {}).get("raw_response") or {}
        prefix = OUT / "development" / key
        prefix.mkdir(parents=True, exist_ok=True)
        old_output = subprocess.run([sys.executable, "-c",
                                     "import json,sys; from screening_assessment import screen_scene;"
                                     f"sys.path.append({str(ROOT)!r});"
                                     "from replay_constructionsite10k_development import parse_saved;"
                                     "g,v=json.load(sys.stdin);print(json.dumps(screen_scene(g,parse_saved(g,v))))"],
                                    cwd=old, input=json.dumps([graph, raw]), capture_output=True,
                                    encoding="utf-8", check=True)
        before = json.loads(old_output.stdout)
        save(prefix / "current.json", {**before, "original_photo_path": str(original), "source_report": str(source)})
        updated = parse_saved(graph, raw)
        after = screen_scene(graph, updated)
        save(prefix / "upgraded.json", {**after, "original_photo_path": str(original), "source_report": str(source),
                                       "raw_response": raw, "parsed_replay": updated})
        summary.append({"id": key, "archived": report["screening_outcome"]["finding_count"],
                        "current": before["screening_outcome"]["finding_count"],
                        "upgraded": after["screening_outcome"]["finding_count"],
                        "current_machinery": before["safety_assessment"]["summary"]["potential_worker_machinery_interaction"],
                        "upgraded_machinery": after["safety_assessment"]["summary"]["potential_worker_machinery_interaction"]})
    save(OUT / "development" / "summary.json", summary)


if __name__ == "__main__":
    replay()
