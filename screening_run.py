"""Run and save the same screening workflow from the app or a pilot batch."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from inference_graph import DETECTIONS, SCREENING, VISUAL_REASONING, read_report, save_graph
from screening_assessment import PPE_ITEMS, screen_scene
from vision_language_reasoning import MODELS, run_vision_language_analysis
from fall_edge_screening import check_fall_edges

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
RUNS = REPORTS / "screening_runs_v2"
PILOTS = REPORTS / "screening_pilots_v2"
RULES = "Scene-graph rules"
DETECTORS = {"YOLO11n": "yolo", "RT-DETR-L": "rtdetr"}
REASONERS = [RULES, *MODELS]
SCREENING_VERSION = "2.3"
DETECTION_CONFIDENCE = 0.25
DETECTION_IMAGE_SIZE = 640


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def detect_photo(photo, detector, folder):
    started = perf_counter()
    command = [
        sys.executable, str(ROOT / "unified_inference.py"), "--image", str(photo),
        "--conf", str(DETECTION_CONFIDENCE), "--imgsz", str(DETECTION_IMAGE_SIZE), "--output-dir", str(folder),
        "--screening-model", DETECTORS[detector], "--graph-only",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, encoding="utf-8",
                            errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"Exit code {result.returncode}")
    report = read_report(folder / DETECTIONS)
    report["detection_seconds"] = round(perf_counter() - started, 3)
    return report


def finish_screening(photo, original_name, detector, reasoner, folder, detection=None, detection_error=None,
                     progress=None, fall_edge=False):
    started = perf_counter()
    report = {
        **(detection or {}),
        "screening_version": SCREENING_VERSION,
        "original_photo_name": original_name,
        "original_photo_path": str(photo),
        "detection_model": detector,
        "reasoning_model": reasoner,
        "reasoning_model_id": MODELS.get(reasoner, "scene_graph_rules"),
        "reasoning_status": "NOT_RUN",
        "detection_error": detection_error,
    }
    if detection is not None:
        visual = {}
        report["reasoning_status"] = "COMPLETED"
        if reasoner != RULES:
            # Keep a useful report on disk even if the local model hangs or the app exits.
            report["reasoning_status"] = "RUNNING"
            report.update(screen_scene(detection["scene_graph"]))
            save_graph(folder / SCREENING, report)
            try:
                visual = run_vision_language_analysis(
                    photo, detection, reasoner, folder / "visual_views", screening=True,
                    progress=progress,
                )
            except Exception as error:
                visual = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}
            report["reasoning_status"] = visual["status"]
            report["visual_reasoning"] = visual
        analysis = visual.get("analysis")
        if analysis is None and report["reasoning_status"] in ("ERROR", "PARTIAL", "VALIDATION_ERROR"):
            analysis = {"ppe_diagnostics": {
                node["object_id"]: {item: {"issue": "view_failed"} for item in PPE_ITEMS}
                for node in detection["scene_graph"]["nodes"] if node["object_category"] == "person"
            }}
        report.update(screen_scene(detection["scene_graph"], analysis))
    if fall_edge and detection is not None:
        report["fall_edge"] = {"status": "RUNNING", "findings": []}
        save_graph(folder / SCREENING, report)
        try:
            report["fall_edge"] = check_fall_edges(photo, MODELS.get(reasoner, MODELS["Qwen3-VL"]))
        except Exception as error:
            report["fall_edge"] = {"status": "ERROR", "findings": [], "error": str(error)}
    report["reasoning_seconds"] = round(perf_counter() - started, 3)
    save_graph(folder / SCREENING, report)
    if "visual_reasoning" in report:
        path = folder / VISUAL_REASONING
        save_graph(path, report["visual_reasoning"])
    return report
