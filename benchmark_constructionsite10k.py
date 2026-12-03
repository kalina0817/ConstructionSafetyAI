"""Freeze and run a matched ConstructionSite-10k evaluation using local originals."""
import argparse
import ast
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import zipfile

from inference_graph import DETECTIONS, SCREENING, read_report, report_path, report_paths

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports" / "constructionsite10k_comparison"
REF = ROOT.parent / "ConstructionSite-10k-Implementation"
TEST = REF / "dataset_download" / "test.parquet"
EVALUATOR = REF / "Evaluations" / "safety_violation_vqa" / "vqa_evaluator.py"
GEMINI = EVALUATOR.parent / "gemini_5_shot" / "gemini_5_shot_random1_vqa_seed1.json"
LABELS = REF / "Annotations" / "random1_vqa_references.json"
VISUAL_PILOT_MANIFEST = ROOT / "reports" / "batch_11_fixed_full" / "manifest.json"


def load(path):
    return read_report(path)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def test_images():
    from pyarrow.parquet import ParquetFile
    for batch in ParquetFile(TEST).iter_batches(columns=["image_id", "image"], batch_size=20):
        for row in batch.to_pylist():
            yield row["image_id"], row["image"]["bytes"]


def freeze():
    if (OUT / "holdout.json").is_file():
        raise FileExistsError("The holdout is already frozen.")
    labels, archive = load(LABELS), load(GEMINI)
    splits = load(REF / "Annotations" / "dataset10k_metadata.json")
    dev = {load(path)["original_photo_name"].split(".")[0]
           for path in report_paths(ROOT / "reports/screening_runs_v2", SCREENING)
           if load(path).get("original_photo_name", "").split(".")[0] in labels}
    other = load(ROOT / "research/worker_machine_blind_12/evaluation/source_key.json")["photos"]
    excluded = dev | {row["source_id"] for row in other.values()}
    pilot_images = load(VISUAL_PILOT_MANIFEST)["images"] if VISUAL_PILOT_MANIFEST.is_file() else {}
    excluded.update(pilot_images)
    pilot_hashes = {image["sha256"] for image in pilot_images.values()}
    training_dirs = [
        ROOT / "data/processed/construction-ppe-corrected/train/images",
        ROOT / "data/processed/construction-vehicle-detection-clean-loader-corrected/train/images",
        ROOT / "data/processed/construction-toolset-35-restored/train/images",
        ROOT / "data/processed/ppe_detector/train/images",
    ]
    training_hashes, inventory = set(), {}
    for folder in training_dirs:
        files = [f for f in folder.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        inventory[str(folder)] = len(files)
        training_hashes.update(sha(f) for f in files)
    rows, exclusions, seen = [], {}, set()
    for key, image in test_images():
        digest = hashlib.sha256(image).hexdigest() if image else None
        if key in seen:
            raise ValueError(f"Duplicate test image ID {key}")
        seen.add(key)
        cause = ("development" if key in excluded or digest in pilot_hashes
                 else "reference training split" if key in splits["training_split"]
                 else "unmatched label or prediction" if key not in labels or key not in archive else
                 "missing photo" if not digest else "exact match in available app training files" if digest in training_hashes else None)
        if cause:
            exclusions[key] = cause
        else:
            rows.append({"id": key, "sha256": digest, "reference": labels[key], "archived_gemini": archive[key]})
    ranked = sorted(rows, key=lambda row: hashlib.sha256(("fall-edge-v1:" + row["id"]).encode()).hexdigest())
    fall_ids = set()
    for rule in ("2", "3"):
        fall_ids.update(row["id"] for row in [r for r in ranked if rule in r["reference"]][:2])
    fall_ids.update(row["id"] for row in [r for r in ranked if not ({"2", "3"} & r["reference"].keys())][:2])
    save(OUT / "holdout.json", {"rows": rows, "exclusions": exclusions, "test_rows": len(seen),
                               "fall_edge_ids": sorted(fall_ids),
                               "development_ids": sorted(dev), "training_file_counts": inventory,
                               "settings": {"detector": "YOLO11n", "reasoner": "Scene-graph rules",
                                            "confidence": 0.25, "image_size": 640, "app_optional_check": False},
                               "reference_sha256": sha(LABELS), "archive_sha256": sha(GEMINI),
                               "evaluator_sha256": sha(EVALUATOR)})
    print(f"Frozen {len(rows)}/{len(seen)} matched photos", flush=True)


def fall_pass():
    from fall_edge_screening import check_fall_edges
    from vision_language_reasoning import MODELS
    config = load(OUT / "holdout.json")
    if "fall_edge_ids" not in config:
        ranked = sorted(config["rows"], key=lambda r: hashlib.sha256(("fall-edge-v1:" + r["id"]).encode()).hexdigest())
        config["fall_edge_ids"] = sorted({r["id"] for rule in ("2", "3")
            for r in [r for r in ranked if rule in r["reference"]][:2]} |
            {r["id"] for r in [r for r in ranked if not ({"2", "3"} & r["reference"].keys())][:2]})
        save(OUT / "fall_edge_manifest.json", {"ids": config["fall_edge_ids"], "model": MODELS["Qwen3-VL"]})
    pending = set(config["fall_edge_ids"])
    dest = OUT / "fall_edge"
    dest.mkdir(exist_ok=True)
    for key, data in test_images():
        if key not in pending:
            continue
        pending.remove(key)
        folder = dest / key
        folder.mkdir(exist_ok=True)
        photo = folder / f"{key}.jpg"
        photo.write_bytes(data)
        result = folder / "fall_edge.json"
        if not result.exists():
            save(result, check_fall_edges(photo, MODELS["Qwen3-VL"]))
            print(f"Finished fall/edge photo {key}", flush=True)
        if not pending:
            break


def detector_pass(priority=False):
    import unified_inference as detector
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    detector.YOLO = lru_cache(maxsize=3)(detector.YOLO)
    detector.cv2.imwrite = lambda *_: True
    for entry in load(OUT / "pre_upgrade_settings.json")["detectors"]["YOLO11n"].values():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("Frozen checkpoint hash mismatch.")
    eligible = {row["id"]: row["sha256"] for row in load(OUT / "holdout.json")["rows"]}
    if priority:
        chosen = set(load(OUT / "priority_manifest.json")["ids"])
        eligible = {key: digest for key, digest in eligible.items() if key in chosen}
    dest = OUT / "detections"
    dest.mkdir(exist_ok=True)
    original_args = sys.argv[:]
    scratch = OUT / "input"
    scratch.mkdir(exist_ok=True)
    with open(os.devnull, "w") as quiet:
        for index, (key, data) in enumerate(test_images(), 1):
            if key not in eligible:
                continue
            target = dest / key
            if report_path(target, DETECTIONS).is_file() or (target / "failure.json").is_file():
                continue
            if target.is_dir() and not any(target.iterdir()):
                target.rmdir()
            file = scratch / f"{key}.jpg"
            try:
                if hashlib.sha256(data).hexdigest() != eligible[key]:
                    raise ValueError("Frozen photo hash mismatch.")
                file.write_bytes(data)
                sys.argv = [original_args[0], "--image", str(file), "--conf", "0.25", "--imgsz", "640",
                            "--output-dir", str(target), "--screening-model", "yolo", "--graph-only"]
                with redirect_stdout(quiet):
                    detector.main()
            except (Exception, SystemExit) as error:
                target.mkdir(exist_ok=True)
                save(target / "failure.json", {"error": repr(error)})
            finally:
                sys.argv = original_args
                file.unlink(missing_ok=True)
            if index % 25 == 0:
                print(f"Processed through test row {index}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "detect", "fall", "priority"])
    {"freeze": freeze, "detect": detector_pass, "fall": fall_pass,
     "priority": lambda: detector_pass(priority=True)}[parser.parse_args().stage]()
