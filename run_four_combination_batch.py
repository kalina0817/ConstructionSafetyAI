"""Run the 11 original photos through the four app configurations, with safe resume."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import msvcrt
from pathlib import Path
import sys
from time import perf_counter

import requests

from inference_graph import DETECTIONS, SCREENING, read_report
from screening_run import (
    DETECTION_CONFIDENCE, DETECTION_IMAGE_SIZE, DETECTORS, ROOT, SCREENING_VERSION,
    detect_photo, finish_screening, save_json,
)
from vision_language_reasoning import MODELS, OLLAMA_URL, ensure_local_ollama, model_request_settings

IMAGES = ("0000001", "0000007", "0000015", "0000019", "0000020", "0000039",
          "0000041", "0000046", "0000327", "0000424", "0004235")
IMAGE_ROOT = ROOT.parent / "ConstructionSite-10k-Implementation" / "10k_images"
DEFAULT_OUTPUT = ROOT / "reports" / "batch_11_four_combinations"
SMOKE = ("0000039", "YOLO11n", "Qwen3-VL")
REASONERS = ("Qwen3-VL", "MiniCPM-V")
JOBS = [(image, detector, reasoner) for reasoner in REASONERS for detector in DETECTORS for image in IMAGES]
SOURCE_FILES = (
    "app.py", "integrated_app.py", "screening_run.py", "unified_inference.py", "reasoning_engine.py",
    "screening_assessment.py", "ppe_safety_rules.py", "vision_language_reasoning.py",
    "fall_edge_screening.py", "screening_report_view.py",
)


def read_json(path):
    try:
        return read_report(path)
    except (OSError, ValueError):
        return None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def exclusive_batch():
    lock_path = DEFAULT_OUTPUT.parent / ".screening_batch_11.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SystemExit("Another 11-photo batch is already running.") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def ollama_get(endpoint):
    response = requests.get(OLLAMA_URL.rsplit("/", 1)[0] + "/" + endpoint, timeout=15)
    response.raise_for_status()
    return response.json()


def model_digest(reasoner):
    model_id = MODELS[reasoner]
    entry = next((m for m in ollama_get("tags")["models"] if m["name"] == model_id), None)
    if not entry or not entry.get("digest"):
        raise RuntimeError(f"Cannot verify the installed digest for {model_id}.")
    return entry["digest"]


def manifest(image_root):
    from unified_inference import MODEL_PATHS, RTDETR_MODEL_PATHS

    if (DETECTION_CONFIDENCE, DETECTION_IMAGE_SIZE) != (0.25, 640):
        raise RuntimeError("The app's detector settings differ from the requested 0.25 and 640.")
    ensure_local_ollama(MODELS["Qwen3-VL"])
    configured = {"YOLO11n": MODEL_PATHS, "RT-DETR-L": RTDETR_MODEL_PATHS}
    return {
        "screening_version": SCREENING_VERSION,
        "app_source_sha256": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "images": {key: {"path": str(image_root / f"{key}.jpg"),
                         "sha256": digest(image_root / f"{key}.jpg")} for key in IMAGES},
        "detectors": {
            key: {name: {"path": str(path), "sha256": digest(path)} for name, path in paths.items()}
            for key, paths in configured.items()
        },
        "reasoners": {
            key: {"model_id": MODELS[key], "model_digest": model_digest(key),
                  "request_settings": model_request_settings(MODELS[key], response_format=True)}
            for key in REASONERS
        },
        "runtime": {"python": sys.version, "ollama": ollama_get("version")["version"],
                    **{name: version(name) for name in ("torch", "ultralytics", "Pillow", "opencv-python")}},
        "confidence": DETECTION_CONFIDENCE,
        "image_size": DETECTION_IMAGE_SIZE,
        "fall_edge": True,
    }


def case_path(output, job):
    image, detector, reasoner = job
    return output / image / f"{detector}__{reasoner}"


def attempts(folder):
    return sorted(folder.glob("attempt-*"), reverse=True)


def new_attempt(folder):
    previous = attempts(folder)
    number = int(previous[0].name.split("-")[-1]) + 1 if previous else 1
    target = folder / f"attempt-{number:04}"
    target.mkdir(parents=True, exist_ok=False)
    return target


def completed_report(report, job, frozen):
    if not isinstance(report, dict):
        return False
    image, detector, reasoner = job
    fall = report.get("fall_edge") or {}
    return (
        isinstance(report.get("reasoning_seconds"), (float, int))
        and report.get("screening_version") == frozen["screening_version"]
        and report.get("original_photo_name") == f"{image}.jpg"
        and report.get("detection_model") == detector
        and report.get("reasoning_model") == reasoner
        and report.get("reasoning_model_id") == frozen["reasoners"][reasoner]["model_id"]
        and report.get("screening_checkpoints") == {
            name: value["path"] for name, value in frozen["detectors"][detector].items()
        }
        and report.get("confidence_threshold") == frozen["confidence"]
        and report.get("image_size") == frozen["image_size"]
        and not report.get("detection_error")
        and report.get("reasoning_status") in ("COMPLETED", "SKIPPED")
        and fall.get("status") == "COMPLETED"
        and fall.get("model_id") == frozen["reasoners"][reasoner]["model_id"]
        and set(fall.get("states", {})) == {"2", "3"}
    )


def result_for(output, job, frozen, fingerprint):
    latest = None
    for folder in attempts(case_path(output, job)):
        record = read_json(folder / "attempt.json")
        if not isinstance(record, dict) or record.get("manifest_sha256") != fingerprint:
            continue
        report_path = folder / SCREENING
        report = read_json(report_path)
        # The app writes the final report atomically. Recover it even if the batch
        # was stopped just before it could update its own marker and CSV.
        if completed_report(report, job, frozen):
            return {
                **record, "status": "COMPLETED", "attempt": folder.name,
                "report": str(report_path.relative_to(output)),
                "elapsed_seconds": record.get("elapsed_seconds", report["reasoning_seconds"]),
                "detection_seconds": report.get("detection_seconds"),
                "visual_status": report.get("reasoning_status"),
                "fall_edge_status": report["fall_edge"]["status"],
            }
        if latest is None:
            latest = {**record, "attempt": folder.name,
                      "report": str(report_path.relative_to(output)) if report_path.exists() else ""}
    return latest or {"status": "PENDING"}


def refresh_csv(output, frozen, fingerprint):
    columns = ("image_id", "detector", "reasoner", "status", "attempt", "elapsed_seconds",
               "detection_seconds", "visual_status", "fall_edge_status", "report", "error")
    temporary = output / "progress.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for job in JOBS:
            writer.writerow(dict(zip(columns[:3], job)) | result_for(output, job, frozen, fingerprint))
    temporary.replace(output / "progress.csv")


def recover_interruptions(output, frozen, fingerprint):
    for job in JOBS:
        for folder in attempts(case_path(output, job)):
            record = read_json(folder / "attempt.json")
            if not record or record.get("status") != "RUNNING" or record.get("manifest_sha256") != fingerprint:
                continue
            if not completed_report(read_json(folder / SCREENING), job, frozen):
                save_json(folder / "attempt.json", {**record, "status": "INTERRUPTED", "finished_utc": now()})


def detect_once(output, image, detector, frozen, fingerprint):
    folder = output / image / "_detections" / detector
    for candidate in attempts(folder):
        marker = read_json(candidate / "attempt.json")
        if not marker or marker.get("manifest_sha256") != fingerprint:
            continue
        result = read_json(candidate / "output" / DETECTIONS)
        if (isinstance(result, dict) and isinstance(result.get("scene_graph"), dict)
                and result.get("screening_checkpoints") == {
                    name: data["path"] for name, data in frozen["detectors"][detector].items()
                }
                and result.get("confidence_threshold") == frozen["confidence"]
                and result.get("image_size") == frozen["image_size"]):
            result["detection_seconds"] = marker.get("elapsed_seconds")
            return result
    attempt = new_attempt(folder)
    save_json(attempt / "attempt.json", {"manifest_sha256": fingerprint, "started_utc": now()})
    started = perf_counter()
    result = detect_photo(Path(frozen["images"][image]["path"]), detector, attempt / "output")
    save_json(attempt / "attempt.json", {"manifest_sha256": fingerprint, "finished_utc": now(),
                                         "elapsed_seconds": round(perf_counter() - started, 3)})
    return result


def run_job(output, job, frozen, fingerprint, detector_errors, ollama_version):
    image, detector, reasoner = job
    if result_for(output, job, frozen, fingerprint)["status"] == "COMPLETED":
        return
    folder = new_attempt(case_path(output, job))
    marker = folder / "attempt.json"
    record = {"manifest_sha256": fingerprint, "started_utc": now(), "status": "RUNNING",
              "ollama_version": ollama_version}
    save_json(marker, record)
    refresh_csv(output, frozen, fingerprint)
    print(f"Starting {image} / {detector} / {reasoner}", flush=True)
    started = perf_counter()
    try:
        photo = Path(frozen["images"][image]["path"])
        if digest(photo) != frozen["images"][image]["sha256"]:
            raise RuntimeError("The original photo changed after the batch started.")
        if model_digest(reasoner) != frozen["reasoners"][reasoner]["model_digest"]:
            raise RuntimeError("The installed model changed after the batch started.")
        key = (image, detector)
        if key not in detector_errors:
            try:
                detection = detect_once(output, image, detector, frozen, fingerprint)
            except (OSError, RuntimeError, ValueError) as error:
                detector_errors[key] = str(error)
        if key in detector_errors:
            report = finish_screening(photo, photo.name, detector, reasoner, folder,
                                      detection_error=detector_errors[key], fall_edge=True)
        else:
            report = finish_screening(
                photo, photo.name, detector, reasoner, folder, detection=detection, fall_edge=True,
                progress=lambda index, count: print(f"  Worker view {index}/{count}", flush=True),
            )
        visual = report.get("visual_reasoning") or {}
        fall = report.get("fall_edge") or {}
        record.update(detection_seconds=report.get("detection_seconds"), visual_status=report.get("reasoning_status"),
                      fall_edge_status=fall.get("status"),
                      elapsed_seconds=report["reasoning_seconds"])
        if completed_report(report, job, frozen):
            record["status"] = "COMPLETED"
        else:
            record.update(status="RUNTIME_FAILURE", error=report.get("detection_error") or visual.get("error")
                          or fall.get("error") or "The app report was incomplete or did not match the frozen settings.")
    except KeyboardInterrupt:
        record["status"] = "INTERRUPTED"
        raise
    except Exception as error:
        record.update(status="RUNTIME_FAILURE", error=f"{type(error).__name__}: {error}")
    finally:
        record.setdefault("elapsed_seconds", round(perf_counter() - started, 3))
        record["finished_utc"] = now()
        save_json(marker, record)
        refresh_csv(output, frozen, fingerprint)
        print(f"{image} / {detector} / {reasoner}: {record['status']}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--images", type=Path, default=IMAGE_ROOT)
    cli.add_argument("--verify-only", action="store_true", help="Stop after the first completed end-to-end check.")
    cli.add_argument("--keep-failures", action="store_true",
                     help="Leave recorded failures intact and continue interrupted or pending jobs.")
    cli.add_argument("--image-id", choices=IMAGES, help="Screen only this pilot photo.")
    cli.add_argument("--detector", choices=DETECTORS, help="Screen only with this detector.")
    cli.add_argument("--unload-between-photos", action="store_true",
                     help="Release the Ollama model after each run to recover local memory.")
    args = cli.parse_args()
    if args.verify_only and (args.image_id or args.detector):
        cli.error("Use --verify-only for the standard smoke check, or select a photo or detector.")
    jobs = [job for job in JOBS if (not args.image_id or job[0] == args.image_id)
            and (not args.detector or job[1] == args.detector)]
    output = args.output.resolve()
    with exclusive_batch():
        frozen = manifest(args.images.resolve())
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "manifest.json"
        ollama_version = frozen["runtime"]["ollama"]
        if manifest_path.exists():
            saved = read_json(manifest_path)
            compatible = {**frozen, "runtime": {**frozen["runtime"],
                                               "ollama": saved["runtime"]["ollama"]}}
            if saved != compatible:
                raise SystemExit("Settings changed from the saved manifest. Preserve this batch and choose a new --output.")
            if ollama_version != saved["runtime"]["ollama"]:
                print(f"Ollama runtime updated from {saved['runtime']['ollama']} to {ollama_version}. "
                      "New attempts record the installed runtime version.", flush=True)
            frozen = saved
        else:
            if any(output.iterdir()):
                raise SystemExit("This output directory already contains data without a matching manifest.")
            save_json(manifest_path, frozen)
        fingerprint = digest(manifest_path)
        recover_interruptions(output, frozen, fingerprint)
        refresh_csv(output, frozen, fingerprint)
        detector_errors = {}
        if SMOKE in jobs:
            run_job(output, SMOKE, frozen, fingerprint, detector_errors, ollama_version)
            smoke = result_for(output, SMOKE, frozen, fingerprint)
            if smoke["status"] != "COMPLETED" or smoke.get("visual_status") != "COMPLETED":
                raise SystemExit("End-to-end verification did not complete. The remaining batch was not started.")
            print(f"End-to-end verification passed. Output: {output}", flush=True)
            if args.verify_only:
                return
        print("Starting the remaining combinations, one reasoner request at a time.", flush=True)
        for job in jobs:
            if job != SMOKE:
                status = result_for(output, job, frozen, fingerprint)["status"]
                if status == "COMPLETED" or (args.keep_failures and status == "RUNTIME_FAILURE"):
                    continue
                run_job(output, job, frozen, fingerprint, detector_errors, ollama_version)
                if args.unload_between_photos:
                    try:
                        endpoint = OLLAMA_URL.rsplit("/", 1)[0] + "/generate"
                        requests.post(endpoint, json={"model": MODELS[job[2]], "keep_alive": 0, "stream": False},
                                      timeout=(5, 60)).raise_for_status()
                    except requests.RequestException as error:
                        print(f"Could not release the model after {job[0]}: {error}", flush=True)
        counts = {status: sum(result_for(output, job, frozen, fingerprint)["status"] == status for job in jobs)
                  for status in ("COMPLETED", "RUNTIME_FAILURE")}
        print(f"Pass finished: {counts}", flush=True)
        if counts["RUNTIME_FAILURE"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
