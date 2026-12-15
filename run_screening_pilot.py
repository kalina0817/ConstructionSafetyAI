"""Screen the original 12 pilot photos with one fixed detector configuration."""

from argparse import ArgumentParser
from datetime import datetime, timezone

from inference_graph import SCREENING
from screening_run import PILOTS, REASONERS, ROOT, RULES, detect_photo, finish_screening, save_json


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=REASONERS, action="append",
                        help="Run only this method. Repeat to select more than one.")
    args = parser.parse_args()
    methods = list(dict.fromkeys(args.method or REASONERS))
    photos = ROOT / "research" / "worker_machine_blind_12" / "reviewer" / "photos"
    images = sorted(photos.glob("Photo_*.jpg"))
    if len(images) != 12:
        raise RuntimeError(f"Expected 12 pilot photos, found {len(images)}.")
    folder = PILOTS / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Saving pilot results to {folder}", flush=True)
    detector = "YOLO11n"
    rows = []
    inputs = []

    def run_method(image, reasoner, detection, detection_error):
        target = folder / image.stem / reasoner
        target.mkdir(parents=True)
        report = finish_screening(
            image, image.name, detector, reasoner, target, detection, detection_error,
            progress=lambda index, count: print(f"{image.name} {reasoner}: worker view {index}/{count}", flush=True),
        )
        findings = report.get("safety_assessment", {}).get("findings", [])
        rows.append({
            "photo": image.name, "reasoner": reasoner, "status": report["reasoning_status"],
            "alerts": len(findings),
            "unclear_ppe": sum(row["status"] == "unassessable" for row in report.get("worker_ppe", [])),
            "time_per_photo": round(report.get("detection_seconds", 0) + report["reasoning_seconds"], 3)
            if detection else None,
            "report": str(target.relative_to(folder) / SCREENING),
        })
        save_json(folder / "comparison.json", {"detector": detector, "rows": rows})
        print(image.name, reasoner, report["reasoning_status"], flush=True)

    for image in images:
        detection_error = None
        try:
            detection = detect_photo(image, detector, folder / image.stem / "detector")
        except (OSError, ValueError, RuntimeError) as error:
            detection = None
            detection_error = str(error)
        inputs.append((image, detection, detection_error))
        if RULES in methods:
            run_method(image, RULES, detection, detection_error)

    for image, detection, detection_error in inputs:
        for reasoner in methods:
            if reasoner != RULES:
                run_method(image, reasoner, detection, detection_error)


if __name__ == "__main__":
    main()
