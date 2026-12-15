"""Match independent reviewer labels to exact alert subjects in a fixed-detector pilot."""

import csv
import json
from io import StringIO

from screening_assessment import PPE_ITEMS

LABEL_TEMPLATE = "photo,worker,item,machine,label\nPhoto_01.jpg,Worker 1,helmet,,unclear\n"


def read_labels(data):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    columns = {"photo", "worker", "item", "machine", "label"}
    if columns - set(reader.fieldnames or []):
        raise ValueError("Use the provided photo, worker, item, machine, and label columns.")
    labels = {}
    for number, row in enumerate(reader, 2):
        photo, worker, item, machine, label = ((row[key] or "").strip() for key in
                                               ("photo", "worker", "item", "machine", "label"))
        if not photo or not worker or (bool(item) == bool(machine)) or (item and item not in PPE_ITEMS):
            raise ValueError(f"Row {number} needs a photo, worker, and either one gear item or one machine.")
        key = photo, worker, item, machine
        if key in labels or label not in ("concern", "clear", "unclear"):
            raise ValueError(f"Row {number} repeats a check or uses an invalid label.")
        labels[key] = label
    if not labels:
        raise ValueError("The label file has no checks.")
    return labels


def score_pilot(rows, folder, labels):
    counts = dict.fromkeys(("Correct alerts", "False alerts", "Missed concerns", "Unclear labels", "Scored checks"), 0)
    for row in rows:
        report = json.loads((folder / row["report"]).read_text(encoding="utf-8"))
        if report.get("detection_error"):
            continue
        names = report["subject_labels"]
        alerts = set()
        for finding in report["safety_assessment"]["findings"]:
            worker, *objects = finding["source_object_ids"]
            item = finding.get("item", "")
            alerts.add((names[worker], item, "" if item else names[objects[0]]))
        for (photo, worker, item, machine), label in labels.items():
            if photo != row["photo"]:
                continue
            has_alert = (worker, item, machine) in alerts
            if label == "unclear":
                counts["Unclear labels"] += 1
                continue
            counts["Scored checks"] += 1
            if label == "concern":
                counts["Correct alerts" if has_alert else "Missed concerns"] += 1
            elif has_alert:
                counts["False alerts"] += 1
    return counts
