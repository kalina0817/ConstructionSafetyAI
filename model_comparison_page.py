import json
from statistics import mean

import streamlit as st

from inference_graph import read_report
from pilot_scoring import LABEL_TEMPLATE, read_labels, score_pilot
from screening_run import PILOTS, REASONERS, ROOT


def alert_messages(report):
    messages = {}
    for finding in report.get("safety_assessment", {}).get("findings", []):
        item = finding.get("item")
        subjects = finding["source_object_ids"][:1 if item else 2]
        messages[finding["finding_category"], item, *subjects] = finding["observation"]
    return messages


st.title("Compare results")
pilot, detection, construction = st.tabs(["Safety screening", "Object detection", "ConstructionSite-10k"])
with construction:
    st.header("Matched ConstructionSite-10k comparison")
    benchmark_path = ROOT / "reports" / "constructionsite10k_comparison" / "results.json"
    interim = not benchmark_path.is_file()
    if interim:
        benchmark_path = benchmark_path.with_name("priority_results.json")
    if benchmark_path.is_file():
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        if interim:
            st.info("These are interim results from a frozen sample. The full holdout is still being prepared.")
        st.write(f"Results use {benchmark['matched_photos']:,} held-out photos. The 11 reviewed photos are set aside.")
        st.write("The app's hard-hat check covers part of Rule 1. A proximity alert alone cannot establish Rule 4.")
        st.caption("An unclear or failed check counts as a missed concern when the reference has a concern.")
        st.dataframe([
            {"Rule": rule, "Method": method, "Reference concerns": scores["reference_positive"],
             "Precision": scores["precision"], "Recall": scores["recall"], "F1": scores["f1"],
             "False alerts": scores["false_alerts"], "Missed concerns": scores["missed_concerns"],
             "Unclear": scores["unclear"], "Failures": None if method == "archived Gemini" else scores["failures"]}
            for method, rules in benchmark["metrics"].items() for rule, scores in rules.items()
            if rule in ("1", "4")
        ], hide_index=True)
        if benchmark.get("excavator_region_counts"):
            st.subheader("Excavator location")
            st.caption("A match overlaps a labeled excavator box by at least half of the combined area.")
            st.dataframe([
                {"Method": method, "Boxes found": scores["predicted_regions"],
                 "Labeled excavators": scores["reference_regions"], "Matches": scores["matched_iou_50"]}
                for method, scores in benchmark["excavator_region_counts"].items()
            ], hide_index=True)
        if benchmark["fall_edge"].get("metrics"):
            st.subheader("Fall and edge pilot")
            st.write("These photo findings were scored on a smaller, frozen sample.")
            st.dataframe([
                {"Rule": rule, "Method": method, **scores}
                for rule, methods in benchmark["fall_edge"]["metrics"].items() for method, scores in methods.items()
            ], hide_index=True)
        else:
            progress = benchmark["fall_edge"]
            st.caption(f"Fall and edge pilot: {len(progress['completed_ids'])} of {len(progress['planned_ids'])} saved checks.")
    else:
        st.info("The held-out comparison is still being prepared. The pilot results remain available.")
with pilot:
    st.header("Fixed-detector pilot")
    st.write("Each method uses the same 12 photos, YOLO11n detections, and photo rules. "
             "The visual methods can add gear alerts and observations about individual checks.")
    files = sorted(PILOTS.glob("*/comparison.json"), reverse=True)
    if files:
        selected = st.selectbox("Pilot run", files, format_func=lambda path: path.parent.name)
        try:
            results = json.loads(selected.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st.warning("This pilot summary could not be opened.")
        else:
            lookup = {(row["photo"], row["reasoner"]): row for row in results["rows"]}
            first, second = st.columns(2)
            reference = first.selectbox("Starting method", REASONERS)
            candidate = second.selectbox("Switch to", [method for method in REASONERS if method != reference])
            photos = sorted({photo for photo, _ in lookup
                             if (photo, reference) in lookup and (photo, candidate) in lookup})
            st.caption(f"{len(photos)} of 12 photos have a recorded attempt from both selected methods.")
            if photos:
                timed_photos = [photo for photo in photos if all(
                    lookup[photo, method]["status"] == "COMPLETED"
                    and lookup[photo, method]["time_per_photo"] is not None
                    for method in (reference, candidate)
                )]
                results_table = {"Reasoning method": [], "Alerts issued": [], "Unclear gear checks": [],
                                 "Failed or partial runs": [], "Time per photo (seconds)": []}
                for method in (reference, candidate):
                    rows = [lookup[photo, method] for photo in photos]
                    times = [lookup[photo, method]["time_per_photo"] for photo in timed_photos]
                    results_table["Reasoning method"].append(method)
                    results_table["Alerts issued"].append(sum(row["alerts"] for row in rows))
                    results_table["Unclear gear checks"].append(sum(row["unclear_ppe"] for row in rows))
                    results_table["Failed or partial runs"].append(
                        sum(row["status"] not in ("COMPLETED", "SKIPPED") for row in rows))
                    results_table["Time per photo (seconds)"].append(round(mean(times), 2) if times else None)
                st.dataframe(results_table, hide_index=True)
                st.caption(f"Average timing uses {len(timed_photos)} shared photos with both methods completed. "
                           "It includes detection and reasoning. "
                           "Alert counts include alerts the rules kept during visual failures.")
                with st.expander("Results by photo"):
                    st.dataframe([
                        {"Photo": photo, f"Alerts with {reference}": lookup[photo, reference]["alerts"],
                         f"Alerts with {candidate}": lookup[photo, candidate]["alerts"],
                         "Change in alerts": lookup[photo, candidate]["alerts"] - lookup[photo, reference]["alerts"]}
                        for photo in photos
                    ], hide_index=True)
                    photo = st.selectbox("Inspect one photo", photos)
                    try:
                        before, after = [
                            read_report(selected.parent / lookup[photo, method]["report"])
                            for method in (reference, candidate)
                        ]
                    except (OSError, ValueError):
                        st.info("The saved reports for this photo could not be opened.")
                    else:
                        previous, current = alert_messages(before), alert_messages(after)
                        changes = [
                            {"Change": "Added" if key not in previous else "Wording changed", "Alert": text}
                            for key, text in current.items() if previous.get(key) != text
                        ]
                        changes.extend({"Change": "Removed", "Alert": text}
                                       for key, text in previous.items() if key not in current)
                        if changes:
                            st.dataframe(changes, hide_index=True)
                        else:
                            st.write("Both methods issued the same alerts on this photo.")
                with st.expander("Technical details"):
                    st.json(results, expanded=False)
                with st.expander("Score both methods against human labels"):
                    st.write("Use the same labels for both methods. Record what you see before looking at alerts. "
                             "Match each label to the fixed detector's worker and machine numbers. "
                             "For a worker missed by the detector, use a distinct label such as Missed worker A.")
                    st.write("Only labeled checks contribute to the scores. Enter concern, clear, or unclear. Fill in either a gear item "
                             "(helmet, high_visibility_vest, gloves, boots, eye_protection) or a machine number.")
                    st.download_button("Download the pilot label template", LABEL_TEMPLATE,
                                       file_name="pilot_labels.csv", mime="text/csv")
                    uploaded = st.file_uploader("Upload pilot labels", type=["csv"])
                    if uploaded:
                        try:
                            labels = read_labels(uploaded.getvalue())
                            scores = [{"Reasoning method": method, **score_pilot(
                                [lookup[photo, method] for photo in photos], selected.parent, labels
                            )} for method in (reference, candidate)]
                        except (OSError, ValueError, KeyError) as error:
                            st.error(f"Could not score the pilot. {error}")
                        else:
                            st.dataframe(scores, hide_index=True)
    else:
        st.info("The revised pilot has no saved results yet.")

    st.caption("The pilot has no bundled independent human labels for the revised worker, gear, and machine checks.")
    st.header("ConstructionSite-10k baseline")
    st.write("The 12 pilot photos come from ConstructionSite-10k. The earlier pilot evaluated visible relationships "
             "and potential exposure. The revised pilot also checks whether each pair meets the photo proximity rule.")
    original = (ROOT / "research" / "worker_machine_blind_12" / "evaluation"
                / "visual_comparison" / "Morning report.md")
    if original.is_file():
        st.download_button("Download the original pilot report", original.read_bytes(),
                           file_name="original_pilot_report.md", mime="text/markdown")

with detection:
    st.header("Earlier object detection benchmark")
    st.write("Compare object-finding scores within each photo group. CPU timing uses 30 images per model in each group. "
             "The validation scores were recorded on a Tesla T4.")
    path = ROOT / "reports" / "model_benchmark" / "combined_model_comparison.json"
    try:
        benchmark = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("The saved object detection benchmark is unavailable.")
    else:
        records = benchmark.get("results", [])
        if records:
            dataset = st.selectbox("Photo group", sorted({row["dataset"] for row in records}))
            st.dataframe([
                {"Model": row["model"], "Share of detections that matched labels": row["gpu_validation"]["precision"],
                 "Share of labeled objects found": row["gpu_validation"]["recall"],
                 "Time per photo on CPU (ms)": row["local_cpu"]["mean_ms_per_image"]}
                for row in records if row["dataset"] == dataset
            ], hide_index=True)
            with st.expander("Technical details"):
                st.json(benchmark, expanded=False)
