import streamlit as st

from inference_graph import DETECTIONS, SCREENING, read_report, report_path
from screening_report_graph import has_reasoning_result
from screening_report_view import photo_name, render_report
from screening_run import REPORTS, RUNS

st.title("Saved reports")
search = st.text_input("Find a report by photo name, model, or run date").strip().casefold()
records = {}
unreadable = 0
for root in (RUNS, REPORTS / "inference_runs"):
    for folder in sorted(root.glob("*/"), reverse=True):
        if not folder.is_dir():
            continue
        path = report_path(folder, SCREENING)
        if not path.is_file():
            path = report_path(folder, DETECTIONS)
        if not path.is_file():
            continue
        try:
            report = read_report(path)
        except (OSError, ValueError):
            unreadable += 1
            continue
        if not isinstance(report, dict):
            unreadable += 1
            continue
        if not has_reasoning_result(report):
            continue
        label = " · ".join([photo_name(report), report.get("detection_model") or "Detector unknown",
                            report.get("reasoning_model") or "Method unknown", folder.name])
        if search in label.casefold():
            records[folder] = (label, report)

if unreadable:
    st.caption(f"Could not read {unreadable} saved report files.")
if records:
    choice = st.selectbox("Open a saved check", records, format_func=lambda folder: records[folder][0])
    render_report(records[choice][1], choice)
elif search:
    st.info("No saved photos or models match your search.")
else:
    st.info("Your first report will appear here after you screen a photo.")
