from datetime import datetime
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from screening_report_view import render_report
from screening_run import DETECTORS, REASONERS, RUNS, detect_photo, finish_screening

st.title("Check a photo")
st.write("Upload one jobsite photo and choose how the app finds objects and checks for concerns.")

with st.container(border=True):
    uploaded = st.file_uploader("Jobsite photo", type=["jpg", "jpeg", "png"])
    image_bytes = None
    if uploaded is not None:
        try:
            contents = uploaded.getvalue()
            with Image.open(BytesIO(contents)) as candidate:
                if candidate.format not in ("JPEG", "PNG"):
                    raise ValueError("Unexpected file format")
                candidate.verify()
            image_bytes = contents
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("This photo could not be opened. Upload a readable JPG or PNG.")
    settings, preview = st.columns([3, 2])
    with settings:
        detector = st.selectbox("Detection model", DETECTORS,
                                help="The selected family loads checkpoints for protective gear, Toolset-35, and vehicles.")
        reasoner = st.selectbox("Reasoning method", REASONERS, key="reasoning_model",
                               help="All methods apply the photo rules. The visual models also inspect the full scene and worker close-ups.")
        fall_edge = st.checkbox("Also check for fall and edge concerns",
                                help="Uses the selected visual model, or Qwen3-VL with scene-graph rules.")
        run = st.button("Run Screening", type="primary", disabled=image_bytes is None)
    with preview:
        if image_bytes is not None:
            st.image(image_bytes, alt="Uploaded jobsite photo")

if run:
    folder = RUNS / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    photo = folder / ("original" + Path(uploaded.name).suffix.lower())
    photo.write_bytes(image_bytes)
    with st.status("Finding workers, protective gear, tools, and vehicles") as progress:
        try:
            detected = detect_photo(photo, detector, folder / "detector")
        except (OSError, RuntimeError, ValueError) as error:
            report = finish_screening(photo, uploaded.name, detector, reasoner, folder, detection_error=str(error))
            progress.update(label="Object detection could not finish", state="error")
        else:
            progress.update(label="Checking workers and machines")
            report = finish_screening(
                photo, uploaded.name, detector, reasoner, folder, detected,
                fall_edge=fall_edge,
                progress=lambda index, total: progress.update(
                    label=f"{reasoner} is checking worker view {index} of {total}"
                ),
            )
            status = report["reasoning_status"]
            if status in ("COMPLETED", "SKIPPED"):
                progress.update(label="Report saved", state="complete")
            else:
                progress.update(label="Report saved with incomplete visual checks", state="complete")
    st.session_state["screening_result"] = (report, folder)

if "screening_result" in st.session_state:
    report, folder = st.session_state["screening_result"]
    st.divider()
    render_report(report, folder)
