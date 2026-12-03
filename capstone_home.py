from pathlib import Path

import streamlit as st

st.title("Construction Safety AI")
intro, picture = st.columns([5, 6], gap="large", vertical_alignment="center")
with intro:
    st.write("Screen a jobsite photo for missing protective gear and workers who appear close to machines.")
    if st.button("Check a photo", type="primary", icon=":material/image_search:"):
        st.switch_page("integrated_app.py")
with picture:
    example = Path(__file__).resolve().parent / (
        "research/worker_machine_blind_12/evaluation/yolo11n_rules_baseline/Photo_01/unified_detections.jpg"
    )
    if example.is_file():
        st.image(str(example), alt="Pilot photo with boxes around detected objects")

st.header("From photo to safety report")
with st.container(border=True):
    st.markdown(
        "1. **Upload and choose.** Add one photo and choose a detection model and a reasoning method.\n"
        "2. **Run Screening.** The app finds workers, protective gear, tools, and vehicles. "
        "It links the gear to individual workers and checks how close each worker appears to each machine.\n"
        "3. **Read and download.** Alerts appear automatically. Open an alert to highlight its evidence in the photo. "
        "The app saves the report so you can reopen it later."
    )
