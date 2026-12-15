import streamlit as st

from reasoning_engine import MACHINERY_REVIEW_DISTANCE_RATIO

st.title("What the app checks")
st.header("Protective gear on each worker")
st.write("The app checks each item separately. A blocked view of the hands still leaves the other gear checks available.")
st.table([
    {"Gear": "Hard hat", "Example": "A clearly visible bare head can trigger a hard hat alert."},
    {"Gear": "Safety vest", "Example": "An unobstructed torso can show whether a vest is visible."},
    {"Gear": "Gloves", "Example": "Mark the glove check unclear if a tool hides the worker's hands."},
    {"Gear": "Boots", "Example": "Mark the boot check unclear if the photo cuts off the worker's feet."},
    {"Gear": "Eye protection", "Example": "A clear view of the eyes can show safety glasses or goggles. Glare can make this check unclear."},
])

st.header("Workers near machines")
st.write("The app checks each detected worker against each detected machine. It raises a danger area alert "
         "when their boxes overlap or their nearest edges are within "
         f"{MACHINERY_REVIEW_DISTANCE_RATIO:.0%} of the photo's diagonal.")
st.warning("Danger area alert: Worker 1 appears close to the excavator.")
st.write("The visual methods can add context, such as whether Worker 1 appears seated in the cab. "
         "A photo can show apparent closeness. Actual distance and motion need an on-site check.")

st.header("Optional fall and edge check")
st.write("This check looks for a visible worker near an exposed elevated edge and for an accessible excavation "
         "edge without visible protection. Findings highlight the worker or edge in the photo. "
         "Actual height and depth require an on-site measurement.")
