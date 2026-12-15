"""GraphML API shared by the screening and capstone apps."""

from capstone.construction_safety.inference_graph import (
    DETECTIONS,
    SCREENING,
    VISUAL_REASONING,
    graphml_bytes,
    read_report,
    report_path,
    report_paths,
    save_graph,
)
