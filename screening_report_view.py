"""Shared live and saved report presentation."""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from inference_graph import SCREENING, VISUAL_REASONING, graphml_bytes
from screening_assessment import ITEM_LABELS, PPE_ITEMS, subject_labels
from screening_report_graph import graph_report_html, has_reasoning_result, photo_name, render_result_charts
from screening_report_graph import visual_reasoning_html


def render_report(report, folder):
    graph = report.get("scene_graph") or {}
    nodes = {node["object_id"]: node for node in graph.get("nodes", [])}
    labels = report.get("subject_labels") or subject_labels(graph)
    findings = (report.get("safety_assessment") or {}).get("findings", [])
    photo = photo_name(report)
    detector = report.get("detection_model") or report.get("model_mode") or "Unknown"
    reasoner = report.get("reasoning_model") or "Unknown"

    def alert_text(finding):
        observation = finding.get("observation", "")
        if report.get("screening_version") and observation:
            return observation
        subjects = finding.get("source_object_ids", [])
        worker = next((labels[key] for key in subjects if labels.get(key, "").startswith("Worker ")), "A worker")
        if finding.get("finding_category") == "potential_missing_ppe":
            absent = {negative: item for item, (_, negative) in PPE_ITEMS.items()}
            item = next((absent[nodes[key]["class_name"].lower()] for key in subjects
                         if key in nodes and nodes[key]["class_name"].lower() in absent), None)
            gear = ITEM_LABELS.get(item, "protective gear")
            article = "a " if item in ("helmet", "high_visibility_vest") else ""
            return f"PPE alert: {worker} may be missing {article}{gear}."
        if finding.get("finding_category") == "potential_worker_machinery_interaction":
            machine = next((nodes[key]["class_name"].lower().replace("_", " ") for key in subjects
                            if key in nodes and nodes[key]["object_category"] == "machinery"), "a machine")
            return f"Danger area alert: {worker} appears close to {machine}."
        return observation or "A possible concern was recorded."

    st.caption(f"{photo} · {detector} · {reasoner}")
    if has_reasoning_result(report):
        st.subheader("Screening results charts")
        graph_image = render_result_charts(report)
        st.image(graph_image, alt="Bar charts of recorded alerts and available protective gear checks")
        st.download_button("Download graph report", graph_report_html(report),
                           file_name=f"{Path(photo).stem}_safety_report.html", mime="text/html")
    if report.get("worker_ppe") and report.get("screening_version") in ("2.0", "2.1"):
        st.caption("Archived report saved before the PPE decision update.")
    st.subheader("Safety alerts")

    def show(message, style="write"):
        getattr(st, style)(message)

    if report.get("detection_error"):
        show("Object detection failed. The app could not check this photo.", "error")
    else:
        for finding in findings:
            show(alert_text(finding), "warning")
        if not findings:
            show("No alerts were recorded. See the individual checks for what the app could assess.", "info")
        if report.get("reasoning_status") in ("PARTIAL", "ERROR", "VALIDATION_ERROR"):
            visual_run = report.get("visual_reasoning") or {}
            if visual_run.get("service_unavailable"):
                detail = "The selected visual model was unavailable."
            elif report["reasoning_status"] == "PARTIAL":
                detail = "The visual model returned incomplete results for some checks."
            else:
                detail = "The visual model could not finish checking this photo."
            show(detail + " The app kept the alerts from the photo rules.", "warning")
        elif report.get("reasoning_status") == "RUNNING":
            show("The photo rules finished. Visual results have yet to be saved.", "info")

    if findings:
        st.subheader("Evidence in the photo")
        path = Path(report.get("original_photo_path") or report.get("input_image") or report.get("image_path") or "")
        if path.is_file() and nodes:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            choice = st.selectbox("Choose an alert to highlight", range(len(findings)),
                                  format_func=lambda index: alert_text(findings[index]))
            draw = ImageDraw.Draw(image)
            width = max(2, round(min(image.size) / 250))
            font = ImageFont.load_default(size=max(14, width * 5))
            for object_id in findings[choice].get("source_object_ids", []):
                node = nodes.get(object_id)
                if node is None:
                    continue
                box = node["box_xyxy"]
                color = "#56e8ff" if node["object_category"] == "person" else "#ffd365"
                draw.rectangle(box, outline=color, width=width)
                label = labels.get(object_id, node["class_name"].replace("_", " "))
                if node["object_category"] == "machinery":
                    label += " · " + node["class_name"].replace("_", " ")
                draw.text((box[0] + width, box[1] + width), label, fill=color,
                          font=font, stroke_width=2, stroke_fill="black")
            st.image(image, alt="Original photo with the selected alert's subjects outlined")
        else:
            backup = (folder / "detector" / "unified_detections.jpg"
                      if (folder / "detector").is_dir() else folder / "unified_detections.jpg")
            if backup.is_file():
                st.image(str(backup), alt="Photo with saved detection boxes")
            else:
                st.info("The evidence photo is unavailable for this report.")

    ppe = report.get("worker_ppe") or []
    pairs = report.get("worker_machinery_assessments") or []
    if ppe:
        with st.expander("Protective gear by worker", expanded=True):
            for row in sorted(ppe, key=lambda row: list(labels).index(row["worker"]) if row["worker"] in labels else len(labels)):
                if row.get("decision_text"):
                    show(row["decision_text"])
                    continue
                worker, item = labels.get(row["worker"], "Worker"), ITEM_LABELS.get(row["item"], row["item"])
                status = {"present": "appears present", "potentially_missing": "may be missing",
                          "unassessable": "unclear"}.get(row["status"], "unclear")
                show(f"{worker} · {item} {status}. {row['visual_basis_or_uncertainty']}")
    elif not report.get("detection_error"):
        show("This report has no worker-level gear checks.")
    if pairs:
        with st.expander("Workers and machines"):
            for row in pairs:
                worker = labels.get(row["worker"], "Worker")
                machine = labels.get(row["machine"], "Machine")
                node = nodes.get(row["machine"], {})
                if node:
                    machine += " · " + node["class_name"].lower().replace("_", " ")
                if row.get("photo_proximity_alert"):
                    proximity = "Met the photo proximity rule."
                elif row.get("proximity_candidate"):
                    proximity = ("The machine could not be identified." if row.get("machine_identity") != "identified"
                                 else "The worker could not be identified.")
                else:
                    proximity = "Outside the photo proximity rule."
                if "photo_proximity_alert" not in row:
                    proximity = "Earlier visual check."
                visual = row.get("visual_observation") or row
                evidence = visual.get("visual_evidence", "")
                if visual.get("decision") == "unassessable":
                    evidence = "Visual check unclear. " + evidence
                    if visual.get("limitation"):
                        evidence += " " + visual["limitation"]
                elif not evidence and reasoner in ("MiniCPM-V", "Qwen3-VL"):
                    evidence = "No visual observation was available for this pair."
                show(f"{worker} and {machine} · {proximity} {evidence}".rstrip())
    elif not report.get("detection_error") and report.get("screening_version"):
        if any(label.startswith("Worker ") for label in labels.values()):
            show("No machines were detected for a worker–machine check.")
        else:
            show("No workers were detected for individual checks.")
    if not report.get("detection_error"):
        show("The photo rule measures closeness in the image. Actual distance, movement, and site conditions need an on-site check.")

    edge_check = report.get("fall_edge")
    if edge_check:
        st.subheader("Fall and edge check")
        if edge_check["status"] != "COMPLETED":
            show("The separate fall and edge check has no completed result.", "info")
        else:
            for rule, state in edge_check["states"].items():
                if state != "alert":
                    name = "Harness near an exposed edge" if rule == "2" else "Excavation edge protection"
                    show(f"{name} · {'Unclear in the photo' if state == 'unclear' else 'No concern reported'}")
            for finding in edge_check["findings"]:
                show(finding["observation"], "warning")
                show(f"{finding['surface']} · {finding['evidence']}")
            if edge_check["findings"]:
                selected = st.selectbox("Highlight a fall or edge finding", edge_check["findings"],
                                        format_func=lambda f: f["observation"])
                photo_path = Path(report.get("original_photo_path") or "")
                if photo_path.is_file():
                    with Image.open(photo_path) as original:
                        localized = ImageOps.exif_transpose(original).convert("RGB")
                    draw = ImageDraw.Draw(localized)
                    for key, color in (("region", "#ffd365"), ("worker_region", "#56e8ff")):
                        box = selected.get(key)
                        if box:
                            draw.rectangle(tuple(v * d for v, d in zip(box, localized.size * 2)),
                                           outline=color, width=max(2, localized.width // 250))
                    st.image(localized, alt="Fall or edge finding outlined on the photo")
            show("This check describes visible photo evidence. Actual height and depth require an on-site measurement.")
    with st.expander("Technical details"):
        visual = report.get("visual_reasoning")
        views = (visual or {}).get("sent_views") or {}
        if views:
            key = st.selectbox("Image sent to the visual model", list(views),
                               format_func=lambda value: labels.get(value, value))
            sent = views[key].get("image_path")
            if sent and Path(sent).is_file():
                st.image(sent, alt="Exact image sent to the selected visual model")
        st.download_button("Download inference graph (GraphML)", graphml_bytes(report),
                           file_name=SCREENING, mime="application/xml")
        if isinstance(visual, dict):
            path = folder / VISUAL_REASONING
            st.download_button("Download visual reasoning charts", visual_reasoning_html(visual),
                               file_name=path.with_suffix(".html").name, mime="text/html")
            graph_data = path.read_bytes() if path.is_file() else graphml_bytes(visual)
            st.download_button("Download visual reasoning graph (GraphML)", graph_data,
                               file_name=VISUAL_REASONING, mime="application/xml")
