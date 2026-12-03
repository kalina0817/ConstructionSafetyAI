import json
from xml.etree import ElementTree as ET

from inference_graph import DETECTIONS, SCREENING, VISUAL_REASONING, read_report, report_paths, save_graph
from migrate_inference_reports import migrate, migrate_visual_reasoning
from screening_report_graph import chart_data, has_reasoning_result


def test_migrate_preserves_report_data_and_finding_relationships(tmp_path):
    report = {
        "scene_graph": {
            "nodes": [{"object_id": "worker", "class_name": "person"}],
            "relationships": [],
        },
        "safety_assessment": {
            "findings": [{"observation": "Possible missing hard hat", "source_object_ids": ["worker"]}],
        },
        "metadata": {"": "", "raw\r\n": "line\r\n\x00", "values": [None, True, 2, 0.75, {}, []]},
    }
    source = tmp_path / "detections.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    assert migrate(tmp_path) == 0

    target = tmp_path / DETECTIONS
    assert read_report(target) == report
    assert read_report(source) == report
    assert report_paths(tmp_path, DETECTIONS) == [target]
    assert not source.exists()

    graph = ET.parse(target)
    edge = graph.find(".//{*}edge/{*}data[.='supported_by']/..")
    assert edge is not None
    labels = {node.attrib["id"]: node.findtext("{*}data[@key='label']")
              for node in graph.findall(".//{*}node")}
    assert labels[edge.attrib["source"]] == "Possible missing hard hat"
    assert labels[edge.attrib["target"]] == "person"


def test_charts_use_final_reasoning_findings_and_skip_pending_assessments():
    pending = {"safety_assessment": {"status": "AWAITING_REASONING", "findings": []}}
    assert not has_reasoning_result(pending)
    final = {"reasoning_status": "COMPLETED", "safety_assessment": {"findings": [
        {"finding_category": "potential_missing_ppe", "observation": "Possible missing hard hat"}
    ]}}
    assert has_reasoning_result(final)
    alerts, _, _ = chart_data(final)
    assert alerts == {"Protective gear": 1, "Worker–machine proximity": 0}


def test_backfill_visual_reasoning_graph_from_final_report(tmp_path):
    visual = {"status": "COMPLETED", "analysis": {"worker_ppe": []}}
    save_graph(tmp_path / SCREENING, {"visual_reasoning": visual})
    assert migrate_visual_reasoning(tmp_path) == (0, 1)
    assert read_report(tmp_path / VISUAL_REASONING) == visual
    assert migrate_visual_reasoning(tmp_path) == (0, 0)
