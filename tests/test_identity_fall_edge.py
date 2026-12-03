import json
from pathlib import Path

from fall_edge_screening import assess_fall_response
from reasoning_engine import build_scene_graph
from screening_assessment import screen_scene
from screening_run import finish_screening


def make_detection(name, box, confidence):
    return {"class_name": name, "box_xyxy": box, "confidence": confidence, "detector": "fixture"}


def test_weak_machine_prediction_cannot_fan_out_and_confirmed_pair_survives():
    graph = build_scene_graph([
        make_detection("Excavator", [10, 10, 130, 160], 0.89),
        make_detection("Bulldozer", [120, 50, 190, 170], 0.30),
        make_detection("Person", [15, 13, 44, 85], 0.72),
        make_detection("Person", [125, 115, 150, 171], 0.62),
    ], 200, 200)
    facts = screen_scene(graph)
    assert facts["identity_checks"]["object_0002"] == "worker_box_may_be_part_of_machine"
    assert facts["identity_checks"]["object_0001"] == "unconfirmed_machine_detection"
    alerts = facts["safety_assessment"]["findings"]
    assert [row["source_object_ids"] for row in alerts] == [["object_0003", "object_0000"]]


def test_fall_localization_and_optional_failure_are_independent(tmp_path, monkeypatch):
    import screening_run

    graph = build_scene_graph([
        make_detection("Person", [0, 0, 80, 160], 0.90),
        make_detection("no_helmet", [12, 6, 30, 23], 0.87),
        make_detection("Excavator", [82, 10, 150, 175], 0.86),
    ], 200, 200)
    photo = Path("photo.jpg")
    off = finish_screening(photo, photo.name, "YOLO11n", "Scene-graph rules", tmp_path, {"scene_graph": graph})
    result = assess_fall_response(json.dumps({
        "2": {"status": "alert", "region": [0.1, 0.4, 0.4, 0.6],
              "worker_region": [0.2, 0.2, 0.3, 0.45], "surface": "scaffold deck",
              "evidence": "A worker stands near the open end of the deck, with the back in view.",
              "protection": "no_visible_harness", "target_visible": True},
        "3": {"status": "alert", "region": [0.3, 0.4, 0.2, 0.7]},
    }))
    assert result["states"] == {"2": "alert", "3": "unclear"}
    monkeypatch.setattr(screening_run, "check_fall_edges", lambda *_: {"status": "COMPLETED", **result})
    on = finish_screening(photo, photo.name, "YOLO11n", "Scene-graph rules", tmp_path, {"scene_graph": graph},
                          fall_edge=True)
    assert on["fall_edge"]["findings"][0]["worker_region"]
    assert on["safety_assessment"] == off["safety_assessment"]
    assert on["worker_ppe"] == off["worker_ppe"]

    def fail(*_):
        raise RuntimeError("offline")

    monkeypatch.setattr(screening_run, "check_fall_edges", fail)
    failed = finish_screening(photo, photo.name, "YOLO11n", "Scene-graph rules", tmp_path, {"scene_graph": graph},
                              fall_edge=True)
    assert failed["fall_edge"]["status"] == "ERROR"
    assert failed["safety_assessment"] == off["safety_assessment"]
    assert failed["worker_ppe"] == off["worker_ppe"]
