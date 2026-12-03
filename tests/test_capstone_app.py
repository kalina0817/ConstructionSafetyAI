import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from evaluate_detector_baselines import run_evaluation, sha256_file


ROOT = Path(__file__).resolve().parents[1]


class CapstoneApplicationTests(unittest.TestCase):
    def test_navigation_opens_research_overview(self):
        app = AppTest.from_file(
            str(ROOT / "app.py"),
            default_timeout=45,
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(any(
            "Construction Safety AI" in title.value
            for title in app.title
        ))

    def test_research_methods_page_renders_without_annotations(self):
        app = AppTest.from_file(
            str(ROOT / "research_workbench.py"),
            default_timeout=45,
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(any(
            "How we test" in title.value
            for title in app.title
        ))

    def test_locked_test_evaluation_requires_explicit_confirmation(self):
        with self.assertRaisesRegex(ValueError, "test split is locked"):
            run_evaluation("ppe", split="test")

    def test_checkpoint_hash_is_sha256(self):
        test_file = ROOT / "tests" / "test_capstone_app.py"

        self.assertEqual(len(sha256_file(test_file)), 64)


if __name__ == "__main__":
    unittest.main()



def test_all_six_pages_use_the_root_entry_point():
    for page in ("capstone_home.py", "dashboard_page.py", "integrated_app.py",
                 "reports_page.py", "research_workbench.py", "model_comparison_page.py"):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        app.switch_page(page).run()
        assert not app.exception, page


def test_one_click_saves_alerts_when_visual_reasoner_fails(tmp_path, monkeypatch):
    from PIL import Image
    from io import BytesIO
    from reasoning_engine import build_scene_graph

    def box(name, bounds):
        return {"class_name": name, "box_xyxy": bounds, "confidence": 0.9, "detector": "fixture"}

    detections = [box("person", [75, 0, 99, 90]), box("person", [0, 0, 30, 90]),
                  box("no_helmet", [80, 2, 95, 15]), box("excavator", [32, 10, 52, 90])]
    graph = build_scene_graph(detections, 100, 100, machinery_review_distance_ratio=0.05)
    import screening_run

    def fail(*args, **kwargs):
        raise RuntimeError("reasoner offline")

    monkeypatch.setattr(screening_run, "RUNS", tmp_path)
    monkeypatch.setattr(screening_run, "detect_photo", lambda *args: {"scene_graph": graph})
    monkeypatch.setattr(screening_run, "run_vision_language_analysis", fail)
    import streamlit as st

    downloads = {}
    monkeypatch.setattr(st, "download_button", lambda label, data, **kwargs: downloads.update({label: data}))
    photo = BytesIO()
    Image.new("RGB", (100, 100)).save(photo, format="JPEG")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.switch_page("integrated_app.py").run()
    app.file_uploader[0].upload("site.jpg", photo.getvalue(), "image/jpeg").run()
    app.selectbox(key="reasoning_model").select("Qwen3-VL").run()
    app.button[0].click().run()
    assert not app.exception
    report, folder = app.session_state["screening_result"]
    observations = [finding["observation"] for finding in report["safety_assessment"]["findings"]]
    assert report["reasoning_status"] == "ERROR"
    assert "Worker 2 may be missing a hard hat." in observations
    text = "Worker 2 may be missing a hard hat."
    assert "Download safety report" not in downloads
    assert not (folder / "visual_reasoning.json").exists()
    assert any(row["decision_text"] == text and row["visual_diagnostic"]["issue"] == "view_failed"
               for row in report["worker_ppe"])
    assert "Danger area alert: Worker 1 appears close to the excavator." in observations
    assert len(report["worker_machinery_assessments"]) == 2
    from inference_graph import SCREENING, VISUAL_REASONING, read_report

    assert read_report(folder / SCREENING) == report
    assert read_report(folder / VISUAL_REASONING) == report["visual_reasoning"]
    assert not (folder / "screening_report.json").exists()
    assert not (folder / "screening_report.html").exists()
    html = downloads["Download graph report"]
    assert "Recorded safety alerts" in html
    assert "Protective gear checks" in html
    assert text in html
    app.selectbox(key="reasoning_model").select("MiniCPM-V").run()
    assert app.session_state["screening_result"][0]["reasoning_model"] == "Qwen3-VL"
    app.switch_page("reports_page.py").run()
    assert not app.exception
    assert any("site.jpg" in option for option in app.selectbox[0].options)
    assert any(heading.value == "Screening results charts" for heading in app.subheader)


def test_partial_visual_response_identifies_bare_head_and_hidden_hands():
    import json
    from reasoning_engine import build_scene_graph
    from screening_assessment import screen_scene
    from vision_language_reasoning import read_worker_observations

    graph = build_scene_graph([
        {"class_name": "person", "box_xyxy": [50, 0, 100, 100]},
        {"class_name": "person", "box_xyxy": [0, 0, 49, 100]},
    ], 100, 100)
    worker = graph["nodes"][0]["object_id"]
    visual, _ = read_worker_observations(json.dumps({
        "subject": "person", "headwear": {"appearance": "bare_head", "reason": "Hair is visible."},
        "ppe": {"gloves": {"status": "u", "reason": "Worker 2’s hands are hidden in this photo."},
                "high_visibility_vest": {"status": "m", "reason": "Vest not visible."},
                "boots": {"status": "p"}, "eye_protection": {"status": "p", "reason": "Glasses are visible."}},
        "machinery": {"unrelated": {"decision": "supported"}},
    }), worker, [])
    report = screen_scene(graph, visual)
    assert report["safety_assessment"]["findings"][0]["observation"] == "Worker 2 is not wearing a hard hat."
    rows = {row["item"]: row for row in report["worker_ppe"] if row["worker"] == worker}
    assert rows["gloves"]["status"] == "unassessable"
    assert "hands" in rows["gloves"]["decision_text"]
    assert rows["boots"]["visual_observation"] is None
    assert rows["helmet"]["decision_text"] == report["safety_assessment"]["findings"][0]["observation"]
    assert rows["boots"]["status"] == "unassessable"
    assert rows["high_visibility_vest"]["status"] == "unassessable"
    assert rows["eye_protection"]["status"] == "present"
    assert len(report["safety_assessment"]["findings"]) == 1


def test_ppe_decisions_distinguish_conflict_clothing_and_missing_items():
    import json
    from reasoning_engine import build_scene_graph
    from screening_assessment import screen_scene
    from vision_language_reasoning import read_worker_observations

    graph = build_scene_graph([
        {"class_name": "person", "box_xyxy": [20, 5, 75, 100]},
        {"class_name": "no_helmet", "box_xyxy": [30, 8, 48, 18]},
    ], 100, 100)
    worker = graph["nodes"][0]["object_id"]
    observations, _ = read_worker_observations(json.dumps({
        "subject": "person",
        "headwear": {"appearance": "rigid_hard_hat", "reason": "Orange rigid shell", "visibility": "clear"},
        "ppe": {
            "high_visibility_vest": {"status": "p", "visibility": "clear", "reason": "White tank top"},
            "boots": {"status": "u", "visibility": "outside_photo", "reason": "Feet below bottom edge"},
            "eye_protection": {"status": "u", "visibility": "outside_crop", "reason": "Eyes are above the crop"},
        },
    }), worker, [], {"crop_box_xyxy": [10, 0, 85, 100], "photo_size": [100, 100]})
    observations["ppe_diagnostics"] = {worker: observations["ppe_diagnostics"]}
    report = screen_scene(graph, observations)
    rows = {row["item"]: row for row in report["worker_ppe"]}
    assert not report["safety_assessment"]["findings"]
    assert rows["helmet"]["decision_source"] == "conflicting_evidence"
    assert rows["high_visibility_vest"]["visual_observation"]["issue"] == "gear_not_identified"
    assert rows["boots"]["decision_text"] == "Worker 1’s boots can’t be checked because their feet are outside the photo."
    assert rows["eye_protection"]["visual_observation"]["issue"] == "outside_crop"
    assert rows["gloves"]["visual_diagnostic"]["issue"] == "missing_response"
