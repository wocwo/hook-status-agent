import os

os.environ["HOOK_AGENT_VLM"] = "0"

from hook_status_agent.agent.copilot import HookStatusAgent
from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.loop.labels import prefix_class
from hook_status_agent.loop.review import ReviewQueue
from hook_status_agent.perception.detector import Detector
from hook_status_agent.runtime.events import Detection, FrameMeta, HookEvent
from hook_status_agent.vlm.gate import should_run_vlm


def test_prefix_class_order():
    assert prefix_class("aqd_wzqpd_000108") == "Belt_UnHooked"
    assert prefix_class("aqd_wpd_0003") == "UnBelt_UnHooked"
    assert prefix_class("aqd_zqpd_00010") == "Belt_Hooked"


def test_vlm_gate_skips_empty_and_safe():
    run, reason = should_run_vlm([], flagged_only=True)
    assert run is False
    assert "empty" in reason
    hooked = HookEvent(
        track_id=1,
        camera_id="x",
        timestamp_s=0,
        frame_index=0,
        class_name="Belt_Hooked",
        confidence=0.8,
        bbox=(1, 2, 3, 4),
        risk="ok",
    )
    run, reason = should_run_vlm([hooked], flagged_only=True)
    assert run is False
    unhooked = hooked.model_copy(update={"class_name": "Belt_UnHooked", "risk": "critical", "confidence": 0.9})
    run, _ = should_run_vlm([unhooked], flagged_only=True)
    assert run is True


def test_shadow_strips_notify():
    pipe = HookPipeline(detector=Detector())
    pipe.policy.shadow_mode = True
    fps = 15.0
    last = None
    for i in range(40):
        meta = FrameMeta(
            camera_id="cam_facade_b",
            timestamp_s=i / fps,
            frame_index=i,
            width=1280,
            height=720,
            altitude_m=18.0,
        )
        det = Detection(xyxy=(400, 80, 520, 280), class_name="Belt_UnHooked", confidence=0.9)
        last = pipe.process_detections([det], meta, source="mock", fps=fps)[-1]
    assert last is not None
    assert last.confirmed
    assert "notify_supervisor" not in last.actions
    assert "review_queue" in last.actions or "log" in last.actions


def test_review_queue_dedupe_and_relabel(tmp_path):
    q = ReviewQueue(path=tmp_path / "q.jsonl")
    q.thumb_dir = tmp_path / "thumbs"
    q.thumb_dir.mkdir()
    a = q.add_case(
        kind="fn",
        image="/x/a.jpg",
        gt_class="Belt_UnHooked",
        pred_class=None,
        bbox=[1, 2, 3, 4],
        confidence=0,
    )
    b = q.add_case(
        kind="fn",
        image="/x/a.jpg",
        gt_class="Belt_UnHooked",
        pred_class=None,
        bbox=[1, 2, 3, 4],
        confidence=0,
    )
    assert a
    assert b is None
    row = q.set_verdict(a, "relabel", relabel_to="UnBelt_UnHooked")
    assert row["relabel_to"] == "UnBelt_UnHooked"
    assert q.export_overrides()[0]["id"] == a


def test_inspector_reminder_uses_briefing():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("下一步应该怎么提醒")
    assert "还没有简报" in out
    agent.last_briefing = {
        "briefing": "box_id=1 Belt_UnHooked → stop work",
        "boxes": [{"box_id": 1, "class_name": "Belt_UnHooked"}],
        "class_source": "cs-yolo",
        "permitted_verbs": ["inspect", "correct", "stop work", "review"],
        "referred_box_ids": [],
    }
    out = agent.handle("下一步应该怎么提醒")
    assert "Belt_UnHooked" in out
    assert "stop work" in out
    assert "cs-yolo" in out


def test_remap_public_class_names():
    from hook_status_agent.loop.remap import map_class_name

    assert map_class_name("Body Harness Unhooked") == 1
    assert map_class_name("aqd_wpd") == 0
    assert map_class_name("安全带规范使用") == 2
    assert map_class_name("helmet") is None
    assert map_class_name("Safety_Harness") is None
    assert map_class_name("安全带穿戴规范") is None


def test_remap_yolo_file_drops_unknown(tmp_path):
    from hook_status_agent.loop.remap import remap_yolo_file

    src = tmp_path / "a.txt"
    src.write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n")
    dest = tmp_path / "out.txt"
    n = remap_yolo_file(src, dest, {0: "helmet", 1: "aqd_wzqpd"})
    assert n == 1
    assert dest.read_text().startswith("1 ")


def test_copypaste_writes_yolo_labels(tmp_path):
    import cv2
    import numpy as np

    from hook_status_agent.loop.copypaste import collect_crops, paste_on_backgrounds

    img_dir = tmp_path / "images"
    lab_dir = tmp_path / "labels"
    img_dir.mkdir()
    lab_dir.mkdir()
    canvas = np.zeros((120, 160, 3), dtype=np.uint8)
    canvas[20:80, 30:90] = (0, 140, 255)
    cv2.imwrite(str(img_dir / "src.jpg"), canvas)
    (lab_dir / "src.txt").write_text("1 0.375 0.416667 0.375 0.5\n")
    crops = collect_crops(img_dir, lab_dir, skip_oversample=False, min_side=8)
    assert crops
    bg = tmp_path / "bg.jpg"
    cv2.imwrite(str(bg), np.full((200, 240, 3), 80, dtype=np.uint8))
    dest = tmp_path / "extra"
    summary = paste_on_backgrounds([bg], crops, dest, n=2, seed=1)
    assert summary["wrote"] == 2
    labels = list((dest / "labels").glob("*.txt"))
    assert labels
    line = labels[0].read_text().split()
    assert int(line[0]) == 1
