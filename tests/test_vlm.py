import os

os.environ["HOOK_AGENT_VLM"] = "0"

from hook_status_agent.runtime.events import HookEvent
from hook_status_agent.vlm.evidence import build_evidence, letterbox_xyxy, normalized_xyxy
from hook_status_agent.vlm.prompt import prompt_hash, user_prompt
from hook_status_agent.vlm.reporter import freeze_report, json_fallback_text, load_vlm_cfg, sanitize_briefing


def _ev(**kw) -> HookEvent:
    base = dict(
        track_id=1,
        camera_id="audit_upload",
        timestamp_s=0.0,
        frame_index=0,
        class_name="Belt_UnHooked",
        confidence=0.93,
        bbox=(100.0, 50.0, 200.0, 400.0),
        confirmed=False,
        risk="critical",
        actions=[],
        reason="Fig 3.7",
    )
    base.update(kw)
    return HookEvent(**base)


def test_prompt_hash_is_stable():
    h = prompt_hash()
    assert len(h) == 64
    assert h == prompt_hash()


def test_evidence_stores_three_coordinate_systems():
    ev = _ev()
    rec = build_evidence([ev], width=1280, height=720, imgsz=640, checkpoint="cs-yolo-best.pt")
    box = rec["boxes"][0]
    assert box["class_name"] == "Belt_UnHooked"
    assert box["xyxy_original"] == [100.0, 50.0, 200.0, 400.0]
    assert box["xyxy_normalized"] == normalized_xyxy(ev.bbox, 1280, 720)
    assert box["xyxy_resized"] == letterbox_xyxy(ev.bbox, 1280, 720, 640)
    assert rec["yolo_settings"]["imgsz"] == 640
    assert box["class_name"] in user_prompt(rec)


def test_low_confidence_is_pending_review_not_alarm():
    ev = _ev(confidence=0.28, class_name="Belt_UnHooked")
    rec = build_evidence([ev], width=640, height=480, review_below=0.40)
    assert rec["boxes"][0]["pending_review"] is True
    assert rec["boxes"][0]["confidence_band"] == "low"
    text = json_fallback_text(rec)
    assert "review" in text
    assert rec["boxes"][0]["class_name"] == "Belt_UnHooked"
    assert "Belt_Hooked" not in text or "Belt_UnHooked" in text


def test_empty_boxes_refuse_to_invent_scene():
    rec = build_evidence([], width=640, height=480)
    text = json_fallback_text(rec)
    assert "没有挂钩状态证据" in text
    frozen = freeze_report(
        rec, briefing=text, backend="json_fallback", model_id="test", latency_s=0.01
    )
    assert frozen["class_source"] == "cs-yolo"
    assert frozen["boxes"] == []
    assert frozen["provenance"]["prompt_hash"] == prompt_hash()


def test_vlm_cannot_replace_frozen_class():
    ev = _ev(class_name="UnBelt_UnHooked", confidence=0.90)
    rec = build_evidence([ev], width=640, height=480)
    lying = "CONCLUSION: worker is Belt_Hooked and safe."
    frozen = freeze_report(
        rec, briefing=lying, backend="json_fallback", model_id="test", latency_s=0.0
    )
    assert frozen["boxes"][0]["class_name"] == "UnBelt_UnHooked"
    assert frozen["class_source"] == "cs-yolo"
    assert frozen["boxes"][0]["confidence"] == 0.9


def test_high_conf_unbelt_recommends_inspect():
    ev = _ev(class_name="UnBelt_UnHooked", confidence=0.90)
    rec = build_evidence([ev], width=640, height=480)
    text = json_fallback_text(rec)
    assert "inspect" in text
    assert "UnBelt_UnHooked" in text


def test_vlm_cfg_names_qwen3_vl():
    cfg = load_vlm_cfg()
    assert "Qwen3-VL" in str(cfg.get("model_id", ""))


def test_sanitize_rejects_empty_claim_when_boxes_exist():
    ev = _ev(class_name="Belt_Hooked", confidence=0.41)
    rec = build_evidence([ev], width=640, height=480)
    text, guarded = sanitize_briefing("无挂钩状态证据。", rec)
    assert guarded is True
    assert "Belt_Hooked" in text
    assert "box_id=1" in text


def test_vlm_dir_complete_reads_shard_filenames(tmp_path):
    from hook_status_agent.defaults import vlm_dir_complete
    import json

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.weight": "model-00001-of-00002.safetensors"}})
    )
    shard = tmp_path / "model-00001-of-00002.safetensors"
    shard.write_bytes(b"x" * 1_000_001)
    assert vlm_dir_complete(tmp_path) is True
