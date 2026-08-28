from pathlib import Path

from hook_status_agent.agent.demo import run_unhooked_demo
from hook_status_agent.agent.copilot import HookStatusAgent
from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.perception.detector import Detector
from hook_status_agent.runtime.events import Detection, FrameMeta


def test_demo_eventually_alerts():
    lines = run_unhooked_demo(frames=40)
    joined = "\n".join(lines)
    assert "CRITICAL" in joined
    assert "notify_supervisor" in joined


def test_copilot_fig37_keywords():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("harness yes, unhooked, not on anchor")
    assert "Belt_UnHooked" in out
    assert "fig_3_7" in out


def test_copilot_refuses_certify_without_image():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("这位工人安全带挂好了吗？可以证明已正确佩戴吗？")
    assert "cannot certify" in out.lower()
    assert "不能证明" in out
    assert '"class_name"' not in out


def test_copilot_chinese_evidence_still_maps_fig37():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("安全带穿了但没挂在锚点上")
    assert "Belt_UnHooked" in out
    assert "fig_3_7" in out


def test_explain_current_without_track_id():
    pipe = HookPipeline(detector=Detector())
    meta = FrameMeta(camera_id="audit_upload", width=1280, height=720, altitude_m=15.0)
    det = Detection(xyxy=(244, 131, 352, 401), class_name="UnBelt_UnHooked", confidence=0.61)
    pipe.process_detections([det], meta, source="mock")
    agent = HookStatusAgent(pipeline=pipe)
    out = agent.handle("解释目前结果")
    assert "Pass a track_id" not in out
    assert "UnBelt_UnHooked" in out
    assert "Fig 3.7" in out
    assert "confirmed=False" in out or "confirmed=false" in out
    assert "notify_supervisor" not in out.split("动作")[-1] if "动作" in out else True
    one = agent.handle("explain 1")
    assert "UnBelt_UnHooked" in one


def test_explain_current_without_detect_refuses():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("解释目前结果")
    assert "cannot certify" in out.lower() or "No HookEvent" in out
    assert '"class_name"' not in out


def test_copilot_history_without_inventing_class():
    agent = HookStatusAgent(pipeline=HookPipeline(detector=Detector()))
    out = agent.handle("最近历史有多少违规")
    assert "审计历史" in out or "为空" in out or "ALERT=" in out
    assert '"class_name"' not in out


def test_query_after_mock_frames():
    pipe = HookPipeline(detector=Detector())
    fps = 15.0
    for i in range(20):
        meta = FrameMeta(
            camera_id="cam_facade_b",
            timestamp_s=i / fps,
            frame_index=i,
            width=1280,
            height=720,
        )
        det = Detection(
            xyxy=(400, 80, 520, 280),
            class_name="UnBelt_UnHooked",
            confidence=0.91,
        )
        pipe.process_detections([det], meta, source="mock", fps=fps)
    crit = pipe.query(risk="critical", confirmed_only=True)
    assert len(crit) >= 1
