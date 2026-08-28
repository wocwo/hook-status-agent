from hook_status_agent.runtime.events import HookEvent
from hook_status_agent.web.report import build_report


def test_empty_report_cannot_certify():
    r = build_report([], notified=False)
    assert r["verdict"] == "cannot_certify"
    assert r["dispatch"] is False
    assert r["still"] is True


def test_still_unhooked_is_pending_no_dispatch():
    ev = HookEvent(
        track_id=1,
        camera_id="audit_upload",
        timestamp_s=0.0,
        frame_index=0,
        class_name="Belt_UnHooked",
        confidence=0.93,
        bbox=(1, 2, 3, 4),
        confirmed=False,
        risk="critical",
        actions=[],
        reason="Fig 3.7",
    )
    r = build_report([ev], notified=False)
    assert r["tone"] == "danger"
    assert r["dispatch"] is False
    assert r["tracks"][0]["class_zh"] == "有安全带未挂钩"
    assert r["still"] is True
    assert r["status"] == "ALERT"
    assert r["kpis"]["violations"] == 1
    assert r["kpis"]["compliant"] == 0
    assert r["kpis"]["compliance_rate"] == 0.0
