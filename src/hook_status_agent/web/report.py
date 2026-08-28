"""Operator-facing still-image audit report. Does not invent classes."""

from __future__ import annotations

from hook_status_agent.runtime.events import HookEvent

CLASS_ZH = {
    "UnBelt_UnHooked": "未佩戴安全带",
    "Belt_UnHooked": "有安全带未挂钩",
    "Belt_Hooked": "安全带已挂钩",
}

RISK_ZH = {
    "critical": "高危",
    "warn": "警告",
    "ok": "视觉通过",
    "ignore": "区外忽略",
}

_RISK_ORDER = {"critical": 0, "warn": 1, "ok": 2, "ignore": 3}

COMPLIANT_CLASS = "Belt_Hooked"


def compliance_stats(events: list[HookEvent]) -> dict:
    """PPE-Guard style KPIs. Class labels still come only from detections."""
    n = len(events)
    hooked = sum(1 for e in events if e.class_name == COMPLIANT_CLASS)
    viol = n - hooked
    unhooked = sum(1 for e in events if e.class_name == "Belt_UnHooked")
    unbelt = sum(1 for e in events if e.class_name == "UnBelt_UnHooked")
    if n == 0:
        status = "NO_DETECT"
    elif viol == 0:
        status = "SAFE"
    else:
        status = "ALERT"
    return {
        "workers": n,
        "compliant": hooked,
        "violations": viol,
        "unhooked": unhooked,
        "unbelt": unbelt,
        "compliance_rate": round(100.0 * hooked / n, 1) if n else 0.0,
        "status": status,
    }


def build_report(
    events: list[HookEvent],
    *,
    notified: bool,
    extra: dict | None = None,
) -> dict:
    extra = extra or {}
    still = not extra.get("n_frames")
    tracks = [_track(e) for e in events]
    kpis = compliance_stats(events)
    if not events:
        return {
            "verdict": "cannot_certify",
            "tone": "danger",
            "status": "NO_DETECT",
            "title": "无法出具挂钩证明",
            "subtitle": "CS-YOLO 未检出目标。不能证明已佩戴或已挂钩。",
            "dispatch": False,
            "still": still,
            "notified": False,
            "tracks": [],
            "kpis": kpis,
        }
    primary = min(events, key=lambda e: _RISK_ORDER.get(e.risk, 9))
    cls = primary.class_name
    if cls == "Belt_UnHooked":
        title = "高危：有安全带但未挂额定锚点"
        tone = "danger"
    elif cls == "UnBelt_UnHooked":
        title = "未佩戴安全带"
        tone = "warn"
    else:
        title = "视觉上像已挂钩"
        tone = "ok"
    if still:
        subtitle = "单帧静图审计：结果为暂定，系统不会派单。视觉不能证明锚点钢材额定。"
    else:
        subtitle = "驻留演示（同一张静图重放），不是工地实时视频，不能当作现场派单依据。"
    if notified and still:
        subtitle += " 异常：单帧不应 notify_supervisor。"
    return {
        "verdict": cls,
        "tone": tone,
        "status": kpis["status"],
        "title": title,
        "subtitle": subtitle,
        "dispatch": notified,
        "still": still,
        "notified": notified,
        "tracks": tracks,
        "kpis": kpis,
    }


def _track(e: HookEvent) -> dict:
    return {
        "track_id": e.track_id,
        "class_name": e.class_name,
        "class_zh": CLASS_ZH.get(e.class_name, e.class_name),
        "confidence": round(float(e.confidence), 3),
        "confirmed": e.confirmed,
        "risk": e.risk,
        "risk_zh": RISK_ZH.get(e.risk, e.risk),
        "actions": list(e.actions),
        "dwell_s": round(float(e.dwell_s), 2),
        "zone_id": e.zone_id,
        "reason": e.reason,
        "pending_review": float(e.confidence) < 0.40,
    }
