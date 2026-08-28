"""Fig 3.7 decision tree + risk matrix. Deterministic — not an LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from hook_status_agent.runtime.dwell import DwellState
from hook_status_agent.runtime.events import CLASS_NAMES, Detection, FrameMeta, HookEvent
from hook_status_agent.policy.zones import ZoneMap


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text()) or {}


def classify_from_evidence(harness_visible: bool, hook_on_rated_anchor: bool) -> str:
    """Figure 3.7 — hard labels only."""
    if not harness_visible:
        return "UnBelt_UnHooked"
    if hook_on_rated_anchor:
        return "Belt_Hooked"
    return "Belt_UnHooked"


class RiskPolicy:
    def __init__(self, cfg: dict[str, Any], zones: ZoneMap | None = None):
        self.cfg = cfg
        self.zones = zones or ZoneMap()
        self.conf_default = float(cfg.get("confidence", {}).get("default", 0.25))
        self.conf_per_class: dict[str, float] = {
            str(k): float(v)
            for k, v in (cfg.get("confidence", {}).get("per_class") or {}).items()
        }
        self.matrix: dict[str, dict[str, str]] = cfg.get("risk", {}).get("matrix") or {}
        self.escalation = cfg.get("escalation") or {}
        self.occ_penalty = float(cfg.get("occlusion_conf_penalty", 0.0))
        self.out_of_scope = list(cfg.get("out_of_scope") or [])
        self.shadow_mode = bool(cfg.get("shadow_mode", False))

    @classmethod
    def from_file(cls, path: str | Path, zones: ZoneMap | None = None) -> "RiskPolicy":
        return cls(load_yaml(path), zones=zones)

    def class_threshold(self, class_name: str) -> float:
        return self.conf_per_class.get(class_name, self.conf_default)

    def accept_detection(self, det: Detection) -> bool:
        conf = det.confidence
        if det.occluded:
            conf = max(0.0, conf - self.occ_penalty)
        return conf >= self.class_threshold(det.class_name)

    def score(
        self,
        track_id: int,
        det: Detection,
        meta: FrameMeta,
        dwell: DwellState,
    ) -> HookEvent:
        zone_id, in_zone, alt = self.zones.lookup(det, meta)
        key = "in_zone" if in_zone else "out_zone"
        risk = (self.matrix.get(det.class_name) or {}).get(key, "ok")
        if any(tag in self.out_of_scope for tag in meta.out_of_scope):
            if risk == "critical":
                risk = "warn"
        actions: list[str] = []
        crit_t = float(self.escalation.get("critical_dwell_seconds", 2.0))
        warn_t = float(self.escalation.get("warn_dwell_seconds", 5.0))
        table = self.escalation.get("actions") or {}
        if dwell.confirmed and risk == "critical" and dwell.seconds >= crit_t:
            actions = list(table.get("critical") or [])
        elif dwell.confirmed and risk == "warn" and dwell.seconds >= warn_t:
            actions = list(table.get("warn") or [])
        elif dwell.confirmed and risk in {"ok", "ignore"}:
            actions = list(table.get(risk) or [])
        elif dwell.confirmed and risk in {"critical", "warn"}:
            actions = ["log"]
        if self.shadow_mode:
            actions = [a for a in actions if a != "notify_supervisor"]
        reason = _reason(det, in_zone, zone_id, dwell, risk)
        return HookEvent(
            track_id=track_id,
            camera_id=meta.camera_id,
            timestamp_s=meta.timestamp_s,
            frame_index=meta.frame_index,
            class_name=det.class_name,  # type: ignore[arg-type]
            confidence=det.confidence,
            bbox=det.xyxy,
            occluded=det.occluded,
            altitude_m=alt,
            zone_id=zone_id,
            in_height_zone=in_zone,
            dwell_s=dwell.seconds,
            confirmed=dwell.confirmed,
            risk=risk,  # type: ignore[arg-type]
            actions=actions,
            reason=reason,
        )


def _reason(
    det: Detection,
    in_zone: bool,
    zone_id: str | None,
    dwell: DwellState,
    risk: str,
) -> str:
    loc = f"位于高度区 {zone_id}" if in_zone else "不在高度区"
    conf_note = "已确认" if dwell.confirmed else f"未确认（{dwell.frames} 帧）"
    if det.class_name == "Belt_UnHooked":
        core = "可见安全带，但连接器未挂在额定锚点上（Fig 3.7）。"
    elif det.class_name == "UnBelt_UnHooked":
        core = "躯干上看不见安全带部件（Fig 3.7）。"
    else:
        core = "连接器看起来已闭合在锚点上。现场图仍须证明钢材额定。"
    return f"{core} 工人{loc}；驻留 {dwell.seconds:.1f}s（{conf_note}）；risk={risk}。"


def render_explanation(event: HookEvent) -> str:
    """Operator-facing template. Does not invent hook status."""
    return (
        f"工人 track {event.track_id}（镜头 {event.camera_id}）："
        f"{event.class_name} 已持续 {event.dwell_s:.1f}s "
        f"（conf={event.confidence:.2f}, confirmed={event.confirmed}）。"
        f"{event.reason} "
        f"动作：{', '.join(event.actions) or '无'}。"
    )


def validate_class_name(name: str) -> bool:
    return name in CLASS_NAMES
