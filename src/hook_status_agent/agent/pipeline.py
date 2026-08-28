"""Frame → detect → track → dwell → policy → HookEvent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hook_status_agent.defaults import default_policy_path, default_weights, default_zones_path
from hook_status_agent.perception.detector import Detector
from hook_status_agent.policy.rules import RiskPolicy, load_yaml, render_explanation
from hook_status_agent.policy.zones import ZoneMap
from hook_status_agent.runtime.dwell import DwellConfirmer
from hook_status_agent.runtime.events import Detection, FrameMeta, HookEvent
from hook_status_agent.runtime.tracker import IoUTracker


def make_pipeline(
    weights: str | Path | None = None,
    conf: float = 0.25,
    *,
    policy_path: str | Path | None = None,
    zones_path: str | Path | None = None,
) -> "HookPipeline":
    w = weights or default_weights()
    return HookPipeline(
        detector=Detector(weights=w, conf=conf),
        policy_path=policy_path,
        zones_path=zones_path,
    )


class HookPipeline:
    def __init__(
        self,
        detector: Detector | None = None,
        policy: RiskPolicy | None = None,
        *,
        policy_path: str | Path | None = None,
        zones_path: str | Path | None = None,
    ):
        self.detector = detector or Detector(weights=default_weights())
        zones = ZoneMap.from_file(zones_path) if zones_path else ZoneMap.from_file(default_zones_path())
        cfg = load_yaml(policy_path or default_policy_path())
        dwell_cfg = cfg.get("dwell") or {}
        self.policy = policy or RiskPolicy(cfg, zones=zones)
        self.tracker = IoUTracker()
        self.dwell = DwellConfirmer(
            min_frames=int(dwell_cfg.get("min_frames", 5)),
            min_seconds=float(dwell_cfg.get("min_seconds", 1.0)),
            majority=float(dwell_cfg.get("majority", 0.6)),
            fps_hint=float(dwell_cfg.get("fps_hint", 15.0)),
        )
        self.log: list[HookEvent] = []

    def process_detections(
        self,
        detections: list[Detection],
        meta: FrameMeta,
        *,
        source: str = "cs-yolo",
        fps: float | None = None,
    ) -> list[HookEvent]:
        kept = [d for d in detections if self.policy.accept_detection(d)]
        tracks = self.tracker.update(kept, meta)
        events: list[HookEvent] = []
        for tid, det in tracks:
            state = self.dwell.update(tid, det, meta.timestamp_s, fps=fps)
            ev = self.policy.score(tid, det, meta, state)
            ev.source = source  # type: ignore[assignment]
            events.append(ev)
        self.log.extend(events)
        return events

    def process_image(self, image: Any, meta: FrameMeta | None = None) -> list[HookEvent]:
        meta = meta or FrameMeta()
        if hasattr(image, "shape"):
            h, w = image.shape[:2]
            meta.width, meta.height = int(w), int(h)
        dets = self.detector.detect(image, meta)
        return self.process_detections(dets, meta, source=self.detector.source)

    def query(
        self,
        *,
        class_name: str | None = None,
        zone_id: str | None = None,
        risk: str | None = None,
        confirmed_only: bool = False,
    ) -> list[HookEvent]:
        rows = self.log
        if class_name:
            rows = [e for e in rows if e.class_name == class_name]
        if zone_id:
            rows = [e for e in rows if e.zone_id == zone_id]
        if risk:
            rows = [e for e in rows if e.risk == risk]
        if confirmed_only:
            rows = [e for e in rows if e.confirmed]
        return rows

    def explain(self, event: HookEvent) -> str:
        return render_explanation(event)

    def reset(self) -> None:
        self.tracker.reset()
        self.dwell.reset()
        self.log.clear()
