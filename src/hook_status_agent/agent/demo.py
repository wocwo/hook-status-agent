"""Synthetic pipeline so the agent can be exercised without CS-YOLO weights."""

from __future__ import annotations

from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.perception.detector import Detector
from hook_status_agent.runtime.events import Detection, FrameMeta


def run_unhooked_demo(frames: int = 40, fps: float = 15.0) -> list[str]:
    """Worker in a height zone, Belt_UnHooked every frame → critical after dwell."""
    pipe = HookPipeline(detector=Detector())
    pipe.policy.shadow_mode = False  # demo shows the full escalation path
    lines: list[str] = []
    w, h = 1280, 720
    for i in range(frames):
        meta = FrameMeta(
            camera_id="cam_facade_b",
            timestamp_s=i / fps,
            frame_index=i,
            width=w,
            height=h,
            altitude_m=18.0,
        )
        det = Detection(
            xyxy=(400, 80, 520, 280),
            class_name="Belt_UnHooked",
            confidence=0.88,
        )
        events = pipe.process_detections([det], meta, source="mock", fps=fps)
        for e in events:
            lines.append(e.summary())
            if e.actions:
                lines.append("  actions: " + ", ".join(e.actions))
                lines.append("  " + pipe.explain(e))
    return lines
