"""Tool schemas. detect_hook_status is the only source of class labels."""

from __future__ import annotations

from typing import Any, Callable

from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.policy.rules import classify_from_evidence, render_explanation
from hook_status_agent.runtime.events import HookEvent

SYSTEM_PROMPT = """You are the operator copilot for a construction-site hook-status agent.
CS-YOLO (detect_hook_status) is the only source of hooked / unhooked / no-harness labels.
You MUST NOT invent, override, or “correct” a detection class.
If detect_hook_status has not run, say you cannot certify attachment.
Cite Fig 3.7 rules: harness visible? → hook on a rated anchor?
Belt_UnHooked means equipped but unprotected — treat as the primary hazard.
Out of scope: night, heavy rain, extreme crowding, rigging procedure analysis.
"""

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "detect_hook_status",
        "description": "Run CS-YOLO on an image. Returns boxes and one of Belt_Hooked, Belt_UnHooked, UnBelt_UnHooked.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "camera_id": {"type": "string", "default": "unknown"},
            },
            "required": ["image_path"],
        },
    },
    {
        "name": "query_events",
        "description": "Filter persisted HookEvent log by class, zone, or risk.",
        "parameters": {
            "type": "object",
            "properties": {
                "class_name": {"type": "string"},
                "zone_id": {"type": "string"},
                "risk": {"type": "string"},
                "confirmed_only": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "explain_and_act",
        "description": "Render the operator template. Omit track_id to explain the latest detect_hook_status results. Does not change the class.",
        "parameters": {
            "type": "object",
            "properties": {"track_id": {"type": "integer"}},
        },
    },
    {
        "name": "classify_from_evidence",
        "description": "Fig 3.7 tree from boolean evidence. For annotation assist only, not live video.",
        "parameters": {
            "type": "object",
            "properties": {
                "harness_visible": {"type": "boolean"},
                "hook_on_rated_anchor": {"type": "boolean"},
            },
            "required": ["harness_visible", "hook_on_rated_anchor"],
        },
    },
]


class ToolBox:
    def __init__(self, pipeline: HookPipeline):
        self.pipeline = pipeline

    def detect_hook_status(self, image_path: str, camera_id: str = "unknown") -> list[dict]:
        from hook_status_agent.perception.detector import bgr_from_path
        from hook_status_agent.runtime.events import FrameMeta

        img = bgr_from_path(image_path)
        h, w = img.shape[:2]
        meta = FrameMeta(camera_id=camera_id, width=w, height=h)
        events = self.pipeline.process_image(img, meta)
        return [e.model_dump() for e in events]

    def query_events(
        self,
        class_name: str | None = None,
        zone_id: str | None = None,
        risk: str | None = None,
        confirmed_only: bool = False,
    ) -> list[dict]:
        return [
            e.model_dump()
            for e in self.pipeline.query(
                class_name=class_name,
                zone_id=zone_id,
                risk=risk,
                confirmed_only=confirmed_only,
            )
        ]

    def explain_and_act(self, track_id: int | None = None) -> str:
        if track_id is None:
            return self.explain_current()
        rows = [e for e in self.pipeline.log if e.track_id == track_id]
        if not rows:
            return f"No HookEvent for track {track_id}. Run detect_hook_status first."
        return render_explanation(rows[-1])

    def explain_current(self) -> str:
        """Explain the latest event per track. Does not invent a class."""
        if not self.pipeline.log:
            return (
                "还没有 HookEvent。请先运行 detect_hook_status。"
                "I cannot certify hook attachment without CS-YOLO boxes."
            )
        agent = getattr(self, "owner", None)
        briefing = getattr(agent, "last_briefing", None) if agent else None
        latest: dict[int, object] = {}
        for e in self.pipeline.log:
            latest[e.track_id] = e
        parts = [render_explanation(e) for e in latest.values()]  # type: ignore[arg-type]
        confirmed = [e for e in latest.values() if getattr(e, "confirmed", False)]
        notified = any(
            "notify_supervisor" in getattr(e, "actions", []) for e in latest.values()
        )
        if notified:
            note = (
                "至少一条 track 已驻留确认并触发 notify_supervisor。"
                "视觉仍不能证明锚点钢材额定。"
            )
        elif confirmed:
            note = "至少一条 track 已驻留确认；仍不是额定锚点证明。"
        else:
            note = (
                "单帧结果为暂定（confirmed=false），驻留未满不会 notify_supervisor。"
            )
        body = note + "\n" + "\n".join(parts)
        if briefing and briefing.get("briefing"):
            return (
                "Qwen3-VL 简报（类别仍以 CS-YOLO JSON 为准，VLM 不得改写）：\n"
                + str(briefing["briefing"])
                + "\n\n"
                + body
            )
        return body

    def classify_from_evidence(self, harness_visible: bool, hook_on_rated_anchor: bool) -> dict:
        label = classify_from_evidence(harness_visible, hook_on_rated_anchor)
        return {"class_name": label, "source": "fig_3_7", "not_a_detection": True}

    def dispatch(self, name: str, arguments: dict[str, Any]) -> Any:
        fn: Callable[..., Any] | None = getattr(self, name, None)
        if fn is None:
            raise KeyError(name)
        return fn(**arguments)
