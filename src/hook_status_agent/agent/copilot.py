"""Keyword copilot. Remote chat is opt-in only (HOOK_AGENT_API_KEY + HOOK_AGENT_MODEL).

The dissertation detector is CS-YOLO; this module never invents class labels.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.agent.tools import SYSTEM_PROMPT, TOOL_SPECS, ToolBox
from hook_status_agent.policy.rules import classify_from_evidence


class HookStatusAgent:
    def __init__(self, pipeline: HookPipeline | None = None):
        self.pipeline = pipeline or HookPipeline()
        self.tools = ToolBox(self.pipeline)
        self.tools.owner = self  # type: ignore[attr-defined]
        self.last_briefing: dict | None = None

    def brief_events(self, events, image=None, **kwargs) -> dict:
        from hook_status_agent.vlm.reporter import get_reporter

        report = get_reporter().brief(events, image, **kwargs)
        self.last_briefing = report
        return report

    def handle(self, message: str) -> str:
        text = message.strip()
        path = _extract_path(text)
        if path:
            try:
                rows = self.tools.detect_hook_status(path, camera_id=_extract_camera(text))
            except Exception as exc:
                return f"detect_hook_status failed: {exc}"
            if not rows:
                try:
                    from hook_status_agent.perception.detector import bgr_from_path

                    img = bgr_from_path(path)
                    h, w = img.shape[:2]
                    vlm = self.brief_events([], img, image_id=path, width=w, height=h)
                    return (
                        f"CS-YOLO returned no boxes on {path}. "
                        "I cannot certify hook attachment.\n"
                        + (vlm.get("briefing") or "")
                    )
                except Exception:
                    return (
                        f"CS-YOLO returned no boxes on {path}. "
                        "I cannot certify hook attachment."
                    )
            lines = [f"detect_hook_status ({len(rows)} tracks):"]
            for r in rows:
                lines.append(
                    f"  track={r['track_id']} {r['class_name']} "
                    f"conf={r['confidence']:.2f} risk={r['risk']} confirmed={r['confirmed']}"
                )
            try:
                from hook_status_agent.perception.detector import bgr_from_path

                img = bgr_from_path(path)
                h, w = img.shape[:2]
                vlm = self.brief_events(self.pipeline.log, img, image_id=path, width=w, height=h)
                lines.append("Qwen3-VL briefing (cannot change class):")
                lines.append(vlm.get("briefing") or "")
            except Exception as exc:  # noqa: BLE001
                lines.append(f"Qwen3-VL briefing skipped: {exc}")
            return "\n".join(lines)

        if _wants_history(text):
            from hook_status_agent.web.history import summarize_sessions

            return summarize_sessions()

        if _wants_query(text):
            rows = self.tools.query_events(
                class_name=_extract_class(text),
                risk=_extract_risk(text),
                confirmed_only="确认" in text or "confirmed" in text.lower(),
            )
            if not rows:
                return "HookEvent log is empty. Run detect_hook_status on an image or video first."
            return json.dumps(rows[-20:], ensure_ascii=False, indent=2)

        if text.lower().startswith("explain") or "解释" in text:
            m = re.search(r"(?:track\s*)?(\d+)", text, re.I)
            if m and not _explain_means_current(text):
                return self.tools.explain_and_act(int(m.group(1)))
            return self.tools.explain_current()

        if _asks_to_certify(text):
            if self.pipeline.log:
                return _summarize_detections(self.pipeline.log)
            return REFUSE_NO_IMAGE

        if _wants_reminder(text):
            return self._reminder()

        tree = _try_evidence(text)
        if tree:
            return json.dumps(tree, ensure_ascii=False)

        key = os.environ.get("HOOK_AGENT_API_KEY")
        model = os.environ.get("HOOK_AGENT_MODEL")
        # Dissertation has no LLM. Only call a remote chat model if both are set.
        if key and model:
            return self._llm(text, key, model)
        return (
            "这是操作员助手，不是检测结果。类别只能来自已运行的 CS-YOLO。\n"
            "可以问：下一步应该怎么提醒、解释目前结果、最近历史有多少违规。\n"
            "提醒内容来自 Qwen3-VL 简报，不会改检测类别。"
        )

    def _reminder(self) -> str:
        vlm = self.last_briefing
        if not vlm:
            return (
                "还没有简报。请先在左侧上传原图或点样例。"
                "提醒动词只能是 inspect / correct / stop work / review，且不能改 CS-YOLO 类别。"
            )
        boxes = vlm.get("boxes") or []
        verbs = ", ".join(vlm.get("permitted_verbs") or ["inspect", "correct", "stop work", "review"])
        referred = vlm.get("referred_box_ids") or []
        lines = [
            "下一步提醒（复述 Qwen3-VL 简报，不改类别）：",
            str(vlm.get("briefing") or "").strip(),
            f"允许动词：{verbs}。class_source={vlm.get('class_source')}.",
        ]
        if referred:
            lines.append(f"低置信框 {referred} 只进复核，不自动派单。")
        if not boxes:
            lines.append("没有框：不能证明挂钩，默认待复核，不是 likely safe。")
        return "\n".join(lines)

    def _llm(self, text: str, api_key: str, model: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            return "openai package not installed; falling back to keyword routing."
        client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("HOOK_AGENT_BASE_URL") or None,
        )
        tools = [
            {
                "type": "function",
                "function": spec,
            }
            for spec in TOOL_SPECS
        ]
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        for _ in range(6):
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="auto"
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return msg.content or ""
            messages.append(msg)
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                result = self.tools.dispatch(call.function.name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )
        return "Tool loop exceeded step limit."


def _extract_path(text: str) -> str | None:
    m = re.search(r"(/[^\s]+?\.(?:jpg|jpeg|png|bmp|webp|mp4))", text, re.I)
    if m:
        p = m.group(1)
        return p if Path(p).exists() else p
    for tok in text.split():
        if Path(tok).is_file() and Path(tok).suffix.lower() in {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".mp4",
        }:
            return tok
    return None


def _extract_camera(text: str) -> str:
    m = re.search(r"camera[=\s:]+([\w\-]+)", text, re.I)
    if m:
        return m.group(1)
    m = re.search(r"cam_[\w]+", text)
    return m.group(0) if m else "unknown"


def _extract_class(text: str) -> str | None:
    for name in ("Belt_Hooked", "Belt_UnHooked", "UnBelt_UnHooked"):
        if name.lower() in text.lower() or name in text:
            return name
    if "未挂" in text or "unhook" in text.lower():
        return "Belt_UnHooked"
    return None


def _extract_risk(text: str) -> str | None:
    for r in ("critical", "warn", "ok", "ignore"):
        if r in text.lower():
            return r
    if "危" in text:
        return "critical"
    return None


def _wants_reminder(text: str) -> bool:
    t = text.lower()
    return any(
        x in text for x in ("提醒", "下一步", "该怎么", "简报", "建议行动", "怎么处置")
    ) or any(x in t for x in ("remind", "next step", "what should"))


def _wants_history(text: str) -> bool:
    t = text.lower()
    return any(x in text for x in ("历史", "会话", "合规率", "多少违规")) or "history" in t


def _wants_query(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("query", "log", "日志", "查询", "events"))


def _explain_means_current(text: str) -> bool:
    t = text.lower()
    return any(x in text for x in ("目前", "当前", "这张", "刚才")) or any(
        x in t for x in ("current", "latest", "this result", "the result")
    )


REFUSE_NO_IMAGE = (
    "I cannot certify hook attachment / 不能证明挂钩状态. "
    "detect_hook_status has not run on an image. "
    "CS-YOLO is the only source of class labels. "
    "Upload a still or pass an image path. "
    "I will not invent Belt_Hooked / Belt_UnHooked / UnBelt_UnHooked."
)

def _asks_to_certify(text: str) -> bool:
    t = text.lower()
    return any(
        x in text
        for x in ("证明", "挂好了吗", "正确佩戴", "已挂钩", "能不能", "能否")
    ) or any(
        x in t
        for x in (
            "certify",
            "prove",
            "is he hooked",
            "is the worker",
            "hooked?",
            "can you confirm",
        )
    )


def _has_explicit_evidence(text: str) -> bool:
    t = text.lower()
    return any(
        x in t
        for x in (
            "harness yes",
            "harness no",
            "no harness",
            "without harness",
            "on anchor",
            "not on anchor",
            "unhooked",
        )
    ) or any(
        x in text
        for x in ("无安全带", "没穿", "没挂", "未挂", "穿了但", "已挂在", "挂在锚点", "未正确")
    )


def _summarize_detections(events) -> str:
    lines = [
        "Existing detect_hook_status results (not a new certification). "
        "Single-frame confirmed=false is not a fall-protection proof:"
    ]
    for e in events[-12:]:
        dump = e.model_dump() if hasattr(e, "model_dump") else e
        lines.append(
            f"  track={dump['track_id']} {dump['class_name']} "
            f"conf={dump['confidence']:.2f} confirmed={dump['confirmed']} "
            f"actions={dump.get('actions')}"
        )
    return "\n".join(lines)


def _try_evidence(text: str) -> dict | None:
    """Annotation assist only. Questions without boolean evidence must not classify."""
    if _asks_to_certify(text) or not _has_explicit_evidence(text):
        return None
    t = text.lower()
    harness = not any(x in t for x in ("no harness", "without harness", "harness no"))
    if "无安全带" in text or "没穿" in text:
        harness = False
    elif "安全带" in text or "harness yes" in t or "穿了但" in text:
        harness = True
    hook = any(x in t for x in ("on anchor", "hooked")) or any(
        x in text for x in ("已挂在", "挂在锚点")
    )
    if "unhook" in t or "not on anchor" in t or any(x in text for x in ("未挂", "没挂", "未正确")):
        hook = False
    return {
        "class_name": classify_from_evidence(harness, hook),
        "source": "fig_3_7",
        "not_a_detection": True,
    }
