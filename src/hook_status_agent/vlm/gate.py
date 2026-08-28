"""When to spend the ~4s Qwen3-VL call. Empty/SAFE scenes use JSON-only fallback."""

from __future__ import annotations

from hook_status_agent.runtime.events import HookEvent


def should_run_vlm(events: list[HookEvent], *, flagged_only: bool = True) -> tuple[bool, str]:
    """Paper §5.2: brief flagged frames only; do not pay 4s on empty scenes."""
    if not flagged_only:
        return True, "flagged_only_disabled"
    if not events:
        return False, "empty_scene_json_fallback"
    if any(float(e.confidence) < 0.40 for e in events):
        return True, "low_confidence_review"
    if any(e.class_name != "Belt_Hooked" for e in events):
        return True, "violation_flagged"
    return False, "safe_or_unflagged_json_fallback"
