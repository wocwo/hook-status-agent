"""HookEvent schema — one worker, one timestamp (agent runtime contract)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


CLASS_NAMES = ("Belt_Hooked", "Belt_UnHooked", "UnBelt_UnHooked")
ClassName = Literal["Belt_Hooked", "Belt_UnHooked", "UnBelt_UnHooked"]
RiskLevel = Literal["ok", "warn", "critical", "ignore"]


class HookClass(str, Enum):
    BELTED_HOOKED = "Belt_Hooked"
    BELTED_UNHOOKED = "Belt_UnHooked"
    UNBELTED = "UnBelt_UnHooked"


class FrameMeta(BaseModel):
    camera_id: str = "unknown"
    timestamp_s: float = 0.0
    frame_index: int = 0
    width: int = 0
    height: int = 0
    altitude_m: float | None = None
    gps: tuple[float, float] | None = None
    out_of_scope: list[str] = Field(default_factory=list)


class Detection(BaseModel):
    """Raw CS-YOLO box. LLM must not invent or rewrite this object."""

    xyxy: tuple[float, float, float, float]
    class_name: ClassName
    confidence: float
    occluded: bool = False

    @property
    def cxcy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def iou(self, other: "Detection") -> float:
        return _iou(self.xyxy, other.xyxy)


class HookEvent(BaseModel):
    track_id: int
    camera_id: str
    timestamp_s: float
    frame_index: int
    class_name: ClassName
    confidence: float
    bbox: tuple[float, float, float, float]
    occluded: bool = False
    altitude_m: float | None = None
    zone_id: str | None = None
    in_height_zone: bool = False
    dwell_s: float = 0.0
    confirmed: bool = False
    risk: RiskLevel = "ok"
    actions: list[str] = Field(default_factory=list)
    reason: str = ""
    source: Literal["cs-yolo", "mock"] = "cs-yolo"

    def summary(self) -> str:
        zone = self.zone_id or "no-zone"
        flag = "CONFIRMED" if self.confirmed else "pending"
        return (
            f"[{self.risk.upper()}/{flag}] track={self.track_id} "
            f"{self.class_name} conf={self.confidence:.2f} "
            f"dwell={self.dwell_s:.1f}s zone={zone} cam={self.camera_id}"
        )


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
