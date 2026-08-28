"""Freeze CS-YOLO boxes into the Stage-1 JSON the VLM is allowed to read."""

from __future__ import annotations

from typing import Any

from hook_status_agent.runtime.events import HookEvent

CLASS_ZH = {
    "UnBelt_UnHooked": "未佩戴安全带",
    "Belt_UnHooked": "有安全带未挂钩",
    "Belt_Hooked": "安全带已挂钩",
}


def letterbox_xyxy(
    xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
    imgsz: int = 640,
) -> list[float]:
    w = max(int(width), 1)
    h = max(int(height), 1)
    scale = imgsz / max(w, h)
    nw, nh = w * scale, h * scale
    pad_x = (imgsz - nw) / 2.0
    pad_y = (imgsz - nh) / 2.0
    x1, y1, x2, y2 = xyxy
    return [
        round(x1 * scale + pad_x, 2),
        round(y1 * scale + pad_y, 2),
        round(x2 * scale + pad_x, 2),
        round(y2 * scale + pad_y, 2),
    ]


def normalized_xyxy(
    xyxy: tuple[float, float, float, float],
    width: int,
    height: int,
) -> list[float]:
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    x1, y1, x2, y2 = xyxy
    return [round(x1 / w, 6), round(y1 / h, 6), round(x2 / w, 6), round(y2 / h, 6)]


def confidence_band(conf: float, review_below: float, high_conf: float) -> str:
    if conf < review_below:
        return "low"
    if conf >= high_conf:
        return "high"
    return "mid"


def build_evidence(
    events: list[HookEvent],
    *,
    image_id: str = "",
    width: int = 0,
    height: int = 0,
    checkpoint: str = "",
    operating_threshold: float = 0.25,
    imgsz: int = 640,
    review_below: float = 0.40,
    high_conf: float = 0.70,
) -> dict[str, Any]:
    """Stage-1 record. The VLM must echo these fields, not replace them."""
    boxes = []
    for e in events:
        conf = float(e.confidence)
        band = confidence_band(conf, review_below, high_conf)
        pending = band == "low"
        boxes.append(
            {
                "box_id": int(e.track_id),
                "class_name": e.class_name,
                "class_zh": CLASS_ZH.get(e.class_name, e.class_name),
                "confidence": round(conf, 4),
                "confidence_band": band,
                "pending_review": pending,
                "xyxy_original": [round(float(x), 2) for x in e.bbox],
                "xyxy_resized": letterbox_xyxy(e.bbox, width, height, imgsz),
                "xyxy_normalized": normalized_xyxy(e.bbox, width, height),
                "risk": e.risk,
                "occluded": bool(e.occluded),
                "zone_id": e.zone_id,
            }
        )
    return {
        "image_id": image_id,
        "checkpoint": checkpoint,
        "operating_threshold": operating_threshold,
        "yolo_settings": {"imgsz": imgsz, "conf": operating_threshold},
        "image_size": {"width": int(width), "height": int(height)},
        "n_boxes": len(boxes),
        "boxes": boxes,
    }
