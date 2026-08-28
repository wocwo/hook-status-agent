"""Draw GT / prediction boxes for audit stills."""

from __future__ import annotations

import cv2
import numpy as np

from hook_status_agent.runtime.events import Detection

COLORS = {
    "Belt_Hooked": (46, 160, 67),
    "Belt_UnHooked": (0, 140, 255),
    "UnBelt_UnHooked": (50, 50, 220),
}
ID_TO_NAME = {0: "UnBelt_UnHooked", 1: "Belt_UnHooked", 2: "Belt_Hooked"}


def yolo_line_to_det(line: str, width: int, height: int) -> Detection | None:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cid, cx, cy, bw, bh = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    name = ID_TO_NAME.get(int(cid))
    if name is None:
        return None
    x1 = (cx - bw / 2.0) * width
    y1 = (cy - bh / 2.0) * height
    x2 = (cx + bw / 2.0) * width
    y2 = (cy + bh / 2.0) * height
    return Detection(xyxy=(x1, y1, x2, y2), class_name=name, confidence=1.0)  # type: ignore[arg-type]


def load_gt(label_path, width: int, height: int) -> list[Detection]:
    from pathlib import Path

    p = Path(label_path)
    if not p.exists():
        return []
    out: list[Detection] = []
    for line in p.read_text().splitlines():
        det = yolo_line_to_det(line, width, height)
        if det:
            out.append(det)
    return out


def annotate(
    bgr: np.ndarray,
    detections: list[Detection],
    *,
    prefix: str = "",
    thickness: int = 2,
) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    t = max(thickness, int(round(min(h, w) / 400)))
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.xyxy]
        color = COLORS.get(det.class_name, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, t)
        label = f"{prefix}{det.class_name} {det.confidence:.2f}".strip()
        scale = max(0.4, min(h, w) / 900)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, t))
        y0 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, y0), (x1 + tw + 6, y0 + th + 6), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 3, y0 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, t - 1),
            cv2.LINE_AA,
        )
    return vis
