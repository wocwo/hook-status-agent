"""Height-zone lookup. Polygons are normalised 0–1 xy (image fraction)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from hook_status_agent.runtime.events import Detection, FrameMeta


def _point_in_poly(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


class ZoneMap:
    def __init__(self, cameras: dict[str, Any] | None = None):
        self.cameras = cameras or {}

    @classmethod
    def from_file(cls, path: str | Path) -> "ZoneMap":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        # JSON is valid YAML; also accept {"cameras": ...} or a bare camera dict
        if "cameras" in raw:
            return cls(raw["cameras"])
        return cls(raw)

    def lookup(
        self, det: Detection, meta: FrameMeta
    ) -> tuple[str | None, bool, float | None]:
        cam = self.cameras.get(meta.camera_id) or self.cameras.get("uav_default")
        if not cam:
            return None, False, meta.altitude_m
        w, h = max(meta.width, 1), max(meta.height, 1)
        cx, cy = det.cxcy
        nx, ny = cx / w, cy / h
        for zone in cam.get("height_zones") or []:
            poly = zone.get("polygon_xy") or []
            if poly and _point_in_poly(nx, ny, poly):
                alt = zone.get("altitude_m", meta.altitude_m)
                return zone.get("id"), True, alt
        return None, False, meta.altitude_m
