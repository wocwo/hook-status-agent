"""Build a short demo clip from a val still so video dwell can be exercised."""

from __future__ import annotations

from pathlib import Path

import cv2

from hook_status_agent.defaults import ROOT

SAMPLE = ROOT / "data" / "raw" / "dataset" / "val" / "images" / "aqd_wzqpd_000108.jpg"


def make_unhooked_clip(
    dest: str | Path | None = None,
    *,
    frames: int = 45,
    fps: float = 15.0,
) -> Path:
    out = Path(dest) if dest else ROOT / "data" / "raw" / "clips" / "unhooked_dwell.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(SAMPLE))
    if img is None:
        raise FileNotFoundError(SAMPLE)
    h, w = img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(out), fourcc, fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError(f"cannot write {out}")
    for _ in range(int(frames)):
        wr.write(img)
    wr.release()
    return out
