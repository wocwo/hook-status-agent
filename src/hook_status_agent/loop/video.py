"""Video / repeated-still dwell. Stills must not skip this path."""

from __future__ import annotations

from typing import Any

from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.runtime.events import FrameMeta, HookEvent


def run_still_dwell(
    pipeline: HookPipeline,
    image: Any,
    *,
    frames: int = 40,
    fps: float = 15.0,
    camera_id: str = "audit_upload",
) -> list[HookEvent]:
    """Replay one still so N-frame dwell can confirm. Does not change the class."""
    pipeline.reset()
    last: list[HookEvent] = []
    h, w = image.shape[:2]
    n = max(1, int(frames))
    for i in range(n):
        meta = FrameMeta(
            camera_id=camera_id,
            timestamp_s=i / max(fps, 1e-6),
            frame_index=i,
            width=int(w),
            height=int(h),
        )
        last = pipeline.process_image(image, meta)
    return last


def run_video_bgr(
    pipeline: HookPipeline,
    frames_iter,
    *,
    fps: float = 15.0,
    camera_id: str = "audit_upload",
    max_frames: int = 90,
) -> tuple[list[HookEvent], Any]:
    """Consume BGR frames. Returns last events and last frame."""
    pipeline.reset()
    last_events: list[HookEvent] = []
    last_frame = None
    for i, frame in enumerate(frames_iter):
        if max_frames and i >= max_frames:
            break
        last_frame = frame
        h, w = frame.shape[:2]
        meta = FrameMeta(
            camera_id=camera_id,
            timestamp_s=i / max(fps, 1e-6),
            frame_index=i,
            width=int(w),
            height=int(h),
        )
        last_events = pipeline.process_image(frame, meta)
    return last_events, last_frame


def run_video_file(
    pipeline: HookPipeline,
    path: str,
    *,
    camera_id: str = "uav_default",
    max_frames: int = 90,
    stride: int = 1,
) -> tuple[list[HookEvent], Any, dict]:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n_read = 0

    def _iter():
        nonlocal n_read
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n_read += 1
            if stride > 1 and (n_read - 1) % stride:
                continue
            yield frame
            i += 1
            if max_frames and i >= max_frames:
                break

    try:
        events, last = run_video_bgr(
            pipeline, _iter(), fps=fps / max(stride, 1), camera_id=camera_id, max_frames=max_frames
        )
    finally:
        cap.release()
    meta = {"n_read": n_read, "fps": fps, "max_frames": max_frames, "stride": stride}
    return events, last, meta
