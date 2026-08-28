"""IoU tracker — identity over time so dwell can be measured."""

from __future__ import annotations

from dataclasses import dataclass, field

from hook_status_agent.runtime.events import Detection, FrameMeta


@dataclass
class Track:
    track_id: int
    det: Detection
    hits: int = 1
    missed: int = 0
    last_frame: int = 0


@dataclass
class IoUTracker:
    iou_threshold: float = 0.3
    max_missed: int = 15
    _next_id: int = 1
    _tracks: dict[int, Track] = field(default_factory=dict)

    def update(self, detections: list[Detection], meta: FrameMeta) -> list[tuple[int, Detection]]:
        assigned: set[int] = set()
        used_det: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        track_ids = list(self._tracks.keys())
        for ti, tid in enumerate(track_ids):
            for di, det in enumerate(detections):
                pairs.append((self._tracks[tid].det.iou(det), ti, di))
        pairs.sort(reverse=True)

        matched: list[tuple[int, Detection]] = []
        for iou, ti, di in pairs:
            tid = track_ids[ti]
            if iou < self.iou_threshold or tid in assigned or di in used_det:
                continue
            assigned.add(tid)
            used_det.add(di)
            tr = self._tracks[tid]
            tr.det = detections[di]
            tr.hits += 1
            tr.missed = 0
            tr.last_frame = meta.frame_index
            matched.append((tid, detections[di]))

        for di, det in enumerate(detections):
            if di in used_det:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track(
                track_id=tid, det=det, last_frame=meta.frame_index
            )
            matched.append((tid, det))

        dead = []
        for tid, tr in self._tracks.items():
            if tid not in assigned and tid not in {m[0] for m in matched}:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    dead.append(tid)
        for tid in dead:
            del self._tracks[tid]
        return matched

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
