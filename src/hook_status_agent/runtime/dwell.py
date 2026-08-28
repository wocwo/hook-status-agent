"""N-frame majority confirmation — stops one-frame flicker from paging the site."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from hook_status_agent.runtime.events import Detection


@dataclass
class DwellState:
    class_name: str
    frames: int
    seconds: float
    majority: float
    confirmed: bool


@dataclass
class DwellConfirmer:
    min_frames: int = 5
    min_seconds: float = 1.0
    majority: float = 0.6
    fps_hint: float = 15.0
    maxlen: int = 45
    _hist: dict[int, deque[tuple[str, float]]] = field(default_factory=lambda: defaultdict(deque))

    def update(
        self,
        track_id: int,
        det: Detection,
        timestamp_s: float,
        fps: float | None = None,
    ) -> DwellState:
        hist = self._hist[track_id]
        if hist.maxlen != self.maxlen:
            hist = deque(hist, maxlen=self.maxlen)
            self._hist[track_id] = hist
        hist.append((det.class_name, timestamp_s))
        n = len(hist)
        counts = Counter(c for c, _ in hist)
        top_cls, top_n = counts.most_common(1)[0]
        share = top_n / n
        dt = hist[-1][1] - hist[0][1]
        fps_eff = fps or self.fps_hint
        seconds = dt if dt > 0 else n / max(fps_eff, 1e-6)
        confirmed = (
            top_cls == det.class_name
            and n >= self.min_frames
            and seconds >= self.min_seconds
            and share >= self.majority
        )
        return DwellState(
            class_name=top_cls,
            frames=n,
            seconds=seconds,
            majority=share,
            confirmed=confirmed,
        )

    def reset(self, track_id: int | None = None) -> None:
        if track_id is None:
            self._hist.clear()
        else:
            self._hist.pop(track_id, None)
