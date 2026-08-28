"""detect_hook_status — CS-YOLO inference tool. Never invents classes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hook_status_agent.runtime.events import CLASS_NAMES, Detection, FrameMeta


class Detector:
    def __init__(
        self,
        weights: str | Path | None = None,
        model_yaml: str | Path | None = None,
        conf: float = 0.25,
        device: str | int = 0,
        imgsz: int = 640,
    ):
        self.conf = conf
        self.device = device
        self.imgsz = imgsz
        self.names = list(CLASS_NAMES)
        self._model = None
        self.source = "cs-yolo"
        if weights:
            self._load(weights, model_yaml)

    def _load(self, weights: str | Path, model_yaml: str | Path | None) -> None:
        from hook_status_agent.perception.register import register_cs_yolo_modules

        register_cs_yolo_modules()
        from ultralytics import YOLO

        w = str(weights)
        if w.endswith((".yaml", ".yml")):
            self._model = YOLO(w)
        else:
            self._model = YOLO(w)
        names = self._model.names
        if isinstance(names, dict):
            self.names = [names[i] for i in sorted(names)]
        elif names:
            self.names = list(names)

    @property
    def ready(self) -> bool:
        return self._model is not None

    def detect(self, image: Any, meta: FrameMeta | None = None) -> list[Detection]:
        if self._model is None:
            raise RuntimeError(
                "No CS-YOLO weights loaded. Train with `hook-status-agent train` "
                "or pass --weights. Use `hook-status-agent demo` for a mock pipeline."
            )
        meta = meta or FrameMeta()
        results = self._model.predict(
            image,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        out: list[Detection] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return out
        xyxy = r0.boxes.xyxy.cpu().numpy()
        cls = r0.boxes.cls.cpu().numpy().astype(int)
        conf = r0.boxes.conf.cpu().numpy()
        for box, c, p in zip(xyxy, cls, conf):
            name = self.names[int(c)] if int(c) < len(self.names) else f"class_{int(c)}"
            if name not in CLASS_NAMES:
                continue
            out.append(
                Detection(
                    xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    class_name=name,  # type: ignore[arg-type]
                    confidence=float(p),
                )
            )
        return out


def letterbox_shape(h: int, w: int) -> tuple[int, int]:
    return h, w


def bgr_from_path(path: str | Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return img
