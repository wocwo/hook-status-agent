"""Officer review queue — hard cases flow back into the labelled corpus."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from hook_status_agent.runtime.events import CLASS_NAMES, HookEvent

_LOCK = threading.Lock()
NAME_TO_ID = {n: i for i, n in enumerate(("UnBelt_UnHooked", "Belt_UnHooked", "Belt_Hooked"))}


class ReviewQueue:
    def __init__(self, path: str | Path | None = None):
        root = Path(__file__).resolve().parents[3]
        self.root = root
        self.path = Path(path) if path else root / "data" / "sets" / "hard_cases.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.thumb_dir = root / "runs" / "review" / "thumbs"
        self.thumb_dir.mkdir(parents=True, exist_ok=True)

    def add(self, event: HookEvent, note: str = "", verdict: str = "pending") -> str | None:
        return self.add_case(
            kind="live",
            image="",
            gt_class=None,
            pred_class=event.class_name,
            bbox=list(event.bbox),
            confidence=float(event.confidence),
            note=note or event.reason,
            verdict=verdict,
            extra={"event": event.model_dump()},
        )

    def add_case(
        self,
        *,
        kind: str,
        image: str,
        gt_class: str | None,
        pred_class: str | None,
        bbox: list[float],
        confidence: float,
        note: str = "",
        verdict: str = "pending",
        thumb_bgr: np.ndarray | None = None,
        extra: dict | None = None,
    ) -> str | None:
        key = _dedupe_key(kind, image, bbox, gt_class, pred_class)
        with _LOCK:
            rows = self._load()
            if any(r.get("key") == key for r in rows):
                return None
            cid = uuid.uuid4().hex[:12]
            thumb = None
            if thumb_bgr is not None:
                dest = self.thumb_dir / f"{cid}.jpg"
                cv2.imwrite(str(dest), thumb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                thumb = f"/api/review_image?id={cid}"
            row = {
                "id": cid,
                "key": key,
                "ts": datetime.now(timezone.utc).isoformat(),
                "kind": kind,
                "image": image,
                "gt_class": gt_class,
                "pred_class": pred_class,
                "bbox": [round(float(x), 2) for x in bbox],
                "confidence": round(float(confidence), 4),
                "verdict": verdict,
                "relabel_to": None,
                "note": note,
                "thumb": thumb,
            }
            if extra:
                row.update(extra)
            rows.append(row)
            self._dump(rows)
            return cid

    def list(self, limit: int = 50, verdict: str | None = "pending") -> list[dict]:
        rows = self._load()
        if verdict and verdict not in {"all", ""}:
            rows = [r for r in rows if r.get("verdict") == verdict]
        return rows[-limit:][::-1]

    def count(self, verdict: str | None = None) -> int:
        rows = self._load()
        if verdict:
            return sum(1 for r in rows if r.get("verdict") == verdict)
        return len(rows)

    def set_verdict(self, cid: str, verdict: str, relabel_to: str | None = None, note: str = "") -> dict:
        if verdict not in {"pending", "keep", "relabel", "discard"}:
            raise ValueError(verdict)
        if relabel_to and relabel_to not in CLASS_NAMES:
            raise ValueError(relabel_to)
        with _LOCK:
            rows = self._load()
            found = None
            for r in rows:
                if r.get("id") == cid:
                    r["verdict"] = verdict
                    r["relabel_to"] = relabel_to if verdict == "relabel" else None
                    if note:
                        r["note"] = note
                    r["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                    found = r
                    break
            if found is None:
                raise KeyError(cid)
            self._dump(rows)
            return found

    def export_overrides(self) -> list[dict]:
        return [r for r in self._load() if r.get("verdict") == "relabel" and r.get("relabel_to")]

    def export_yolo(self, dest: str | Path | None = None) -> Path:
        """Copy relabeled images into a train extra split. Does not rewrite val labels."""
        out = Path(dest) if dest else self.root / "data" / "raw" / "dataset" / "review_extra"
        img_dir = out / "images"
        lab_dir = out / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for r in self.export_overrides():
            src = Path(r.get("image") or "")
            if not src.is_file():
                continue
            name = f"{src.stem}_{r['id']}{src.suffix}"
            bgr = cv2.imread(str(src))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            cv2.imwrite(str(img_dir / name), bgr)
            cls_id = NAME_TO_ID[r["relabel_to"]]
            x1, y1, x2, y2 = r["bbox"]
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = max(x2 - x1, 1.0) / w
            bh = max(y2 - y1, 1.0) / h
            (lab_dir / f"{Path(name).stem}.txt").write_text(
                f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
            )
            n += 1
        manifest = {"n": n, "path": str(out)}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out

    def thumb_path(self, cid: str) -> Path | None:
        if not cid or any(c in cid for c in "./\\"):
            return None
        p = self.thumb_dir / f"{cid}.jpg"
        return p if p.is_file() else None

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _dump(self, rows: list[dict]) -> None:
        tmp = self.path.with_suffix(".jsonl.tmp")
        tmp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        tmp.replace(self.path)


def _dedupe_key(kind: str, image: str, bbox: list[float], gt: str | None, pred: str | None) -> str:
    box = ",".join(str(int(round(x))) for x in bbox[:4])
    return f"{kind}|{Path(image).name}|{box}|{gt}|{pred}"
