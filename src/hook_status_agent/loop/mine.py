"""Mine val FN/FP and prefix mismatches into the officer review queue."""

from __future__ import annotations

from pathlib import Path

import cv2
import yaml

from hook_status_agent.defaults import ROOT, default_data_yaml, default_weights
from hook_status_agent.loop.audit import _match
from hook_status_agent.loop.labels import prefix_class
from hook_status_agent.loop.review import ReviewQueue
from hook_status_agent.perception.detector import Detector
from hook_status_agent.perception.draw import load_gt


def mine_val(
    *,
    weights: str | Path | None = None,
    conf: float = 0.25,
    split: str = "val",
) -> dict:
    data = yaml.safe_load(default_data_yaml().read_text())
    root = Path(data["path"])
    img_dir = root / data[split]
    lab_dir = img_dir.parent / "labels"
    wpath = Path(weights) if weights else default_weights()
    if wpath is None:
        raise FileNotFoundError("no CS-YOLO weights")
    det = Detector(weights=wpath, conf=conf)
    q = ReviewQueue()
    n_fn = n_fp = n_mismatch = n_skip = 0
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt = load_gt(lab_dir / f"{img_path.stem}.txt", w, h)
        pred = det.detect(bgr)
        m = _match(gt, pred)
        matched_gt = {id(g) for g, _ in m["pairs"]}
        used = m["used_p"]
        hint = prefix_class(img_path.stem)
        if hint and gt and hint not in {g.class_name for g in gt}:
            cid = q.add_case(
                kind="prefix_mismatch",
                image=str(img_path),
                gt_class=gt[0].class_name,
                pred_class=hint,
                bbox=list(gt[0].xyxy),
                confidence=1.0,
                note=f"filename prefix suggests {hint}",
                thumb_bgr=_crop(bgr, gt[0].xyxy),
            )
            if cid:
                n_mismatch += 1
            else:
                n_skip += 1
        for g in gt:
            if id(g) in matched_gt:
                continue
            cid = q.add_case(
                kind="fn",
                image=str(img_path),
                gt_class=g.class_name,
                pred_class=None,
                bbox=list(g.xyxy),
                confidence=0.0,
                note="CS-YOLO miss vs GT",
                thumb_bgr=_crop(bgr, g.xyxy),
            )
            if cid:
                n_fn += 1
            else:
                n_skip += 1
        for j, p in enumerate(pred):
            if j in used:
                continue
            cid = q.add_case(
                kind="fp",
                image=str(img_path),
                gt_class=None,
                pred_class=p.class_name,
                bbox=list(p.xyxy),
                confidence=float(p.confidence),
                note="prediction unmatched to GT",
                thumb_bgr=_crop(bgr, p.xyxy),
            )
            if cid:
                n_fp += 1
            else:
                n_skip += 1
    summary = {
        "images": len(images),
        "added_fn": n_fn,
        "added_fp": n_fp,
        "added_prefix_mismatch": n_mismatch,
        "skipped_dup": n_skip,
        "queue": str(q.path),
        "pending": q.count(verdict="pending"),
    }
    (ROOT / "data" / "sets" / "mine_summary.json").write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _crop(bgr, xyxy, pad: int = 12):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return bgr
    return bgr[y1:y2, x1:x2]
