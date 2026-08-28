"""Paste paper GT crops onto web construction photos. Labels stay the original class ids."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from hook_status_agent.perception.draw import ID_TO_NAME

EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".WEBP")


def image_for(img_dir: Path, stem: str) -> Path | None:
    for ext in EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def collect_crops(
    img_dir: Path,
    lab_dir: Path,
    *,
    skip_oversample: bool = True,
    min_side: int = 32,
) -> list[tuple[int, np.ndarray]]:
    crops: list[tuple[int, np.ndarray]] = []
    for lab in sorted(lab_dir.glob("*.txt")):
        if skip_oversample and "_os" in lab.stem:
            continue
        src = image_for(img_dir, lab.stem)
        if src is None:
            continue
        bgr = cv2.imread(str(src))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        for line in lab.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if cid not in ID_TO_NAME:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = int(max(0, (cx - bw / 2.0) * w))
            y1 = int(max(0, (cy - bh / 2.0) * h))
            x2 = int(min(w, (cx + bw / 2.0) * w))
            y2 = int(min(h, (cy + bh / 2.0) * h))
            if min(x2 - x1, y2 - y1) < min_side:
                continue
            crop = bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append((cid, crop))
    return crops


def paste_on_backgrounds(
    backgrounds: list[Path],
    crops: list[tuple[int, np.ndarray]],
    dest: Path,
    *,
    n: int = 400,
    seed: int = 0,
    prefer_class: int = 1,
) -> dict:
    """Write dest/images + dest/labels. Prefers Belt_UnHooked (id 1)."""
    rng = random.Random(seed)
    img_dir = dest / "images"
    lab_dir = dest / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    if not backgrounds or not crops:
        return {"wrote": 0, "reason": "no_bg_or_crops"}
    preferred = [c for c in crops if c[0] == prefer_class] or crops
    others = [c for c in crops if c[0] != prefer_class]
    wrote = 0
    class_counts: dict[int, int] = {}
    bg_cycle = list(backgrounds)
    rng.shuffle(bg_cycle)
    i = 0
    while wrote < n and i < n * 4:
        bg_path = bg_cycle[i % len(bg_cycle)]
        i += 1
        canvas = cv2.imread(str(bg_path))
        if canvas is None:
            continue
        ch, cw = canvas.shape[:2]
        if min(ch, cw) < 64:
            continue
        n_paste = 1 if rng.random() < 0.7 else 2
        lines: list[str] = []
        ok = False
        for _ in range(n_paste):
            pool = preferred if rng.random() < 0.75 else (others or preferred)
            cid, crop = rng.choice(pool)
            scale = rng.uniform(0.45, 1.15)
            nh = max(24, int(crop.shape[0] * scale))
            nw = max(24, int(crop.shape[1] * scale))
            if nh >= ch or nw >= cw:
                continue
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x1 = rng.randint(0, cw - nw)
            y1 = rng.randint(0, ch - nh)
            canvas[y1 : y1 + nh, x1 : x1 + nw] = resized
            cx = (x1 + nw / 2.0) / cw
            cy = (y1 + nh / 2.0) / ch
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw / cw:.6f} {nh / ch:.6f}")
            class_counts[cid] = class_counts.get(cid, 0) + 1
            ok = True
        if not ok:
            continue
        stem = f"webcp_{wrote:04d}_{bg_path.stem[:40]}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        wrote += 1
    return {
        "wrote": wrote,
        "dest": str(dest),
        "class_counts": {ID_TO_NAME.get(k, str(k)): v for k, v in sorted(class_counts.items())},
        "n_backgrounds": len(backgrounds),
        "n_crops": len(crops),
    }
