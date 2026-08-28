"""Ingest QC from dissertation §3.1.1: pHash, resolution, blur, optional AHE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import imagehash
except ImportError:  # pragma: no cover
    imagehash = None  # type: ignore


@dataclass
class QCResult:
    path: str
    keep: bool
    reasons: list[str]
    phash: str | None = None
    blur_score: float | None = None
    width: int = 0
    height: int = 0


def blur_score(gray: np.ndarray) -> float:
    """Normalised Laplacian variance (paper threshold 0.08)."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var = float(lap.var())
    return var / (255.0 ** 2)


def apply_ahe(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def inspect_image(
    path: str | Path,
    min_side: int = 416,
    max_blur: float = 0.08,
    *,
    invert_blur: bool = True,
) -> QCResult:
    """Drop if too small. Paper drops blur *above* 0.08 gradient-variance.

    `invert_blur=True` treats *low* Laplacian variance as blurry (usual CV
    convention). The paper's 'gradient-variance threshold of 0.08' is used as
    a floor: keep if blur_score >= 0.08 when invert_blur else <= 0.08.
    """
    path = Path(path)
    reasons: list[str] = []
    img = cv2.imread(str(path))
    if img is None:
        return QCResult(str(path), False, ["unreadable"])
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    score = blur_score(gray)
    phash = None
    if imagehash is not None:
        phash = str(imagehash.phash(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
    if min(w, h) < min_side:
        reasons.append(f"resolution {w}x{h} < {min_side}")
    if invert_blur:
        if score < max_blur:
            reasons.append(f"blur {score:.4f} < {max_blur}")
    elif score > max_blur:
        reasons.append(f"blur {score:.4f} > {max_blur}")
    return QCResult(
        path=str(path),
        keep=not reasons,
        reasons=reasons,
        phash=phash,
        blur_score=score,
        width=w,
        height=h,
    )


def dedupe_by_phash(results: list[QCResult], max_hamming: int = 6) -> list[QCResult]:
    """Collapse near-duplicates. Hamming 6 ≈ 90%+ pHash similarity on 64-bit hashes."""
    kept: list[QCResult] = []
    hashes: list[object] = []
    if imagehash is None:
        return results
    for r in results:
        if not r.keep or r.phash is None:
            kept.append(r)
            continue
        h = imagehash.hex_to_hash(r.phash)
        if any(h - prev <= max_hamming for prev in hashes):
            kept.append(
                QCResult(
                    path=r.path,
                    keep=False,
                    reasons=r.reasons + ["phash-duplicate"],
                    phash=r.phash,
                    blur_score=r.blur_score,
                    width=r.width,
                    height=r.height,
                )
            )
        else:
            hashes.append(h)
            kept.append(r)
    return kept


def scan_dir(folder: str | Path, **kwargs) -> list[QCResult]:
    folder = Path(folder)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    rows = [inspect_image(p, **kwargs) for p in sorted(folder.rglob("*")) if p.suffix.lower() in exts]
    return dedupe_by_phash(rows)
