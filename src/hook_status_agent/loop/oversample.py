"""Duplicate Belt_UnHooked train images so the next train run sees more of the weak class."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from hook_status_agent.defaults import ROOT, default_data_yaml
from hook_status_agent.perception.draw import ID_TO_NAME


def oversample_unhooked(copies: int = 1) -> dict:
    data = yaml.safe_load(default_data_yaml().read_text())
    root = Path(data["path"])
    img_dir = root / "train" / "images"
    lab_dir = root / "train" / "labels"
    extra_img = root / "train" / "images"
    n = 0
    skipped = 0
    for lab in sorted(lab_dir.glob("*.txt")):
        names = _classes(lab)
        if "Belt_UnHooked" not in names:
            continue
        src_img = _image_for(img_dir, lab.stem)
        if src_img is None:
            continue
        for k in range(1, copies + 1):
            stem = f"{lab.stem}_os{k}"
            dst_img = extra_img / f"{stem}{src_img.suffix}"
            dst_lab = lab_dir / f"{stem}.txt"
            if dst_img.exists() and dst_lab.exists():
                skipped += 1
                continue
            shutil.copy2(src_img, dst_img)
            shutil.copy2(lab, dst_lab)
            n += 1
    summary = {"added_images": n, "already_present": skipped, "copies": copies}
    (ROOT / "data" / "sets" / "oversample_summary.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _classes(path: Path) -> set[str]:
    out: set[str] = set()
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        name = ID_TO_NAME.get(int(float(parts[0])))
        if name:
            out.add(name)
    return out


def _image_for(img_dir: Path, stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".JPG"):
        p = img_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None
