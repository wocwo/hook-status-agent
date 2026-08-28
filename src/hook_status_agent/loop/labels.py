"""Filename prefix vs YOLO class. Prefix is a hint, not ground truth."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from hook_status_agent.defaults import ROOT, default_data_yaml
from hook_status_agent.perception.draw import ID_TO_NAME

PREFIX_CLASS = (
    ("aqd_wzqpd", "Belt_UnHooked"),
    ("aqd_zqpd", "Belt_Hooked"),
    ("aqd_wpd", "UnBelt_UnHooked"),
)


def prefix_class(stem: str) -> str | None:
    s = stem.lower()
    for prefix, name in PREFIX_CLASS:
        if s.startswith(prefix):
            return name
    return None


def audit_split(split: str = "train") -> dict:
    import yaml

    data = yaml.safe_load(default_data_yaml().read_text())
    root = Path(data["path"])
    img_dir = root / data[split]
    lab_dir = img_dir.parent / "labels"
    mismatch: list[dict] = []
    counts = Counter()
    n = 0
    for img in sorted(img_dir.glob("*")):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        n += 1
        hint = prefix_class(img.stem)
        labs = _label_names(lab_dir / f"{img.stem}.txt")
        if not labs:
            counts["no_label"] += 1
            continue
        for name in labs:
            counts[name] += 1
        if hint and hint not in labs:
            mismatch.append(
                {
                    "file": img.name,
                    "path": str(img),
                    "prefix_hint": hint,
                    "label_classes": labs,
                    "split": split,
                }
            )
            counts["mismatch"] += 1
    return {
        "split": split,
        "n_images": n,
        "counts": dict(counts),
        "n_mismatch": len(mismatch),
        "mismatch": mismatch,
    }


def write_audit(out: Path | None = None) -> Path:
    dest = out or (ROOT / "data" / "sets" / "label_prefix_audit.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "train": audit_split("train"),
        "val": audit_split("val"),
        "note": "Prefix is a capture hint. Do not auto-relabel; queue mismatches for officers.",
    }
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def _label_names(path: Path) -> list[str]:
    if not path.is_file():
        return []
    names: list[str] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        name = ID_TO_NAME.get(int(float(parts[0])))
        if name:
            names.append(name)
    return names
