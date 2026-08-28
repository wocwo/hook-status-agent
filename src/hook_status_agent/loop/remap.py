"""Map public YOLO class names onto the paper's three hook-status ids.

Helmet / vest / generic 'Safety_Harness present' names are dropped — they are
not hooked vs unhooked. Val labels are never rewritten.
"""

from __future__ import annotations

from pathlib import Path

# Canonical YOLO ids in this repo (dataset.zip).
NAME_TO_ID = {
    "UnBelt_UnHooked": 0,
    "Belt_UnHooked": 1,
    "Belt_Hooked": 2,
}

# Lowercase aliases. None = drop (do not train on this box).
_ALIAS: dict[str, int | None] = {
    "unbelt_unhooked": 0,
    "aqd_wpd": 0,
    "未佩戴": 0,
    "未佩戴安全带": 0,
    "no_harness": 0,
    "no-harness": 0,
    "noharness": 0,
    "harness_off": 0,
    "harness-off": 0,
    "belt_unhooked": 1,
    "aqd_wzqpd": 1,
    "未正确佩戴": 1,
    "未正确佩戴安全带": 1,
    "body harness unhooked": 1,
    "body_harness_unhooked": 1,
    "unhooked": 1,
    "unhooking": 1,
    "un-hooked": 1,
    "belt_hooked": 2,
    "aqd_zqpd": 2,
    "正确佩戴": 2,
    "安全带规范使用": 2,
    "body harness hooked": 2,
    "body_harness_hooked": 2,
    "hooked": 2,
    "hookingconfirm": 2,
    "hooking_confirm": 2,
    # Worn-on-body without latch evidence — do not map to Hooked.
    "安全带穿戴规范": None,
    "gkzy_yrjh": None,
    "safety_harness": None,
    "safety-harness": None,
    "harness": None,
    "helmet": None,
    "hardhat": None,
    "vest": None,
    "person": None,
}


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


_NORM_ALIAS = {_norm(k): v for k, v in _ALIAS.items()}


def map_class_name(name: str) -> int | None:
    """Return target id, or None to drop the box. Unknown names are dropped, not guessed."""
    if name in NAME_TO_ID:
        return NAME_TO_ID[name]
    key = _norm(name)
    if key in _NORM_ALIAS:
        return _NORM_ALIAS[key]
    return None


def remap_yolo_file(src: Path, dest: Path, names: dict[int, str]) -> int:
    """Rewrite one YOLO txt. `names` is source id → source class name. Returns kept boxes."""
    kept: list[str] = []
    if src.is_file():
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            sid = int(float(parts[0]))
            src_name = names.get(sid, str(sid))
            tid = map_class_name(src_name)
            if tid is None:
                continue
            kept.append(" ".join([str(tid), *parts[1:5]]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(("\n".join(kept) + ("\n" if kept else "")), encoding="utf-8")
    return len(kept)
