"""Resolve repo paths and the trained CS-YOLO checkpoint."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return ROOT


def default_weights() -> Path | None:
    for p in (
        ROOT / "weights" / "cs-yolo-best.pt",
        ROOT / "runs" / "detect" / "runs" / "cs-yolo" / "train" / "weights" / "best.pt",
    ):
        if p.is_file():
            return p
    return None


def default_policy_path() -> Path:
    return ROOT / "configs" / "policy.yaml"


def default_zones_path() -> Path:
    return ROOT / "examples" / "zones.json"


def default_data_yaml() -> Path:
    return ROOT / "configs" / "data.yaml"


def vlm_dir_complete(path: Path) -> bool:
    """True only when config + all listed safetensor shards exist (download finished)."""
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        import json

        weight_map = (json.loads(index.read_text()) or {}).get("weight_map") or {}
        files = set(weight_map.values())
        if not files:
            return False
        return all((path / f).is_file() and (path / f).stat().st_size > 1_000_000 for f in files)
    shards = [p for p in path.glob("*.safetensors") if p.stat().st_size > 1_000_000]
    return bool(shards)


def default_vlm_dir() -> Path | None:
    for p in (
        Path("/root/autodl-tmp/models/Qwen3-VL-4B-Instruct"),
        ROOT / "weights" / "Qwen3-VL-4B-Instruct",
    ):
        if vlm_dir_complete(p):
            return p
    return Path("/root/autodl-tmp/models/Qwen3-VL-4B-Instruct")
