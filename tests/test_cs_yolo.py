"""CS-YOLO custom modules load and run."""

from __future__ import annotations

import torch

from hook_status_agent.perception.modules import CBAM, C3k2MS, SWC


def test_blocks_forward():
    x = torch.randn(2, 64, 20, 20)
    y = C3k2MS(64, 64, n=1, k1=3, k2=5)(x)
    assert y.shape == x.shape
    y = SWC(64, 16)(x)
    assert y.shape == x.shape
    y = CBAM(64, 16)(x)
    assert y.shape == x.shape


def test_cs_yolo_yaml_builds():
    from pathlib import Path

    from hook_status_agent.perception.register import register_cs_yolo_modules

    register_cs_yolo_modules()
    from ultralytics import YOLO

    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "cs_yolo.yaml"
    model = YOLO(str(yaml_path))
    names = {m.__class__.__name__ for m in model.model.modules()}
    assert "SWC" in names
    assert "CBAM" in names
    assert "C3k2MS" in names
    dummy = torch.zeros(1, 3, 640, 640)
    pred = model.model(dummy)
    assert pred is not None
