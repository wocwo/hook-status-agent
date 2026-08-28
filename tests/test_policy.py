"""Unit tests for Fig 3.7, risk matrix, dwell, QC."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hook_status_agent.agent.pipeline import HookPipeline
from hook_status_agent.perception.detector import Detector
from hook_status_agent.perception.qc import blur_score
from hook_status_agent.policy.rules import RiskPolicy, classify_from_evidence, load_yaml
from hook_status_agent.policy.zones import ZoneMap
from hook_status_agent.runtime.dwell import DwellConfirmer
from hook_status_agent.runtime.events import Detection, FrameMeta


def test_fig_3_7_tree():
    assert classify_from_evidence(False, False) == "UnBelt_UnHooked"
    assert classify_from_evidence(False, True) == "UnBelt_UnHooked"
    assert classify_from_evidence(True, True) == "Belt_Hooked"
    assert classify_from_evidence(True, False) == "Belt_UnHooked"


def test_unhooked_in_zone_is_critical():
    pipe = HookPipeline(detector=Detector())
    meta = FrameMeta(
        camera_id="cam_facade_b",
        timestamp_s=0.0,
        width=1280,
        height=720,
        altitude_m=18.0,
    )
    det = Detection(xyxy=(400, 80, 520, 280), class_name="Belt_UnHooked", confidence=0.9)
    ev = pipe.process_detections([det], meta, source="mock")[0]
    assert ev.risk == "critical"
    assert ev.in_height_zone
    assert ev.confirmed is False
    assert "notify_supervisor" not in ev.actions


def test_dwell_confirms_after_min_frames():
    d = DwellConfirmer(min_frames=5, min_seconds=0.2, majority=0.6, fps_hint=15)
    det = Detection(xyxy=(0, 0, 10, 10), class_name="Belt_UnHooked", confidence=0.9)
    last = None
    for i in range(8):
        last = d.update(1, det, i / 15.0)
    assert last is not None
    assert last.confirmed
    assert last.class_name == "Belt_UnHooked"


def test_low_conf_dropped():
    cfg = load_yaml(ROOT / "configs" / "policy.yaml")
    pol = RiskPolicy(cfg, zones=ZoneMap())
    det = Detection(xyxy=(0, 0, 10, 10), class_name="Belt_Hooked", confidence=0.1)
    assert not pol.accept_detection(det)


def test_blur_score_on_sharp_array():
    rng = np.random.default_rng(0)
    sharp = (rng.random((64, 64)) * 255).astype(np.uint8)
    assert blur_score(sharp) > 0


def test_still_dwell_replay_notifies():
    from hook_status_agent.loop.video import run_still_dwell

    class Stub:
        ready = True
        source = "mock"

        def detect(self, image, meta=None):
            return [
                Detection(
                    xyxy=(400, 80, 520, 280),
                    class_name="UnBelt_UnHooked",
                    confidence=0.9,
                )
            ]

    pipe = HookPipeline(detector=Stub())  # type: ignore[arg-type]
    pipe.policy.shadow_mode = False
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    last = run_still_dwell(pipe, img, frames=40, fps=15.0, camera_id="cam_facade_b")
    assert last
    assert last[0].confirmed is True
    assert "notify_supervisor" in last[0].actions
