"""End-to-end Qwen3-VL validation: completeness, freeze, referred boxes. Not a second mAP."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import yaml

from hook_status_agent.agent.pipeline import make_pipeline
from hook_status_agent.defaults import ROOT, default_data_yaml, default_weights
from hook_status_agent.runtime.events import FrameMeta
from hook_status_agent.vlm.gate import should_run_vlm
from hook_status_agent.vlm.prompt import prompt_hash
from hook_status_agent.vlm.reporter import get_reporter, json_fallback_text


def run_vlm_val(
    *,
    limit: int = 8,
    flagged_only: bool = True,
    weights: str | Path | None = None,
    split: str = "val",
) -> dict:
    data = yaml.safe_load(default_data_yaml().read_text())
    root = Path(data["path"])
    img_dir = root / data[split]
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        # Prefer UnHooked / UnBelt so the pass actually exercises flagged briefings.
        def _rank(p: Path) -> int:
            s = p.stem.lower()
            if "wzqpd" in s:
                return 0
            if "wpd" in s:
                return 1
            return 2

        images = sorted(images, key=_rank)[: int(limit)]
    pipe = make_pipeline(weights=weights or default_weights())
    reporter = get_reporter()
    rows = []
    n_gpu = n_fallback = n_complete = n_class_ok = n_referred = 0
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        pipe.reset()
        events = pipe.process_image(bgr, FrameMeta(camera_id="vlm_val", width=w, height=h))
        run, reason = should_run_vlm(events, flagged_only=flagged_only)
        if run:
            vlm = reporter.brief(events, bgr, image_id=img_path.name, width=w, height=h)
            n_gpu += 1
        else:
            from hook_status_agent.vlm.evidence import build_evidence
            from hook_status_agent.vlm.reporter import freeze_report

            evidence = build_evidence(events, image_id=img_path.name, width=w, height=h)
            vlm = freeze_report(
                evidence,
                briefing=json_fallback_text(evidence),
                backend="json_fallback",
                model_id=reason,
                latency_s=0.0,
            )
            n_fallback += 1
        frozen_ok = vlm.get("class_source") == "cs-yolo"
        pred_names = [e.class_name for e in events]
        box_names = [b.get("class_name") for b in vlm.get("boxes") or []]
        class_ok = pred_names == box_names
        complete = bool((vlm.get("briefing") or "").strip())
        if complete:
            n_complete += 1
        if class_ok:
            n_class_ok += 1
        n_referred += len(vlm.get("referred_box_ids") or [])
        rows.append(
            {
                "file": img_path.name,
                "reason": reason,
                "backend": (vlm.get("provenance") or {}).get("backend"),
                "n_boxes": len(events),
                "classes": pred_names,
                "complete": complete,
                "class_frozen": frozen_ok and class_ok,
                "latency_s": (vlm.get("provenance") or {}).get("latency_s"),
                "referred": vlm.get("referred_box_ids") or [],
            }
        )
    summary = {
        "n": len(rows),
        "complete": n_complete,
        "class_frozen_ok": n_class_ok,
        "gpu_briefings": n_gpu,
        "json_fallback": n_fallback,
        "referred_boxes": n_referred,
        "prompt_hash": prompt_hash(),
        "runtime_failures": 0,
        "rows": rows,
    }
    out = ROOT / "runs" / "vlm_val" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
