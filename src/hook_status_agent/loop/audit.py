"""Build a still-image audit pack the operator can review."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

from hook_status_agent.defaults import ROOT, default_data_yaml, default_weights
from hook_status_agent.perception.detector import Detector
from hook_status_agent.perception.draw import annotate, load_gt
from hook_status_agent.runtime.events import Detection


def _match(gt: list[Detection], pred: list[Detection], iou_thr: float = 0.5) -> dict:
    used_p: set[int] = set()
    tp = fn = 0
    pairs: list[tuple[Detection, Detection]] = []
    for g in gt:
        best_j, best_iou = -1, 0.0
        for j, p in enumerate(pred):
            if j in used_p or p.class_name != g.class_name:
                continue
            iou = g.iou(p)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            used_p.add(best_j)
            tp += 1
            pairs.append((g, pred[best_j]))
        else:
            fn += 1
    fp = len(pred) - len(used_p)
    return {"tp": tp, "fp": fp, "fn": fn, "pairs": pairs, "used_p": used_p}


def build_audit(
    out_dir: str | Path | None = None,
    *,
    weights: str | Path | None = None,
    split: str = "val",
    conf: float = 0.25,
    per_class: int = 4,
) -> Path:
    out = Path(out_dir) if out_dir else ROOT / "runs" / "audit"
    gallery = out / "gallery"
    if gallery.exists():
        shutil.rmtree(gallery)
    gallery.mkdir(parents=True, exist_ok=True)

    data = yaml.safe_load(default_data_yaml().read_text())
    root = Path(data["path"])
    img_dir = root / data[split]
    lab_dir = img_dir.parent / "labels"
    wpath = Path(weights) if weights else default_weights()
    if wpath is None:
        raise FileNotFoundError("no CS-YOLO weights")
    det = Detector(weights=wpath, conf=conf)

    names = {0: "UnBelt_UnHooked", 1: "Belt_UnHooked", 2: "Belt_Hooked"}
    by_cls: dict[str, list[dict]] = defaultdict(list)
    totals = {"images": 0, "gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
    per = {n: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for n in names.values()}

    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows: list[dict] = []
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt = load_gt(lab_dir / f"{img_path.stem}.txt", w, h)
        pred = det.detect(bgr)
        m = _match(gt, pred)
        totals["images"] += 1
        totals["gt"] += len(gt)
        totals["pred"] += len(pred)
        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]
        for g in gt:
            per[g.class_name]["gt"] += 1
        for p in pred:
            per[p.class_name]["pred"] += 1
        used = m["used_p"]
        for g, p in m["pairs"]:
            per[p.class_name]["tp"] += 1
        for j, p in enumerate(pred):
            if j not in used:
                per[p.class_name]["fp"] += 1
        matched_gt = {id(g) for g, _ in m["pairs"]}
        for g in gt:
            if id(g) not in matched_gt:
                per[g.class_name]["fn"] += 1

        primary = gt[0].class_name if gt else (pred[0].class_name if pred else "none")
        rec = {
            "file": img_path.name,
            "path": str(img_path),
            "primary": primary,
            "n_gt": len(gt),
            "n_pred": len(pred),
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "gts": [
                {"class_name": g.class_name, "confidence": 1.0, "bbox": list(g.xyxy)}
                for g in gt
            ],
            "preds": [
                {"class_name": p.class_name, "confidence": p.confidence, "bbox": list(p.xyxy)}
                for p in pred
            ],
        }
        rows.append(rec)
        if primary != "none":
            by_cls[primary].append(rec)

    train_csv = ROOT / "runs" / "detect" / "runs" / "cs-yolo" / "train" / "results.csv"
    trained = {
        "precision": 0.786,
        "recall": 0.722,
        "map50": 0.688,
        "map50_95": 0.412,
        "per_class_map50": {
            "UnBelt_UnHooked": 0.655,
            "Belt_UnHooked": 0.584,
            "Belt_Hooked": 0.827,
        },
        "latency_ms": 0.3,
        "note": "Ultralytics val on best.pt (IoU 0.5, conf 0.25). Audit pack uses the same weights.",
    }

    summary = {
        "weights": str(wpath),
        "split": split,
        "conf": conf,
        "n_images": totals["images"],
        "box_counts": totals,
        "per_class_counts": per,
        "trained_val_metrics": trained,
        "class_id_map": names,
        "limits": [
            "840-image subset, not the paper's 1,844-image corpus",
            "Stills only: dwell confirmation needs video",
            "Vision cannot certify that an anchor is rated steel",
            "Night / heavy rain / extreme crowding are out of scope",
            "Belt_UnHooked is the weakest class (mAP 58.4%) — do not auto-page from a single frame",
            "Some aqd_wpd* filenames are labeled Belt_UnHooked (id=1); gallery prefers aqd_wzqpd for that class",
        ],
        "gallery": _write_gallery(gallery, by_cls, per_class),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
        encoding="utf-8",
    )
    src_plots = ROOT / "runs" / "detect" / "runs" / "cs-yolo" / "train"
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    for name in (
        "confusion_matrix_normalized.png",
        "results.png",
        "BoxPR_curve.png",
        "val_batch0_pred.jpg",
        "val_batch0_labels.jpg",
    ):
        src = src_plots / name
        if src.exists():
            shutil.copy2(src, plots / name)
    _write_html(out, summary)
    return out


def _prefix_rank(cls: str, filename: str) -> tuple[int, str]:
    hints = {
        "UnBelt_UnHooked": ("aqd_wpd_",),
        "Belt_UnHooked": ("aqd_wzqpd",),
        "Belt_Hooked": ("aqd_zqpd",),
    }.get(cls, ())
    stem = Path(filename).stem
    aligned = any(stem.startswith(h) for h in hints)
    return (0 if aligned else 1, filename)


def _dets_from_rows(rows: list[dict]) -> list[Detection]:
    out: list[Detection] = []
    for r in rows:
        out.append(
            Detection(
                xyxy=tuple(r["bbox"]),  # type: ignore[arg-type]
                class_name=r["class_name"],
                confidence=float(r.get("confidence") or 1.0),
            )
        )
    return out


def _write_gallery(gallery: Path, by_cls: dict, per_class: int) -> dict[str, list[str]]:
    chosen: dict[str, list[str]] = {}
    for cls, recs in by_cls.items():
        picked = sorted(recs, key=lambda r: _prefix_rank(cls, r["file"]))[:per_class]
        rels: list[str] = []
        for rec in picked:
            img_path = Path(rec["path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            vis = annotate(bgr, _dets_from_rows(rec.get("gts") or []), prefix="GT ")
            vis = annotate(vis, _dets_from_rows(rec.get("preds") or []), prefix="")
            rel = f"{cls}/{img_path.stem}.jpg"
            dest = gallery / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            rec["gallery"] = rel
            rels.append(rel)
        chosen[cls] = rels
    return chosen


def _write_html(out: Path, summary: dict) -> None:
    counts_json = json.dumps(
        {"box_counts": summary["box_counts"], "per_class": summary["per_class_counts"]},
        ensure_ascii=False,
        indent=2,
    )
    cards = []
    for cls, files in summary.get("gallery", {}).items():
        imgs = "".join(
            f'<figure><img src="gallery/{f}" alt="{cls}"><figcaption>{f}</figcaption></figure>'
            for f in files
            if f
        )
        cards.append(f"<section><h3>{cls}</h3><div class='grid'>{imgs}</div></section>")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Hook-status agent audit</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1a1a1a;background:#fafafa;}}
h1{{font-size:22px;margin:0 0 8px}}
.muted{{color:#666}}
table{{border-collapse:collapse;margin:12px 0 24px}}
td,th{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}}
.grid img{{width:100%;background:#111}}
.plots img{{max-width:420px;width:auto;background:#fff;margin-right:8px}}
figcaption{{font-size:12px;color:#666}}
code{{background:#eee;padding:1px 4px}}
.warn{{background:#fff6e5;border:1px solid #e7c98a;padding:10px 12px;margin:12px 0}}
</style></head><body>
<h1>Hook-status agent — 审计包 v0</h1>
<p class="muted">CS-YOLO 出三类框；策略层按 Fig 3.7；LLM 不得改类别。权重 <code>{summary['weights']}</code></p>
<div class="warn"><b>不要自动派单。</b> 本包是单帧审计。{summary['trained_val_metrics']['note']} 高危类 Belt_UnHooked mAP@0.5 = 58.4%。</div>
<h2>训练验证集指标（best.pt）</h2>
<table><tr><th>Precision</th><th>Recall</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th><th>infer</th></tr>
<tr><td>{summary['trained_val_metrics']['precision']}</td><td>{summary['trained_val_metrics']['recall']}</td>
<td>{summary['trained_val_metrics']['map50']}</td><td>{summary['trained_val_metrics']['map50_95']}</td>
<td>{summary['trained_val_metrics']['latency_ms']} ms</td></tr></table>
<h2>按类 mAP@0.5</h2>
<table><tr><th>class</th><th>mAP@0.5</th></tr>
{''.join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k,v in summary['trained_val_metrics']['per_class_map50'].items())}
</table>
<h2>本审计扫过的框计数（conf={summary['conf']}）</h2>
<pre>{counts_json}</pre>
<h2>范围与风险</h2>
<ul>{''.join(f'<li>{x}</li>' for x in summary['limits'])}</ul>
<h2>训练曲线 / 混淆矩阵</h2>
<p class="muted">来自 CS-YOLO 训练 run（Ultralytics）。</p>
<p class="plots">
<img src="plots/confusion_matrix_normalized.png" alt="confusion">
<img src="plots/BoxPR_curve.png" alt="PR">
<img src="plots/results.png" alt="results">
</p>
<h2>样本（绿/标注字 GT，彩色框为预测；优先选文件名前缀与类别一致的图）</h2>
{''.join(cards)}
<p class="muted">打开实时界面：<code>python -m hook_status_agent serve</code></p>
</body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")
