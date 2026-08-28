"""CLI: demo, detect, watch, agent, qc, train, review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hook-status-agent",
        description="Safety-belt hook-status agent (CS-YOLO + policy).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="Mock Belt_UnHooked worker through dwell + policy")

    p_det = sub.add_parser("detect", help="Run CS-YOLO on an image")
    p_det.add_argument("image")
    p_det.add_argument("--weights", default="")
    p_det.add_argument("--camera-id", default="unknown")
    p_det.add_argument("--conf", type=float, default=0.25)
    p_det.add_argument("--no-vlm", action="store_true", help="Skip Qwen3-VL briefing")

    p_watch = sub.add_parser("watch", help="Video or camera index through the full pipeline")
    p_watch.add_argument("source")
    p_watch.add_argument("--weights", default="")
    p_watch.add_argument("--camera-id", default="uav_default")
    p_watch.add_argument("--conf", type=float, default=0.25)
    p_watch.add_argument("--max-frames", type=int, default=0)

    p_agent = sub.add_parser("agent", help="Operator copilot (keyword routing over CS-YOLO events)")
    p_agent.add_argument("message", nargs="+")
    p_agent.add_argument("--weights", default="")
    p_agent.add_argument("--conf", type=float, default=0.25)

    p_qc = sub.add_parser("qc", help="pHash / resolution / blur filter")
    p_qc.add_argument("folder")
    p_qc.add_argument("--json", action="store_true")

    p_train = sub.add_parser("train", help="Train CS-YOLO with paper hyperparameters")
    p_train.add_argument("--cfg", default=str(ROOT / "configs" / "train.yaml"))

    p_rev = sub.add_parser("review", help="Hard-case queue")
    p_rev.add_argument("action", choices=["list", "set", "export", "mine"])
    p_rev.add_argument("--id", default="")
    p_rev.add_argument("--verdict", default="pending")
    p_rev.add_argument("--relabel-to", default="")
    p_rev.add_argument("--note", default="")

    p_mine = sub.add_parser("mine", help="Mine val FN/FP into review queue")
    p_mine.add_argument("--conf", type=float, default=0.25)

    p_lab = sub.add_parser("audit-labels", help="Filename prefix vs YOLO class audit")

    p_os = sub.add_parser("oversample", help="Duplicate Belt_UnHooked train images")
    p_os.add_argument("--copies", type=int, default=1)

    p_clip = sub.add_parser("make-clip", help="Write a short unhooked dwell mp4 for video demo")

    p_vlm = sub.add_parser("vlm-val", help="End-to-end Qwen3-VL completeness pass")
    p_vlm.add_argument("--limit", type=int, default=8)

    p_web = sub.add_parser(
        "ingest-web",
        help="Fetch CC/HF construction photos, copy-paste UnHooked crops, optional pseudo-labels",
    )
    p_web.add_argument("--max-copypaste", type=int, default=400)
    p_web.add_argument("--pseudo-conf", type=float, default=0.70)

    p_boot = sub.add_parser("bootstrap", help="Label audit + mine + oversample + demo clip")

    p_audit = sub.add_parser("audit", help="Build val-set audit pack (HTML + JSON + gallery)")
    p_audit.add_argument("--out", default="")
    p_audit.add_argument("--weights", default="")
    p_audit.add_argument("--conf", type=float, default=0.25)

    p_rec = sub.add_parser("record-demo", help="Live-test the agent and write demo/hookguard_walkthrough.mp4")
    p_rec.add_argument("--base", default="http://127.0.0.1:7860")

    p_serve = sub.add_parser("serve", help="Local audit UI")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=7860)

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo()
    if args.cmd == "detect":
        return cmd_detect(args)
    if args.cmd == "watch":
        return cmd_watch(args)
    if args.cmd == "agent":
        return cmd_agent(args)
    if args.cmd == "qc":
        return cmd_qc(args)
    if args.cmd == "train":
        return cmd_train(args)
    if args.cmd == "review":
        return cmd_review(args)
    if args.cmd == "mine":
        return cmd_mine(args)
    if args.cmd == "audit-labels":
        return cmd_audit_labels()
    if args.cmd == "oversample":
        return cmd_oversample(args)
    if args.cmd == "make-clip":
        return cmd_make_clip()
    if args.cmd == "vlm-val":
        return cmd_vlm_val(args)
    if args.cmd == "ingest-web":
        return cmd_ingest_web(args)
    if args.cmd == "record-demo":
        return cmd_record_demo(args)
    if args.cmd == "bootstrap":
        return cmd_bootstrap()
    if args.cmd == "audit":
        return cmd_audit(args)
    if args.cmd == "serve":
        return cmd_serve(args)
    return 1


def cmd_demo() -> int:
    from hook_status_agent.agent.demo import run_unhooked_demo

    for line in run_unhooked_demo():
        print(line)
    return 0


def _pipeline(weights: str, conf: float):
    from hook_status_agent.agent.pipeline import make_pipeline

    return make_pipeline(weights=weights or None, conf=conf)


def cmd_detect(args: argparse.Namespace) -> int:
    from hook_status_agent.perception.detector import bgr_from_path
    from hook_status_agent.runtime.events import FrameMeta

    pipe = _pipeline(args.weights, args.conf)
    img = bgr_from_path(args.image)
    h, w = img.shape[:2]
    meta = FrameMeta(camera_id=args.camera_id, width=w, height=h)
    events = pipe.process_image(img, meta)
    print(json.dumps([e.model_dump() for e in events], ensure_ascii=False, indent=2))
    if getattr(args, "no_vlm", False):
        return 0
    from hook_status_agent.vlm.reporter import get_reporter

    vlm = get_reporter().brief(events, img, image_id=args.image, width=w, height=h)
    print(json.dumps(vlm, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    import cv2

    from hook_status_agent.loop.review import ReviewQueue
    from hook_status_agent.runtime.events import FrameMeta

    src: str | int
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"cannot open {args.source}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    pipe = _pipeline(args.weights, args.conf)
    queue = ReviewQueue()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        meta = FrameMeta(
            camera_id=args.camera_id,
            timestamp_s=idx / fps,
            frame_index=idx,
            width=w,
            height=h,
        )
        events = pipe.process_image(frame, meta)
        for e in events:
            if e.confirmed and e.risk in {"critical", "warn"}:
                print(e.summary())
                if "notify_supervisor" in e.actions:
                    print("  ALERT", pipe.explain(e))
                if "review_queue" in e.actions:
                    queue.add(e, note="auto")
        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break
    cap.release()
    print(f"processed {idx} frames, {len(pipe.log)} events")
    return 0


def cmd_agent(args: argparse.Namespace) -> int:
    from hook_status_agent.agent.copilot import HookStatusAgent

    pipe = _pipeline(args.weights, args.conf)
    agent = HookStatusAgent(pipeline=pipe)
    print(agent.handle(" ".join(args.message)))
    return 0


def cmd_qc(args: argparse.Namespace) -> int:
    from hook_status_agent.perception.qc import scan_dir

    rows = scan_dir(args.folder)
    kept = sum(1 for r in rows if r.keep)
    if args.json:
        print(json.dumps([r.__dict__ for r in rows], indent=2))
    else:
        for r in rows:
            flag = "KEEP" if r.keep else "DROP"
            extra = "; ".join(r.reasons) if r.reasons else "ok"
            print(f"{flag}\t{r.width}x{r.height}\tblur={r.blur_score:.4f}\t{extra}\t{r.path}")
        print(f"{kept}/{len(rows)} kept")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from hook_status_agent.perception.register import register_cs_yolo_modules

    register_cs_yolo_modules()
    from ultralytics import YOLO
    import yaml
    from ultralytics.cfg import DEFAULT_CFG_DICT

    cfg = yaml.safe_load(Path(args.cfg).read_text())
    model_spec = cfg.pop("model")
    cfg.pop("task", None)
    cfg.pop("mode", None)
    cfg = {k: v for k, v in cfg.items() if k in DEFAULT_CFG_DICT}
    model_path = str(ROOT / model_spec) if not Path(model_spec).is_absolute() else model_spec
    model = YOLO(model_path)
    model.train(**cfg)
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.review import ReviewQueue

    q = ReviewQueue()
    if args.action == "list":
        print(json.dumps(q.list(verdict=args.verdict or "pending"), ensure_ascii=False, indent=2))
        return 0
    if args.action == "mine":
        return cmd_mine(args)
    if args.action == "export":
        dest = q.export_yolo()
        print(dest)
        return 0
    if args.action == "set":
        row = q.set_verdict(args.id, args.verdict, relabel_to=args.relabel_to or None, note=args.note)
        print(json.dumps(row, ensure_ascii=False, indent=2))
        return 0
    return 1


def cmd_mine(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.mine import mine_val

    summary = mine_val(conf=getattr(args, "conf", 0.25))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_audit_labels() -> int:
    from hook_status_agent.loop.labels import write_audit

    path = write_audit()
    print(path)
    return 0


def cmd_oversample(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.oversample import oversample_unhooked

    print(json.dumps(oversample_unhooked(copies=args.copies), indent=2))
    return 0


def cmd_make_clip() -> int:
    from hook_status_agent.loop.clip import make_unhooked_clip

    print(make_unhooked_clip())
    return 0


def cmd_vlm_val(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.vlm_val import run_vlm_val

    summary = run_vlm_val(limit=args.limit)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print(f"wrote {ROOT / 'runs' / 'vlm_val' / 'summary.json'}")
    return 0


def cmd_ingest_web(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.web_ingest import ingest_web

    summary = ingest_web(
        max_copypaste=getattr(args, "max_copypaste", 400),
        pseudo_conf=getattr(args, "pseudo_conf", 0.70),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


def cmd_record_demo(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.record_demo import record_demo

    summary = record_demo(base=args.base)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    failed = summary.get("failed_samples") or []
    if not summary.get("pytest", {}).get("ok") or failed:
        return 2
    return 0


def cmd_bootstrap() -> int:
    cmd_audit_labels()
    from argparse import Namespace

    cmd_mine(Namespace(conf=0.25))
    cmd_oversample(Namespace(copies=1))
    cmd_make_clip()
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    from hook_status_agent.loop.audit import build_audit

    out = build_audit(
        args.out or None,
        weights=args.weights or None,
        conf=args.conf,
    )
    print(f"audit pack → {out / 'index.html'}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from hook_status_agent.web.server import run_server

    run_server(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
