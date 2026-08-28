"""Local audit UI: stills, val samples, and still-replay dwell."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from hook_status_agent.agent.copilot import HookStatusAgent
from hook_status_agent.agent.pipeline import make_pipeline
from hook_status_agent.defaults import ROOT, default_weights
from hook_status_agent.loop.video import run_still_dwell
from hook_status_agent.perception.draw import annotate
from hook_status_agent.runtime.events import Detection, FrameMeta, HookEvent
from hook_status_agent.web.report import build_report

STATIC = Path(__file__).resolve().parent / "static"
MIME = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}

VAL_IMAGES = ROOT / "data" / "raw" / "dataset" / "val" / "images"
DEMO_SAMPLES = ROOT / "demo" / "samples"
SAMPLES = {
    "unbelt": VAL_IMAGES / "aqd_wpd_0003.jpg",
    "unhooked": VAL_IMAGES / "aqd_wzqpd_000108.jpg",
    "hooked": VAL_IMAGES / "aqd_zqpd_00010.jpg",
}
SAMPLE_FALLBACK = {
    "unbelt": DEMO_SAMPLES / "unbelt.jpg",
    "unhooked": DEMO_SAMPLES / "unhooked.jpg",
    "hooked": DEMO_SAMPLES / "hooked.jpg",
}


def _b64_jpeg(bgr: np.ndarray) -> str:
    import base64

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _gated_brief(agent: HookStatusAgent, img: np.ndarray, events: list[HookEvent], extra: dict) -> dict:
    from hook_status_agent.vlm.evidence import build_evidence
    from hook_status_agent.vlm.gate import should_run_vlm
    from hook_status_agent.vlm.reporter import freeze_report, json_fallback_text, load_vlm_cfg

    h, w = img.shape[:2]
    flagged_only = bool((load_vlm_cfg() or {}).get("flagged_only", True))
    still_replay = extra.get("mode") == "still_dwell"
    if still_replay:
        run, reason = False, "still_dwell_skip_gpu"
    else:
        run, reason = should_run_vlm(events, flagged_only=flagged_only)
    if run:
        vlm = agent.brief_events(events, img, width=w, height=h)
    else:
        evidence = build_evidence(events, width=w, height=h)
        vlm = freeze_report(
            evidence,
            briefing=json_fallback_text(evidence),
            backend="json_fallback",
            model_id=reason,
            latency_s=0.0,
        )
        agent.last_briefing = vlm
    prov = vlm.setdefault("provenance", {})
    prov["gate"] = reason
    return vlm


def _enqueue_live(img: np.ndarray, events: list[HookEvent], extra: dict) -> None:
    from hook_status_agent.loop.review import ReviewQueue

    q = ReviewQueue()
    sample = extra.get("sample") or extra.get("mode") or "upload"
    if not events:
        q.add_case(
            kind="no_detect",
            image=str(sample),
            gt_class=None,
            pred_class=None,
            bbox=[0, 0, 0, 0],
            confidence=0.0,
            note="CS-YOLO returned no boxes",
            thumb_bgr=img,
        )
        return
    for e in events:
        if float(e.confidence) < 0.40 or e.class_name != "Belt_Hooked":
            q.add_case(
                kind="live_flagged",
                image=str(sample),
                gt_class=None,
                pred_class=e.class_name,
                bbox=list(e.bbox),
                confidence=float(e.confidence),
                note=e.reason,
                thumb_bgr=_crop(img, e.bbox),
            )


def _crop(bgr: np.ndarray, xyxy, pad: int = 12):
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return bgr
    return bgr[y1:y2, x1:x2]


def _payload(agent: HookStatusAgent, img: np.ndarray, events: list[HookEvent], extra: dict | None = None) -> bytes:
    vis = annotate(
        img,
        [
            Detection(xyxy=e.bbox, class_name=e.class_name, confidence=e.confidence)  # type: ignore[arg-type]
            for e in events
        ],
    )
    notified = any("notify_supervisor" in e.actions for e in agent.pipeline.log)
    extra = extra or {}
    h, w = img.shape[:2]
    vlm = _gated_brief(agent, img, events, extra)
    if extra.get("mode") != "still_dwell":
        try:
            _enqueue_live(img, events, extra)
        except Exception:
            pass
    report = build_report(events, notified=notified, extra=extra)
    from hook_status_agent.web.history import append_session

    session = append_session(
        report=report,
        events=[e.model_dump() for e in events],
        vis=vis,
        extra=extra,
    )
    summary = (
        f"{len(events)} tracks. "
        + "; ".join(e.summary() for e in events)
        if events
        else "no boxes — cannot certify attachment"
    )
    if extra.get("n_frames"):
        summary = f"{extra['n_frames']} frames. notified={notified}. " + summary
    body = {
        "events": [e.model_dump() for e in events],
        "image_jpeg": _b64_jpeg(vis),
        "summary": summary,
        "explanation": (vlm or {}).get("briefing") or agent.tools.explain_current(),
        "vlm": vlm,
        "notified": notified,
        "report": report,
        "session": session,
    }
    body.update(extra)
    return json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")


def _load_sample(sid: str) -> np.ndarray | None:
    for path in (SAMPLES.get(sid), SAMPLE_FALLBACK.get(sid)):
        if path is not None and path.is_file():
            img = cv2.imread(str(path))
            if img is not None:
                return img
    return None


def _static_file(rel: str) -> Path | None:
    if not rel or rel.endswith("/"):
        rel = "index.html"
    target = (STATIC / rel).resolve()
    try:
        target.relative_to(STATIC.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def make_handler(agent: HookStatusAgent):
    audit_dir = ROOT / "runs" / "audit"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            print("[serve]", fmt % args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                page = STATIC / "index.html"
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
                return
            if path.startswith("/static/"):
                f = _static_file(path[len("/static/") :])
                if f is None:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, f.read_bytes(), MIME.get(f.suffix, "application/octet-stream"))
                return
            if path == "/api/samples":
                rows = {k: str(v.name) for k, v in SAMPLES.items() if v.is_file()}
                self._send(200, json.dumps(rows).encode(), "application/json")
                return
            if path.startswith("/audit/"):
                rel = path[len("/audit/") :] or "index.html"
                target = (audit_dir / rel).resolve()
                try:
                    target.relative_to(audit_dir.resolve())
                except ValueError:
                    self._send(403, b"forbidden", "text/plain")
                    return
                if not target.is_file():
                    self._send(404, b"no audit pack; run: python -m hook_status_agent audit", "text/plain")
                    return
                ctype = "text/html; charset=utf-8"
                if target.suffix == ".json":
                    ctype = "application/json"
                elif target.suffix in {".jpg", ".jpeg"}:
                    ctype = "image/jpeg"
                elif target.suffix == ".png":
                    ctype = "image/png"
                self._send(200, target.read_bytes(), ctype)
                return
            if path == "/api/history":
                from hook_status_agent.web.history import list_sessions

                st = (parse_qs(urlparse(self.path).query).get("status") or ["all"])[0]
                rows = list_sessions(limit=50, status=st)
                self._send(200, json.dumps(rows, ensure_ascii=False).encode(), "application/json")
                return
            if path == "/api/session_image":
                from hook_status_agent.web.history import session_thumb

                sid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                img_path = session_thumb(sid)
                if img_path is None:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, img_path.read_bytes(), "image/jpeg")
                return
            if path == "/api/health":
                from hook_status_agent.loop.review import ReviewQueue
                from hook_status_agent.policy.rules import load_yaml
                from hook_status_agent.defaults import default_policy_path
                from hook_status_agent.vlm.reporter import get_reporter

                w = default_weights()
                vlm = get_reporter()
                pol = load_yaml(default_policy_path())
                payload = json.dumps(
                    {
                        "ok": True,
                        "weights": str(w) if w else None,
                        "ready": agent.pipeline.detector.ready,
                        "detector": "CS-YOLO",
                        "base": "YOLOv11",
                        "vlm": vlm.model_id,
                        "vlm_backend": vlm.backend_name,
                        "vlm_ready": vlm.weights_ready or vlm.backend_name == "openai_compat",
                        "shadow_mode": bool(pol.get("shadow_mode")),
                        "review_pending": ReviewQueue().count("pending"),
                    }
                )
                self._send(200, payload.encode(), "application/json")
                return
            if path == "/api/review":
                from hook_status_agent.loop.review import ReviewQueue

                st = (parse_qs(urlparse(self.path).query).get("verdict") or ["pending"])[0]
                rows = ReviewQueue().list(limit=40, verdict=st)
                self._send(200, json.dumps(rows, ensure_ascii=False).encode(), "application/json")
                return
            if path == "/api/review_image":
                from hook_status_agent.loop.review import ReviewQueue

                cid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                img_path = ReviewQueue().thumb_path(cid)
                if img_path is None:
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, img_path.read_bytes(), "image/jpeg")
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            if path == "/api/chat":
                msg = json.loads(raw.decode("utf-8") or "{}").get("message") or ""
                reply = agent.handle(msg)
                self._send(200, json.dumps({"reply": reply}, ensure_ascii=False).encode(), "application/json")
                return
            if path == "/api/detect_sample":
                sid = (qs.get("id") or [""])[0]
                img = _load_sample(sid)
                if img is None:
                    self._send(400, json.dumps({"error": "unknown sample"}).encode(), "application/json")
                    return
                agent.pipeline.reset()
                h, w = img.shape[:2]
                events = agent.pipeline.process_image(
                    img, FrameMeta(camera_id="audit_upload", width=w, height=h)
                )
                self._send(200, _payload(agent, img, events, {"sample": sid}), "application/json")
                return
            if path == "/api/dwell":
                img, sid = _parse_dwell_body(self.headers.get("Content-Type", ""), raw)
                if img is None and sid:
                    img = _load_sample(sid)
                if img is None:
                    self._send(400, json.dumps({"error": "no image"}).encode(), "application/json")
                    return
                events = run_still_dwell(agent.pipeline, img, frames=40, fps=15.0)
                extra = {"n_frames": 40, "mode": "still_dwell", "sample": sid}
                self._send(200, _payload(agent, img, events, extra), "application/json")
                return
            if path == "/api/detect":
                img = _parse_multipart_image(self.headers.get("Content-Type", ""), raw)
                if img is None:
                    self._send(400, json.dumps({"error": "no image"}).encode(), "application/json")
                    return
                agent.pipeline.reset()
                h, w = img.shape[:2]
                events = agent.pipeline.process_image(
                    img, FrameMeta(camera_id="audit_upload", width=w, height=h)
                )
                self._send(200, _payload(agent, img, events), "application/json")
                return
            if path == "/api/watch":
                vpath = _parse_multipart_file(self.headers.get("Content-Type", ""), raw)
                if vpath is None:
                    clip = ROOT / "data" / "raw" / "clips" / "unhooked_dwell.mp4"
                    if clip.is_file():
                        vpath = str(clip)
                    else:
                        self._send(400, json.dumps({"error": "no video"}).encode(), "application/json")
                        return
                from hook_status_agent.loop.video import run_video_file

                events, last, meta = run_video_file(agent.pipeline, vpath, camera_id="uav_default")
                if last is None:
                    self._send(400, json.dumps({"error": "empty video"}).encode(), "application/json")
                    return
                extra = {"n_frames": meta.get("n_read"), "mode": "video", **meta}
                self._send(200, _payload(agent, last, events, extra), "application/json")
                return
            if path == "/api/review_verdict":
                from hook_status_agent.loop.review import ReviewQueue

                body = json.loads(raw.decode("utf-8") or "{}")
                try:
                    row = ReviewQueue().set_verdict(
                        str(body.get("id") or ""),
                        str(body.get("verdict") or ""),
                        relabel_to=body.get("relabel_to") or None,
                        note=str(body.get("note") or ""),
                    )
                except (KeyError, ValueError) as exc:
                    self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                    return
                self._send(200, json.dumps(row, ensure_ascii=False).encode(), "application/json")
                return
            self._send(404, b"not found", "text/plain")

    return Handler


def _parse_dwell_body(content_type: str, raw: bytes) -> tuple[np.ndarray | None, str | None]:
    sid = None
    img = None
    if "multipart/form-data" not in content_type:
        if raw:
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img, sid
    bound = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            bound = part.split("=", 1)[1].strip('"').encode()
    if not bound:
        return None, None
    for ch in raw.split(b"--" + bound):
        header, _, blob = ch.partition(b"\r\n\r\n")
        disp = header.decode("utf-8", "replace")
        if blob.endswith(b"\r\n"):
            blob = blob[:-2]
        if 'name="sample"' in disp:
            sid = blob.decode("utf-8", "replace").strip()
        elif 'name="image"' in disp or b"filename=" in header:
            arr = np.frombuffer(blob, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img, sid


def _parse_multipart_image(content_type: str, raw: bytes):
    if "multipart/form-data" not in content_type:
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    bound = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            bound = part.split("=", 1)[1].strip('"').encode()
    if not bound:
        return None
    chunks = raw.split(b"--" + bound)
    for ch in chunks:
        if b"Content-Type: image" in ch or b"filename=" in ch:
            idx = ch.find(b"\r\n\r\n")
            if idx < 0:
                continue
            blob = ch[idx + 4 :]
            if blob.endswith(b"\r\n"):
                blob = blob[:-2]
            arr = np.frombuffer(blob, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return None


def _parse_multipart_file(content_type: str, raw: bytes) -> str | None:
    import tempfile

    if "multipart/form-data" not in content_type:
        return None
    bound = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            bound = part.split("=", 1)[1].strip('"').encode()
    if not bound:
        return None
    for ch in raw.split(b"--" + bound):
        if b"filename=" not in ch:
            continue
        idx = ch.find(b"\r\n\r\n")
        if idx < 0:
            continue
        blob = ch[idx + 4 :]
        if blob.endswith(b"\r\n"):
            blob = blob[:-2]
        if len(blob) < 32:
            continue
        suf = ".mp4"
        header = ch[:idx].decode("utf-8", "replace").lower()
        if ".webm" in header:
            suf = ".webm"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suf)
        tmp.write(blob)
        tmp.close()
        return tmp.name
    return None


def run_server(host: str = "0.0.0.0", port: int = 7860) -> None:
    import threading

    w = default_weights()
    if w is None:
        raise FileNotFoundError("weights/cs-yolo-best.pt missing")
    agent = HookStatusAgent(pipeline=make_pipeline(w))

    def _warm() -> None:
        from hook_status_agent.vlm.reporter import get_reporter

        status = get_reporter().warmup()
        print(f"[serve] Qwen3-VL warmup → {status}", flush=True)

    threading.Thread(target=_warm, daemon=True, name="qwen3-vl-warmup").start()
    httpd = ThreadingHTTPServer((host, port), make_handler(agent))
    print(f"hook-status-agent serve  http://127.0.0.1:{port}  weights={w}", flush=True)
    httpd.serve_forever()
