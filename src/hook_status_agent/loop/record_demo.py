"""Exercise the live agent and encode a walkthrough MP4 (no display required)."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from hook_status_agent.defaults import ROOT

W, H = 1280, 720
FPS = 30
BASE = "http://127.0.0.1:7860"
DEMO = ROOT / "demo"
FRAMES = DEMO / "frames"
SAMPLES_OUT = DEMO / "samples"
VIDEO = DEMO / "hookguard_walkthrough.mp4"

BG = (12, 17, 23)
INK = (246, 238, 232)
MUTED = (168, 152, 139)
SAFE = (140, 214, 61)
ALERT = (92, 92, 255)
ACC = (253, 139, 61)
PANEL = (37, 28, 21)


def record_demo(*, base: str = BASE) -> dict:
    FRAMES.mkdir(parents=True, exist_ok=True)
    SAMPLES_OUT.mkdir(parents=True, exist_ok=True)
    shots: list[tuple[Path, float]] = []
    log: dict = {"steps": []}

    def add_card(name: str, lines: list[str], seconds: float, accent=ACC) -> None:
        img = _card(lines, accent=accent)
        path = FRAMES / f"{len(shots):03d}_{name}.jpg"
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shots.append((path, seconds))

    t0 = time.time()
    health = _get(f"{base}/api/health")
    log["health"] = {k: health.get(k) for k in ("ok", "ready", "vlm_backend", "shadow_mode", "review_pending")}
    add_card(
        "title",
        [
            "HookGuard",
            "CS-YOLO hook-status agent  +  Qwen3-VL briefing",
            "live test  ·  three classes  ·  no auto-dispatch (shadow mode)",
        ],
        3.0,
    )
    add_card(
        "health",
        [
            "1. Health",
            f"detector ready = {health.get('ready')}    VLM = {health.get('vlm_backend')}",
            f"shadow_mode = {health.get('shadow_mode')}    review_pending = {health.get('review_pending')}",
        ],
        3.2,
        accent=SAFE if health.get("ready") else ALERT,
    )

    pytest_ok = _run_pytest()
    log["pytest"] = pytest_ok
    add_card(
        "pytest",
        [
            "2. Unit tests",
            pytest_ok["summary"],
            "policy / VLM gate / review queue / class remap",
        ],
        2.8,
        accent=SAFE if pytest_ok["ok"] else ALERT,
    )

    demo_txt = _run_cli(["demo"])
    notified = "notify_supervisor" in demo_txt
    log["cli_demo_notified"] = notified
    add_card(
        "cli-demo",
        [
            "3. CLI demo  (Belt_UnHooked dwell)",
            "mock worker in facade height zone, 40 frames @ 15 fps",
            f"notify_supervisor after confirm: {notified}  (shadow off in this demo)",
        ],
        3.2,
        accent=ALERT if notified else MUTED,
    )

    agent_txt = _run_cli(["agent", "安全带穿了但没挂在锚点上"])
    log["cli_agent"] = agent_txt.strip().splitlines()[-1][:180] if agent_txt.strip() else ""
    add_card(
        "cli-agent",
        [
            "4. Copilot routing",
            'query: "wearing a belt but not clipped to an anchor"',
            (log["cli_agent"] or "no reply")[:110],
        ],
        3.2,
    )

    for sid, title, expect in (
        ("unbelt", "5. Sample  UnBelt_UnHooked  (not wearing)", "ALERT"),
        ("unhooked", "6. Sample  Belt_UnHooked  (worn, not latched)", "ALERT"),
        ("hooked", "7. Sample  Belt_Hooked  (latched)", "SAFE"),
    ):
        body = _post_json(f"{base}/api/detect_sample?id={sid}", {})
        status = ((body.get("report") or {}).get("status")) or "?"
        vis = _decode_jpeg(body.get("image_jpeg") or "")
        _copy_sample(sid)
        n = len(body.get("events") or [])
        vlm = body.get("vlm") or {}
        backend = (vlm.get("provenance") or {}).get("backend") or vlm.get("backend") or ""
        log["steps"].append(
            {
                "sample": sid,
                "status": status,
                "n_events": n,
                "classes": [e.get("class_name") for e in body.get("events") or []],
                "vlm_backend": backend,
                "ok_status": status == expect,
            }
        )
        frame = _stage(
            vis,
            [
                title,
                f"HTTP POST /api/detect_sample?id={sid}",
                f"status {status}   boxes {n}   VLM {backend or '—'}",
            ],
            badge=status,
        )
        path = FRAMES / f"{len(shots):03d}_{sid}.jpg"
        cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shots.append((path, 5.0 if sid == "unhooked" else 4.2))

    chat = _post_json(f"{base}/api/chat", {"message": "下一步应该怎么提醒"})
    reply = (chat.get("reply") or "")[:220]
    log["inspector"] = reply
    add_card(
        "inspector",
        [
            "8. Inspector  (does not re-detect)",
            'ask: "what should we tell the supervisor next?"',
            reply.replace("\n", "  ")[:140] or "no briefing yet",
        ],
        4.0,
        accent=ACC,
    )

    watch = _post_json(f"{base}/api/watch", {})
    log["watch"] = {
        "n_frames": watch.get("n_frames"),
        "status": (watch.get("report") or {}).get("status"),
        "notified": watch.get("notified"),
        "n_events": len(watch.get("events") or []),
    }
    vis = _decode_jpeg(watch.get("image_jpeg") or "")
    frame = _stage(
        vis,
        [
            "9. Video dwell  /api/watch  (unhooked_dwell.mp4)",
            f"frames={watch.get('n_frames')}  status={(watch.get('report') or {}).get('status')}  "
            f"notified={watch.get('notified')} (shadow strips paging)",
        ],
        badge=(watch.get("report") or {}).get("status") or "VIDEO",
    )
    path = FRAMES / f"{len(shots):03d}_watch.jpg"
    cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    shots.append((path, 4.5))

    failed = [s for s in log["steps"] if not s.get("ok_status")]
    add_card(
        "close",
        [
            "10. Result",
            f"pytest {'PASS' if pytest_ok['ok'] else 'FAIL'}   "
            f"samples {sum(1 for s in log['steps'] if s.get('ok_status'))}/3   "
            f"watch {(watch.get('report') or {}).get('status')}",
            "CS-YOLO owns class/conf/boxes. Qwen3-VL only writes the briefing.",
        ],
        4.0,
        accent=SAFE if pytest_ok["ok"] and not failed else ALERT,
    )

    VIDEO.parent.mkdir(parents=True, exist_ok=True)
    _encode(shots, VIDEO)
    log["video"] = str(VIDEO)
    log["elapsed_s"] = round(time.time() - t0, 1)
    log["failed_samples"] = failed
    (DEMO / "test_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return log


def _run_pytest() -> dict:
    r = subprocess.run(
        ["python", "-m", "pytest", "-q", "--tb=no"],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": "src", "HOOK_AGENT_VLM": "0"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    tail = (r.stdout or r.stderr or "").strip().splitlines()
    summary = tail[-1] if tail else f"exit {r.returncode}"
    return {"ok": r.returncode == 0, "summary": summary, "returncode": r.returncode}


def _run_cli(argv: list[str]) -> str:
    r = subprocess.run(
        ["python", "-m", "hook_status_agent", *argv],
        cwd=str(ROOT),
        env={**os.environ, "PYTHONPATH": "src", "HOOK_AGENT_VLM": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return (r.stdout or "") + (r.stderr or "")


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _decode_jpeg(data_url: str) -> np.ndarray | None:
    import base64

    if not data_url or "base64," not in data_url:
        return None
    raw = base64.b64decode(data_url.split("base64,", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _copy_sample(sid: str) -> None:
    src = ROOT / "data" / "raw" / "dataset" / "val" / "images"
    names = {
        "unbelt": "aqd_wpd_0003.jpg",
        "unhooked": "aqd_wzqpd_000108.jpg",
        "hooked": "aqd_zqpd_00010.jpg",
    }
    p = src / names[sid]
    dest = SAMPLES_OUT / f"{sid}.jpg"
    if p.is_file() and not dest.is_file():
        dest.write_bytes(p.read_bytes())


def _card(lines: list[str], accent=ACC) -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(img, (0, 0), (18, H), accent, -1)
    _put(img, "HookGuard  live test", (48, 64), 0.72, MUTED, 1)
    y = 220
    if lines:
        _put(img, lines[0], (48, y), 1.35, INK, 2)
        y += 70
    for line in lines[1:]:
        _put(img, line, (48, y), 0.78, MUTED, 1)
        y += 48
    return img


def _stage(vis: np.ndarray | None, captions: list[str], badge: str = "") -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(img, (0, 0), (W, 88), PANEL, -1)
    _put(img, captions[0] if captions else "", (24, 38), 0.78, INK, 2)
    if len(captions) > 1:
        _put(img, captions[1], (24, 70), 0.55, MUTED, 1)
    if len(captions) > 2:
        _put(img, captions[2], (24, H - 28), 0.55, MUTED, 1)
    color = {"ALERT": ALERT, "SAFE": SAFE, "NO_DETECT": (41, 180, 240)}.get(badge, ACC)
    if badge:
        cv2.rectangle(img, (W - 220, 18), (W - 24, 70), color, -1)
        _put(img, badge, (W - 200, 54), 0.85, (255, 255, 255), 2)
    if vis is not None:
        box_h, box_w = H - 140, W - 48
        vis = _fit(vis, box_w, box_h)
        y0 = 100 + (box_h - vis.shape[0]) // 2
        x0 = 24 + (box_w - vis.shape[1]) // 2
        img[y0 : y0 + vis.shape[0], x0 : x0 + vis.shape[1]] = vis
    return img


def _fit(bgr: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)


def _put(img, text, org, scale, color, thick) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _encode(shots: list[tuple[Path, float]], dest: Path) -> None:
    wr = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not wr.isOpened():
        raise RuntimeError(f"cannot write {dest}")
    for path, seconds in shots:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H))
        n = max(1, int(round(seconds * FPS)))
        for _ in range(n):
            wr.write(frame)
    wr.release()
    # Re-encode H.264 when ffmpeg exists so GitHub / browsers can play it.
    h264 = dest.with_suffix(".h264.mp4")
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(dest), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "23", "-movflags", "+faststart", str(h264),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0 and h264.is_file() and h264.stat().st_size > 10_000:
        dest.write_bytes(h264.read_bytes())
        h264.unlink(missing_ok=True)
