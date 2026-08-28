"""Session history — PPE-Guard style audit trail. Does not change class labels."""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from hook_status_agent.defaults import ROOT

_LOCK = threading.Lock()


def _log_path() -> Path:
    p = ROOT / "data" / "sets" / "audit_sessions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _thumb_dir() -> Path:
    d = ROOT / "runs" / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def append_session(
    *,
    report: dict,
    events: list[dict],
    vis: np.ndarray | None,
    extra: dict | None = None,
) -> dict:
    extra = extra or {}
    sid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    thumb = None
    if vis is not None:
        dest = _thumb_dir() / f"{sid}.jpg"
        cv2.imwrite(str(dest), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        thumb = f"/api/session_image?id={sid}"
    kpis = report.get("kpis") or {}
    row = {
        "id": sid,
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": kpis.get("status") or report.get("status"),
        "title": report.get("title"),
        "workers": kpis.get("workers", 0),
        "violations": kpis.get("violations", 0),
        "compliant": kpis.get("compliant", 0),
        "compliance_rate": kpis.get("compliance_rate", 0),
        "still": report.get("still", True),
        "dispatch": report.get("dispatch", False),
        "sample": extra.get("sample"),
        "mode": extra.get("mode") or "still",
        "thumb": thumb,
        "classes": [e.get("class_name") for e in events],
    }
    line = json.dumps(row, ensure_ascii=False)
    with _LOCK:
        with _log_path().open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return row


def list_sessions(limit: int = 40, status: str | None = None) -> list[dict]:
    path = _log_path()
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if status and status not in {"all", ""}:
        want = status.upper()
        rows = [r for r in rows if (r.get("status") or "").upper() == want]
    return rows[-limit:][::-1]


import re

def session_thumb(sid: str) -> Path | None:
    if not sid or not re.fullmatch(r"[\w\-]+", sid):
        return None
    p = _thumb_dir() / f"{sid}.jpg"
    return p if p.is_file() else None


def summarize_sessions(limit: int = 40) -> str:
    rows = list_sessions(limit=limit)
    if not rows:
        return "审计历史为空。先上传静图跑一次检测。"
    alert = sum(1 for r in rows if r.get("status") == "ALERT")
    safe = sum(1 for r in rows if r.get("status") == "SAFE")
    none = sum(1 for r in rows if r.get("status") == "NO_DETECT")
    lines = [
        f"最近 {len(rows)} 次静图审计：ALERT={alert} SAFE={safe} NO_DETECT={none}。",
        "类别仍以当时 CS-YOLO 结果为准，助手不能改写。",
    ]
    for r in rows[:8]:
        lines.append(
            f"  {r.get('ts','')} {r.get('status')} workers={r.get('workers')} "
            f"violations={r.get('violations')} rate={r.get('compliance_rate')}%"
        )
    return "\n".join(lines)
