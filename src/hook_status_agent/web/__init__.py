"""Web package. Import server lazily so unit tests can load report.py without serving."""

from __future__ import annotations

__all__ = ["run_server"]


def run_server(*args, **kwargs):
    from hook_status_agent.web.server import run_server as _run

    return _run(*args, **kwargs)
