"""Register C3k2MS / SWC / CBAM into Ultralytics parse_model."""

from __future__ import annotations

import inspect

from hook_status_agent.perception.modules import CBAM, C3k2MS, SWC

_REGISTERED = False


def register_cs_yolo_modules() -> None:
    """Patch ultralytics so configs/cs_yolo.yaml can name C3k2MS, SWC, CBAM."""
    global _REGISTERED
    if _REGISTERED:
        return

    import ultralytics.nn.modules as nn_modules
    import ultralytics.nn.tasks as tasks
    from ultralytics.nn.modules import block

    for name, cls in (("C3k2MS", C3k2MS), ("SWC", SWC), ("CBAM", CBAM)):
        setattr(block, name, cls)
        setattr(tasks, name, cls)
        setattr(nn_modules, name, cls)

    orig = tasks.parse_model
    if getattr(orig, "_cs_yolo_patched", False):
        _REGISTERED = True
        return

    src = inspect.getsource(orig)
    src = src.replace("            C3k2,\n", "            C3k2,\n            C3k2MS,\n")
    needle = "        else:\n            c2 = ch[f]"
    insert = (
        "        elif m in frozenset({SWC, CBAM}):\n"
        "            args = [ch[f], *args]\n"
        "            c2 = ch[f]\n"
        "        else:\n"
        "            c2 = ch[f]"
    )
    if needle not in src:
        raise RuntimeError("ultralytics parse_model layout changed; cannot patch SWC/CBAM")
    src = src.replace(needle, insert, 1)
    exec(compile(src, orig.__code__.co_filename, "exec"), tasks.__dict__)  # noqa: S102
    tasks.parse_model._cs_yolo_patched = True  # type: ignore[attr-defined]
    _REGISTERED = True
