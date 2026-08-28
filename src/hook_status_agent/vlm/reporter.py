"""Qwen3-VL briefing. Outside the camera loop. Cannot rewrite detector fields."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from hook_status_agent.defaults import ROOT, default_vlm_dir, default_weights, vlm_dir_complete
from hook_status_agent.runtime.events import HookEvent
from hook_status_agent.vlm.evidence import CLASS_ZH, build_evidence
from hook_status_agent.vlm.prompt import (
    PERMITTED_VERBS,
    SYSTEM_PROMPT,
    evidence_hash,
    prompt_hash,
    user_prompt,
)

_LOCK = threading.Lock()
_INFER = threading.Lock()
_SINGLETON: "Qwen3VLReporter | None" = None


def load_vlm_cfg(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "configs" / "vlm.yaml"
    if not p.is_file():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def get_reporter() -> "Qwen3VLReporter":
    global _SINGLETON
    with _LOCK:
        if _SINGLETON is None:
            _SINGLETON = Qwen3VLReporter()
        return _SINGLETON


class Qwen3VLReporter:
    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_vlm_cfg()
        self.model_id = os.environ.get("HOOK_AGENT_VLM_MODEL") or str(
            self.cfg.get("model_id") or "Qwen/Qwen3-VL-4B-Instruct"
        )
        self.local_dir = Path(
            os.environ.get("HOOK_AGENT_VLM_PATH")
            or self.cfg.get("local_dir")
            or (default_vlm_dir() or "")
        )
        self.imgsz = int(self.cfg.get("imgsz") or 640)
        self.max_new_tokens = int(self.cfg.get("max_new_tokens") or 384)
        self.review_below = float(self.cfg.get("review_below") or 0.40)
        self.high_conf = float(self.cfg.get("high_conf") or 0.70)
        self._model = None
        self._processor = None
        self._load_error: str | None = None

    @property
    def weights_ready(self) -> bool:
        return vlm_dir_complete(self.local_dir)

    @property
    def backend_name(self) -> str:
        if os.environ.get("HOOK_AGENT_VLM", "1") in {"0", "false", "no"}:
            return "json_fallback"
        if os.environ.get("HOOK_AGENT_VLM_API_KEY") and os.environ.get("HOOK_AGENT_VLM_BASE_URL"):
            return "openai_compat"
        if self.weights_ready:
            return "local_transformers"
        return "json_fallback"

    def warmup(self) -> str:
        if self.backend_name != "local_transformers":
            return self.backend_name
        self._ensure_local()
        return "local_transformers" if self._model is not None else f"json_fallback:{self._load_error}"

    def brief(
        self,
        events: list[HookEvent],
        image: Any | None = None,
        *,
        image_id: str = "",
        width: int = 0,
        height: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ckpt = default_weights()
        evidence = build_evidence(
            events,
            image_id=image_id,
            width=width,
            height=height,
            checkpoint=str(ckpt) if ckpt else "",
            operating_threshold=0.25,
            imgsz=self.imgsz,
            review_below=self.review_below,
            high_conf=self.high_conf,
        )
        backend = self.backend_name
        text = ""
        err = None
        if backend == "local_transformers":
            try:
                text = self._local(evidence, image)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                backend = "json_fallback"
                text = json_fallback_text(evidence)
        elif backend == "openai_compat":
            try:
                text = self._openai(evidence, image)
            except Exception as exc:  # noqa: BLE001
                err = str(exc)
                backend = "json_fallback"
                text = json_fallback_text(evidence)
        else:
            text = json_fallback_text(evidence)

        text, guarded = sanitize_briefing(text, evidence)
        if guarded:
            err = (err + "; " if err else "") + "briefing_guarded_against_empty_mismatch"

        elapsed = round(time.perf_counter() - t0, 3)
        return freeze_report(
            evidence,
            briefing=text,
            backend=backend,
            model_id=self.model_id,
            latency_s=elapsed,
            error=err,
        )

    def _ensure_local(self) -> None:
        with _INFER:
            if self._model is not None:
                return
            if not self.weights_ready:
                self._load_error = f"missing weights at {self.local_dir}"
                return
            try:
                import torch
                from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

                path = str(self.local_dir)
                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                self._processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
                self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                    path,
                    torch_dtype=dtype,
                    device_map=device,
                    trust_remote_code=True,
                )
                self._model.eval()
                self._load_error = None
            except Exception as exc:  # noqa: BLE001
                self._model = None
                self._processor = None
                self._load_error = str(exc)

    def _local(self, evidence: dict, image: Any | None) -> str:
        self._ensure_local()
        if self._model is None or self._processor is None:
            raise RuntimeError(self._load_error or "Qwen3-VL not loaded")
        import torch

        user = user_prompt(evidence)
        if image is None:
            user += "\n\n(No image attached. JSON-only fallback. Do not add visual observations.)"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": user}]},
            ]
        else:
            pil = _to_pil(image)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil},
                        {"type": "text", "text": user},
                    ],
                },
            ]
        try:
            from qwen_vl_utils import process_vision_info

            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except Exception:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with _INFER:
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out_ids)]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return (decoded or "").strip()

    def _openai(self, evidence: dict, image: Any | None) -> str:
        from openai import OpenAI

        key = os.environ["HOOK_AGENT_VLM_API_KEY"]
        base = os.environ.get("HOOK_AGENT_VLM_BASE_URL")
        client = OpenAI(api_key=key, base_url=base or None)
        user = user_prompt(evidence)
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        if image is not None:
            content.insert(0, {"type": "image_url", "image_url": {"url": _data_url(image)}})
        else:
            content[0]["text"] += "\n\n(No image attached. JSON-only fallback. Do not add visual observations.)"
        resp = client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            max_tokens=self.max_new_tokens,
            temperature=0,
        )
        return (resp.choices[0].message.content or "").strip()


def freeze_report(
    evidence: dict,
    *,
    briefing: str,
    backend: str,
    model_id: str,
    latency_s: float,
    error: str | None = None,
) -> dict[str, Any]:
    """Attach frozen detector fields. VLM text cannot replace them."""
    boxes = evidence.get("boxes") or []
    referred = [b["box_id"] for b in boxes if b.get("pending_review")]
    return {
        "conclusion": _first_line(briefing) if boxes else "没有挂钩状态证据。",
        "briefing": briefing,
        "boxes": boxes,
        "referred_box_ids": referred,
        "permitted_verbs": list(PERMITTED_VERBS),
        "class_source": "cs-yolo",
        "provenance": {
            "backend": backend,
            "model_id": model_id,
            "yolo_settings": evidence.get("yolo_settings"),
            "checkpoint": evidence.get("checkpoint"),
            "prompt_hash": prompt_hash(),
            "evidence_hash": evidence_hash(evidence),
            "latency_s": latency_s,
            "error": error,
        },
    }


def sanitize_briefing(text: str, evidence: dict) -> tuple[str, bool]:
    """If VLM contradicts box count, keep JSON and fall back to the bounded template."""
    boxes = evidence.get("boxes") or []
    raw = (text or "").strip()
    empty_talk = any(
        x in raw for x in ("没有挂钩状态证据", "无挂钩状态证据", "no hook-status evidence", "未返回任何框")
    )
    if boxes and empty_talk:
        return json_fallback_text(evidence), True
    if (not boxes) and raw and not empty_talk and any(
        x in raw for x in ("Belt_Hooked", "Belt_UnHooked", "UnBelt_UnHooked", "已挂钩", "未佩戴")
    ):
        return json_fallback_text(evidence), True
    return raw, False


def json_fallback_text(evidence: dict) -> str:
    """Bounded JSON-only briefing (§3.2.5). No invented visual detail."""
    boxes = evidence.get("boxes") or []
    if not boxes:
        return (
            "没有挂钩状态证据。CS-YOLO 未返回任何框，不能虚构现场。"
            "默认叙述为待复核，而不是“可能安全”。"
        )
    lines = ["以下简报仅转写检测 JSON，未改类别、分数或框。"]
    for b in boxes:
        bid = b["box_id"]
        name = b["class_name"]
        zh = CLASS_ZH.get(name, name)
        conf = b["confidence"]
        band = b["confidence_band"]
        if b.get("pending_review"):
            action = "review（待人工复核，不自动告警，不是 likely safe）"
        elif name == "UnBelt_UnHooked":
            action = "inspect（高置信未佩戴，建议当班检查）"
        elif name == "Belt_UnHooked":
            action = "correct + review（有安全带未挂额定锚点）"
        else:
            action = "review（视觉像已挂钩，不能证明锚点钢材额定）"
        lines.append(
            f"box_id={bid} {name}（{zh}） conf={conf:.2f} band={band} → {action}"
        )
    unsafe = [b for b in boxes if b["class_name"] != "Belt_Hooked" and not b.get("pending_review")]
    pending = [b for b in boxes if b.get("pending_review")]
    if unsafe:
        lines.append(
            "现场结论：存在检测器给出的违规框，建议 inspect / correct；"
            "类别仍以 JSON 为准。"
        )
    elif pending:
        lines.append("现场结论：仅有低置信框， awaiting approval，送 review，不自动放行。")
    else:
        lines.append("现场结论：检测器给出 Belt_Hooked；仍须现场确认额定锚点。动作：review。")
    return "\n".join(lines)


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        s = line.strip()
        if s:
            return s[:180]
    return "Qwen3-VL 简报为空。"


def _to_pil(image: Any) -> Any:
    from PIL import Image
    import numpy as np

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        # OpenCV BGR
        rgb = arr[:, :, ::-1]
        return Image.fromarray(rgb)
    raise TypeError("unsupported image for Qwen3-VL")


def _data_url(image: Any) -> str:
    import base64
    import cv2
    import numpy as np

    if hasattr(image, "save"):
        import io

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    arr = np.asarray(image)
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
