"""Pull CC / HuggingFace construction photos when the paper's extra ~1000 images are missing.

Labeled helmet/vest sets are used as *backgrounds only*. Unsplash height-work stills
are unlabeled: high-confidence CS-YOLO boxes may enter extra-train; the rest go to
the officer review queue. Val (168) is never rewritten.
"""

from __future__ import annotations

import json
import os
import tarfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import yaml

from hook_status_agent.defaults import ROOT, default_data_yaml, default_weights
from hook_status_agent.loop.copypaste import collect_crops, paste_on_backgrounds
from hook_status_agent.loop.review import NAME_TO_ID, ReviewQueue

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
UA = "HookStatusAgent/1.0 (research ingest; thesis data expansion)"

# Unsplash License stills of people at height / construction — skip pets.
UNSPLASH_PHOTOS = [
    "1674558346850-7cbd4025ecff",
    "1674558346964-e7196a409880",
    "1768310625494-908da4aa66ff",
    "1589325999888-06f95cc11f61",
    "1761625291169-44e97331f370",
    "1763478537711-aa9a396e92b4",
    "1763478545926-e988846846f7",
    "1776397280297-7654582c7fe1",
    "1768268004429-e59aeea1b932",
    "1763478552358-d9fcf07c3212",
    "1771591123716-e678d551c9e6",
    "1764925925904-66da3bffecba",
    "1761689502577-0013be84f1bf",
    "1775927974219-d41ccccb52fa",
    "1758836113725-a1b082c622bd",
    "1758246260025-f665f275279e",
    "1776291690367-c685c2c89550",
    "1769788161278-8dc624a2d537",
    "1504307651254-35680f356dfd",
    "1541888946425-d81bb19240f5",
    "1503387762-592deb58ef4e",
    "1581094794329-c8112a89af12",
    "1601584115197-04ecc1bdc4d5",
    "1464822753276-4c0333275cee",
    "1504328345606-18bbc8c9d7d1",
    "1429497419412-c26e3d0eedfa",
    "1590496793929-36417d3117de",
    "1482739979416-8d5d2b82c635",
    "1581092160562-40aac6276f97",
    "1581092918056-0c4c3acd3789",
]


def ingest_web(*, max_copypaste: int = 400, pseudo_conf: float = 0.70) -> dict:
    raw = ROOT / "data" / "raw"
    src_dir = raw / "web_src"
    extra = raw / "web_extra"
    src_dir.mkdir(parents=True, exist_ok=True)
    extra.mkdir(parents=True, exist_ok=True)

    unsplash_dir = src_dir / "unsplash"
    n_unsplash = _download_unsplash(unsplash_dir)
    n_hf, hf_imgs = _download_keremberke(src_dir / "keremberke")

    data = yaml.safe_load(default_data_yaml().read_text())
    paper = Path(data["path"])
    crops = collect_crops(paper / "train" / "images", paper / "train" / "labels")
    backgrounds = hf_imgs + _list_images(unsplash_dir)
    cp = paste_on_backgrounds(backgrounds, crops, extra / "copypaste", n=max_copypaste)

    pseudo = _pseudo_label_unsplash(unsplash_dir, extra / "pseudo", conf=pseudo_conf)
    manifest = write_union_manifest()
    summary = {
        "unsplash_downloaded": n_unsplash,
        "keremberke_images": n_hf,
        "copypaste": cp,
        "pseudo": pseudo,
        "union": manifest,
        "val_frozen": str(paper / "val" / "images"),
        "notes": (
            "Helmet/vest labels were not mapped onto hook-status. "
            "Paid CSDN aqd_* packs and Roboflow body-harness (needs API key) were skipped."
        ),
    }
    (ROOT / "data" / "sets" / "web_ingest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def write_union_manifest() -> dict:
    data = yaml.safe_load(default_data_yaml().read_text())
    paper = Path(data["path"])
    raw = ROOT / "data" / "raw"
    lines: list[str] = []
    for folder in (
        paper / "train" / "images",
        raw / "web_extra" / "copypaste" / "images",
        raw / "web_extra" / "pseudo" / "images",
        paper / "review_extra" / "images",
    ):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                lines.append(str(p.resolve()))
    dest = raw / "train_union.txt"
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    yaml_path = ROOT / "configs" / "data_finetune.yaml"
    payload = {
        "path": str(raw),
        "train": "train_union.txt",
        "val": "dataset/val/images",
        "test": "dataset/val/images",
        "names": {0: "UnBelt_UnHooked", 1: "Belt_UnHooked", 2: "Belt_Hooked"},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"n_train_images": len(lines), "manifest": str(dest), "data_yaml": str(yaml_path)}


def _download_unsplash(dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for pid in UNSPLASH_PHOTOS:
        out = dest / f"unsplash_{pid}.jpg"
        if out.is_file() and out.stat().st_size > 8000:
            n += 1
            continue
        url = f"https://images.unsplash.com/photo-{pid}?w=1280&q=80&fm=jpg&fit=crop"
        if _http_get(url, out):
            n += 1
    return n


def _download_keremberke(dest: Path) -> tuple[int, list[Path]]:
    dest.mkdir(parents=True, exist_ok=True)
    img_dir = dest / "train" / "images"
    if img_dir.is_dir() and any(img_dir.iterdir()):
        imgs = _list_images(img_dir)
        return len(imgs), imgs
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return 0, []
    try:
        zpath = hf_hub_download(
            repo_id="keremberke/construction-safety-object-detection",
            filename="data/train.zip",
            repo_type="dataset",
            endpoint=HF_ENDPOINT,
        )
    except Exception:
        return 0, []
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    # Roboflow zips often nest train/images at various depths.
    imgs = _list_images(dest)
    return len(imgs), imgs


def _pseudo_label_unsplash(src: Path, dest: Path, *, conf: float) -> dict:
    weights = default_weights()
    images = _list_images(src)
    if weights is None or not images:
        return {"wrote": 0, "review": 0, "reason": "no_weights_or_images"}
    from hook_status_agent.perception.detector import Detector
    from hook_status_agent.perception.register import register_cs_yolo_modules

    register_cs_yolo_modules()
    det = Detector(weights=weights, conf=0.25)
    img_dir = dest / "images"
    lab_dir = dest / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    queue = ReviewQueue()
    wrote = 0
    review = 0
    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        preds = det.detect(bgr)
        high = [p for p in preds if p.confidence >= conf]
        mid = [p for p in preds if 0.35 <= p.confidence < conf]
        if high:
            lines = []
            for p in high:
                x1, y1, x2, y2 = p.xyxy
                cid = NAME_TO_ID[p.class_name]
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = max(x2 - x1, 1.0) / w
                bh = max(y2 - y1, 1.0) / h
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            stem = f"pseudo_{path.stem}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            wrote += 1
        for p in mid:
            x1, y1, x2, y2 = [float(x) for x in p.xyxy]
            cid = queue.add_case(
                kind="web_pseudo",
                image=str(path),
                gt_class=None,
                pred_class=p.class_name,
                bbox=[x1, y1, x2, y2],
                confidence=float(p.confidence),
                note="Unsplash unlabeled; CS-YOLO suggestion only",
                thumb_bgr=bgr,
            )
            if cid:
                review += 1
    return {"wrote": wrote, "review": review, "n_images": len(images), "conf": conf}


def _list_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            out.append(p)
    return sorted(out)


def _http_get(url: str, dest: Path, timeout: int = 25) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = Request(url, headers={"User-Agent": UA, "Accept": "image/jpeg,image/*,*/*"})
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if len(data) < 8000:
            return False
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def extract_tar_if_present(path: Path, dest: Path) -> None:
    if path.suffixes[-2:] == [".tar", ".gz"] or path.suffix == ".tgz":
        with tarfile.open(path) as tf:
            tf.extractall(dest)
