"""Third-party training chips rebuilt from the original public downloads (not redistributed here).

Utrecht (Fidder / Utrecht University, DOI 10.24416/UU01-NRFYSC, CC BY 4.0): 224 px RGB patches of
16 m from the 2023 PDOK HR orthomosaic, file names = lower-left RD corner, CVAT XML annotations.
Label rule: mask-annotated patches -> PV-panel mask (solar-thermal is not PV, = 0); tag-negative
patches without masks -> all 0 (dense); tag-positive patches without masks -> unknown (MIL only).
Emmen (Univ. of Groningen campus Fryslan, DOI 10.5281/zenodo.14860030, CC BY 4.0): 224 px chips
of 30 m from a 2023 7.5 cm true ortho; label = mask PNG > 0.
Both are resampled to 8 cm: images bicubic (PIL), labels nearest. Which chips are used, and in
which order, comes from the release's external_chips.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..raster import GSD

UTRECHT_SIDE_M, UTRECHT_PX = 16.0, 224
EMMEN_SIDE_M, EMMEN_PX = 30.0, 224


def decode_cvat_mask(element, image_shape) -> np.ndarray:
    """CVAT RLE: row-major alternating background/foreground runs inside the box (omitted suffix = background)."""
    left, top, width, height = (int(element.get(k)) for k in ("left", "top", "width", "height"))
    h, w = image_shape
    if min(left, top) < 0 or min(width, height) <= 0 or left + width > w or top + height > h:
        raise ValueError("mask rectangle outside image")
    runs = np.asarray([int(v.strip()) for v in element.get("rle").split(",")], dtype=np.int64)
    if np.any(runs < 0) or runs.sum() > width * height:
        raise ValueError("RLE length exceeds mask rectangle")
    flat = np.repeat(np.arange(len(runs)) % 2, runs)
    patch = np.pad(flat, (0, width * height - len(flat))).reshape(height, width)
    out = np.zeros((h, w), dtype=np.uint8)
    out[top:top + height, left:left + width] = patch
    return out


def utrecht_name(sample_id: str) -> tuple[str, str]:
    """'utrecht-training-100000.5-396604' -> ('training', '100000.5,396604.jpg')."""
    m = re.match(r"utrecht-(training|testing)-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$", sample_id)
    if not m:
        raise ValueError(sample_id)
    return m.group(1), f"{m.group(2)},{m.group(3)}.jpg"


def _resize(a, size, nearest):
    if a.shape[0] == size:
        return a
    return np.array(Image.fromarray(a).resize((size, size), Image.NEAREST if nearest else Image.BICUBIC))


def utrecht_chip(root, split, name, masks_xml: dict, dense: bool, size: int):
    img = np.array(Image.open(Path(root) / "extracted" / split / "rgb" / name).convert("RGB"))
    if dense:
        lab = np.zeros(img.shape[:2], np.uint8)
        el = masks_xml.get(name)
        if el is not None:
            for mm in el.findall("mask"):
                if mm.get("label") == "pv_panel":
                    lab |= decode_cvat_mask(mm, img.shape[:2])
    else:
        lab = np.full(img.shape[:2], 255, np.uint8)
    return _resize(img, size, False), _resize(lab, size, True)


def emmen_chip(root, sample_id, size: int):
    idx = sample_id.split("-")[1]
    img = np.array(Image.open(Path(root) / "extracted" / "input" / f"{idx}.png").convert("RGB"))
    lab = (np.asarray(Image.open(Path(root) / "extracted" / "mask" / f"{idx}.png")) > 0).astype(np.uint8)
    return _resize(img, size, False), _resize(lab, size, True)


def _read_masks(root, split):
    from lxml import etree
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    tree = etree.parse(str(Path(root) / split / "mask_annotations.xml"), parser)
    return {e.get("name"): e for e in tree.findall("image")}


def build(chips_csv, utrecht_root, emmen_root, out_dir, limit=None):
    chips = pd.read_csv(chips_csv)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for source in ("utrecht", "emmen"):
        c = chips[chips.source == source].reset_index(drop=True)
        if limit:
            c = c.head(limit)
        size = int(c.size_px.max())
        imgs = np.lib.format.open_memmap(out / f"{source}_images.npy", "w+", np.uint8, (len(c), size, size, 3))
        labs = np.lib.format.open_memmap(out / f"{source}_labels.npy", "w+", np.uint8, (len(c), size, size))
        labs[:] = 255
        masks = {}
        for k, r in enumerate(c.itertuples()):
            if source == "utrecht":
                split, name = utrecht_name(r.sample_id)
                if split not in masks:
                    masks[split] = _read_masks(utrecht_root, split)
                img, lab = utrecht_chip(utrecht_root, split, name, masks[split], r.dense, r.size_px)
            else:
                img, lab = emmen_chip(emmen_root, r.sample_id, r.size_px)
            s = img.shape[0]
            imgs[k, :s, :s] = img
            labs[k, :s, :s] = lab
            if k % 5000 == 0:
                print(source, k, len(c), flush=True)
        imgs.flush(); labs.flush()
        json.dump([dict(sample_id=r.sample_id, truth=bool(r.truth), dense=bool(r.dense), size=int(r.size_px)) for r in c.itertuples()],
                  open(out / f"{source}.json", "w"))
        print(source, len(c), "chips", size, "px", flush=True)
    return out


def expected_size(side_m, px=224):
    return int(round(px * (side_m / px) / GSD))
