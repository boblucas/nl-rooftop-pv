"""Training data sampler for the scene-level PV segmenter (8 cm grid).

Training directory layout (written by `nlpv labels build`, identical to the 2026 research data):
    human.json                      sample list: sample_id, pand_id, kind, truth, dense, bounds, ...
    human/<sample_id>.npz           image (H,W,3 uint8), label (H,W uint8: 0 not PV, 1 PV, 255 unknown),
                                    region (H,W bool: target roof / MIL region)
    utrecht_images.npy / utrecht_labels.npy / utrecht.json     third-party chips (Utrecht University)
    emmen_images.npy / emmen_labels.npy / emmen.json           third-party chips (Emmen / Groningen)
Pseudo-label directories (nlpv pseudo): pseudo_<shard>.json + crops/<id>.npz (image, label).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(image: np.ndarray) -> torch.Tensor:
    x = (image.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def d4(arrays, k=None, flip=None):
    k = random.randrange(4) if k is None else k
    flip = random.random() < 0.5 if flip is None else flip
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(0, 1))
        if flip:
            a = a[:, ::-1]
        out.append(np.ascontiguousarray(a))
    return out


def hue_sat(img: np.ndarray) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + random.randint(-12, 12)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.6, 1.4), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def color_jitter(img: np.ndarray) -> np.ndarray:
    if random.random() < 0.5:
        img = hue_sat(img)
    x = img.astype(np.float32)
    x = x * random.uniform(0.75, 1.25) + random.uniform(-20, 20)
    x = x * np.array([random.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    gamma = random.uniform(0.8, 1.25)
    x = 255.0 * np.clip(x / 255.0, 0, 1) ** gamma
    return np.clip(x, 0, 255).astype(np.uint8)


def crop_pad(arrs, fills, size, cy=None, cx=None):
    h, w = arrs[0].shape[:2]
    if cy is None:
        y0 = random.randint(min(0, h - size), max(0, h - size))
        x0 = random.randint(min(0, w - size), max(0, w - size))
    else:
        y0 = int(np.clip(cy - size // 2 + random.randint(-size // 4, size // 4), min(0, h - size), max(0, h - size)))
        x0 = int(np.clip(cx - size // 2 + random.randint(-size // 4, size // 4), min(0, w - size), max(0, w - size)))
    out = []
    for a, f in zip(arrs, fills):
        o = np.full((size, size) + a.shape[2:], f, a.dtype)
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(h, y0 + size), min(w, x0 + size)
        o[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
        out.append(o)
    return out


def sample_bounds(m: dict):
    if "bounds" in m:
        return m["bounds"]
    return json.load(open(m["geometry_path"]))["bounds"]


def utrecht_centre(sample_id: str):
    """RD centre of a Utrecht chip from its id (lower-left corner + 8 m)."""
    a = re.findall(r"(\d+(?:\.\d+)?)", sample_id.split("utrecht-")[1])
    return float(a[0]) + 8, float(a[1]) - 8


class Mixture(torch.utils.data.Dataset):
    """Infinite-style mixture sampler: expert scenes, Utrecht chips, Emmen chips, pseudo-labelled crops.

    weights: sampling probabilities (human, utrecht, emmen[, pseudo]).
    human_ids: restrict expert scenes (CV training folds); exclude_xy: RD centres of held-out samples,
    Utrecht chips within 60 m of them are dropped (Utrecht chips overlap some expert windows)."""

    def __init__(self, root, size=384, weights=(0.45, 0.4, 0.15), length=10**7, human_ids=None, extra=None, exclude_xy=None):
        root = Path(root)
        self.root = root
        self.size = size
        hm = json.load(open(root / "human.json"))
        self.human = [m for m in hm if m.get("subset", "train") == "train"] if human_ids is None else [m for m in hm if m["sample_id"] in human_ids]
        self.ut_img = np.load(root / "utrecht_images.npy", mmap_mode="r")
        self.ut_lab = np.load(root / "utrecht_labels.npy", mmap_mode="r")
        self.ut_meta = json.load(open(root / "utrecht.json"))
        self.em_img = np.load(root / "emmen_images.npy", mmap_mode="r")
        self.em_lab = np.load(root / "emmen_labels.npy", mmap_mode="r")
        self.em_meta = json.load(open(root / "emmen.json"))
        keep = np.ones(len(self.ut_meta), bool)
        if exclude_xy is not None and len(exclude_xy):
            from scipy.spatial import cKDTree
            xy = [utrecht_centre(m["sample_id"]) for m in self.ut_meta]
            d, _ = cKDTree(np.asarray(exclude_xy)).query(np.asarray(xy))
            keep = d > 60.0
            print("utrecht chips excluded near eval samples:", int((~keep).sum()), flush=True)
        self.ut_dense = [i for i, m in enumerate(self.ut_meta) if m["dense"] and keep[i]]
        self.ut_tagpos = [i for i, m in enumerate(self.ut_meta) if not m["dense"] and m["truth"] and keep[i]]
        self.pseudo = []
        for d in extra or []:
            d = Path(d)
            for mf in sorted(d.glob("pseudo*.json")):
                self.pseudo += [d / "crops" / f"{m['sample_id']}.npz" for m in json.load(open(mf))]
        if extra:
            print("pseudo crops:", len(self.pseudo), flush=True)
        weights = tuple(weights)
        if len(weights) == 3:
            weights = weights + (0.0,)
        if not self.pseudo:
            weights = tuple(weights[:3]) + (0.0,)
        self.weights = np.cumsum(weights) / sum(weights)
        self.length = length

    def __len__(self):
        return self.length

    def _human(self):
        m = random.choice(self.human)
        z = np.load(self.root / "human" / f"{m['sample_id']}.npz")
        img, lab, region = z["image"], z["label"].copy(), z["region"]
        mil = 1 if (m["truth"] and not m["dense"]) else -1   # presence-only positive: MIL over the region
        ys, xs = np.nonzero(region)
        if len(ys) and random.random() < 0.85:
            k = random.randrange(len(ys))
            cy, cx = ys[k], xs[k]
        else:
            cy = cx = None
        img, lab, region = crop_pad([img, lab, region.astype(np.uint8)], [0, 255, 0], self.size, cy, cx)
        milmask = ndimage.binary_dilation(region > 0, iterations=6) if mil == 1 else np.zeros(region.shape, bool)
        if mil == 1 and not milmask.any():
            mil = -1
        return img, lab, milmask, mil

    def _utrecht(self):
        n = 2
        cs = self.ut_img.shape[1]
        canvas = np.zeros((cs * n, cs * n, 3), np.uint8)
        lab = np.full((cs * n, cs * n), 255, np.uint8)
        milmask = np.zeros((cs * n, cs * n), bool)
        mil = -1
        for a in range(n):
            for b in range(n):
                if random.random() < 0.15 and self.ut_tagpos:
                    i = random.choice(self.ut_tagpos)
                    if mil == -1:  # tag-only positive: MIL on one chip per canvas
                        mil = 1
                        milmask[a * cs:(a + 1) * cs, b * cs:(b + 1) * cs] = True
                        canvas[a * cs:(a + 1) * cs, b * cs:(b + 1) * cs] = d4([np.array(self.ut_img[i])])[0]
                        continue
                i = random.choice(self.ut_dense)
                ch, cl = d4([np.array(self.ut_img[i]), np.array(self.ut_lab[i])])
                canvas[a * cs:(a + 1) * cs, b * cs:(b + 1) * cs] = ch
                lab[a * cs:(a + 1) * cs, b * cs:(b + 1) * cs] = cl
        canvas, lab, milmask = crop_pad([canvas, lab, milmask.astype(np.uint8)], [0, 255, 0], self.size)
        return canvas, lab, milmask.astype(bool), mil

    def _emmen(self):
        i = random.randrange(len(self.em_meta))
        img, lab = np.array(self.em_img[i]), np.array(self.em_lab[i])
        img, lab = crop_pad([img, lab], [0, 255], self.size)
        return img, lab, np.zeros(lab.shape, bool), -1

    def _pseudo(self):
        z = np.load(random.choice(self.pseudo))
        if "mil" in z.files and z["mil"].any():
            mm = z["mil"]
            ys, xs = np.nonzero(mm)
            k = random.randrange(len(ys))
            img, lab, mm = crop_pad([z["image"], z["label"], mm.astype(np.uint8)], [0, 255, 0], self.size, ys[k], xs[k])
            mm = mm > 0
            return img, lab, mm, (1 if mm.any() else -1)
        img, lab = crop_pad([z["image"], z["label"]], [0, 255], self.size)
        return img, lab, np.zeros(lab.shape, bool), -1

    def __getitem__(self, idx):
        r = random.random()
        if r < self.weights[0]:
            img, lab, milmask, mil = self._human()
        elif r < self.weights[1]:
            img, lab, milmask, mil = self._utrecht()
        elif r < self.weights[2]:
            img, lab, milmask, mil = self._emmen()
        else:
            img, lab, milmask, mil = self._pseudo()
        img, lab, milmask = d4([img, lab, milmask])
        img = color_jitter(img)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64)), torch.from_numpy(milmask), torch.tensor(mil)


def worker_init(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)
