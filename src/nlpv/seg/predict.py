"""Inference helpers: whole-image prediction (CV windows) and windowed GPU segmentation of 1 km tiles."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import to_tensor

WIN, OVERLAP = 1024, 64
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


@torch.no_grad()
def predict(model, image: np.ndarray, tta: bool = False) -> np.ndarray:
    """PV probability map (H, W) float32 for an RGB uint8 image (optional D4 test-time augmentation)."""
    h, w = image.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    x = to_tensor(image)[None].cuda()
    x = F.pad(x, (0, pw, 0, ph), mode="reflect" if min(h, w) > 32 else "constant")
    variants = [(0, False)] if not tta else [(k, f) for k in range(4) for f in (False, True)]
    if tta and x.shape[-1] == x.shape[-2]:
        xs = []
        for k, f in variants:
            xi = torch.rot90(x, k, (2, 3))
            xs.append(torch.flip(xi, (3,)) if f else xi)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ys = torch.sigmoid(model(torch.cat(xs)).float())
        acc = None
        for i, (k, f) in enumerate(variants):
            y = ys[i:i + 1]
            if f:
                y = torch.flip(y, (3,))
            y = torch.rot90(y, -k, (2, 3))
            acc = y if acc is None else acc + y
        return (acc / len(variants))[0, 0, :h, :w].cpu().numpy()
    acc = None
    for k, f in variants:
        xi = torch.rot90(x, k, (2, 3))
        if f:
            xi = torch.flip(xi, (3,))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(xi).float()
        if f:
            y = torch.flip(y, (3,))
        y = torch.rot90(y, -k, (2, 3))
        p = torch.sigmoid(y)
        acc = p if acc is None else acc + p
    return (acc / len(variants))[0, 0, :h, :w].cpu().numpy()


def window_jobs(need, h, w, win=WIN, overlap=OVERLAP, scale=1):
    """Top-left corners of win x win windows (stride win - 2*overlap) whose core intersects `need`
    (`need` may be at 1/scale resolution)."""
    step = win - 2 * overlap
    jobs = []
    for y0 in range(-overlap, h - overlap, step):
        for x0 in range(-overlap, w - overlap, step):
            cy0, cx0 = max(0, y0 + overlap), max(0, x0 + overlap)
            cy1, cx1 = min(h, y0 + overlap + step), min(w, x0 + overlap + step)
            if cy1 > cy0 and cx1 > cx0 and need[cy0 // scale:(cy1 + scale - 1) // scale, cx0 // scale:(cx1 + scale - 1) // scale].any():
                jobs.append((y0, x0))
    return jobs


@torch.no_grad()
def segment_planar(model, planar: np.ndarray, jobs, win=WIN, overlap=OVERLAP, batch=8, device="cuda"):
    """Windowed segmentation of a planar uint8 (4, H, W) array (RGB + validity).

    Windows are cut and normalised on the GPU from one upload; batches are padded to a fixed size
    (stable shapes for torch.compile). Returns a uint8 probability map on the device (0 where invalid)."""
    _, h, w = planar.shape
    step = win - 2 * overlap
    g = torch.from_numpy(planar).to(device, non_blocking=False)
    pad = torch.zeros((3, h + 2 * win, w + 2 * win), dtype=torch.uint8, device=device)
    pad[:, win:win + h, win:win + w] = g[:3]
    mean, std = _MEAN.to(device), _STD.to(device)
    out = torch.zeros((h, w), dtype=torch.uint8, device=device)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        xs = [pad[:, y0 + win:y0 + 2 * win, x0 + win:x0 + 2 * win] for y0, x0 in chunk]
        nreal = len(xs)
        while len(xs) < batch:
            xs.append(torch.zeros_like(xs[0]))
        x = ((torch.stack(xs).float() - mean) / std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(x).float())[:nreal, 0]
        p = (p * 255).round().to(torch.uint8)
        for (y0, x0), pi in zip(chunk, p):
            cy0, cx0 = max(0, y0 + overlap), max(0, x0 + overlap)
            cy1, cx1 = min(h, y0 + overlap + step), min(w, x0 + overlap + step)
            out[cy0:cy1, cx0:cx1] = pi[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    out[g[3] == 0] = 0
    return out
