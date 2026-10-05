"""Segmentation model: UNet with an ImageNet-22k ConvNeXt-B encoder (segmentation_models_pytorch + timm).

Only the architecture used for the 2026 dataset is kept. Alternatives tried in the research phase
(ConvNeXt-L, EfficientNet-B5, UPerNet, SegFormer, DINOv3-L with a CNN stem, 1.5x input scaling,
ensembles) gave no gain on spatial CV and were removed; see docs/METHOD.md.
"""
from __future__ import annotations

import torch

ARCH = "unet_convnext_base"


def build_model(name: str = ARCH, pretrained: bool = True):
    import segmentation_models_pytorch as smp
    if name != ARCH:
        raise ValueError(f"unknown model {name!r}; only {ARCH!r} is supported")
    return smp.Unet("tu-convnext_base.fb_in22k_ft_in1k", encoder_weights="imagenet" if pretrained else None, classes=1)


def load_model(ckpt, device="cuda", channels_last=True, compile_model=False):
    """Build the model and load a state dict (EMA weights as written by `nlpv train`)."""
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m = m.to(device).eval()
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
    if compile_model:
        m = torch.compile(m, mode="max-autotune-no-cudagraphs")
    return m
