"""Segmentation pieces on CPU: loss terms, window tiling, model shape (no pretrained download)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_loss_ignores_unknown_and_mil():
    from nlpv.seg.train import seg_loss
    logits = torch.zeros(2, 1, 8, 8)
    labels = torch.full((2, 8, 8), 255, dtype=torch.long)
    labels[0, :4] = 0
    milmask = torch.zeros(2, 8, 8, dtype=torch.bool)
    milmask[1, 2:6, 2:6] = True
    mil = torch.tensor([-1, 1])
    loss, parts = seg_loss(logits, labels, milmask, mil, pos_weight=3.0)
    assert parts["bce"] == pytest.approx(np.log(2), rel=1e-4)       # only the 32 known pixels count
    assert parts["mil"] == pytest.approx(np.log(2), rel=1e-4)
    logits2 = logits.clone()
    logits2[1, 0, 3, 3] = 20.0                                       # one confident PV pixel inside the MIL region
    _, parts2 = seg_loss(logits2, labels, milmask, mil)
    assert parts2["mil"] < parts["mil"]


def test_window_jobs_cover_needed_area():
    from nlpv.seg.predict import window_jobs
    need = np.zeros((300, 300), bool)
    need[10:20, 280:290] = True
    jobs = window_jobs(need, 2400, 2400, scale=8)
    assert jobs == [(-64, 1728)]                      # one 1024 px window whose 896 px core holds the building
    assert window_jobs(np.zeros((300, 300), bool), 2400, 2400, scale=8) == []


def test_model_output_shape():
    from nlpv.seg.model import build_model
    m = build_model(pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 3, 64, 64))
    assert y.shape == (1, 1, 64, 64)
