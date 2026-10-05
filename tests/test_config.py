from pathlib import Path

from nlpv import config


def test_overlay_env_and_paths(tmp_path, monkeypatch):
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("year: 2026\ndata_root: ${NLPV_TEST_ROOT:-/x}\nimagery: {dir: ortho, gsd_m: 0.08}\n")
    b.write_text("imagery: {dir: /abs/ortho}\n")
    monkeypatch.setenv("NLPV_TEST_ROOT", str(tmp_path))
    c = config.load([str(a), str(b)])
    assert c.year == 2026
    assert c.data_root == tmp_path
    assert c.path("imagery.dir") == Path("/abs/ortho")      # overlay wins, absolute kept
    assert c["imagery.gsd_m"] == 0.08                        # merged, not replaced
    assert c.resolve("runs/x") == tmp_path / "runs/x"
    assert c.resolve("configs/2026/pseudo_tiles_v1.json") == config.REPO_ROOT / "configs/2026/pseudo_tiles_v1.json"


def test_repo_configs_parse():
    for name in ("2026.yaml", "2027.example.yaml", "local.example.yaml"):
        c = config.load([str(config.REPO_ROOT / "configs" / "2026.yaml"), str(config.REPO_ROOT / "configs" / name)])
        assert c["imagery.gsd_m"] == 0.08
        assert c.get("training.area.pos_weight") == 3.0
