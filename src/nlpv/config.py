"""Year-parametrised configuration.

A run is configured by one or more YAML files (later files override earlier ones, dicts are merged).
The CLI stores the list of files in the environment variable NLPV_CONFIG so worker processes
(forkserver/spawn pools) load the same configuration.

Relative paths are resolved against `data_root`; `${VAR}` and `${VAR:-default}` are expanded.
"""
from __future__ import annotations

import copy
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ENV = "NLPV_CONFIG"
_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _expand(value):
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, data: dict, files: tuple[str, ...] = ()):
        self.data = data
        self.files = files
        root = Path(data.get("data_root") or "data")
        self.data_root = root if root.is_absolute() else (Path.cwd() / root)

    @property
    def year(self) -> int:
        return int(self.data["year"])

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def __getitem__(self, dotted: str) -> Any:
        v = self.get(dotted, KeyError)
        if v is KeyError:
            raise KeyError(f"config key {dotted!r} missing (files: {self.files})")
        return v

    def path(self, dotted: str) -> Path:
        """Config value as a path; relative values are taken relative to data_root.
        Values starting with 'configs/' are taken relative to the repository."""
        p = Path(str(self[dotted]))
        if p.is_absolute():
            return p
        if p.parts and p.parts[0] == "configs":
            return REPO_ROOT / p
        return self.data_root / p

    def resolve(self, value: str | os.PathLike) -> Path:
        p = Path(value)
        if p.is_absolute():
            return p
        if p.parts and p.parts[0] == "configs":
            return REPO_ROOT / p
        return self.data_root / p


def load(files: list[str] | tuple[str, ...]) -> Config:
    data: dict = {}
    for f in files:
        with open(f) as fh:
            data = _merge(data, yaml.safe_load(fh) or {})
    return Config(_expand(data), tuple(str(Path(f).resolve()) for f in files))


def activate(files: list[str] | tuple[str, ...]) -> Config:
    """Load files and export them to NLPV_CONFIG for child processes."""
    files = [str(Path(f).resolve()) for f in files]
    os.environ[ENV] = os.pathsep.join(files)
    get.cache_clear()
    return get()


@lru_cache(maxsize=1)
def get() -> Config:
    raw = os.environ.get(ENV)
    if raw:
        files = [f for f in raw.split(os.pathsep) if f]
    else:
        default = REPO_ROOT / "configs" / "2026.yaml"
        files = [str(default)]
    return load(files)
