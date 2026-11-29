"""YAML configs with command-line style overrides (``train.lr=0.002``)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": "run",
    "seed": 0,
    "device": "auto",
    "data_dir": "data/3et_plus",
    "cache_dir": "cache/3et_plus",
    "split": {"n_val_subjects": 2, "n_test_subjects": 3, "seed": 0},
    "model": {"type": "cnn_gru", "n_bins": 3, "width_mult": 1.0},
    "train": {
        "epochs": 20,
        "batch_size": 20,
        "lr": 1e-3,
        "seq_len": 30,
        "stride": 15,
        "val_interval": 1,
        "num_workers": 4,
        "grad_clip": 0.0,
        "max_minutes": 0,
        "max_train_seqs": 0,
        "max_recordings": 0,
    },
}


def deep_update(base: dict, new: dict) -> dict:
    """Recursively merge ``new`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = (
            deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load ``path`` over the defaults, then apply ``key.sub=value`` overrides (YAML-typed values)."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def representation(model_cfg: dict) -> tuple[str, int]:
    """Input representation and bins per label step implied by the model type."""
    if model_cfg["type"] == "snn":
        return "count", int(model_cfg.get("n_bins", 5))
    return "voxel", int(model_cfg.get("n_bins", 3))
