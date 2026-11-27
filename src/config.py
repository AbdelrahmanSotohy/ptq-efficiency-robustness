"""Config loading and the run "context" (resolved folders) shared by all stages."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

# Repository root = parent of src/. All paths in the config are relative to it,
# so no absolute or personal path ever appears in code or outputs.
ROOT = Path(__file__).resolve().parents[1]


def _merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into `base` (dicts merge, everything else replaces)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config. A `base: other.yaml` key inherits from another config."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    return cfg


def fingerprint(cfg: dict, keys: list[str]) -> str:
    """Short hash of selected config sections, used to name cache folders.

    If a setting that affects cached files changes (seed, sample size, ...),
    the hash changes and a fresh cache folder is used, so stale results can
    never be mixed with new ones.
    """
    blob = json.dumps({k: cfg[k] for k in keys}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


@dataclass
class Context:
    cfg: dict
    data_root: Path     # extracted dataset folder
    models_dir: Path    # ONNX files for this configuration
    cache_dir: Path     # arrays + predictions for this configuration
    results_dir: Path
    figures_dir: Path

    def model_path(self, model: str, variant: str) -> Path:
        return self.models_dir / f"{model}_{variant}.onnx"

    def pred_path(self, model: str, condition: str, variant: str) -> Path:
        return self.cache_dir / "preds" / model / condition / f"{variant}.npy"


def make_context(cfg: dict) -> Context:
    p = cfg["paths"]
    model_fp = fingerprint(cfg, ["seed", "dataset", "export", "quantization"])
    cache_fp = fingerprint(
        cfg, ["seed", "dataset", "export", "quantization", "corruptions", "attacks", "latency"]
    )
    ctx = Context(
        cfg=cfg,
        data_root=ROOT / p["data_dir"] / cfg["dataset"]["name"],
        models_dir=ROOT / p["models_dir"] / model_fp,
        cache_dir=ROOT / p["cache_dir"] / cache_fp,
        results_dir=ROOT / p["results_dir"],
        figures_dir=ROOT / p["figures_dir"],
    )
    for d in (ctx.models_dir, ctx.cache_dir, ctx.results_dir, ctx.figures_dir):
        d.mkdir(parents=True, exist_ok=True)
    return ctx
