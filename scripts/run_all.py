"""Run the whole benchmark (or selected stages).

    python scripts/run_all.py                              # full run, configs/default.yaml
    python scripts/run_all.py --config configs/smoke.yaml  # tiny smoke test
    python scripts/run_all.py --stages latency,collect     # only some stages

Finished work is cached, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable

import numpy as np  # noqa: E402

from src.config import ROOT, load_config, make_context  # noqa: E402
from src.pipeline import STAGES, log  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stages", default=",".join(STAGES),
                    help=f"comma-separated subset of: {', '.join(STAGES)}")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    ctx = make_context(cfg)
    if not (ctx.data_root / "val").is_dir():
        sys.exit("Dataset not found. Run first:  python scripts/setup_data.py")

    # Fix every random number generator we might touch.
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    try:
        import torch
        torch.manual_seed(cfg["seed"])
    except ImportError:
        pass

    start = time.time()
    for name in args.stages.split(","):
        t0 = time.time()
        log(f"=== stage: {name} ===")
        STAGES[name.strip()](ctx)
        log(f"=== stage {name} finished in {(time.time() - t0) / 60:.1f} min ===")
    log(f"all done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
