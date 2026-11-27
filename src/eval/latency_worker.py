"""Latency / throughput / memory measurement for ONE model file.

Run in a fresh Python process per model (see pipeline.stage_latency) so that
  * peak memory is the peak of this model only, and
  * no state from a previous model (caches, thread pools) affects the timing.
Prints one JSON line with the results.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import psutil

from src.data.imagenette import to_model_input
from src.eval.ort_runner import make_session


def _peak_rss_bytes(proc: psutil.Process) -> int:
    """Highest resident memory this process has ever used."""
    info = proc.memory_info()
    if hasattr(info, "peak_wset"):          # Windows
        return int(info.peak_wset)
    import resource  # Linux (kB) / macOS (bytes)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--runs", type=int, required=True)
    ap.add_argument("--tp-batch", type=int, required=True)
    ap.add_argument("--tp-runs", type=int, required=True)
    a = ap.parse_args()

    proc = psutil.Process()
    images = np.load(a.images, mmap_mode="r")
    idx = np.arange(a.tp_batch) % len(images)
    real = to_model_input(np.asarray(images[idx]))    # real images, not random noise
    singles = [real[i:i + 1] for i in range(len(real))]

    rss_before = proc.memory_info().rss               # Python + libraries + inputs
    sess = make_session(a.model, a.threads)
    name = sess.get_inputs()[0].name

    # Batch size 1: warm up (first runs allocate memory / fill caches), then time.
    for i in range(a.warmup):
        sess.run(None, {name: singles[i % len(singles)]})
    times = np.empty(a.runs)
    for i in range(a.runs):
        x = singles[i % len(singles)]
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        times[i] = time.perf_counter() - t0
    peak_b1 = _peak_rss_bytes(proc)                   # read before the larger batch runs

    # Throughput with a larger batch.
    sess.run(None, {name: real})
    t0 = time.perf_counter()
    for _ in range(a.tp_runs):
        sess.run(None, {name: real})
    tp_seconds = time.perf_counter() - t0

    mb = 1024 * 1024
    print(json.dumps({
        "latency_median_ms": float(np.median(times) * 1e3),
        "latency_p95_ms": float(np.percentile(times, 95) * 1e3),
        "latency_mean_ms": float(times.mean() * 1e3),
        "throughput_b1_img_s": float(1.0 / np.median(times)),
        "throughput_batch_img_s": float(a.tp_batch * a.tp_runs / tp_seconds),
        "peak_rss_mb": peak_b1 / mb,
        "baseline_rss_mb": rss_before / mb,
        # memory attributable to loading + running the model at batch size 1
        "model_mem_mb": max(peak_b1 - rss_before, 0) / mb,
    }))


if __name__ == "__main__":
    main()
