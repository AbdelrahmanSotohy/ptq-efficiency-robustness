"""Follow-up study: why does static INT8 collapse on MobileNetV3 and EfficientNet?

    python scripts/run_followup.py                    # all stages
    python scripts/run_followup.py --stages latency   # selected stages

Stages
  calibrate    activation ranges per model with MinMax, entropy (KL) and percentile calibration
  ablation     weights-only vs activations-only quantization; calibration methods
  sensitivity  quantize one layer at a time and measure the accuracy drop
  mixed        keep the most sensitive layers in FP32 and quantize the rest
  ranges       activation ranges around the first layers (explains the sensitivity)
  latency      latency of the mixed-precision models (run on an idle machine)
  collect      write results/followup/*.csv

Requires the main pipeline's export stage (scripts/run_all.py). Predictions and
models are cached, so an interrupted run continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ROOT, Context, load_config, make_context  # noqa: E402
from src.data.imagenette import first_k_per_class, load_split  # noqa: E402
from src.eval.ort_runner import make_session, predict_top5  # noqa: E402
from src.pipeline import benchmark_latency, log  # noqa: E402
from src.quantization import analysis  # noqa: E402
from src.quantization.variants import build_variant, preprocessed_path  # noqa: E402

# recipe: (description, how to build it)
ABLATION = {
    "fp32": ("FP32 reference", None),
    "weights_only_pt": ("INT8 weights only, per-tensor",
                        dict(weights_only=True, per_channel=False)),
    "weights_only_pc": ("INT8 weights only, per-channel",
                        dict(weights_only=True, per_channel=True)),
    "activations_only": ("INT8 activations only (16-bit weights), MinMax",
                         dict(method="minmax", weight_bits=16)),
    "w8a8_pt_minmax": ("INT8 weights + activations, per-tensor, MinMax",
                       dict(method="minmax", per_channel=False)),
    "w8a8_pc_minmax": ("INT8 weights + activations, per-channel, MinMax", dict(method="minmax")),
    "w8a8_pc_entropy": ("INT8 weights + activations, per-channel, entropy (KL)",
                        dict(method="entropy")),
    "w8a8_pc_percentile": ("INT8 weights + activations, per-channel, percentile 99.999",
                           dict(method="percentile")),
    "w8a8_pc_minmax_conv_only": ("As per-channel MinMax, but only Conv/Gemm layers quantized",
                                 dict(method="minmax", op_types_to_quantize=["Conv", "Gemm"])),
}


class Study:
    def __init__(self, ctx: Context):
        self.ctx, self.cfg = ctx, ctx.cfg
        self.fcfg = ctx.cfg["followup"]
        self.model_dir = ctx.models_dir / "followup"
        self.cache = ctx.cache_dir / "followup"
        self.out_dir = ctx.results_dir / "followup"
        for d in (self.model_dir, self.cache / "preds", self.cache / "latency", self.out_dir):
            d.mkdir(parents=True, exist_ok=True)
        images, labels, _ = load_split(ctx, "eval")
        idx = first_k_per_class(len(images), ctx.cfg["dataset"]["eval_per_class"],
                                self.fcfg["eval_per_class"])
        self.images, self.labels = images[idx], labels[idx]

    # --------------------------------------------------------------------- helpers
    def path(self, model: str, tag: str) -> Path:
        return self.model_dir / f"{model}_{tag}.onnx"

    def calib_cache(self, model: str, method: str) -> Path:
        return self.model_dir / f"{model}_calibration_{method}.json"

    def preds(self, model: str, tag: str, onnx_path: Path | None = None) -> np.ndarray:
        """Top-5 predictions of a model file on the follow-up images (cached)."""
        out = self.cache / "preds" / model / f"{tag}.npy"
        if out.exists():
            return np.load(out)
        rt = self.cfg["runtime"]
        sess = make_session(onnx_path or self.path(model, tag), rt["eval_threads"])
        preds = predict_top5(sess, self.images, rt["eval_batch_size"])
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, preds)
        return preds

    def has_preds(self, model: str, tag: str) -> bool:
        return (self.cache / "preds" / model / f"{tag}.npy").exists()

    def metrics(self, model: str, tag: str) -> dict:
        p = self.preds(model, tag)
        ref = self.preds(model, "fp32", self.ctx.model_path(model, "fp32"))
        return {"n": len(self.labels),
                "top1": round(100 * float((p[:, 0] == self.labels).mean()), 2),
                "top5": round(100 * float((p == self.labels[:, None]).any(axis=1).mean()), 2),
                "agreement_fp32": round(100 * float((p[:, 0] == ref[:, 0]).mean()), 2)}

    def build(self, model: str, out: Path, *, method: str, **kwargs) -> None:
        prep = preprocessed_path(self.ctx.model_path(model, "fp32"))
        analysis.quantize_from_cache(prep, out, self.calib_cache(model, method), method, **kwargs)

    def ranked_layers(self, model: str) -> list[dict]:
        """Layers ordered from most to least sensitive (accuracy drop, then disagreement)."""
        rows = self.sensitivity_rows(model)
        return sorted(rows, key=lambda r: (-r["drop"], r["agreement_fp32"], r["index"]))

    def sensitivity_rows(self, model: str) -> list[dict]:
        fp32_top1 = self.metrics(model, "fp32")["top1"]
        rows = []
        for layer in analysis.list_layers(preprocessed_path(self.ctx.model_path(model, "fp32"))):
            m = self.metrics(model, f"only_{layer['index']:03d}")
            rows.append({**layer, **m, "fp32_top1": fp32_top1,
                         "drop": round(fp32_top1 - m["top1"], 2)})
        return rows

    # ---------------------------------------------------------------------- stages
    def calibrate(self) -> None:
        calib = load_split(self.ctx, "calib")[0]
        qcfg = self.cfg["quantization"]
        for model in self.fcfg["models"]:
            fp32 = self.ctx.model_path(model, "fp32")
            # MinMax and percentile ranges come from the same builds as the main
            # experiment, so the follow-up reproduces its INT8 models exactly.
            for method, variant in (("minmax", "int8_static_pc"),
                                    ("percentile", "int8_static_pc_pctl")):
                cache = self.calib_cache(model, method)
                if not cache.exists():
                    t0 = time.time()
                    build_variant(variant, fp32, self.path(model, f"w8a8_pc_{method}"), calib,
                                  qcfg, calibration_cache=cache)
                    log(f"calibrate {model}: {method} in {time.time() - t0:.0f}s")
            cache = self.calib_cache(model, "entropy")
            if not cache.exists():
                t0 = time.time()
                analysis.entropy_calibration(
                    preprocessed_path(fp32), calib, cache, qcfg["calibration_batch_size"],
                    self.fcfg["entropy_bins"], self.fcfg["entropy_quantized_bins"])
                log(f"calibrate {model}: entropy in {time.time() - t0:.0f}s")

    def ablation(self) -> None:
        for model in self.fcfg["models"]:
            for tag, (_, recipe) in ABLATION.items():
                if self.has_preds(model, tag):
                    continue
                if tag == "fp32":
                    self.preds(model, tag, self.ctx.model_path(model, "fp32"))
                    continue
                out = self.path(model, tag)
                if not out.exists():
                    recipe = dict(recipe)
                    if recipe.pop("weights_only", False):
                        analysis.quantize_weights_only(self.ctx.model_path(model, "fp32"), out,
                                                       recipe["per_channel"])
                    else:
                        self.build(model, out, **recipe)
                log(f"ablation  {model}/{tag}: top-1 {self.metrics(model, tag)['top1']:.1f}%")

    def sensitivity(self) -> None:
        for model in self.fcfg["sensitivity_models"]:
            prep = preprocessed_path(self.ctx.model_path(model, "fp32"))
            layers = analysis.list_layers(prep)
            t0 = time.time()
            for layer in layers:
                tag = f"only_{layer['index']:03d}"
                if self.has_preds(model, tag):
                    continue
                out = self.path(model, tag)
                self.build(model, out, method="minmax", nodes_to_quantize=[layer["layer"]])
                self.preds(model, tag)
                out.unlink()  # mostly-FP32 copies are large and not needed afterwards
            worst = self.ranked_layers(model)[0]
            log(f"sensitivity {model}: {len(layers)} layers in {time.time() - t0:.0f}s; "
                f"most sensitive {worst['layer']} ({worst['kind']}), drop {worst['drop']:.1f}")

    def mixed_tag(self, k: int) -> str:
        return f"mixed_minmax_keep{k:02d}"

    def mixed(self) -> None:
        for model in self.fcfg["sensitivity_models"]:
            prep = preprocessed_path(self.ctx.model_path(model, "fp32"))
            ranked = self.ranked_layers(model)
            for k in self.fcfg["mixed_precision_keep"]:
                tag, out = self.mixed_tag(k), self.path(model, self.mixed_tag(k))
                keep = [r["layer"] for r in ranked[:k]]
                if not out.exists():
                    exclude = sorted({node for layer in keep
                                      for node in analysis.float_unit(prep, layer)})
                    self.build(model, out, method="minmax", nodes_to_exclude=exclude)
                    not_float = [layer for layer in keep if not analysis.runs_in_float(out, layer)]
                    if not_float:
                        raise RuntimeError(f"{model} keep={k}: still quantized: {not_float}")
                log(f"mixed     {model} keep {k:2d} in FP32: top-1 "
                    f"{self.metrics(model, tag)['top1']:.1f}%")

    def ranges(self) -> None:
        calib = load_split(self.ctx, "calib")[0]
        rows = []
        for model in self.fcfg["models"]:
            prep = preprocessed_path(self.ctx.model_path(model, "fp32"))
            for row in analysis.activation_ranges(prep, analysis.stem_tensors(prep), calib,
                                                  self.cfg["runtime"]["eval_batch_size"]):
                rows.append({"model": model, **row})
        pd.DataFrame(rows).to_csv(self.out_dir / "stem_activation_ranges.csv", index=False)
        log(f"ranges: wrote {len(rows)} rows")

    def latency(self) -> None:
        for model in self.fcfg["sensitivity_models"]:
            targets = {"fp32": self.ctx.model_path(model, "fp32")}
            targets.update({self.mixed_tag(k): self.path(model, self.mixed_tag(k))
                            for k in self.fcfg["mixed_precision_keep"]})
            for tag, path in targets.items():
                out = self.cache / "latency" / f"{model}_{tag}.json"
                if out.exists():
                    continue
                data = benchmark_latency(self.ctx, path)
                out.write_text(json.dumps(data), encoding="utf-8")
                log(f"latency   {model}/{tag}: median {data['latency_median_ms']:.2f} ms")

    def collect(self) -> None:
        rows = [{"model": m, "recipe": tag, "description": desc, **self.metrics(m, tag)}
                for m in self.fcfg["models"] for tag, (desc, _) in ABLATION.items()]
        pd.DataFrame(rows).to_csv(self.out_dir / "ablation.csv", index=False)

        sens = [r | {"model": m} for m in self.fcfg["sensitivity_models"]
                for r in self.sensitivity_rows(m)]
        cols = ["model", "index", "layer", "kind", "block", "n", "fp32_top1", "top1", "drop",
                "top5", "agreement_fp32"]
        pd.DataFrame(sens)[cols].to_csv(self.out_dir / "layer_sensitivity.csv", index=False)

        mixed = []
        for model in self.fcfg["sensitivity_models"]:
            ranked = self.ranked_layers(model)
            for k in [None] + self.fcfg["mixed_precision_keep"]:
                tag = "fp32" if k is None else self.mixed_tag(k)
                path = self.ctx.model_path(model, "fp32") if k is None else self.path(model, tag)
                row = {"model": model, "setting": "FP32" if k is None else f"keep {k} in FP32",
                       "layers_kept_fp32": "" if k is None else k,
                       "kept_layers": "" if k is None else ";".join(r["layer"] for r in ranked[:k]),
                       **self.metrics(model, tag), "size_mb": round(path.stat().st_size / 2**20, 2)}
                if k is not None:
                    n_float, n_layers = analysis.count_float_layers(path)
                    row.update(fp32_layers_total=n_float, layers_total=n_layers)
                lat = self.cache / "latency" / f"{model}_{tag}.json"
                if lat.exists():
                    d = json.loads(lat.read_text())
                    row.update(latency_median_ms=round(d["latency_median_ms"], 3),
                               latency_p95_ms=round(d["latency_p95_ms"], 3))
                mixed.append(row)
        pd.DataFrame(mixed).to_csv(self.out_dir / "mixed_precision.csv", index=False)
        log(f"collect: wrote {self.out_dir.relative_to(ROOT).as_posix()}/")


STAGES = ["calibrate", "ablation", "sensitivity", "mixed", "ranges", "latency", "collect"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--stages", default=",".join(STAGES))
    args = ap.parse_args()
    ctx = make_context(load_config(ROOT / args.config))
    missing = [m for m in ctx.cfg["followup"]["models"] if not ctx.model_path(m, "fp32").exists()]
    if missing:
        sys.exit(f"FP32 models missing for {missing}. Run first: python scripts/run_all.py")
    study = Study(ctx)
    timings = []
    for stage in args.stages.split(","):
        t0 = time.time()
        log(f"=== follow-up stage: {stage} ===")
        getattr(study, stage.strip())()
        timings.append({"stage": stage, "minutes": round((time.time() - t0) / 60, 2)})
        log(f"=== {stage} finished in {timings[-1]['minutes']:.1f} min ===")
    log_path = study.out_dir / "timings.csv"
    pd.DataFrame(timings).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


if __name__ == "__main__":
    main()
