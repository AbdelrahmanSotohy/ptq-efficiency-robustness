"""Experiment stages. Each stage caches its outputs, so re-runs skip finished work.

  export       FP32 ONNX export and all compressed variants
  latency      batch-1 latency, throughput and memory, one fresh process per model file
  accuracy     clean and corrupted images -> predictions of every variant
  adversarial  FGSM / PGD on the PyTorch FP32 model -> predictions of every variant
  collect      cached predictions and timings -> CSV files in results/

Only top-5 predictions are cached; every reported number is recomputed from them.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.config import ROOT, Context
from src.data import corruptions
from src.data.imagenette import CLASSES, first_k_per_class, load_split, to_model_input
from src.eval import env
from src.eval.ort_runner import make_session, predict_top5

TORCH_REF = "pytorch_fp32"  # the PyTorch model the attacks are crafted on


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _record_time(ctx: Context, stage, model, variant, what, items, seconds) -> None:
    """Append a row to results/timings.csv (used for runtime estimates)."""
    path = ctx.results_dir / "timings.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["stage", "model", "variant", "what", "items", "seconds"])
        writer.writerow([stage, model, variant, what, items, round(seconds, 3)])


def _save_preds(path, preds) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, preds)


def _weights_dir(ctx: Context):
    return ROOT / ctx.cfg["paths"]["models_dir"] / "torch_weights"


# --------------------------------------------------------------------------- export
def stage_export(ctx: Context) -> None:
    from src.models.zoo import export_fp32
    from src.quantization.variants import build_variant

    cfg, calib = ctx.cfg, None
    for model in cfg["models"]:
        fp32 = ctx.model_path(model, "fp32")
        if not fp32.exists():
            t0 = time.time()
            diff = export_fp32(model, fp32, cfg["export"]["opset"], _weights_dir(ctx))
            log(f"export  {model}: FP32 ONNX written, max |PyTorch - ORT| logit diff = {diff:.2e}")
            _record_time(ctx, "export", model, "fp32", "export", 1, time.time() - t0)
        for variant in cfg["variants"]:
            out = ctx.model_path(model, variant)
            if variant == "fp32" or out.exists():
                continue
            if variant.startswith("int8_static") and calib is None:
                calib = load_split(ctx, "calib")[0]
            t0 = time.time()
            build_variant(variant, fp32, out, calib, cfg["quantization"])
            log(f"export  {model}: built {variant} ({out.stat().st_size / 2**20:.1f} MB, "
                f"{time.time() - t0:.0f}s)")
            _record_time(ctx, "export", model, variant, "build", 1, time.time() - t0)


# ------------------------------------------------------------------------- accuracy
def corruption_conditions(cfg: dict) -> list[tuple]:
    """[(condition id, corruption name, severity 1..3, parameter value)]"""
    return [(f"corr-{name}-s{i + 1}", name, i + 1, level)
            for name, levels in cfg["corruptions"].items()
            for i, level in enumerate(levels)]


def _run_variants(ctx, model, condition, images, sessions, timing) -> None:
    """Predict `images` with every variant of `model` that has no cached result yet."""
    rt = ctx.cfg["runtime"]
    for variant in ctx.cfg["variants"]:
        out = ctx.pred_path(model, condition, variant)
        if out.exists():
            continue
        if variant not in sessions:
            # several sessions stay open, so idle threads must not spin
            sessions[variant] = make_session(ctx.model_path(model, variant),
                                             rt["eval_threads"], spinning=False)
        t0 = time.time()
        _save_preds(out, predict_top5(sessions[variant], images, rt["eval_batch_size"]))
        secs, n = timing.get(variant, (0.0, 0))
        timing[variant] = (secs + time.time() - t0, n + len(images))


def _flush_timing(ctx, stage, model, timing) -> None:
    for variant, (secs, n) in timing.items():
        _record_time(ctx, stage, model, variant, "inference_images", n, secs)
        log(f"{stage:<12}{model}/{variant}: {n} images in {secs:.0f}s "
            f"({1e3 * secs / n:.1f} ms/image)")


def stage_accuracy(ctx: Context) -> None:
    cfg = ctx.cfg
    images, _, _ = load_split(ctx, "eval")
    conditions = [("clean", None, None, None)] + corruption_conditions(cfg)
    for model in cfg["models"]:
        sessions, timing = {}, {}
        for i, (cond, name, _, level) in enumerate(conditions):
            if all(ctx.pred_path(model, cond, v).exists() for v in cfg["variants"]):
                continue
            # the seed depends on the condition only, so all models see identical noise
            x = images if name is None else corruptions.apply(images, name, level, cfg["seed"] + i)
            _run_variants(ctx, model, cond, x, sessions, timing)
        _flush_timing(ctx, "accuracy", model, timing)


# ---------------------------------------------------------------------- adversarial
def adversarial_conditions(cfg: dict) -> list[tuple]:
    """[(condition id, attack name, eps in units of 1/255)]"""
    attacks = cfg["attacks"]
    return [(f"adv-{name}-eps{eps}", name, eps)
            for name in ("fgsm", "pgd") if attacks[name]["enabled"]
            for eps in attacks["epsilons"]]


def attack_indices(cfg: dict, attack: str, n_images: int) -> np.ndarray:
    """Evaluation images an attack runs on: all, or `attacks.<name>.per_class` per class."""
    per_class = cfg["dataset"]["eval_per_class"]
    k = cfg["attacks"].get(attack, {}).get("per_class") or per_class
    return first_k_per_class(n_images, per_class, k)


def stage_adversarial(ctx: Context) -> None:
    import torch

    from src.attacks.gradient import fgsm, pgd, to_uint8_images
    from src.models.zoo import load_torch_model

    cfg, acfg = ctx.cfg, ctx.cfg["attacks"]
    all_images, all_labels, _ = load_split(ctx, "eval")
    bs = acfg["batch_size"]

    def torch_top5(net, imgs):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                logits = net(torch.from_numpy(to_model_input(imgs[i:i + bs])))
                out.append(logits.topk(5, dim=1).indices.numpy())
        return np.concatenate(out).astype(np.int16)

    for model in cfg["models"]:
        todo = [c for c in adversarial_conditions(cfg)
                if not all(ctx.pred_path(model, c[0], v).exists()
                           for v in cfg["variants"] + [TORCH_REF])]
        clean_ref = ctx.pred_path(model, "clean", TORCH_REF)
        if not todo and clean_ref.exists():
            continue
        net = load_torch_model(model, _weights_dir(ctx))
        if not clean_ref.exists():
            _save_preds(clean_ref, torch_top5(net, all_images))

        sessions, timing = {}, {}
        for cond, attack, eps_int in todo:
            idx = attack_indices(cfg, attack, len(all_images))
            images, y_all = all_images[idx], torch.from_numpy(all_labels[idx])
            eps = eps_int / 255.0
            gen = torch.Generator().manual_seed(cfg["seed"] + eps_int)  # PGD random start
            t0, adv = time.time(), []
            for i in range(0, len(images), bs):
                x = torch.from_numpy(to_model_input(images[i:i + bs]))
                y = y_all[i:i + bs]
                if attack == "fgsm":
                    x_adv = fgsm(net, x, y, eps)
                else:
                    p = acfg["pgd"]
                    x_adv = pgd(net, x, y, eps, p["steps"], p["step_size_factor"] * eps, gen)
                adv.append(to_uint8_images(x_adv))
            adv = np.concatenate(adv)
            secs = time.time() - t0
            _record_time(ctx, "adversarial", model, TORCH_REF, f"generate_{attack}", len(adv),
                         secs)

            linf = int(np.abs(adv.astype(np.int16) - images.astype(np.int16)).max())
            assert linf <= eps_int, f"{cond}: L-inf {linf} > budget {eps_int}"
            log(f"attack  {model}/{cond}: generated in {secs:.0f}s (max pixel change {linf}/255)")

            # Adversarial images are large, so only predictions on them are stored.
            _run_variants(ctx, model, cond, adv, sessions, timing)
            ref_path, ref_preds = ctx.pred_path(model, cond, TORCH_REF), torch_top5(net, adv)
            if ref_path.exists():
                # Regenerated after a variant was added: must match the earlier images.
                changed = int((np.load(ref_path)[:, 0] != ref_preds[:, 0]).sum())
                log(f"attack  {model}/{cond}: regenerated; source-model predictions that "
                    f"differ from the cached run: {changed} of {len(ref_preds)}")
            _save_preds(ref_path, ref_preds)
        _flush_timing(ctx, "adversarial", model, timing)


# -------------------------------------------------------------------------- latency
def benchmark_latency(ctx: Context, model_path) -> dict:
    """Latency, throughput and memory of one model file, measured in a fresh process."""
    lat = ctx.cfg["latency"]
    load_split(ctx, "eval")  # the worker reads the cached image array
    cmd = [sys.executable, "-m", "src.eval.latency_worker",
           "--model", str(model_path),
           "--images", str(ctx.cache_dir / "eval_images.npy"),
           "--threads", str(lat["threads"]),
           "--warmup", str(lat["warmup_runs"]), "--runs", str(lat["timed_runs"]),
           "--tp-batch", str(lat["throughput_batch_size"]),
           "--tp-runs", str(lat["throughput_runs"])]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def stage_latency(ctx: Context) -> None:
    cfg, lat = ctx.cfg, ctx.cfg["latency"]
    out_dir = ctx.cache_dir / "latency"
    out_dir.mkdir(exist_ok=True)
    for model in cfg["models"]:
        for variant in cfg["variants"]:
            out = out_dir / f"{model}_{variant}.json"
            if out.exists():
                continue
            t0 = time.time()
            data = benchmark_latency(ctx, ctx.model_path(model, variant))
            out.write_text(json.dumps(data), encoding="utf-8")
            _record_time(ctx, "latency", model, variant, "benchmark", 1, time.time() - t0)
            log(f"latency {model}/{variant}: median {data['latency_median_ms']:.2f} ms, "
                f"p95 {data['latency_p95_ms']:.2f} ms, "
                f"{data['throughput_batch_img_s']:.0f} img/s at batch "
                f"{lat['throughput_batch_size']}, model memory {data['model_mem_mb']:.0f} MB")


# -------------------------------------------------------------------------- collect
def accuracy_metrics(preds, labels, ref_preds) -> dict:
    """Top-1/top-5 accuracy (%), 95% interval half-width, and top-1 agreement with a reference."""
    n = len(labels)
    top1 = float((preds[:, 0] == labels).mean())
    return {
        "n": n,
        "top1": round(100 * top1, 2),
        "top5": round(100 * float((preds == labels[:, None]).any(axis=1).mean()), 2),
        "top1_ci95": round(100 * 1.96 * (top1 * (1 - top1) / n) ** 0.5, 2),
        "agreement_fp32": round(100 * float((preds[:, 0] == ref_preds[:, 0]).mean()), 2),
    }


def stage_collect(ctx: Context) -> None:
    cfg = ctx.cfg
    _, labels, files = load_split(ctx, "eval")
    res = ctx.results_dir

    conds = [("clean", "clean", "clean", 0, "")]
    conds += [(c, "corruption", name, sev, lvl)
              for c, name, sev, lvl in corruption_conditions(cfg)]
    conds += [(c, "adversarial", atk, eps, f"{eps}/255")
              for c, atk, eps in adversarial_conditions(cfg)]

    rows = []
    for model in cfg["models"]:
        for cond, kind, name, level, param in conds:
            ref_path = ctx.pred_path(model, cond, "fp32")
            if not ref_path.exists():
                continue
            ref = np.load(ref_path)
            y = labels[attack_indices(cfg, name, len(labels))] if kind == "adversarial" else labels
            for variant in cfg["variants"] + [TORCH_REF]:
                p = ctx.pred_path(model, cond, variant)
                if p.exists():
                    rows.append({"model": model, "variant": variant, "condition": cond,
                                 "kind": kind, "name": name, "level": level, "param": param,
                                 **accuracy_metrics(np.load(p), y, ref)})

    # When an attack uses a subset, clean accuracy on that same subset is the eps = 0 point.
    for model in cfg["models"]:
        for attack in sorted({a for _, a, _ in adversarial_conditions(cfg)}):
            idx = attack_indices(cfg, attack, len(labels))
            ref_path = ctx.pred_path(model, "clean", "fp32")
            if len(idx) == len(labels) or not ref_path.exists():
                continue
            ref = np.load(ref_path)[idx]
            for variant in cfg["variants"] + [TORCH_REF]:
                p = ctx.pred_path(model, "clean", variant)
                if p.exists():
                    rows.append({"model": model, "variant": variant,
                                 "condition": f"clean-{attack}-subset", "kind": "clean_subset",
                                 "name": attack, "level": 0, "param": "",
                                 **accuracy_metrics(np.load(p)[idx], labels[idx], ref)})

    acc = pd.DataFrame(rows)
    acc.to_csv(res / "accuracy_all.csv", index=False)
    onnx_acc = acc[acc.variant != TORCH_REF]
    clean = onnx_acc[onnx_acc.kind == "clean"].set_index(["model", "variant"])

    # Experiment 1: efficiency
    eff = []
    for model in cfg["models"]:
        for variant in cfg["variants"]:
            row = {"model": model, "variant": variant}
            mp = ctx.model_path(model, variant)
            if mp.exists():
                row["size_mb"] = round(mp.stat().st_size / 2 ** 20, 2)
            if (model, variant) in clean.index:
                c = clean.loc[(model, variant)]
                row.update(top1=c.top1, top5=c.top5, top1_ci95=c.top1_ci95,
                           agreement_fp32=c.agreement_fp32)
            lp = ctx.cache_dir / "latency" / f"{model}_{variant}.json"
            if lp.exists():
                row.update({k: round(v, 3) for k, v in json.loads(lp.read_text()).items()})
            eff.append(row)
    pd.DataFrame(eff).to_csv(res / "efficiency.csv", index=False)

    # Experiment 2: corruptions
    corr = onnx_acc[onnx_acc.kind == "corruption"]
    corr.to_csv(res / "corruption.csv", index=False)
    if len(corr):
        summ = corr.groupby(["model", "variant"], sort=False).top1.mean().round(2) \
                   .rename("mean_corruption_top1").reset_index()
        summ["clean_top1"] = [clean.loc[(m, v)].top1
                              for m, v in zip(summ.model, summ.variant, strict=True)]
        # left empty when clean accuracy is exactly zero
        summ["relative_drop_pct"] = (100 * (summ.clean_top1 - summ.mean_corruption_top1)
                                     / summ.clean_top1.where(summ.clean_top1 > 0)).round(2)
        summ.to_csv(res / "corruption_summary.csv", index=False)

    # Experiment 3: adversarial, with clean rows as the eps = 0 point
    adv = acc[acc.kind.isin(["clean", "clean_subset", "adversarial"])]
    if (adv.kind == "adversarial").any():
        adv.to_csv(res / "adversarial.csv", index=False)

    per_class = {"class": [n for _, _, n in CLASSES]}
    for model in cfg["models"]:
        p = ctx.pred_path(model, "clean", "fp32")
        if p.exists():
            top1 = np.load(p)[:, 0]
            per_class[model] = [round(100 * float((top1[labels == i] == i).mean()), 1)
                                for _, i, _ in CLASSES]
    pd.DataFrame(per_class).to_csv(res / "per_class_fp32.csv", index=False)

    pd.DataFrame({"file": files, "imagenet_label": labels}).to_csv(
        res / "eval_subset.csv", index=False)
    info = env.collect()
    info["config"] = cfg
    info["imagenette_classes"] = [{"wnid": w, "imagenet_index": i, "name": n}
                                  for w, i, n in CLASSES]
    (res / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"collect: wrote CSV files to {res.relative_to(ROOT).as_posix()}/")


STAGES = {
    "export": stage_export,
    "latency": stage_latency,  # early: short, and best measured on an idle machine
    "accuracy": stage_accuracy,
    "adversarial": stage_adversarial,
    "collect": stage_collect,
}
