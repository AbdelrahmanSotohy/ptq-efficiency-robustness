"""Regenerate every table and figure from the CSV files in results/.

    python scripts/make_report.py                               # full results
    python scripts/make_report.py --config configs/smoke.yaml   # smoke-test results

Only results/*.csv are read; no model is run. Tables are written as Markdown to
results/tables/ and figures as PNG to figures/. For the full results, the tables in
README.md and report/technical_report.md are refreshed between their
<!-- table:NAME --> markers, so no number in the documents is typed by hand.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, FuncFormatter

from src.config import ROOT, load_config, make_context

MODEL_LABELS = {
    "mobilenet_v3_small": "MobileNetV3-Small",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
}
VARIANT_LABELS = {
    "fp32": "FP32",
    "fp16": "FP16",
    "int8_dynamic": "INT8 dynamic",
    "int8_static_pt": "INT8 static (per-tensor)",
    "int8_static_pc": "INT8 static (per-channel)",
    "int8_static_pc_pctl": "INT8 static (per-channel, percentile)",
    "pytorch_fp32": "PyTorch FP32 (attack source)",
}
CORRUPTION_LABELS = {
    "gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur",
    "brightness": "Brightness", "contrast": "Contrast", "jpeg": "JPEG",
}

# Three hues that stay distinguishable with colour-vision deficiencies; markers,
# line styles and hatching carry identity as well, so nothing relies on colour alone.
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
STYLE = {  # variant: (colour = number format, marker, line style)
    "fp32": (BLUE, "o", "-"),
    "fp16": (ORANGE, "X", "--"),
    "int8_dynamic": (AQUA, "^", ":"),
    "int8_static_pt": (AQUA, "s", "-."),
    "int8_static_pc": (AQUA, "D", "-"),
    "int8_static_pc_pctl": (AQUA, "P", (0, (5, 1.5))),
}
LAYER_COLORS = {"depthwise": BLUE, "pointwise": ORANGE, "squeeze-excitation": AQUA,
                "first/last layer": GRAY}
COLLAPSE_BELOW = 5.0  # clean top-1 (%) under which a variant is reported as collapsed


def setup_style() -> None:
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans") if f in installed)
    plt.rcParams.update({
        "font.family": font,
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def finish(fig, title: str, path: Path, bottom: float = 0.06) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, bottom, 1, 0.97))
    fig.savefig(path, metadata={"Software": None})  # no text metadata in the PNG
    plt.close(fig)


def variant_legend(fig, variants, with_lines=False, extra=()) -> None:
    handles = [Line2D([], [], color=STYLE[v][0], marker=STYLE[v][1], markersize=7,
                      linestyle=STYLE[v][2] if with_lines else "none", linewidth=2,
                      markeredgecolor="white", markeredgewidth=0.8, label=VARIANT_LABELS[v])
               for v in variants]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4),
               bbox_to_anchor=(0.5, -0.02), handlelength=3 if with_lines else 1)


def short_layer(name: str) -> str:
    """'/net/features/features.4/block/block.1/block.1.0/Conv' -> 'features.4/block.1.0'."""
    parts = [p for p in name.split("/")
             if p and p not in ("net", "features", "block", "classifier", "Conv", "Gemm")]
    return "/".join(p for i, p in enumerate(parts)
                    if i + 1 == len(parts) or not parts[i + 1].startswith(p + "."))


def layer_group(kind: str) -> str:
    return "first/last layer" if kind in ("first conv", "classifier") else kind


# --------------------------------------------------------------------------- tables
def write_table(df: pd.DataFrame, path: Path) -> None:
    # disable_numparse keeps the formatting chosen here (e.g. "95.0", not "95")
    path.write_text(df.to_markdown(index=False, disable_numparse=True) + "\n", encoding="utf-8")


def fmt(series, spec="{:.1f}"):
    return series.map(spec.format)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    """Replace model / variant ids by readable names and capitalise those columns."""
    out = df.copy()
    if "model" in out:
        out["model"] = out.model.map(MODEL_LABELS)
    if "variant" in out:
        out["variant"] = out.variant.map(VARIANT_LABELS)
    return out.rename(columns={"model": "Model", "variant": "Variant"})


def summary_table(res: Path, out: Path) -> None:
    """One compact row per model and variant, combining the three experiments."""
    eff = pd.read_csv(res / "efficiency.csv")
    corr = pd.read_csv(res / "corruption_summary.csv")
    adv = pd.read_csv(res / "adversarial.csv")
    pgd = adv[(adv.name == "pgd") & (adv.level == 1) & (adv.kind == "adversarial")]
    df = (eff.merge(corr[["model", "variant", "mean_corruption_top1"]], on=["model", "variant"])
          .merge(pgd[["model", "variant", "top1"]].rename(columns={"top1": "pgd1"}),
                 on=["model", "variant"]))
    write_table(labelled(pd.DataFrame({
        "model": df.model, "variant": df.variant,
        "Size (MB)": fmt(df.size_mb),
        "Clean top-1 (%)": fmt(df.top1),
        "Latency (ms)": fmt(df.latency_median_ms, "{:.2f}"),
        "Top-1 under corruptions (%)": fmt(df.mean_corruption_top1),
        "Top-1 under PGD ε=1/255 (%)": fmt(df.pgd1)})), out / "summary.md")


def main_tables(res: Path, cfg: dict, out: Path) -> None:
    eff = pd.read_csv(res / "efficiency.csv")
    write_table(labelled(pd.DataFrame({
        "model": eff.model, "variant": eff.variant,
        "Size (MB)": fmt(eff.size_mb),
        "Top-1 (%)": [f"{a:.1f} ± {c:.1f}"
                      for a, c in zip(eff.top1, eff.top1_ci95, strict=True)],
        "Top-5 (%)": fmt(eff.top5),
        "Agree w/ FP32 (%)": fmt(eff.agreement_fp32),
        "Latency median (ms)": fmt(eff.latency_median_ms, "{:.2f}"),
        "Latency p95 (ms)": fmt(eff.latency_p95_ms, "{:.2f}"),
        "Throughput b=1 (img/s)": fmt(eff.throughput_b1_img_s, "{:.0f}"),
        f"Throughput b={cfg['latency']['throughput_batch_size']} (img/s)":
            fmt(eff.throughput_batch_img_s, "{:.0f}"),
        "Model memory (MB)": fmt(eff.model_mem_mb, "{:.0f}"),
    })), out / "efficiency.md")

    corr = pd.read_csv(res / "corruption.csv")
    summ = pd.read_csv(res / "corruption_summary.csv")
    wide = corr.pivot_table(index=["model", "variant"], columns="name", values="top1",
                            aggfunc="mean", sort=False).reset_index()
    wide = summ.merge(wide, on=["model", "variant"])
    t = pd.DataFrame({"model": wide.model, "variant": wide.variant,
                      "Clean": fmt(wide.clean_top1)})
    for c in cfg["corruptions"]:
        t[CORRUPTION_LABELS[c]] = fmt(wide[c])
    t["Mean corrupted"] = fmt(wide.mean_corruption_top1)
    # a relative drop says nothing about a model that already fails on clean images
    t["Relative drop (%)"] = [f"{d:.1f}" if c >= COLLAPSE_BELOW else "n/a (collapsed)"
                              for d, c in zip(wide.relative_drop_pct, wide.clean_top1,
                                              strict=True)]
    write_table(labelled(t), out / "corruption.md")

    sev = corr.assign(col=corr.name.map(CORRUPTION_LABELS) + " s" + corr.level.astype(str))
    sev = sev.pivot_table(index=["model", "variant"], columns="col", values="top1", sort=False)
    write_table(labelled(sev.map("{:.1f}".format).reset_index()),
                out / "corruption_by_severity.md")

    per_class = pd.read_csv(res / "per_class_fp32.csv").rename(columns=MODEL_LABELS)
    for col in per_class.columns[1:]:
        per_class[col] = fmt(per_class[col], "{:.0f}")
    write_table(per_class.rename(columns={"class": "Class"}), out / "per_class_fp32.md")

    if (res / "adversarial.csv").exists():
        adv = pd.read_csv(res / "adversarial.csv")
        a = adv[adv.kind == "adversarial"]
        a = a.assign(col=a.name.str.upper() + " ε=" + a.param)
        wide = a.pivot_table(index=["model", "variant"], columns="col", values="top1",
                             sort=False).map("{:.1f}".format)
        clean = adv[adv.kind == "clean"].set_index(["model", "variant"]).top1
        wide.insert(0, "Clean", clean.reindex(wide.index).map("{:.1f}".format))
        write_table(labelled(wide.reset_index()), out / "adversarial.md")


def followup_tables(fdir: Path, cfg: dict, out: Path) -> None:
    abl = pd.read_csv(fdir / "ablation.csv")
    wide = abl.pivot(index="description", columns="model", values="top1") \
        .reindex(abl.description.unique())[cfg["followup"]["models"]]
    write_table(wide.map("{:.1f}".format).rename(columns=MODEL_LABELS)
                .rename_axis("Recipe (top-1 %)").reset_index(), out / "followup_ablation.md")

    sens = pd.read_csv(fdir / "layer_sensitivity.csv")
    sens["group"] = sens.kind.map(layer_group)
    by_type = sens.groupby(["model", "group"], sort=False).agg(
        layers=("drop", "size"), mean_drop=("drop", "mean"), max_drop=("drop", "max"))
    by_type = by_type.reset_index()
    write_table(labelled(pd.DataFrame({
        "model": by_type.model, "Layer type": by_type.group, "Layers": by_type.layers,
        "Mean drop (points)": fmt(by_type.mean_drop, "{:.2f}"),
        "Largest drop (points)": fmt(by_type.max_drop)})), out / "layer_sensitivity_by_type.md")

    top = (sens.sort_values(["model", "drop", "agreement_fp32"], ascending=[True, False, True])
           .groupby("model", sort=False).head(5))
    top = top.set_index("model").loc[[m for m in cfg["followup"]["sensitivity_models"]]]
    top = top.reset_index()
    write_table(labelled(pd.DataFrame({
        "model": top.model, "Layer": top.layer.map(short_layer), "Type": top.kind,
        "Top-1 with only this layer in INT8": fmt(top.top1),
        "Drop (points)": fmt(top["drop"])})), out / "layer_sensitivity_top.md")

    if (fdir / "stem_activation_ranges.csv").exists():
        st = pd.read_csv(fdir / "stem_activation_ranges.csv")
        st = st[st.tensor == "first conv output"]
        write_table(labelled(pd.DataFrame({
            "model": st.model,
            "Range (min, max)": [f"{lo:.1f} to {hi:.1f}"
                                 for lo, hi in zip(st["min"], st["max"], strict=True)],
            "8-bit step": fmt(st.int8_step, "{:.3f}"),
            "Largest channel max": fmt(st.largest_channel_absmax),
            "Median channel max": fmt(st.median_channel_absmax, "{:.2f}"),
            "Range / median channel": fmt(st.range_over_median_channel, "{:.0f}×"),
            "Live channels below one step": [
                f"{b} of {c - d}" for b, c, d in zip(st.live_channels_below_one_step,
                                                     st.channels, st.dead_channels,
                                                     strict=True)],
            "Dead channels": st.dead_channels.astype(str)})), out / "stem_ranges.md")

    mixed = pd.read_csv(fdir / "mixed_precision.csv")
    cols = {"model": mixed.model, "Setting": mixed.setting, "Top-1 (%)": fmt(mixed.top1),
            "Agree w/ FP32 (%)": fmt(mixed.agreement_fp32), "Size (MB)": fmt(mixed.size_mb)}
    if "latency_median_ms" in mixed:
        cols["Latency median (ms)"] = fmt(mixed.latency_median_ms, "{:.2f}")
    write_table(labelled(pd.DataFrame(cols)), out / "mixed_precision.md")


# -------------------------------------------------------------------------- figures
def pareto_front(xs, ys):
    """Points for which no other point is both cheaper (smaller x) and more accurate."""
    front, best = [], -1.0
    for x, y in sorted(zip(xs, ys, strict=True)):
        if y > best:
            front.append((x, y))
            best = y
    return front


def fig_tradeoff(eff, cfg, xcol, xlabel, title, path, logx) -> None:
    """One panel per model: clean top-1 accuracy against a cost (latency or size)."""
    models = cfg["models"]
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.4), sharey=True)
    for ax, model in zip(axes, models, strict=True):
        d = eff[eff.model == model]
        fx, fy = zip(*pareto_front(d[xcol], d.top1), strict=True)
        ax.plot(fx, fy, color=AXIS, linewidth=1.5, drawstyle="steps-post", zorder=1)
        for _, r in d.iterrows():
            color, marker, _ = STYLE[r.variant]
            ax.scatter(r[xcol], r.top1, s=80, color=color, marker=marker,
                       edgecolor="white", linewidth=1.0, zorder=3)
        if logx:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            # label 2 and 5 between powers of ten so a narrow range still has ticks
            ax.xaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else ""))
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel(xlabel)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Clean top-1 accuracy (%)")
    front = Line2D([], [], color=AXIS, linewidth=1.5, label="Pareto front")
    variant_legend(fig, cfg["variants"], extra=[front])
    finish(fig, title, path, bottom=0.12)


def fig_corruption_drop(res, cfg, path, int8_variants) -> None:
    """Accuracy lost under each corruption (mean over severities): FP32 vs INT8 variants."""
    corr = pd.read_csv(res / "corruption.csv")
    clean = pd.read_csv(res / "efficiency.csv").set_index(["model", "variant"]).top1
    models, names = cfg["models"], list(cfg["corruptions"])
    int8 = [v for v in int8_variants if v in cfg["variants"]]
    bars = [("fp32", BLUE, None)] + [(v, AQUA, h) for v, h in zip(int8, (None, "////"),
                                                                   strict=False)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.6), sharey=True)
    width = 0.8 / len(bars) - 0.03
    for ax, model in zip(axes, models, strict=True):
        for k, (variant, color, hatch) in enumerate(bars):
            d = corr[(corr.model == model) & (corr.variant == variant)]
            drop = clean[(model, variant)] - d.groupby("name").top1.mean().reindex(names)
            xs = [i + (k - (len(bars) - 1) / 2) * (width + 0.03) for i in range(len(names))]
            ax.bar(xs, drop, width=width, color=color, hatch=hatch, edgecolor="white",
                   linewidth=0)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([CORRUPTION_LABELS[n].replace(" ", "\n") for n in names], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{MODEL_LABELS[model]}\n", loc="left")
        ax.text(0, 1.02, "clean (legend order): "
                + " / ".join(f"{clean[(model, v)]:.1f}%" for v, _, _ in bars),
                transform=ax.transAxes, fontsize=8, color=INK2)
    axes[0].set_ylabel("Accuracy drop from clean (points)")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="white", linewidth=0,
                     label=VARIANT_LABELS[v]) for v, c, h in bars]
    fig.legend(handles=handles, loc="lower center", ncol=len(bars), bbox_to_anchor=(0.5, -0.02))
    finish(fig, "Accuracy drop per corruption, averaged over three severities", path)


def fig_adversarial(res, cfg, path) -> None:
    """Top-1 accuracy against the attack budget, one line per variant (transfer attack)."""
    adv = pd.read_csv(res / "adversarial.csv")
    adv = adv[adv.variant.isin(cfg["variants"])]
    attacks = [a for a in ("fgsm", "pgd") if (adv.name == a).any()]
    models = cfg["models"]
    fig, axes = plt.subplots(len(attacks), len(models), squeeze=False, sharey=True, sharex=True,
                             figsize=(3.1 * len(models), 2.7 * len(attacks) + 0.8))
    for i, attack in enumerate(attacks):
        for j, model in enumerate(models):
            ax = axes[i][j]
            d = adv[adv.model == model]
            subset = d[(d.kind == "clean_subset") & (d.name == attack)]
            zero = subset if len(subset) else d[d.kind == "clean"]  # the eps = 0 point
            for variant in cfg["variants"]:
                color, marker, ls = STYLE[variant]
                pts = pd.concat([zero[zero.variant == variant],
                                 d[(d.name == attack) & (d.variant == variant)]])
                pts = pts.sort_values("level")
                ax.plot(pts.level, pts.top1, color=color, marker=marker, linestyle=ls,
                        linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=0.8)
            ax.set_xticks([0] + cfg["attacks"]["epsilons"])
            ax.set_ylim(-3, 103)
            n = int(d[d.name == attack].n.iloc[0])
            ax.set_title(f"{MODEL_LABELS[model]}: {attack.upper()} (n={n})", fontsize=9)
            if i == len(attacks) - 1:
                ax.set_xlabel("Perturbation budget ε (×1/255)")
        axes[i][0].set_ylabel("Top-1 accuracy (%)")
    variant_legend(fig, cfg["variants"], with_lines=True)
    finish(fig, "Accuracy under transfer attacks crafted on the FP32 PyTorch model", path,
           bottom=0.09)


ABLATION_GROUPS = {  # recipe: (short label, colour, hatch)
    "weights_only_pt": ("Weights only, per-tensor", BLUE, "////"),
    "weights_only_pc": ("Weights only, per-channel", BLUE, None),
    "activations_only": ("Activations only, MinMax", ORANGE, None),
    "w8a8_pt_minmax": ("Both, per-tensor, MinMax", AQUA, "////"),
    "w8a8_pc_minmax": ("Both, per-channel, MinMax", AQUA, None),
    "w8a8_pc_entropy": ("Both, per-channel, entropy", AQUA, None),
    "w8a8_pc_percentile": ("Both, per-channel, percentile", AQUA, None),
    "w8a8_pc_minmax_conv_only": ("Both, Conv/Gemm only, MinMax", AQUA, None),
}


def fig_ablation(fdir, cfg, path) -> None:
    """Which part of INT8 breaks the model: weights, activations, calibration."""
    abl = pd.read_csv(fdir / "ablation.csv")
    models = cfg["followup"]["models"]
    recipes = [r for r in ABLATION_GROUPS if r in set(abl.recipe)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.9), sharey=True)
    for ax, model in zip(axes, models, strict=True):
        d = abl[abl.model == model].set_index("recipe")
        ys = range(len(recipes))[::-1]
        for y, r in zip(ys, recipes, strict=True):
            _, color, hatch = ABLATION_GROUPS[r]
            ax.barh(y, d.loc[r, "top1"], height=0.7, color=color, hatch=hatch,
                    edgecolor="white", linewidth=0)
            value = d.loc[r, "top1"]
            if value > 15:  # inside the bar, clear of the FP32 reference line
                ax.text(value - 1.5, y, f"{value:.1f}", va="center", ha="right", fontsize=7.5,
                        color="white", fontweight="bold")
            else:
                ax.text(value + 1.5, y, f"{value:.1f}", va="center", fontsize=7.5, color=INK2)
        ax.axvline(d.loc["fp32", "top1"], color=INK2, linestyle="--", linewidth=1)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([ABLATION_GROUPS[r][0] for r in recipes])
        ax.set_xlim(0, 105)
        ax.grid(axis="y", visible=False)
        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Top-1 accuracy (%)")
    handles = [Patch(facecolor=BLUE, label="INT8 weights only"),
               Patch(facecolor=ORANGE, label="INT8 activations only"),
               Patch(facecolor=AQUA, label="INT8 weights and activations"),
               Patch(facecolor=GRAY, hatch="////", edgecolor="white", label="per-tensor weights"),
               Line2D([], [], color=INK2, linestyle="--", label="FP32")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    finish(fig, "What breaks static INT8: weights, activations or calibration", path, bottom=0.08)


def fig_layer_sensitivity(fdir, cfg, path) -> None:
    """Accuracy drop when only one layer is quantized, for every layer in graph order."""
    sens = pd.read_csv(fdir / "layer_sensitivity.csv")
    models = cfg["followup"]["sensitivity_models"]
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 2.5 * len(models) + 0.6))
    for ax, model in zip(axes, models, strict=True):
        d = sens[sens.model == model]
        colors = [LAYER_COLORS[layer_group(k)] for k in d.kind]
        ax.bar(d["index"], d["drop"], width=0.8, color=colors)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        top = d.nlargest(3, "drop")
        lines = [f"{rank}. {short_layer(r.layer)} ({r.kind}): −{r['drop']:.1f}"
                 for rank, (_, r) in enumerate(top.iterrows(), 1)]
        ax.text(0.99, 0.95, "\n".join(["Most sensitive layers", *lines]), transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=INK2, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=GRID))
        for rank, (_, r) in enumerate(top.iterrows(), 1):
            ax.annotate(str(rank), (r["index"], r["drop"]), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                        color=INK, fontweight="bold")
        ax.set_xlim(-1, len(d))
        ax.grid(axis="x", visible=False)
        fp32 = d.fp32_top1.iloc[0]
        ax.set_title(f"{MODEL_LABELS[model]} (FP32 top-1 {fp32:.1f}%)")
        ax.set_ylabel("Drop (points)")
    axes[-1].set_xlabel("Layer, in network order (input → output)")
    handles = [Patch(facecolor=c, label=k) for k, c in LAYER_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    finish(fig, "Accuracy drop when only one layer is quantized to INT8 "
                "(per-channel weights, MinMax activations)", path, bottom=0.05)


def fig_mixed_precision(fdir, cfg, path) -> None:
    """Accuracy (and latency, when measured) as the most sensitive layers move back to FP32."""
    mixed = pd.read_csv(fdir / "mixed_precision.csv")
    models = cfg["followup"]["sensitivity_models"]
    rows = [("top1", "Top-1 accuracy (%)")]
    if "latency_median_ms" in mixed and mixed.latency_median_ms.notna().all():
        rows.append(("latency_median_ms", "Median latency (ms)"))
    fig, axes = plt.subplots(len(rows), len(models), squeeze=False, sharex=True,
                             figsize=(3.6 * len(models), 2.8 * len(rows) + 0.6))
    for j, model in enumerate(models):
        d = mixed[mixed.model == model]
        ref, curve = d[d.setting == "FP32"].iloc[0], d[d.setting != "FP32"]
        xs = range(len(curve))
        for i, (col, label) in enumerate(rows):
            ax = axes[i][j]
            ax.axhline(ref[col], color=INK2, linestyle="--", linewidth=1)
            ax.plot(xs, curve[col], color=AQUA, marker="D", linewidth=2, markersize=6,
                    markeredgecolor="white")
            span = ax.get_ylim()[1] if col != "top1" else 100
            for x, v in zip(xs, curve[col], strict=True):
                # labels go below points that sit just under the reference line
                below = 0 < ref[col] - v < 0.12 * span or 0 <= v - ref[col] < 0.05 * span
                ax.annotate(f"{v:.1f}" if col == "top1" else f"{v:.2f}", (x, v),
                            xytext=(0, -13 if below else 6), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK2)
            if col == "top1":
                ax.set_ylim(-3, 103)
                ax.set_title(MODEL_LABELS[model])
            else:
                ax.set_ylim(0, max(curve[col].max(), ref[col]) * 1.25)
            ax.set_xticks(list(xs))
            ax.set_xticklabels([str(int(k)) for k in curve.layers_kept_fp32])
            if j == 0:
                ax.set_ylabel(label)
            if i == len(rows) - 1:
                ax.set_xlabel("Most sensitive layers kept in FP32")
    handles = [Line2D([], [], color=AQUA, marker="D", linewidth=2,
                      label="INT8 (per-channel, MinMax) with k layers in FP32"),
               Line2D([], [], color=INK2, linestyle="--", label="FP32 model")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    finish(fig, "Mixed precision: keeping the most sensitive layers in FP32", path, bottom=0.1)


# ------------------------------------------------------------------------ documents
def inject_tables(doc: Path, tables_dir: Path) -> None:
    """Replace the text between <!-- table:NAME --> markers by results/tables/NAME.md."""
    text = doc.read_text(encoding="utf-8")

    def repl(m):
        table = (tables_dir / f"{m.group(1)}.md").read_text(encoding="utf-8").strip()
        return f"<!-- table:{m.group(1)} -->\n{table}\n<!-- /table:{m.group(1)} -->"

    new = re.sub(r"<!-- table:(\w+) -->.*?<!-- /table:\1 -->", repl, text, flags=re.S)
    if new != text:
        doc.write_text(new, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config)
    ctx = make_context(cfg)
    res, figs = ctx.results_dir, ctx.figures_dir
    tables = res / "tables"
    tables.mkdir(exist_ok=True)

    setup_style()
    main_tables(res, cfg, tables)
    if (res / "adversarial.csv").exists():
        summary_table(res, tables)
    eff = pd.read_csv(res / "efficiency.csv")
    fig_tradeoff(eff, cfg, "latency_median_ms",
                 f"Median latency, batch 1, {cfg['latency']['threads']} threads (ms, log scale)",
                 "Accuracy vs. CPU latency", figs / "accuracy_vs_latency.png", logx=True)
    fig_tradeoff(eff, cfg, "size_mb", "Model file size (MB)",
                 "Accuracy vs. model size", figs / "accuracy_vs_size.png", logx=False)
    fig_corruption_drop(res, cfg, figs / "corruption_drop.png",
                        ["int8_static_pc", "int8_static_pc_pctl"])
    if (res / "adversarial.csv").exists():
        fig_adversarial(res, cfg, figs / "accuracy_vs_epsilon.png")

    fdir = res / "followup"
    if (fdir / "mixed_precision.csv").exists():
        followup_tables(fdir, cfg, tables)
        fig_ablation(fdir, cfg, figs / "int8_ablation.png")
        fig_layer_sensitivity(fdir, cfg, figs / "layer_sensitivity.png")
        fig_mixed_precision(fdir, cfg, figs / "mixed_precision.png")

    if res == ROOT / "results":
        for doc in (ROOT / "README.md", ROOT / "report" / "technical_report.md"):
            if doc.exists():
                inject_tables(doc, tables)
    print(f"Tables: {tables.relative_to(ROOT).as_posix()}/   "
          f"Figures: {figs.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
