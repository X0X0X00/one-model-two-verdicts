#!/usr/bin/env python
"""Figures from one passk_report.py --out JSON, as PNGs (matplotlib, Agg backend).

python scripts/plot_passk.py $GRPO_PASSK_DATA/analysis/main.json [--out-dir DIR] [--models TAG ...]

- passk_curves.png: pass@k against k (log2 axis) per stratum, the base in black, the guessing floor dashed and,
  with a template prior, its sampler dash-dotted and the greedy template list dotted;
- d_k.png: d_k = model - ref with its simultaneous 95% band, one row per model. A report with claim_k_max (passk_report
  since 11/21) is drawn up to k = n/2 only and titled with what the band certifies there (decision rule 3: ahead /
  behind ranges, certified crossover); the point crossover k* is shown only for older reports;
- steps.png: pass@1, pass@K and the above-luck fraction against training step for tags named <prefix>-<step>, with the
  base at step 0. K is the largest n that every point of a run shares (intermediate checkpoints get n = 64), and
  pass@n of the points sampled with the largest n is drawn dotted with open markers;
- kernel.png: the transition table, grouped bars per bin of the kernel base's solve rate.
A figure holds at most 8 models, one colour each in a fixed order; more spill into passk_curves_2.png and so on.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from grpo_passk.passk import AHEAD_THROUGHOUT, NEVER_AHEAD, default_ks

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e4e3df"
SHORT = {NEVER_AHEAD: "never ahead", AHEAD_THROUGHOUT: "ahead throughout"}
STEP_TAG = re.compile(r"(?P<prefix>.+)-(?P<step>\d+)")
WIDTH = 4.2  # inches per stratum column


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def families(report, tags=None):
    """{prefix: [(step, tag), ...]} for the tags named <prefix>-<step>, leaving out the base samples."""
    skip = {report["base"], report.get("base2"), report.get("kernel_base")}
    out = {}
    for tag in tags or report["models"]:
        m = STEP_TAG.fullmatch(tag)
        if m and tag not in skip:
            out.setdefault(m["prefix"], []).append((int(m["step"]), tag))
    return {prefix: sorted(points) for prefix, points in out.items()}


def chunks(items, size=len(COLORS)):
    return [items[i: i + size] for i in range(0, len(items), size)]


def filename(stem, i):
    return f"{stem}.png" if i == 0 else f"{stem}_{i + 1}.png"


def style(ax, title):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9, loc="left")


def log2_axis(ax, n):
    """log2 k axis up to n; above k = 256 every other power of two is labeled, so the labels do not run together."""
    ax.set_xscale("log", base=2)
    ks = default_ks(n)
    step = 1 if n <= 256 else 2
    ax.set_xticks(ks, [str(k) if i % step == 0 else "" for i, k in enumerate(ks)])
    ax.minorticks_off()


def _ranges(runs):
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) or "-"


def band_title(s):
    """What the band certifies at k <= n/2 (new reports), or the point crossover label (reports before 11/21)."""
    c = s.get("certified")
    if c is None:
        cross = SHORT.get(s["crossover"], f"k* = {s['crossover']}")
        return cross + (", certified" if s["certified_crossover"] else "")
    return (f"ahead {_ranges(c['ahead'])}, behind {_ranges(c['behind'])}"
            + (", certified crossover" if c["certified_crossover"] else ""))


def save(plt, fig, path):
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_curves(plt, report, tags, out):
    base, strata, models = report["base"], report["strata"], report["models"]
    files = []
    for i, group in enumerate(chunks([t for t in tags if t != base]) or [[]]):
        fig, axes = plt.subplots(1, len(strata), figsize=(WIDTH * len(strata), 3.6), squeeze=False,
                                 layout="constrained")
        n = max(models[t]["n"] for t in [base] + group)
        for ax, name in zip(axes[0], strata):
            for color, tag in [(INK, base)] + list(zip(COLORS, group)):
                cur = models[tag]["curve"][name]
                ax.plot(np.arange(1, len(cur) + 1), cur, color=color, lw=1.5, label=tag)
            if "guessing_floor" in report:
                fl = sorted((int(k), v) for k, v in report["guessing_floor"][name]["pass_at_k"].items() if int(k) <= n)
                ax.plot(*zip(*fl), color=MUTED, ls="--", lw=1.5, label="guessing floor")
            for key, ls, label in (("prior_sampler", "-.", "template prior"), ("greedy_list", ":", "template list")):
                if "template_prior" in report:
                    tp = sorted((int(k), v) for k, v in report["template_prior"][name][key].items() if int(k) <= n)
                    ax.plot(*zip(*tp), color=MUTED, ls=ls, lw=1.5, label=label)
            log2_axis(ax, n)
            ax.set_ylim(0, 1)
            ax.set_xlabel("k")
            style(ax, f"{name} ({strata[name]} problems), {report['score']} score")
        axes[0, 0].set_ylabel("pass@k")
        axes[0, -1].legend(fontsize=7, frameon=False, loc="lower right")
        files.append(save(plt, fig, out / filename("passk_curves", i)))
    return files


def plot_band(plt, report, tags, out):
    rows = [t for t in tags if "vs_ref" in report["models"][t]]
    if not rows:
        return []
    strata = report["strata"]
    fig, axes = plt.subplots(len(rows), len(strata), figsize=(WIDTH * len(strata), 2.4 * len(rows) + 0.4),
                             squeeze=False, layout="constrained")
    for row, tag in zip(axes, rows):
        vs = report["models"][tag]["vs_ref"]
        top = vs.get("claim_k_max") or vs["n"]  # decision rule 3: no claim beyond n/2
        k = np.arange(1, top + 1)
        for ax, name in zip(row, strata):
            s = vs["strata"][name]
            ax.fill_between(k, s["d_k"]["lo"][:top], s["d_k"]["hi"][:top], color=COLORS[0], alpha=0.25, lw=0,
                            label="simultaneous 95% band")
            ax.plot(k, s["d_k"]["mean"][:top], color=COLORS[0], lw=1.5, label="d_k")
            ax.axhline(0, color=INK, lw=0.8)
            log2_axis(ax, top)
            style(ax, f"{tag} - {vs['ref']}, {name}:\n{band_title(s)}")
        row[0].set_ylabel("d_k")
    for ax in axes[-1]:
        ax.set_xlabel("k")
    axes[0, -1].legend(fontsize=7, frameon=False)
    return [save(plt, fig, out / "d_k.png")]


def plot_steps(plt, report, tags, out):
    fams = families(report, tags)
    if not fams:
        return []
    models, strata, base = report["models"], report["strata"], report["base"]
    luck = "above_luck_frac" in models[base]["coverage"]["all"]
    titles = ["pass@1", "pass@K"] + (["above-luck fraction"] if luck else [])
    files = []
    for i, group in enumerate(chunks(list(fams.items()))):
        fig, axes = plt.subplots(len(titles), len(strata), figsize=(WIDTH * len(strata), 2.6 * len(titles)),
                                 squeeze=False, layout="constrained")
        for color, (prefix, points) in zip(COLORS, group):
            points = [(0, base)] + points
            ns = [models[t]["n"] for _, t in points]
            k_all, k_top = min(ns), max(ns)
            steps = [s for s, _ in points]
            top = [(s, t) for s, t in points if models[t]["n"] == k_top]
            for col, name in enumerate(strata):
                curves = {t: models[t]["curve"][name] for _, t in points}
                axes[0, col].plot(steps, [curves[t][0] for _, t in points], color=color, marker="o", ms=4, lw=1.5,
                                  label=prefix)
                axes[1, col].plot(steps, [curves[t][k_all - 1] for _, t in points], color=color, marker="o", ms=4,
                                  lw=1.5, label=f"{prefix} @{k_all}")
                if k_top > k_all:
                    axes[1, col].plot([s for s, _ in top], [curves[t][k_top - 1] for _, t in top], color=color, ls=":",
                                      marker="o", mfc="none", ms=5, lw=1.2, label=f"{prefix} @{k_top}")
                if luck:
                    axes[2, col].plot(steps, [models[t]["coverage"][name]["above_luck_frac"] for _, t in points],
                                      color=color, marker="o", ms=4, lw=1.5, label=prefix)
        for col, name in enumerate(strata):
            for r, title in enumerate(titles):
                style(axes[r, col], f"{title}, {name}")
                axes[r, col].set_ylim(0, 1)
            axes[-1, col].set_xlabel("training step")
        axes[0, -1].legend(fontsize=7, frameon=False)
        axes[1, -1].legend(fontsize=7, frameon=False)
        files.append(save(plt, fig, out / filename("steps", i)))
    return files


def plot_kernel(plt, report, tags, out):
    rows = [t for t in tags if "kernel" in report["models"][t]]
    if not rows:
        return []
    strata, kbase = report["strata"], report["kernel_base"]
    metrics = [("mean_q", "mean q (black: mean p)"), ("lost", "lost (q = 0)"), ("improved", "improved (q > p)")]
    files = []
    for i, group in enumerate(chunks(rows)):
        fig, axes = plt.subplots(len(metrics), len(strata), figsize=(WIDTH * len(strata), 2.6 * len(metrics)),
                                 squeeze=False, layout="constrained")
        width = 0.8 / len(group)
        for col, name in enumerate(strata):
            bins = report["models"][group[0]]["kernel"]["strata"][name]
            x = np.arange(len(bins))
            for j, (color, tag) in enumerate(zip(COLORS, group)):
                table = report["models"][tag]["kernel"]["strata"][name]
                for r, (key, _) in enumerate(metrics):
                    vals = [np.nan if b[key] is None else b[key] for b in table]
                    axes[r, col].bar(x - 0.4 + width * (j + 0.5), vals, width, color=color, edgecolor="white", lw=0.5,
                                     label=tag)
            mean_p = [np.nan if b["mean_p"] is None else b["mean_p"] for b in bins]
            axes[0, col].scatter(x, mean_p, marker="_", s=200, color=INK, zorder=3, label=f"mean p ({kbase})")
            for r, (_, title) in enumerate(metrics):
                axes[r, col].set_xticks(x, [f"{b['bin']}\nn={b['problems']}" for b in bins], fontsize=7)
                axes[r, col].set_ylim(0, 1)
                style(axes[r, col], f"{title}, {name}")
            axes[-1, col].set_xlabel(f"bin of {kbase} p = c/n")
        axes[0, -1].legend(fontsize=7, frameon=False)
        files.append(save(plt, fig, out / filename("kernel", i)))
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out-dir", type=Path, help="default: <report name>_plots next to the report")
    ap.add_argument("--models", nargs="+", help="tags to draw (default: every model in the report)")
    args = ap.parse_args(argv)

    report = json.loads(args.report.read_text())
    tags = args.models or list(report["models"])
    if unknown := set(tags) - set(report["models"]):
        raise SystemExit(f"not in {args.report}: {sorted(unknown)}")
    out = args.out_dir or args.report.with_name(args.report.stem + "_plots")
    out.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    written = []
    for plot in (plot_curves, plot_band, plot_steps, plot_kernel):
        written += plot(plt, report, tags, out)
    for path in written:
        print(f"wrote {path}")
    return written


if __name__ == "__main__":
    main()
