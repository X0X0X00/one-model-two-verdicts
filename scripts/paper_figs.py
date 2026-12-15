#!/usr/bin/env python
"""The paper's figures F1-F7 and the appendix figures FA1-FA3 as vector PDFs (plan A15).

python scripts/paper_figs.py [--input-dir $GRPO_PASSK_DATA/analysis/paper] [--layout auto|paper|fix] [--evals DIR]
    [--score lenient|strict] [--out-dir docs/paper/figures] [--only f1 f3 ...]

Each figure draws whatever inputs exist. A series or panel whose report does not exist yet is not drawn and is
listed in a red "pending: ..." note inside its panel, so a figure is never silently incomplete; a rerun after new
reports fills it. Settings (tmp/paper_wf/toolchain.md section 3): 5.5 in wide (the NeurIPS text width), STIX fonts
to match the Times body, pdf.fonttype 42 (no Type 3 fonts), 8 pt labels and 7 pt ticks; colours from
scripts/plot_passk.py's palette (it passed the dataviz validator in light mode); its three low-contrast hues are not
used for lines here. Every figure: base black, reasoning GRPO blue, answer-only GRPO orange, long training purple,
target-blind nulls grey; T 1.0 dashed. Claims stop at k = n/2 (decision rule 3), so curves are drawn to n/2.
Lenient score unless --score strict (the thesis quotes lenient first).
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

from grpo_passk.paper import DEFAULT_INPUT, PAPER_DIR, Inputs, Missing, counts_stats, dig

_pp = importlib.util.spec_from_file_location("plot_passk", Path(__file__).with_name("plot_passk.py"))
plot_passk = importlib.util.module_from_spec(_pp)
_pp.loader.exec_module(plot_passk)
COLORS, INK, MUTED, GRID = plot_passk.COLORS, plot_passk.INK, plot_passk.MUTED, plot_passk.GRID
BLUE, ORANGE, PURPLE, DGREEN, RED = COLORS[0], COLORS[1], COLORS[6], COLORS[5], COLORS[7]
PENDING = "#C8102E"
WIDTH = 5.5
RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
      "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300}
STEP = re.compile(r"(?P<prefix>.+)-(?P<step>\d+)$")


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)
    return plt


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left")


def log2_axis(ax, kmax, kmin=1):
    ax.set_xscale("log", base=2)
    ks = [2 ** i for i in range(int(np.log2(kmin)), int(np.log2(kmax)) + 1)]
    ax.set_xticks(ks, [str(k) if i % 2 == 0 else "" for i, k in enumerate(ks)])
    ax.minorticks_off()
    ax.set_xlim(kmin * 0.9, kmax * 1.1)


class Panel:
    """An axis plus the list of what could not be drawn on it."""

    def __init__(self, ax, name=""):
        self.ax = ax
        self.name = name
        self.missing = []

    def need(self, label, fn):
        """Run fn (a drawing call); on Missing record label as pending."""
        try:
            return fn()
        except Missing as e:
            self.missing.append((label, str(e)))
            return None

    def finish(self, loc=None):
        """Kept for symmetry; the pending notes are drawn once per figure by notes() below the panels."""
        return


def notes(fig, panels, y, width=150):
    """One red 'pending:' block under the whole figure (outside every axis, so it never covers data), naming per
    panel what is missing; nothing when the figure is complete."""
    parts = []
    for p in panels:
        labs = list(dict.fromkeys(lab for lab, _ in p.missing))
        if labs:
            parts.append(f"{p.name} {'; '.join(labs)}".strip())
    if parts and hasattr(y, "transAxes"):   # an axis to write into (F5's free panel)
        y.text(0.0, 0.0, wrap("pending: " + " | ".join(parts), width), ha="left", va="bottom", fontsize=6,
               color=PENDING, transform=y.transAxes,
               bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PENDING, lw=0.6))
    elif parts:
        fig.text(0.0, y, wrap("pending: " + " | ".join(parts), width), ha="left", va="top", fontsize=6,
                 color=PENDING, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PENDING, lw=0.6))


def legend(ax, **kw):
    """ax.legend only when something on the axis has a label (an all-pending panel has none)."""
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kw)


def wrap(text, width):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return "\n".join(lines + [cur])


def save(fig, out_dir, name, report):
    out = Path(out_dir) / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    import matplotlib.pyplot as plt
    plt.close(fig)
    report[name] = out


# ------------------------------------------------------------------------------------------------- data helpers

def curve(inp, src, tag, stratum):
    """(k, pass@k) of a pooled-report model, k = 1..n/2."""
    m = dig(inp.load(src)[0], ("models", tag), src)
    c = np.asarray(dig(m, ("curve", stratum), src), float)
    n = m["n"]
    k = np.arange(1, n // 2 + 1)
    return k, c[: n // 2]


def null_curve(inp, src, stratum, which):
    data = inp.load(src)[0]
    block = data["guessing_floor"][stratum]["pass_at_k"] if which == "floor" else data["template_prior"][stratum][which]
    ks = sorted(int(k) for k in block)
    return np.array(ks), np.array([block[str(k)] for k in ks])


def certified(inp, src, tag, stratum):
    return dig(inp.load(src)[0], ("models", tag, "vs_ref", "strata", stratum, "certified"), src)


def seed_points(inp, src, stratum):
    """{seed tag: (ks, pass@k)} at k <= n/2 from a seed_report.py file."""
    data = inp.load(src)[0]
    st = data["vs_base"]["strata"][stratum]
    kmax = data["vs_base"]["claim_k_max"]
    out = {}
    for t, s in st["seeds"].items():
        ks = sorted(int(k) for k in s["pass_at_k"] if int(k) <= kmax)
        out[t] = (np.array(ks), np.array([s["pass_at_k"][str(k)] for k in ks]))
    return out


def draw_nulls(p, inp, src, stratum, kmax, legend=True):
    for which, ls, lab in (("floor", ":", "uniform guess"), ("prior_sampler", "--", "prior sampler"),
                           ("greedy_list", "-.", "greedy shape list")):
        def go(which=which, ls=ls, lab=lab):
            k, v = null_curve(inp, src, stratum, which)
            keep = k <= kmax
            p.ax.plot(k[keep], v[keep], color=MUTED, ls=ls, lw=0.9, label=lab if legend else None, zorder=1)
        p.need(f"target-blind nulls ({src})", go)


def shade(p, cert, color_model, color_ref):
    for a, b in cert.get("ahead") or []:
        p.ax.axvspan(a, b, color=color_model, alpha=0.07, lw=0, zorder=0)
    for a, b in cert.get("behind") or []:
        p.ax.axvspan(a, b, color=color_ref, alpha=0.07, lw=0, zorder=0)


def seed_family(p, inp, pooled_src, pooled_tags, seeds_src, stratum, color, ls, label):
    """Thin line per training seed (pooled n 2048 where it exists, else the n 256 eval to k = 128) and a thick seed
    mean over the k every seed has."""
    lines = {}
    for tag in pooled_tags:
        try:
            lines[tag.replace("-n2048", "").replace("-n1024", "")] = curve(inp, pooled_src, tag, stratum)
        except Missing as e:
            p.missing.append((f"{tag}", str(e)))
    if seeds_src:
        try:
            for t, kv in seed_points(inp, seeds_src, stratum).items():
                lines.setdefault(t, kv)
        except Missing as e:
            p.missing.append((f"seed evals ({seeds_src})", str(e)))
    if not lines:
        return None
    for k, v in lines.values():
        p.ax.plot(k, v, color=color, ls=ls, lw=0.5, alpha=0.55, zorder=2)
    common = sorted(set.intersection(*[set(k.tolist()) for k, _ in lines.values()]))
    if common:
        vals = np.array([[dict(zip(k.tolist(), v))[c] for c in common] for k, v in lines.values()])
        p.ax.plot(common, vals.mean(0), color=color, ls=ls, lw=1.6,
                  label=f"{label} (mean of {len(lines)} seed{'s' if len(lines) > 1 else ''})", zorder=3)
    return lines


# ---------------------------------------------------------------------------------------------------------- F1

def f1(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.55), sharey=True)
    st = "4_numbers"
    dsrc, rsrc = f"passk_direct_t06_{score}.json", f"passk_reason_t06_{score}.json"
    # left: answer-only
    p = Panel(axes[0], "(a)")
    style(p.ax, "(a) answer-only prompt")
    cert = p.need("certified ranges", lambda: certified(inp, dsrc, "direct-400-n2048", st))
    if cert:
        shade(p, cert, ORANGE, INK)
    draw_nulls(p, inp, rsrc if inp.exists(rsrc) else dsrc, st, 1024)
    p.need("answer-only base, n 2048", lambda: p.ax.plot(*curve(inp, dsrc, "direct-base-n2048", st), color=INK,
                                                          lw=1.4, label="base", zorder=4))
    seed_family(p, inp, dsrc, ["direct-400-n2048", "direct-s1-400-n2048"], f"seeds_direct_t06_{score}.json", st,
                ORANGE, "-", "GRPO")
    log2_axis(p.ax, 1024)
    p.ax.set_xlabel("$k$")
    p.ax.set_ylabel(f"pass@$k$, 4-number problems ({score})")
    p.ax.set_ylim(0, 1)
    ins = p.ax.inset_axes([0.07, 0.56, 0.36, 0.36])
    pi = Panel(ins, "(a, inset)")
    pi.need("3-number base", lambda: ins.plot(*curve(inp, dsrc, "direct-base-n2048", "3_numbers"), color=INK, lw=1))
    for tag in ("direct-400-n2048", "direct-s1-400-n2048"):
        pi.need(tag, lambda tag=tag: ins.plot(*curve(inp, dsrc, tag, "3_numbers"), color=ORANGE, lw=0.8))
    ins.set_xscale("log", base=2)
    ins.set_xticks([1, 32, 1024], ["1", "32", "1024"])
    ins.minorticks_off()
    ins.set_ylim(0, 1)
    ins.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
    ins.tick_params(labelsize=5.5, length=2)
    ins.set_title("3-number", fontsize=6, pad=2)
    for s in ins.spines.values():
        s.set_linewidth(0.5)
    p.finish()
    # right: reasoning
    q = Panel(axes[1], "(b)")
    style(q.ax, "(b) reasoning prompt")
    t1src = f"passk_reason_t1_{score}.json"
    cert = q.need("certified ranges", lambda: certified(inp, rsrc, "main-400-n2048", st))
    if cert:
        shade(q, cert, BLUE, INK)
    draw_nulls(q, inp, rsrc, st, 1024, legend=False)
    q.need("base T 0.6, n 2048", lambda: q.ax.plot(*curve(inp, rsrc, "base-n2048", st), color=INK, lw=1.4, zorder=4))
    q.need("base T 1.0 (R04)", lambda: q.ax.plot(*curve(inp, t1src, "base-t1-n2048", st), color=INK, lw=1.2,
                                                 ls="--", label="base, T 1.0", zorder=4))
    seed_family(q, inp, rsrc, ["main-400-n2048", "main-s1-400-n2048"], f"seeds_reason_t06_{score}.json", st, BLUE,
                "-", "GRPO step 400")
    if inp.exists(t1src):
        seed_family(q, inp, t1src, ["main-t1-400-n2048", "main-s1-t1-400-n2048"] +
                    [f"long-s{s}-t1-400-n1024" for s in (2, 3, 4)], None, st, BLUE, "--", "GRPO step 400, T 1.0")
        seed_family(q, inp, t1src, [f"long-s{s}-t1-3200-n1024" for s in (2, 3, 4)], None, st, PURPLE, "--",
                    "GRPO step 3200, T 1.0")
    else:
        q.missing.append(("T 1.0 curves, step 400 and 3200 (R04, R13)", t1src))
    log2_axis(q.ax, 1024)
    q.ax.set_xlabel("$k$")
    q.finish()
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.13), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(w_pad=0.8)
    notes(fig, [p, pi, q], -0.2)
    save(fig, out_dir, "f1_passk", report)


# ---------------------------------------------------------------------------------------------------------- F2

def diff_band(inp, src, tag, stratum):
    m = dig(inp.load(src)[0], ("models", tag), src)
    vr = dig(m, ("vs_ref", "strata", stratum, "d_k"), src)
    n = m["vs_ref"]["n"] if "n" in m["vs_ref"] else m["n"]
    h = int(n) // 2
    k = np.arange(1, h + 1)
    return k, np.asarray(vr["mean"][:h]), np.asarray(vr["lo"][:h]), np.asarray(vr["hi"][:h])


def f2(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    st = "4_numbers"
    p = Panel(axes[0], "(a)")
    style(p.ax, "(a) GRPO minus base, simultaneous 95% band")
    series = [("answer-only, T 0.6", f"passk_direct_t06_{score}.json", "direct-400-n2048", ORANGE, "-"),
              ("reasoning, T 0.6", f"passk_reason_t06_{score}.json", "main-400-n2048", BLUE, "-"),
              ("reasoning seed 1, T 0.6", f"passk_reason_t06_{score}.json", "main-s1-400-n2048", BLUE, ":"),
              ("reasoning, T 1.0", f"passk_reason_t1_{score}.json", "main-t1-400-n2048", BLUE, "--"),
              ("reasoning seed 1, T 1.0", f"passk_reason_t1_{score}.json", "main-s1-t1-400-n2048", PURPLE, "--"),
              ("trained T 0.6 vs base T 1.0", f"passk_reason_adversarial_{score}.json", "main-s1-400-n2048", DGREEN,
               "-.")]
    for lab, src, tag, col, ls in series:
        def go(lab=lab, src=src, tag=tag, col=col, ls=ls):
            k, d, lo, hi = diff_band(inp, src, tag, st)
            p.ax.fill_between(k, lo, hi, color=col, alpha=0.15, lw=0)
            p.ax.plot(k, d, color=col, ls=ls, lw=1.2, label=lab)
        p.need(lab, go)
    p.ax.axhline(0, color=INK, lw=0.6)
    log2_axis(p.ax, 1024)
    p.ax.set_xlabel("$k$")
    p.ax.set_ylabel("$\\Delta$ pass@$k$, 4-number")
    legend(p.ax, loc="upper right", fontsize=6, handlelength=2)
    p.finish("lower left")
    q = Panel(axes[1], "(b)")
    style(q.ax, "(b) base samples per GRPO sample")
    for lab, src, col in (("reasoning, T 0.6", f"exchange_reason_t06_{score}.json", BLUE),
                          ("reasoning, T 1.0", f"exchange_reason_t1_{score}.json", PURPLE),
                          ("answer-only, T 0.6", f"exchange_direct_t06_{score}.json", ORANGE)):
        def go(lab=lab, src=src, col=col):
            at = dig(inp.load(src)[0], ("strata", st, "at_k"), src)
            ks = sorted(int(k) for k in at)
            rate = [at[str(k)]["rate"] for k in ks]
            lo = [(at[str(k)]["rate_ci95"] or [None, None])[0] for k in ks]
            hi = [(at[str(k)]["rate_ci95"] or [None, None])[1] for k in ks]
            ok = [r is not None and a is not None and b is not None for r, a, b in zip(rate, lo, hi)]
            kk = np.array(ks)[ok]
            q.ax.fill_between(kk, np.array(lo, dtype=float)[ok], np.array(hi, dtype=float)[ok], color=col, alpha=0.15,
                              lw=0)
            q.ax.plot(kk, np.array(rate, dtype=float)[ok], color=col, lw=1.2, marker="o", ms=2.5, label=lab)
            tr = [at[str(k)].get("token_rate") for k in ks]
            okt = [t is not None for t in tr]
            q.ax.plot(np.array(ks)[okt], np.array(tr, dtype=object)[okt].astype(float), color=col, lw=1, ls="--",
                      label=f"{lab}, per token")
        q.need(lab, go)
    q.ax.axhline(1, color=INK, lw=0.6)
    q.ax.set_yscale("log", base=2)
    log2_axis(q.ax, 1024)
    q.ax.set_xlabel("$k$ (GRPO samples)")
    q.ax.set_ylabel("$k_{eq}(k) / k$")
    legend(q.ax, loc="lower left", fontsize=6, handlelength=2)
    fig.tight_layout(w_pad=1.0)
    notes(fig, [p, q], -0.04)
    save(fig, out_dir, "f2_diff_exchange", report)


# ---------------------------------------------------------------------------------------------------------- F3

def f3(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw={"width_ratios": [1.05, 1]})
    src, dsrc = "search_decompose_v2.json", "search_decompose_direct_v2.json"
    p = Panel(axes[0], "(a)")
    style(p.ax, "(a) first hit within $j$ candidates")
    min_share = 0.05  # draw a trained curve while at least 5% of its completions are still searching at rank j
    rmax = [4]

    def cut(c):
        """ranks at which at least min_share of the completions are still at risk (beyond, a handful of long
        searches carries the curve)."""
        r = np.array(c["rank"])
        ok = np.array(c["at_risk_share"]) >= min_share
        rmax[0] = max(rmax[0], int(r[ok].max()) if ok.any() else 1)
        return r[ok], np.array(c["first_hit_stratified"])[ok]
    st = "4_numbers"

    def tags():
        return dig(inp.load(src)[0], ("strata", st, "tags"), src)

    def draw_base():
        t = tags()["base"]
        c = t["curve"]
        support = inp.load(src)[0]["strata"][st].get("base_support_rank", 4)
        ranks = np.array(c["rank"])[:support]
        fh = np.array(c["first_hit_stratified"])[:support]
        p.ax.plot(ranks, fh, color=INK, lw=1.4, marker="o", ms=2.5, label="base (ranks 1-4)")
        for r, n in zip(ranks, c["at_risk_completions"][:support]):
            p.ax.annotate(f"{n / 1000:.0f}k", (r, 0), xytext=(0, -17), textcoords="offset points", ha="center",
                          fontsize=5.5, color=MUTED, annotation_clip=False)
        p.ax.plot([t["candidates_per_sample"]] * 2, [0, 0.03], color=INK, lw=1)
    p.need("base", draw_base)
    for tag, col, lw, alpha, lab in (("main-50", BLUE, 0.8, 0.45, "GRPO step 50"),
                                     ("main-200", BLUE, 1.0, 0.7, "GRPO step 200"),
                                     ("main-400", BLUE, 1.6, 1.0, "GRPO step 400")):
        def go(tag=tag, col=col, lw=lw, alpha=alpha, lab=lab):
            t = tags()[tag]
            p.ax.plot(*cut(t["curve"]), color=col, lw=lw, alpha=alpha, label=lab)
            p.ax.plot([t["candidates_per_sample"]] * 2, [0, 0.03], color=col, lw=1, alpha=alpha)
        p.need(tag, go)

    def faint():
        data = inp.load(src)[0]
        seeds = [s for s in data["strata"][st]["seed_mean"]["seeds"] if s != "main-400"]
        if not seeds:
            raise Missing("no other seeds")
        for s in seeds:
            p.ax.plot(*cut(data["strata"][st]["tags"][s]["curve"]), color=BLUE, lw=0.6, alpha=0.35)
    p.need("other step-400 seeds", faint)

    def lists():
        vl = [r for r in tags()["main-400"]["vs_list"] if r["rank"] <= rmax[0]]
        p.ax.plot([r["rank"] for r in vl], [r["list"] for r in vl], color=MUTED, ls="-.", lw=0.9,
                  label="greedy shape list")
        k, v = null_curve(inp, f"passk_reason_t06_{score}.json", st, "prior_sampler")
        keep = k <= max(r["rank"] for r in vl)
        p.ax.plot(k[keep], v[keep], color=MUTED, ls="--", lw=0.9, label="prior sampler")
    p.need("target-blind list", lists)

    def direct_points():
        dt = dig(inp.load(dsrc)[0], ("strata", st, "tags"), dsrc)
        for tag, col, mk, lab in (("direct-base", INK, "s", "answer-only base"),
                                  ("direct-400", ORANGE, "s", "answer-only GRPO")):
            if tag in dt:
                p.ax.plot([1], [dt[tag]["first_candidate_hit_rate"]], color=col, marker=mk, ms=3.5, ls="none",
                          mfc="white" if tag == "direct-base" else col, label=lab)
    p.need("answer-only points", direct_points)
    p.ax.set_xscale("log", base=2)
    ticks = [t for t in (1, 2, 4, 8, 16, 32, 64) if t <= max(rmax[0], 4)]
    p.ax.set_xticks(ticks, [str(t) for t in ticks])
    p.ax.minorticks_off()
    p.ax.set_xlim(0.85, max(rmax[0], 4) * 1.15)
    p.ax.set_ylim(0, None)
    p.ax.set_xlabel("candidate rank $j$", labelpad=9)
    p.ax.set_ylabel("P(first hit $\\leq j$), 4-number")
    legend(p.ax, loc="upper left", fontsize=5.8, handlelength=1.8)
    p.finish()
    q = Panel(axes[1], "(b)")
    style(q.ax, "(b) gain in log pass@1")

    def bars():
        data = inp.load(src)[0]
        vb = data["strata"][st]["vs_base"]
        runs = [t for t in ("main-50", "main-200", "main-400", "main-s1-400", "long-s2-400", "long-s3-400",
                            "long-s4-400", "beta0.04-400", "dapo-400") if t in vb]
        if not runs:
            raise Missing("no runs in vs_base")
        x = np.arange(len(runs))
        cols = {"format": PURPLE, "persistence": BLUE, "proposal": ORANGE}
        for j, sc in enumerate(("lenient", "strict")):
            pos, neg = np.zeros(len(runs)), np.zeros(len(runs))
            off = (j - 0.5) * 0.38
            for term in ("format", "persistence", "proposal"):
                v = np.array([vb[r]["decomposition"][sc]["by_extrapolation"]["model"]["terms"][term]["value"]
                              for r in runs])
                base = np.where(v >= 0, pos, neg)
                q.ax.bar(x + off, v, 0.36, bottom=base, color=cols[term], alpha=1 if sc == "strict" else 0.55,
                         edgecolor="white", lw=0.4, label=f"{term}" if sc == "strict" else None)
                pos = pos + np.where(v >= 0, v, 0)
                neg = neg + np.where(v < 0, v, 0)
            tot = [vb[r]["decomposition"][sc]["total"] for r in runs]
            q.ax.errorbar(x + off, [t["value"] for t in tot],
                          yerr=np.array([[t["value"] - t["ci95"][0], t["ci95"][1] - t["value"]] for t in tot]).T,
                          fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
        q.ax.set_xticks(x, [RUN_LABEL.get(r, r) for r in runs], rotation=35, ha="right", fontsize=6)
        top = max(vb[r]["decomposition"][sc]["total"]["ci95"][1] for r in runs for sc in ("lenient", "strict"))
        q.ax.set_ylim(min(0, q.ax.get_ylim()[0]), top * 1.45)
    q.need("decomposition", bars)
    q.ax.axhline(0, color=INK, lw=0.6)
    q.ax.set_ylabel("$\\Delta \\log$ pass@1 against the base")
    legend(q.ax, loc="upper left", fontsize=6, ncol=3, title="left bar lenient (faint), right bar strict",
                title_fontsize=6, columnspacing=0.8, handlelength=1.2)
    fig.tight_layout(w_pad=1.0)
    notes(fig, [p, q], -0.08)
    save(fig, out_dir, "f3_mechanism", report)


# ---------------------------------------------------------------------------------------------------------- F4

def f4(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    st = "4_numbers"
    p = Panel(axes[0], "(a)")
    style(p.ax, "(a) change against the base at the same cap")
    pts = []  # (cap, k, d, lo, hi, temperature)

    def seed_diffs(src, cap, temp):
        data = inp.load(src)[0]
        for t, s in data["vs_base"]["strata"][st]["seeds"].items():
            for k in ("1", "128"):
                if k in s["d"]:
                    pts.append((cap, int(k), s["d"][k]["mean"], *s["d"][k]["ci95"], temp))
    p.need("answer-only, cap 64", lambda: seed_diffs(f"seeds_direct_t06_{score}.json", 64, 0.6))
    p.need("answer-only, cap 64, T 1.0 (R04)", lambda: seed_diffs(f"seeds_direct_t1_{score}.json", 64, 1.0))
    p.need("reasoning, cap 1024", lambda: seed_diffs(f"seeds_reason_t06_{score}.json", 1024, 0.6))
    p.need("reasoning, cap 1024, T 1.0 (R04)", lambda: seed_diffs(f"seeds_reason_t1_{score}.json", 1024, 1.0))

    def report_diffs(src, tags, cap, temp):
        data = inp.load(src)[0]
        got = 0
        for t in tags:
            if t not in data["models"]:
                continue
            at = data["models"][t]["vs_ref"]["strata"][st]["at"]
            for k in ("1", "128"):
                if k in at:
                    pts.append((cap, int(k), at[k]["mean"], *at[k]["ci95"], temp))
                    got += 1
        if not got:
            raise Missing(f"{src}: none of {tags}")
    p.need("cap 128 (R06)", lambda: report_diffs(f"passk_cap128_{score}.json", ["len128-400", "len128-s1-400"], 128, 0.6))
    p.need("cap 128, T 1.0 (R06)", lambda: report_diffs(f"passk_cap128_t1_{score}.json",
                                                         ["len128-t1-400", "len128-s1-t1-400"], 128, 1.0))
    p.need("cap 2048 (X7)", lambda: report_diffs(f"passk_cap2048_{score}.json", ["len2k-400", "len2k-s1-400"], 2048,
                                                 0.6))

    def caparms(src, temp):
        data = inp.load(src)[0]
        for c in data["compare"]:
            for cap, v in c["caps"].items():
                at = v[score][st]["at"]
                for k in ("1", "128"):
                    if k in at:
                        pts.append((int(cap), int(k), at[k]["mean"], *at[k]["ci95"], temp))
    p.need("caps 256 / 512 (R06)", lambda: caparms("cap_arms_t06.json", 0.6))
    p.need("caps 256 / 512, T 1.0 (R06)", lambda: caparms("cap_arms_t1.json", 1.0))
    rng = np.random.default_rng(0)
    for cap, k, d, lo, hi, temp in pts:
        x = cap * 2 ** (rng.uniform(-0.12, 0.12) + (0.18 if temp == 1.0 else -0.18) * 0.5)
        col = BLUE if k == 1 else ORANGE
        p.ax.errorbar([x], [d], yerr=[[d - lo], [hi - d]], fmt="o" if temp == 0.6 else "s", ms=3,
                      color=col, mfc=col if temp == 0.6 else "white", elinewidth=0.6, capsize=0)
    p.ax.axhline(0, color=INK, lw=0.6)
    p.ax.axvline(64, color=MUTED, lw=0.5, ls=":")
    p.ax.text(64 * 1.08, 0.97, "answer-only\n(64 tokens)", transform=p.ax.get_xaxis_transform(), fontsize=5.8,
              color=MUTED, ha="left", va="top")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, marker="o", ls="none", ms=3, label="pass@1"),
               Line2D([], [], color=ORANGE, marker="o", ls="none", ms=3, label="pass@128"),
               Line2D([], [], color=MUTED, marker="o", ls="none", ms=3, label="T 0.6"),
               Line2D([], [], color=MUTED, marker="s", mfc="white", ls="none", ms=3, label="T 1.0")]
    p.ax.legend(handles=handles, loc="center", fontsize=6, ncol=2)
    try:
        import importlib.util as iu
        spec_ = iu.spec_from_file_location("paper_numbers", Path(__file__).with_name("paper_numbers.py"))
        pn = iu.module_from_spec(spec_)
        spec_.loader.exec_module(pn)
        verdict = pn.rule6(inp)[0]
        p.ax.text(128, 0.02, f"rule 6: {verdict}", transform=p.ax.get_xaxis_transform(), fontsize=6, ha="center")
    except Missing:
        p.missing.append(("rule-6 verdict (R06)", ""))
    log2_axis(p.ax, 2048, 64)
    p.ax.set_xticks([64, 128, 256, 512, 1024, 2048], ["64", "128", "256", "512", "1024", "2048"])
    p.ax.set_xlim(48, 2900)
    p.ax.set_xlabel("training token cap")
    p.ax.set_ylabel("$\\Delta$ pass@$k$, 4-number")
    p.finish("lower right")
    q = Panel(axes[1], "(b)")
    style(q.ax, "(b) pass@$k$ against the evaluation cap")
    for lab, src, g, col, ls in (("base, T 0.6", "cap_reason_t06.json", "base+7", INK, "-"),
                                 ("base, T 1.0", "cap_reason_t1.json", "base-t1+7", INK, "--"),
                                 ("GRPO step 400", "cap_reason_t06.json", "main-400+7", BLUE, "-"),
                                 ("GRPO step 400, T 1.0", "cap_reason_t1.json", "main-t1-400+7", BLUE, "--"),
                                 ("trained at 2048", "cap_reason_single.json", "len2k-400", PURPLE, "-")):
        def go(lab=lab, src=src, g=g, col=col, ls=ls):
            grp = dig(inp.load(src)[0], ("groups", g), src)
            caps = sorted(int(c) for c in grp["caps"])
            for k, mk in (("1", "o"), ("128", "s")):
                v = [grp["caps"][str(c)][st][score].get(k) for c in caps]
                ok = [x is not None and int(k) <= grp["n"][str(c)] // 2 for x, c in zip(v, caps)]
                q.ax.plot(np.array(caps)[ok], np.array(v, dtype=object)[ok].astype(float), color=col, ls=ls,
                          marker=mk, ms=2.5, lw=1.1, label=f"{lab}" if k == "1" else None)
        q.need(lab, go)
    log2_axis(q.ax, 2048, 64)
    q.ax.set_xticks([64, 128, 256, 512, 1024, 2048], ["64", "128", "256", "512", "1024", "2048"])
    q.ax.set_ylim(0, 1)
    q.ax.set_xlabel("evaluation token cap")
    q.ax.set_ylabel("pass@1 (circles), pass@128 (squares)")
    legend(q.ax, loc="upper left", fontsize=6)
    q.finish("lower right")
    fig.tight_layout(w_pad=1.0)
    notes(fig, [p, q], -0.04)
    save(fig, out_dir, "f4_budget", report)


# ---------------------------------------------------------------------------------------------------------- F5

def run_steps(tags):
    """{run prefix: [(step, tag)]} for tags named <prefix>-<step>."""
    out = {}
    for t in tags:
        m = STEP.fullmatch(t)
        if m:
            out.setdefault(m["prefix"], []).append((int(m["step"]), t))
    return {k: sorted(v) for k, v in out.items()}


REASON_RUNS = ["main", "main-s1", "long-s2", "long-s3", "long-s4"]
DIRECT_RUNS = ["direct", "direct-s1", "direct-s2", "direct-s3", "direct-s4"]


def plot_runs(ax, per_run, color, ls, label):
    """Thin line per run, thick mean at the steps every run has."""
    if not per_run:
        return False
    for steps, vals in per_run.values():
        ax.plot(steps, vals, color=color, ls=ls, lw=0.5, alpha=0.55)
    common = sorted(set.intersection(*[set(s) for s, _ in per_run.values()]))
    if common:
        m = [np.mean([dict(zip(s, v))[c] for s, v in per_run.values()]) for c in common]
        ax.plot(common, m, color=color, ls=ls, lw=1.5, marker="o", ms=2, label=label)
    return True


def f5(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.4))
    axs = axes.ravel()
    st = "4_numbers"
    panels = [Panel(a, f"({c})") for a, c in zip(axs[:5], "abcde")]
    titles = ["(a) pass@1 and pass@128", "(b) candidates per sample", "(c) distinct candidates, 256 samples",
              "(d) share cut by the cap", "(e) entropy of the first candidate"]
    for p, t in zip(panels, titles):
        style(p.ax, t)

    def dyn_series(src, runs, k):
        data = inp.load(src)[0]
        out = {}
        for r in runs:
            if r not in data["runs"]:
                continue
            steps, vals = [], []
            for s, c in sorted(data["runs"][r]["checkpoints"].items(), key=lambda kv: int(kv[0])):
                e = c["evals"].get(c["primary"])
                if not e or st not in e:
                    continue
                if k == "truncated":
                    v = e[st].get("truncated")
                else:
                    v = e[st][score]["pass_at_k"].get(k, {}).get("mean")
                if v is not None:
                    steps.append(int(s))
                    vals.append(v)
            if steps:
                out[r] = (steps, vals)
        if not out:
            raise Missing(f"{src}: no runs")
        return out

    pa = panels[0]
    for src, runs, col, ls, lab in (("dynamics_main.json", ["main", "main-s1"], BLUE, "-", "reasoning"),
                                    ("dynamics_long.json", ["long-s2", "long-s3", "long-s4"], PURPLE, "-",
                                     "reasoning, seeds 2-4"),
                                    ("dynamics_direct.json", ["direct", "direct-s1"], ORANGE, "--", "answer-only"),
                                    ("dynamics_direct_long.json", ["direct-s2", "direct-s3", "direct-s4"], ORANGE, ":",
                                     "answer-only, seeds 2-4")):
        for k, mk in (("1", "o"), ("128", "s")):
            pa.need(f"{src.replace('.json', '')}" if k == "1" else f"{src} 128",
                    lambda src=src, runs=runs, col=col, ls=ls, lab=lab, k=k:
                    plot_runs(pa.ax, dyn_series(src, runs, k), col, ls, lab if k == "1" else None))
    pa.missing = [m for m in pa.missing if not m[0].endswith(" 128")]

    def ref_band(spec_src, ls, lab):
        data = inp.load("dynamics_main.json")[0]
        ref = next((v for kk, v in data["refs"].items() if kk.split("+")[0] == spec_src), None)
        if ref is None:
            raise Missing(f"dynamics_main.json: no ref {spec_src}")
        pk = ref[st][score]["pass_at_k"]["128"]
        pa.ax.axhspan(*pk["ci95"], color=INK, alpha=0.08, lw=0)
        pa.ax.axhline(pk["mean"], color=INK, ls=ls, lw=0.8, label=lab)
    pa.need("base T 0.6 band", lambda: ref_band("base", "-", "base pass@128, T 0.6"))
    pa.need("base T 1.0 band (R04)", lambda: ref_band("base-t1", "--", "base pass@128, T 1.0"))
    pa.ax.set_ylim(0, 1)

    def sd_series(src, key, runs, sub=None):
        data = inp.load(src)[0]
        tg = data["strata"][st]["tags"]
        per = {}
        for prefix, pts in run_steps(tg).items():
            if prefix not in runs:
                continue
            vals = [(s, tg[t][key]["value"] if isinstance(tg[t][key], dict) and "value" in tg[t][key] else tg[t][key])
                    for s, t in pts]
            per[prefix] = ([s for s, _ in vals], [v for _, v in vals])
        if not per:
            raise Missing(f"{src}: no tags of {runs}")
        base = tg.get("direct-base" if runs is DIRECT_RUNS else "base")
        bval = None
        if base is not None:
            bval = base[key]["value"] if isinstance(base[key], dict) and "value" in base[key] else base[key]
        return per, bval

    for p, src, dsrc, key in ((panels[1], "search_decompose_v2.json", "search_decompose_direct_v2.json",
                               "candidates_per_sample"),
                              (panels[2], "search_diversity_v2.json", "search_diversity_direct_v2.json", "union"),
                              (panels[3], "search_decompose_v2.json", "search_decompose_direct_v2.json", "p_truncated"),
                              (panels[4], "search_diversity_v2.json", "search_diversity_direct_v2.json",
                               "first_entropy")):
        def go(p=p, src=src, key=key):
            per, bval = sd_series(src, key, REASON_RUNS)
            plot_runs(p.ax, per, BLUE, "-", "reasoning")
            if bval is not None:
                p.ax.axhline(bval, color=INK, lw=0.8)
        p.need("reasoning runs", go)

        def god(p=p, dsrc=dsrc, key=key):
            per, bval = sd_series(dsrc, key, DIRECT_RUNS)
            plot_runs(p.ax, per, ORANGE, "--", "answer-only")
            if bval is not None:
                p.ax.axhline(bval, color=INK, lw=0.8, ls="--")
        p.need("answer-only runs", god)
    for p in panels:
        p.ax.set_xscale("log", base=2)
        p.ax.set_xticks([50, 100, 200, 400, 800, 1600, 3200], ["50", "", "200", "400", "", "1600", "3200"])
        p.ax.minorticks_off()
        p.ax.set_xlim(40, 4000)
        p.finish("upper left" if p is panels[3] else "lower right")
    for a in axs[3:5]:
        a.set_xlabel("training step")
    axs[5].axis("off")
    hs, ls_ = [], []
    for a in axs[:5]:
        h, lab = a.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in ls_:
                hs.append(hh)
                ls_.append(ll)
    axs[5].legend(hs, ls_, loc="upper center", fontsize=6.5, title="4-number problems; black: base",
                  title_fontsize=6.5)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    notes(fig, panels, -0.01)
    save(fig, out_dir, "f5_dynamics", report)


# ---------------------------------------------------------------------------------------------------------- FA1-FA3

def fa1(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.7))
    keys = [("reward", "reward"), ("mean_length", "mean length (tokens)"), ("clipped_ratio", "share clipped"),
            ("entropy", "token entropy")]
    panels = [Panel(a, f"({c})") for a, c in zip(axes, "abcd")]
    for p, (k, t) in zip(panels, keys):
        style(p.ax, t)
    files = [("dynamics_main.json", BLUE, "-"), ("dynamics_long.json", PURPLE, "-"), ("dynamics_direct.json", ORANGE, "-"),
             ("dynamics_direct_long.json", ORANGE, ":")]
    for src, col, ls in files:
        def go(src=src, col=col, ls=ls):
            data = inp.load(src)[0]
            for r, run in data["runs"].items():
                tr = run["train"]
                steps = np.asarray(tr["steps"], float)
                for p, (k, _) in zip(panels, keys):
                    v = np.asarray([np.nan if x is None else x for x in tr["series"].get(k, [])], float)
                    if len(v) != len(steps) or not len(v):
                        continue
                    w = 10
                    sm = np.convolve(np.nan_to_num(v), np.ones(w) / w, mode="valid")
                    p.ax.plot(steps[w - 1:], sm, color=col, ls=ls, lw=0.7, alpha=0.8,
                              label=r if p is panels[0] else None)
        panels[0].need(src.replace(".json", ""), go)
    for p in panels:
        p.ax.set_xlabel("step")
        p.finish("upper right")
    fig.tight_layout(w_pad=0.5)
    notes(fig, panels, -0.08)
    save(fig, out_dir, "fa1_training", report)


def fa2(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2), sharey=True)
    st = "3_numbers"
    fa = []
    for ax, title, src, base, models, col in ((axes[0], "(a) answer-only, 3-number", f"passk_direct_t06_{score}.json",
                                               "direct-base-n2048", ["direct-400-n2048", "direct-s1-400-n2048"], ORANGE),
                                              (axes[1], "(b) reasoning, 3-number", f"passk_reason_t06_{score}.json",
                                               "base-n2048", ["main-400-n2048", "main-s1-400-n2048"], BLUE)):
        p = Panel(ax, title[:3])
        fa.append(p)
        style(ax, title)
        draw_nulls(p, inp, f"passk_reason_t06_{score}.json", st, 1024, legend=ax is axes[0])
        p.need("base", lambda src=src, base=base: ax.plot(*curve(inp, src, base, st), color=INK, lw=1.4,
                                                          label="base" if ax is axes[0] else None))
        for m in models:
            p.need(m, lambda src=src, m=m: ax.plot(*curve(inp, src, m, st), color=col, lw=1.1, label=m.replace(
                "-n2048", "")))
        log2_axis(ax, 1024)
        ax.set_xlabel("$k$")
        ax.set_ylim(0, 1.02)
        legend(ax, loc="lower right", fontsize=6)
        p.finish("upper left")
    axes[0].set_ylabel(f"pass@$k$ ({score})")
    fig.tight_layout(w_pad=0.8)
    notes(fig, fa, -0.04)
    save(fig, out_dir, "fa2_three_numbers", report)


TEMPS = [("base-greedy", 0.0), ("base-t0.3", 0.3), ("base", 0.6), ("base-t0.8", 0.8), ("base-t1", 1.0),
         ("base-t1.2", 1.2), ("base-t1.4", 1.4)]


def fa3(inp, score, out_dir, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.2))
    p = Panel(axes[0], "(a)")
    style(p.ax, "(a) base NLL of correct completions")

    def nll():
        data = inp.load("nll_report.json")[0]
        got = 0
        for key, col in (("main vs base", BLUE), ("main-s1 vs base", PURPLE), ("long-s2 vs base", DGREEN)):
            rows = data["steps"].get(key)
            if not rows:
                continue
            s = [r["step"] for r in rows]
            v = [r["strata"]["4_numbers"]["nll_diff"]["value"] for r in rows]
            lo = [r["strata"]["4_numbers"]["nll_diff"]["ci95"][0] for r in rows]
            hi = [r["strata"]["4_numbers"]["nll_diff"]["ci95"][1] for r in rows]
            p.ax.errorbar(s, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], color=col, marker="o", ms=3, lw=1,
                          capsize=1.5, label=key.replace(" vs base", ""))
            got += 1
        if not got:
            raise Missing("nll_report.json: no step series")
    p.need("step series (R14)", nll)
    p.ax.axhline(0, color=INK, lw=0.6)
    p.ax.set_xlabel("training step")
    p.ax.set_ylabel("$\\Delta$ NLL per token (nats), 4-number")
    legend(p.ax, loc="upper left", fontsize=6)
    p.finish("lower right")
    q = Panel(axes[1], "(b)")
    style(q.ax, "(b) base model against temperature")
    rows = []
    for tag, temp in TEMPS:
        try:
            data, _ = inp.counts(tag)
            s = counts_stats(data, "4_numbers", score, ks=(1, 128))
            rows.append((temp, s.get("pass@1"), s.get("pass@128")))
        except Missing:
            q.missing.append((tag, ""))
    if rows:
        t = [r[0] for r in rows]
        q.ax.plot(t, [r[1] for r in rows], color=INK, marker="o", ms=3, lw=1, label="pass@1")
        t128 = [(r[0], r[2]) for r in rows if r[2] is not None]
        if t128:
            q.ax.plot(*zip(*t128), color=INK, marker="s", ms=3, lw=1, ls="--", label="pass@128")
    q.ax.set_xlabel("temperature (0 = greedy)")
    q.ax.set_ylabel(f"pass@$k$, 4-number ({score})")
    q.ax.set_ylim(0, 1)
    legend(q.ax, loc="center left", fontsize=6)
    q.finish("upper left")
    fig.tight_layout(w_pad=1.0)
    notes(fig, [p, q], -0.04)
    save(fig, out_dir, "fa3_nll_temperature", report)


RUN_LABEL = {"main-50": "seed 0, 50", "main-200": "seed 0, 200", "main-400": "seed 0, 400",
             "main-s1-400": "seed 1, 400", "long-s2-400": "seed 2, 400", "long-s3-400": "seed 3, 400",
             "long-s4-400": "seed 4, 400", "beta0.04-400": "$\\beta$ 0.04, 400", "dapo-400": "dapo, 400"}

# ------------------------------------------------------------------------------------- F6, F7 (added 11/24)

def _counts(inp, tag):
    """counts.json of an eval tag from the first evals root that has it (Missing otherwise)."""
    import json
    for root in inp.evals_roots:
        f = Path(root) / tag / "counts.json"
        if f.exists():
            return json.loads(f.read_text())
    raise Missing(f"evals/{tag}")


def _rates(d, score, four=True):
    key = "c" if score == "strict" else "c_lenient"
    ps = [p for p in d["problems"] if (p["n_nums"] == 4) == four or not four]
    return {p["index"]: p[key] / d["n"] for p in ps}, d["n"]


def f6(inp, score, out_dir, report):
    """F6: per-problem solve rate of the trained model against the base on 4-number problems (pooled n = 2048), both
    prompts: where the points sit relative to the diagonal and to the axes is the collapse / expansion picture."""
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
    pairs = [("(a) answer-only prompt", "direct-base-n2048", "direct-400-n2048", ORANGE),
             ("(b) reasoning prompt", "base-n2048", "main-400-n2048", BLUE)]
    panels = []
    for ax, (title, ref, model, color) in zip(axes, pairs):
        p = Panel(ax, title.split(" ")[0]); panels.append(p)
        style(ax, title)
        try:
            rb, n = _rates(_counts(inp, ref), "strict")
            rm, _ = _rates(_counts(inp, model), "strict")
        except Missing as e:
            p.missing.append((f"{ref} / {model}", str(e))); continue
        floor = 0.5 / n
        idx = sorted(set(rb) & set(rm))
        x = np.array([max(rb[i], floor) for i in idx]); y = np.array([max(rm[i], floor) for i in idx])
        b0 = np.array([rb[i] == 0 for i in idx]); m0 = np.array([rm[i] == 0 for i in idx])
        groups = [(~b0 & ~m0, MUTED, "solved by both"), (b0 & ~m0, color, "model only"),
                  (~b0 & m0, RED, "base only")]
        for mask, col, lab in groups:
            ax.scatter(x[mask], y[mask], s=5, color=col, alpha=0.75, lw=0,
                       label=f"{lab} ({int(mask.sum())})")
        neither = int((b0 & m0).sum())
        ax.plot([floor, 1], [floor, 1], color=INK, lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ticks = [floor, 1e-3, 1e-2, 1e-1, 1]
        labels = ["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"]
        ax.set_xticks(ticks, labels); ax.set_yticks(ticks, labels); ax.minorticks_off()
        ax.set_xlim(floor * 0.7, 1.3); ax.set_ylim(floor * 0.7, 1.3)
        ax.set_xlabel(f"base solve rate ({n} samples)")
        legend(ax, loc="lower right", handletextpad=0.2, borderaxespad=0.2, markerscale=2,
               title=f"neither: {neither}", title_fontsize=6.5)
    axes[0].set_ylabel("GRPO step-400 solve rate")
    notes(fig, panels, -0.02)
    save(fig, out_dir, "f6_reach", report)


def _passk_vec(c, n, k):
    """Unbiased pass@k per problem for integer arrays c (successes) and scalar n."""
    from math import lgamma
    c = np.asarray(c)
    out = np.ones(len(c))
    ok = n - c >= k
    lg = np.vectorize(lgamma)
    nc = (n - c[ok]).astype(float)
    out[ok] = 1 - np.exp(lg(nc + 1) - lg(nc - k + 1) - lg(n + 1) + lg(n - k + 1))
    return out


F7_ROWS = [
    ("Reasoning prompt (vs base)", None, None),
    ("step 400, five seeds", "base", ["main-400", "main-s1-400", "long-s2-400", "long-s3-400", "long-s4-400"]),
    ("step 3200, three seeds", "base", ["long-s2-3200", "long-s3-3200", "long-s4-3200"]),
    ("step 1600 (continued)", "base", ["main-long-1600", "main-s1-long-1600"]),
    (r"KL $\beta$ 0.01 / 0.04", "base", ["beta0.01-400", "beta0.04-400", "beta0.04-s1-400"]),
    ("group size 4 / 16", "base", ["g4-400", "g16-400", "g16-s1-400"]),
    ("DAPO loss", "base", ["dapo-400", "dapo-s1-400"]),
    ("Qwen3-1.7B", "q17-base", ["q17-main-400", "q17-main-s1-400"]),
    ("Answer-only prompt (vs base)", None, None),
    ("step 400, five seeds", "direct-base", ["direct-400", "direct-s1-400", "direct-s2-400", "direct-s3-400",
                                             "direct-s4-400"]),
    ("step 3200, three seeds", "direct-base", ["direct-s2-3200", "direct-s3-3200", "direct-s4-3200"]),
    (r"KL $\beta$ 0.04 / 0.16", "direct-base", ["direct-beta0.04-400", "direct-beta0.04-s1-400",
                                                 "direct-beta0.16-400", "direct-beta0.16-s1-400"]),
    ("group size 4 / 32", "direct-base", ["direct-g4-400", "direct-g4-s1-400", "direct-g32r1024-400",
                                          "direct-g32r1024-s1-400"]),
    ("Qwen3-1.7B (base cut at 64 tok.)", "q17-direct-base", ["q17-direct-400", "q17-direct-s1-400"]),
]


def f7(inp, score, out_dir, report, boot=1000):
    """F7: change in 4-number pass@1 and pass@128 against the identically prompted base for every training run (one
    point per run, n = 256 single evaluations, 95% paired problem-bootstrap intervals): the sign of each verdict across
    seeds, training length, KL, group size, loss and model size."""
    plt = pyplot()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    p1 = Panel(axes[0], "(a)"); p2 = Panel(axes[1], "(b)")
    ylab, yticks, y = [], [], 0
    for label, ref, tags in F7_ROWS:
        y -= 1
        if ref is None:
            ylab.append(label); yticks.append(y); continue
        ylab.append(label); yticks.append(y)
        try:
            rd = _counts(inp, ref)
        except Missing as e:
            p1.missing.append((ref, str(e))); continue
        key = "c" if score == "strict" else "c_lenient"
        rc = {p["index"]: p[key] for p in rd["problems"] if p["n_nums"] == 4}
        color = BLUE if not ref.startswith("direct") and "direct" not in ref else ORANGE
        offs = np.linspace(-0.25, 0.25, len(tags)) if len(tags) > 1 else [0.0]
        for off, tag in zip(offs, tags):
            try:
                md = _counts(inp, tag)
            except Missing as e:
                p1.missing.append((tag, str(e))); continue
            mc = {p["index"]: p[key] for p in md["problems"] if p["n_nums"] == 4}
            idx = sorted(set(rc) & set(mc))
            a = np.array([rc[i] for i in idx]); b = np.array([mc[i] for i in idx])
            for ax, k in ((axes[0], 1), (axes[1], 128)):
                d = _passk_vec(b, md["n"], k) - _passk_vec(a, rd["n"], k)
                bs = d[rng.integers(0, len(d), (boot, len(d)))].mean(axis=1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ax.plot([lo, hi], [y + off] * 2, color=color, lw=0.8)
                ax.plot([d.mean()], [y + off], "o", color=color, ms=2.6)
    headers = {lab for lab, ref, _ in F7_ROWS if ref is None}
    for ax, title in ((axes[0], "(a) change in pass@1"), (axes[1], "(b) change in pass@128")):
        style(ax, title)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_yticks(yticks, ylab)
        for t in ax.get_yticklabels():
            if t.get_text() in headers:
                t.set_fontweight("bold")
        lo, hi = ax.get_xlim(); ax.set_xlim(min(lo, -0.03), hi)
        ax.set_ylim(y - 0.6, -0.4)
        ax.set_xlabel(r"$\Delta$ pass@k, 4-number problems")
        ax.grid(False, axis="y")
    notes(fig, [p1, p2], -0.02)
    save(fig, out_dir, "f7_knobs", report)

FIGS = {"f1": f1, "f2": f2, "f3": f3, "f4": f4, "f5": f5, "f6": f6, "f7": f7, "fa1": fa1, "fa2": fa2,
        "fa3": fa3}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    ap.add_argument("--layout", choices=["auto", "paper", "fix"], default="auto")
    ap.add_argument("--evals", default=None)
    ap.add_argument("--no-default-evals", action="store_true", help="do not read $GRPO_PASSK_DATA/evals (tests)")
    ap.add_argument("--score", choices=["lenient", "strict"], default="lenient")
    ap.add_argument("--out-dir", default=str(PAPER_DIR / "figures"))
    ap.add_argument("--only", nargs="*", choices=sorted(FIGS))
    args = ap.parse_args(argv)
    inp = Inputs(args.input_dir, args.layout, args.evals, not args.no_default_evals)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.only or FIGS:
        FIGS[name](inp, args.score, args.out_dir, report)
    for name, path in report.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
