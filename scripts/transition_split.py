#!/usr/bin/env python
"""Cross-mode transition table at matched base solve rate, with split-sample bins (plan A10, C2 / C5, TA2).

python scripts/transition_split.py \
    --mode reason base-t1,base-t1-s1,base-t1-s2,base-t1-s3,base-t1-s4,base-t1-s5,base-t1-s6,base-t1-s7 main-400 \
    --mode direct direct-base-t1,direct-base-t1-s1,...,direct-base-t1-s7 direct-400 --score lenient --out t.json

The direct-mode collapse could come from a lower starting reward rather than from the format: direct mode starts
with fewer problems the base can solve. This table compares the modes at the same base solve rate. Per mode, the base
eval seeds (comma-separated tags of one sampler, e.g. the base at T 1.0) are split into two halves in the order
given: half A puts each problem in a bin of its base solve rate c / n (bins as passk_report.py's kernel table: 0, then
(0, 1/64], (1/64, 1/8], (1/8, 1/2], (1/2, 1]; --edges), half B gives the bin's base rate (so the bin's rate is not the
one that chose it: no regression to the mean), and the trained model (a tag spec; a+b pools eval seeds) gives the
share of the bin's problems it never solves (c = 0 of its n: "dropped to zero"). Per number count (4_numbers first,
the primary stratum; "all" is not given: the bins already hold different problems per mode), for each mode and bin:
problems, half-B base rate, dropped share with a 95% CI; and per bin the difference of the first mode's dropped share
minus the second's with a paired 95% CI (one problem bootstrap stratified by number count, the same resampled problems
for both modes; each mode's bin is re-formed in every resample from its own half-A bins). A bin with no problem in a
mode gives None. --score lenient reads the lenient counts.
"""
import argparse
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np

from grpo_passk import evalset, passk

EDGES = [0, Fraction(1, 64), Fraction(1, 8), Fraction(1, 2), 1]  # passk_report.py KERNEL_EDGES


def parse_edges(items):
    edges = [Fraction(x) for x in items]
    if edges[0] != 0 or edges[-1] != 1 or sorted(edges) != edges or len(set(edges)) != len(edges):
        raise SystemExit(f"--edges must rise from 0 to 1, got {items}")
    return edges


def load_mode(evals, label, base_tags, model_spec, score):
    """The two base halves and the model, aligned on the problems of the first base tag."""
    tags = [t for t in base_tags.split(",") if t]
    if len(tags) < 2:
        raise SystemExit(f"--mode {label}: give at least two base eval seeds to split")
    half = len(tags) // 2
    a, b = "+".join(tags[:half]), "+".join(tags[half:])
    sets = evalset.align([evalset.load(evals, a, score), evalset.load(evals, b, score),
                          evalset.load(evals, model_spec, score)])
    return {"label": label, "half_a": a, "half_b": b, "model": model_spec, "sets": sets}


def bin_names(edges):
    return ["0"] + [f"({edges[j]}, {edges[j + 1]}]" for j in range(len(edges) - 1)]


def mode_columns(mode, edges, mask):
    """Per-problem columns [problems, 3 * bins] over the problems in mask: in bin, in bin and dropped, half-B rate in
    bin; and the bin of each problem."""
    a, b, m = mode["sets"]
    bins = passk.bin_by_rate(a["counts"][mask] / a["n"], [float(e) for e in edges]) + 1   # 0 = the zero bin
    rate_b = b["counts"][mask] / b["n"]
    dropped = (m["counts"][mask] == 0).astype(float)
    nb = len(edges)
    cols = np.zeros((int(mask.sum()), 3 * nb))
    for j in range(nb):
        inside = (bins == j).astype(float)
        cols[:, 3 * j], cols[:, 3 * j + 1], cols[:, 3 * j + 2] = inside, inside * dropped, inside * rate_b
    return cols, bins


def ratios(means, nb):
    """(dropped share, half-B base rate) per bin from column means [..., 3 * bins]; NaN for an empty bin."""
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = means[..., 0::3]
        return means[..., 1::3] / inside, means[..., 2::3] / inside


def ci(boot):
    boot = np.asarray(boot, dtype=float)
    boot = boot[np.isfinite(boot)]
    return [float(x) for x in np.quantile(boot, [0.025, 0.975])] if boot.size else None


def num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def build(args):
    if len(args.mode) != 2:
        raise SystemExit("give exactly two --mode entries (the first minus the second is the difference)")
    modes = [load_mode(args.evals, label, base, model, args.score) for label, base, model in args.mode]
    first = modes[0]["sets"][0]
    for mode in modes[1:]:
        if mode["sets"][0]["index"].tolist() != first["index"].tolist():
            mode["sets"] = evalset.align([first] + mode["sets"])[1:]
    n_nums = first["n_nums"]
    edges = args.edges
    names = bin_names(edges)
    idx = passk.bootstrap_indices(len(n_nums), args.bootstrap, args.seed, groups=n_nums)
    report = {"score": args.score, "edges": [str(e) for e in edges], "bins": names, "bootstrap": args.bootstrap,
              "seed": args.seed, "modes": [{k: m[k] for k in ("label", "half_a", "half_b", "model")} |
                                           {"n": [s["n"] for s in m["sets"]]} for m in modes], "strata": {}}
    for stratum, k in (("4_numbers", 4), ("3_numbers", 3)):
        mask = n_nums == k
        if not mask.any():
            continue
        sub = passk.subset(idx, mask)
        point, boot, out = {}, {}, {"modes": {}, "difference": []}
        for mode in modes:
            cols, bins = mode_columns(mode, edges, mask)
            point[mode["label"]] = ratios(cols.mean(axis=0), len(names))
            boot[mode["label"]] = ratios(passk.resample_means(cols, sub), len(names))
            rows = []
            for j, name in enumerate(names):
                rows.append({"bin": name, "problems": int((bins == j).sum()),
                             "base_rate_half_b": num(point[mode["label"]][1][j]),
                             "dropped": num(point[mode["label"]][0][j]),
                             "dropped_ci95": ci(boot[mode["label"]][0][:, j]) if (bins == j).any() else None})
            out["modes"][mode["label"]] = rows
        x, y = (m["label"] for m in modes)
        for j, name in enumerate(names):
            d = point[x][0][j] - point[y][0][j]
            out["difference"].append({"bin": name, "difference": num(d),
                                      "ci95": ci(boot[x][0][:, j] - boot[y][0][:, j]) if np.isfinite(d) else None})
        report["strata"][stratum] = out
    return report


def _f(x, spec):
    return "-" if x is None else format(x, spec)


def show(report):
    x, y = (m["label"] for m in report["modes"])
    for m in report["modes"]:
        print(f"{m['label']}: bins from {m['half_a']} (n {m['n'][0]}), base rate from {m['half_b']} (n {m['n'][1]}), "
              f"dropped to zero by {m['model']} (n {m['n'][2]})")
    for stratum, st in report["strata"].items():
        print(f"\n{stratum}: bin of the half-A base rate | per mode: problems, half-B base rate, dropped share [95% CI]"
              f" | {x} - {y} [95% CI]")
        for j, name in enumerate(report["bins"]):
            cells = []
            for mode in (x, y):
                r = st["modes"][mode][j]
                c = r["dropped_ci95"]
                cells.append(f"{r['problems']:>4} {_f(r['base_rate_half_b'], '.3f'):>6} {_f(r['dropped'], '.3f'):>6} "
                             + (f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "[-, -]"))
            d = st["difference"][j]
            diff = _f(d["difference"], "+.3f") + (f" [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d["ci95"] else "")
            print(f"  {name:>13}  " + "  |  ".join(cells) + f"  |  {diff}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", nargs=3, action="append", default=[], metavar=("LABEL", "BASE_SEEDS", "MODEL"),
                    help="a mode: label, comma-separated base eval seeds (split in halves), trained model tag spec")
    ap.add_argument("--edges", nargs="+", type=str, default=[str(e) for e in EDGES],
                    help="bin edges of the base solve rate (fractions allowed; default 0 1/64 1/8 1/2 1)")
    ap.add_argument("--score", choices=sorted(evalset.FIELDS), default="strict")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    args.edges = parse_edges(args.edges)
    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
