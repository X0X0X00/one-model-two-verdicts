#!/usr/bin/env python
"""Two evals at the same number of generated tokens, from their counts.json files.

python scripts/compute_matched.py --a base --b direct-base
python scripts/compute_matched.py --a main-400 --b direct-400 --score lenient
python scripts/compute_matched.py --a main-400 main-seed1-400 --b base base-s1 base-s2 base-s3   # pooled seeds

A sample of A costs about L_a generated tokens and one of B L_b (each the mean over the stratum's problems of their
mean sample length, truncated samples included; the prompt is the same for every sample and not counted). At the
budget of k samples of A, B = k * L_a, B gets k * L_a / L_b samples; its pass@k at a fractional k is interpolated
linearly between the two integers around it. The comparison is paired over problems (bootstrap stratified by number
count, 95% percentile CIs) and stops where B would need more samples than it has. The token ratio L_a / L_b is
recomputed in each resample, so the CI carries its uncertainty too; where a resample would need more than B's n
samples it uses pass@n (beyond_n is the share of such resamples: above 0.025 the lower bound is not known and is
None). Also reported: the smallest number of B samples whose pass@k reaches A's pass@1, and its tokens.
Several tags per side are pooled (grpo_passk/pooling.py: seeds of one eval setting, n adds up). --reason and
--direct are the old names of --a and --b. "all" gives the number counts the shares of --all-weights (default
245 : 255 in token means, curves and differences); --all-weights problems gives the plain mean over the problems, as
earlier versions of this script did.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import passk, pooling
from grpo_passk.countdown import split_sha256


def interpolate(curves, k):
    """Per-problem pass@k at a fractional k >= 1 from curves [problems, n] (column j is pass@(j + 1))."""
    lo = int(np.floor(k))
    if lo >= curves.shape[1]:
        return curves[:, -1]
    frac = k - lo
    return curves[:, lo - 1] * (1 - frac) + curves[:, lo] * frac


def interpolate_rows(curves, k):
    """pass@k at a fractional k per row of curves [rows, n] (one k per row, clipped to [1, n])."""
    k = np.clip(np.asarray(k, dtype=float), 1.0, curves.shape[1])
    lo = np.floor(k).astype(int)
    hi = np.minimum(lo + 1, curves.shape[1])
    frac = k - lo
    rows = np.arange(len(curves))
    return curves[rows, lo - 1] * (1 - frac) + curves[rows, hi - 1] * frac


def matched(a, b, masks, idx, shares=passk.ALL_SHARES):
    pa = passk.per_problem(a["counts"], a["n"], range(1, a["n"] + 1))
    pb = passk.per_problem(b["counts"], b["n"], range(1, b["n"] + 1))
    ta, tb = a["tokens"], b["tokens"]
    out = {}
    for name, m in masks.items():
        w = passk.mask_weights(a["n_nums"], m, shares)
        la, lb = float(passk.wmean(ta[m], w)), float(passk.wmean(tb[m], w))
        sub = passk.subset(idx, m)
        boot_a, boot_b = passk.resample_means(pa[m], sub, w), passk.resample_means(pb[m], sub, w)
        boot_ratio = passk.resample_means(ta[m], sub, w) / passk.resample_means(tb[m], sub, w)
        rows = {}
        for k in passk.default_ks(a["n"]):
            kb = k * la / lb
            if kb > b["n"]:
                break
            d = pa[m, k - 1] - interpolate(pb[m], max(kb, 1.0))
            boot_kb = k * boot_ratio
            boot_d = boot_a[:, k - 1] - interpolate_rows(boot_b, boot_kb)
            beyond = float(np.mean(boot_kb > b["n"]))
            lo, hi = np.quantile(boot_d, [0.025, 0.975])
            rows[k] = {"tokens": k * la, "b_k": kb, "a": float(passk.wmean(pa[m, k - 1], w)),
                       "b": float(passk.wmean(interpolate(pb[m], max(kb, 1.0)), w)), "diff": float(passk.wmean(d, w)),
                       "ci95": [None if beyond > 0.025 else float(lo), float(hi)], "beyond_n": beyond}
        curve, target = passk.wmean(pb[m], w), passk.wmean(pa[m, 0], w)
        even = int(np.argmax(curve >= target)) + 1 if (curve >= target).any() else None
        out[name] = {"a_tokens": la, "b_tokens": lb, "token_ratio_ci95": [float(x) for x in
                                                                         np.quantile(boot_ratio, [0.025, 0.975])],
                     "at_a_k": rows, "break_even_b_k": even, "break_even_tokens": even * lb if even else None,
                     "a_pass_at_1": float(target)}
    return out


def setting(meta):
    s = meta.get("sampling") or {}
    return (f"{meta['tag']}: n {meta['n']}, {(meta.get('prompt') or {}).get('style')} prompt, "
            f"T {s.get('temperature')}, top-p {s.get('top_p')}, cap {s.get('max_tokens')}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", "--reason", dest="a", nargs="+", required=True,
                    help="eval tag(s) whose k samples set the token budget; several seeds are pooled")
    ap.add_argument("--b", "--direct", dest="b", nargs="+", required=True,
                    help="eval tag(s) given the same tokens; several seeds are pooled")
    ap.add_argument("--score", choices=sorted(pooling.SCORE_KEY), default="strict")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    a, b = pooling.load(args.evals, args.a), pooling.load(args.evals, args.b)
    if split_sha256(a) != split_sha256(b) or [p["index"] for p in a["problems"]] != [p["index"] for p in b["problems"]]:
        raise SystemExit(f"{a['tag']} and {b['tag']} were not sampled on the same problems")
    for meta in (a, b):
        meta["counts"], meta["n_nums"], meta["tokens"] = pooling.arrays(meta, args.score)
    masks = pooling.strata(a["n_nums"])
    if args.all_weights and (unshared := sorted(set(a["n_nums"].tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    idx = passk.bootstrap_indices(len(a["counts"]), args.bootstrap, args.seed, groups=a["n_nums"])
    report = {"a": a["tag"], "b": b["tag"], "a_tags": a["tags"], "b_tags": b["tags"], "score": args.score,
              "all_weights": passk.describe_shares(a["n_nums"], args.all_weights),
              "strata": matched(a, b, masks, idx, args.all_weights)}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"A = {setting(a)}\nB = {setting(b)}\n'all' weighs {report['all_weights']}")
    for name, s in report["strata"].items():
        print(f"\n{name}: a sample of A is {s['a_tokens']:.0f} tokens, one of B {s['b_tokens']:.0f}")
        print(f"  {'A k':>8} {'tokens':>8} {'B k':>9} {'A':>7} {'B':>7} {'diff [95% CI]':>24}")
        for k, r in s["at_a_k"].items():
            lo = "-" if r["ci95"][0] is None else f"{r['ci95'][0]:+.3f}"
            print(f"  {k:>8} {r['tokens']:>8.0f} {r['b_k']:>9.1f} {r['a']:>7.3f} {r['b']:>7.3f}"
                  f" {r['diff']:>+8.3f} [{lo}, {r['ci95'][1]:+.3f}]")
        even = s["break_even_b_k"]
        print(f"  B reaches A's pass@1 = {s['a_pass_at_1']:.3f} at k = {even} ({s['break_even_tokens']:.0f} tokens)"
              if even else f"  B never reaches A's pass@1 = {s['a_pass_at_1']:.3f} within its samples")
    return report


if __name__ == "__main__":
    main()
