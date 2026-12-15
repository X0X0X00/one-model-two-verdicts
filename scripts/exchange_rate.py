#!/usr/bin/env python
"""How many base samples one trained sample is worth: k_eq solves base pass@k_eq = model pass@k.

python scripts/exchange_rate.py --base base base-s1 base-s2 base-s3 base-s4 base-s5 base-s6 base-s7 \
    --model main-400 main-seed1-400 main-seed2-400 main-seed3-400 main-seed4-400 main-seed5-400 main-seed6-400 \
    main-seed7-400 --out $GRPO_PASSK_DATA/analysis/exchange_main400.json
python scripts/exchange_rate.py --base base-t1 --model main-400 --score lenient

The base curve b(j) = pass@j, with b(0) = 0 and joined linearly between integers, is followed until it first reaches
the model's pass@k: k_eq_int is the smallest integer j with b(j) >= model pass@k, and k_eq the point of the joined
curve where it gets there (between k_eq_int - 1 and k_eq_int). rate = k_eq / k is how many base samples one model
sample is worth at that k (below 1 the base needs fewer samples than the model). At equal tokens, token_rate = rate *
L_base / L_model, with L the stratum mean of the per-problem mean generated tokens (counts.json mean_tokens; a
truncated sample counts its cap): how many base tokens one model token is worth. When the base does not reach the
target within its n samples, k_eq is censored (> n_base) and given as None; no curve is extended beyond its n.
Where the model's pass@k is at or near 1 (3-number problems at large k), k_eq is where the base solves its last
problems, which depends on n_base: read it as a bound, not a rate.

95% CIs: percentile bootstrap over problems, stratified by number count, base and model resampled with the same
indices (paired), the token ratio recomputed in each resample. A censored resample counts as infinite, so a bound
in the censored region is None (the rate is then only known to exceed n_base / k); the share of censored resamples
is reported. Several tags per side are pooled (grpo_passk/pooling.py): seeds of one eval setting add up to one
sample of n = the sum of their n, so eight n = 256 base seeds reach k = 2048. Rows at k = 1, 2, 4, ... n_model; the
headline is k = n_model / 2. All problems and per number count ("all" gives the number counts the shares of
--all-weights, default 245 : 255, decision rule 1: curves and token means); --score lenient reads the lenient
verifier's counts.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import passk, pooling
from grpo_passk.countdown import split_sha256


def k_equivalent(base_curve, target):
    """(k_eq_int, k_eq) where base_curve (pass@1..n along the last axis, nondecreasing) joined linearly from
    b(0) = 0 first reaches target (one value per row); inf where it never does."""
    b = np.asarray(base_curve, dtype=float)
    t = np.broadcast_to(np.asarray(target, dtype=float), b.shape[:-1])
    reached = b >= t[..., None]
    first = reached.argmax(axis=-1)                                              # index of b(first + 1)
    padded = np.concatenate([np.zeros(b.shape[:-1] + (1,)), b], axis=-1)         # padded[j] = b(j)
    prev = np.take_along_axis(padded, first[..., None], -1)[..., 0]
    cur = np.take_along_axis(padded, first[..., None] + 1, -1)[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.clip(np.where(cur > prev, (t - prev) / (cur - prev), 1.0), 0.0, 1.0)
    never = ~reached.any(axis=-1)
    return np.where(never, np.inf, first + 1.0), np.where(never, np.inf, first + frac)


def ci95(x):
    """Percentile 95% interval; with infinite (censored) values the order statistics, inf given as None."""
    x = np.asarray(x, dtype=float)
    if np.isfinite(x).all():
        lo, hi = np.quantile(x, [0.025, 0.975])
    else:
        lo, hi = np.quantile(x, 0.025, method="lower"), np.quantile(x, 0.975, method="higher")
    return [None if not np.isfinite(v) else float(v) for v in (lo, hi)]


def _num(x):
    return None if not np.isfinite(x) else float(x)


def exchange(base, model, score, idx, shares=passk.ALL_SHARES):
    """Per stratum: the token means and, at each k, k_eq, rate and token_rate with paired bootstrap CIs."""
    cb, n_nums, tb = pooling.arrays(base, score)
    cm, _, tm = pooling.arrays(model, score)
    nb, nm = base["n"], model["n"]
    ks = passk.default_ks(nm)
    pb, pm = passk.per_problem(cb, nb, range(1, nb + 1)), passk.per_problem(cm, nm, ks)
    out = {}
    for name, m in pooling.strata(n_nums).items():
        sub = passk.subset(idx, m)
        w = passk.mask_weights(n_nums, m, shares)
        b, t = passk.wmean(pb[m], w), passk.wmean(pm[m], w)
        lb, lm = float(passk.wmean(tb[m], w)), float(passk.wmean(tm[m], w))
        boot_b, boot_t = passk.resample_means(pb[m], sub, w), passk.resample_means(pm[m], sub, w)
        boot_ratio = passk.resample_means(tb[m], sub, w) / passk.resample_means(tm[m], sub, w)
        rows = {}
        for i, k in enumerate(ks):
            k_int, k_eq = k_equivalent(b, t[i])
            _, boot_k = k_equivalent(boot_b, boot_t[:, i])
            rows[k] = {"model": float(t[i]), "base": float(b[k - 1]) if k <= nb else None,
                       "k_eq_int": _num(k_int), "k_eq": _num(k_eq), "k_eq_ci95": ci95(boot_k),
                       "rate": _num(k_eq / k), "rate_ci95": ci95(boot_k / k),
                       "token_rate": _num(k_eq / k * lb / lm), "token_rate_ci95": ci95(boot_k / k * boot_ratio),
                       "censored": float(np.mean(~np.isfinite(boot_k)))}
        out[name] = {"base_tokens": lb, "model_tokens": lm, "token_ratio": lb / lm,
                     "token_ratio_ci95": ci95(boot_ratio), "at_k": rows}
    return out


def side(meta):
    s = meta.get("sampling") or {}
    return {"tag": meta["tag"], "tags": meta["tags"], "n": meta["n"], "model": meta.get("model"),
            "prompt_style": (meta.get("prompt") or {}).get("style"), "temperature": s.get("temperature"),
            "top_p": s.get("top_p"), "max_tokens": s.get("max_tokens"), "seed": s.get("seed")}


def _ci(x, fmt):
    return "[" + ", ".join("-" if v is None else format(v, fmt) for v in x) + "]"


def show(report):
    b, m = report["base"], report["model"]
    print(f"'all' weighs {report.get('all_weights', 'problems')}")
    print(f"score {report['score']}; base {b['tag']} (n {b['n']}, {b['prompt_style']}, T {b['temperature']}, cap "
          f"{b['max_tokens']}); model {m['tag']} (n {m['n']}, {m['prompt_style']}, T {m['temperature']}, cap "
          f"{m['max_tokens']})")
    for name, s in report["strata"].items():
        print(f"\n{name}: a base sample is {s['base_tokens']:.0f} tokens, a model sample {s['model_tokens']:.0f}; "
              f"k_eq = base samples that match k model samples (None: not within n {b['n']})")
        print(f"  {'k':>5} {'model':>6} {'base':>6} {'k_eq [95% CI]':>26} {'rate [95% CI]':>24} "
              f"{'token rate [95% CI]':>24} {'cens':>5}")
        for k, r in s["at_k"].items():
            k_eq = "-" if r["k_eq"] is None else f"{r['k_eq']:.1f}"
            rate = "-" if r["rate"] is None else f"{r['rate']:.2f}"
            tok = "-" if r["token_rate"] is None else f"{r['token_rate']:.2f}"
            base = "-" if r["base"] is None else f"{r['base']:.3f}"
            print(f"  {k:>5} {r['model']:>6.3f} {base:>6} {k_eq + ' ' + _ci(r['k_eq_ci95'], '.1f'):>26} "
                  f"{rate + ' ' + _ci(r['rate_ci95'], '.2f'):>24} {tok + ' ' + _ci(r['token_rate_ci95'], '.2f'):>24}"
                  f" {r['censored']:>5.2f}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True, help="base eval tag(s); several seeds are pooled")
    ap.add_argument("--model", nargs="+", required=True, help="trained eval tag(s); several seeds are pooled")
    ap.add_argument("--score", choices=sorted(pooling.SCORE_KEY), default="strict")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    base, model = pooling.load(args.evals, args.base), pooling.load(args.evals, args.model)
    if split_sha256(base) != split_sha256(model) or \
            [p["index"] for p in base["problems"]] != [p["index"] for p in model["problems"]]:
        raise SystemExit(f"{base['tag']} and {model['tag']} were not sampled on the same problems")
    n_nums = pooling.arrays(base)[1]
    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    idx = passk.bootstrap_indices(len(n_nums), args.bootstrap, args.seed, groups=n_nums)
    report = {"score": args.score, "base": side(base), "model": side(model), "bootstrap": args.bootstrap,
              "seed": args.seed, "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "strata": exchange(base, model, args.score, idx, args.all_weights)}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
