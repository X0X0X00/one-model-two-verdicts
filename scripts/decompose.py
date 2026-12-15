#!/usr/bin/env python
"""Split GRPO's gain in log pass@1 into validity, per-candidate skill, search breadth and selection (H2).

python scripts/decompose.py --base base --models main-50 main-400 --out $GRPO_PASSK_DATA/analysis/decompose.json
python scripts/decompose.py --base eval_t06 --models cot_t06 --intersect --attempts-dir DIR
python scripts/decompose.py --base base --models main-400 --truncation-term

Reads only the per-completion arrays <tag>.npz that scripts/analyze_attempts.py saves (in --attempts-dir), so the
candidate extractor never runs again. Per completion: V = the final answer is valid (div_by_zero, wrong_value or
correct), C = it is correct, m = distinct attempts, h = attempts that hit the target, H = (h > 0). --score lenient
takes V and C from the lenient verifier; the attempts stay the same.

Every mean is problem-weighted: E[f] is the mean over the stratum's problems of the mean of f over the problem's
completions, so tags with different n per problem stay comparable. A conditional quantity is a ratio of such means
(not a mean of per-problem ratios, which a problem without a valid final answer would leave undefined):
  v = E[V]                       validity of the final answer
  a = E[V h] / E[V m]            per-attempt hit rate of valid-final completions
  M(k) = E[V 1{m = k}] / E[V]    the distribution of m over valid-final completions
  q = E[V H] / E[V]              P(some attempt hits | valid final)
  s = E[C V H] / E[V H]          selection: P(correct | valid final, some attempt hits)
  e = E[C V (1 - H)]             correct without an extracted hit: an extraction residual, normally 0
  Q(a, M) = sum_k M(k) (1 - (1 - a)^k), the hit share if the m attempts of a completion were independent draws at a
  rho = q / Q(a, M)              what independent draws miss (see the caveats)
A correct final answer is valid, so pass@1 = E[C] = v q s + e, and log(v q s) = log v + log Q(a, M) + log rho + log s.

Against --base (0), each model (1) splits D = log(v1 q1 s1) - log(v0 q0 s0) into five terms that sum to D exactly:
Delta log v, Delta log rho, Delta log s, and the Shapley split of Delta log Q into an a-part and an M-part,
  phi_a = [log Q(a1, M0) - log Q(a0, M0) + log Q(a1, M1) - log Q(a0, M1)] / 2,
  phi_M = [log Q(a0, M1) - log Q(a0, M0) + log Q(a1, M1) - log Q(a1, M0)] / 2,
where Q(a1, M0) takes a from the model and the m distribution from the base. v, rho and s enter log(v q s) additively,
so in a Shapley split over (v, a, M, rho, s) their values are their differences, and a and M get phi_a and phi_M.
Each term is also a share of D; H2 says share_v + share_M > 1/2 in reason mode. H2's second test is the observed hit
share against Q, within 0.05: q - Q(a, M) for valid-final completions, and E[H] - Q(a', M') for all completions, with
a' = E[h] / E[m] and M' the distribution of m over all completions.

--truncation-term (needs the truncated flag of a newer analyze_attempts.py .npz) reports truncated completions as a
term of their own: v = f (v / f) with f = P(not truncated), so Delta log v = Delta log f + Delta log(v / f), the part
of the validity change that is finishing within the token cap and the rest; both are printed under v and stored in
vs_base[t]["v_split"]. The five terms and everything else stay as they are.

CIs are 95% percentiles of a problem-level bootstrap stratified by number count (passk.bootstrap_indices), with the
same indices for every tag, so model-vs-base terms are paired; passk.subset gives each stratum its resamples. If v, q,
s or Q is 0 the logs are undefined: the stratum gets None, and the resamples where it happens are dropped (the
fraction dropped is reported). The tags must cover the same problems, or --intersect keeps the common ones.

Caveats:
- a is pooled over the stratum's problems. When problems differ in difficulty, independent draws at the pooled a
  predict a higher hit share than per-problem rates would (1 - (1 - a)^m is concave in a), and this heterogeneity
  ends up in rho, lowering it, together with the correlation between the attempts of one completion.
- the split treats M as given, but a model that stops at its first hit writes fewer attempts when it hits early, so
  m depends on the hits. Stopping shortens M and pushes rho above 1: part of the effect of breadth lands in rho.
- shares are ratios to D: unstable, with wide CIs, when D is near 0.
- e is left out: D is the gain in log(v q s), which is the gain in log pass@1 only when e = 0 for both tags.
"""
import argparse
import json
import os
from functools import reduce
from pathlib import Path

import numpy as np

from grpo_passk import passk

SCORES = {"strict": ("valid", "correct"), "lenient": ("valid_lenient", "correct_lenient")}
STRATA = {"all": None, "3_numbers": 3, "4_numbers": 4}
FACTORS = ("v", "q", "s", "Q")  # the logs need all four > 0
TERMS = ("v", "a", "M", "rho", "s")
TOLERANCE = 0.05
TINY = 1e-12  # |D| below this is rounding (identical tags): no shares


def load(attempts_dir, tag, score, truncation=False):
    path = attempts_dir / f"{tag}.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/analyze_attempts.py on {tag} first")
    z = np.load(path)
    if (z["index"] < 0).any():
        raise SystemExit(f"{path} has completions without an eval index, so its problems cannot be paired")
    valid, correct = SCORES[score]
    out = {"index": z["index"], "n_nums": z["n_nums"], "m": z["n_attempts"], "h": z["n_hits"],
           "H": z["any_hit"].astype(bool), "V": z[valid].astype(bool), "C": z[correct].astype(bool)}
    if truncation:
        if "truncated" not in z.files:
            raise SystemExit(f"{path} has no truncated flag: run scripts/analyze_attempts.py on {tag} again")
        out["T"] = z["truncated"].astype(bool)
    return out


def common_problems(data, intersect):
    """Sorted eval indices of the problems that every tag has; differing sets are refused unless intersect."""
    sets = {tag: np.unique(d["index"]) for tag, d in data.items()}
    common = reduce(np.intersect1d, sets.values())
    sizes = ", ".join(f"{tag} {len(s)}" for tag, s in sets.items())
    if intersect:
        print(f"--intersect: kept {len(common)} common problems ({sizes})")
    elif any(len(s) != len(common) for s in sets.values()):
        raise SystemExit(f"the tags cover different problems ({sizes}; {len(common)} in common): "
                         f"pass --intersect to keep the common ones")
    if not len(common):
        raise SystemExit("the tags have no problem in common")
    return common


def positions(d, common):
    keep = np.isin(d["index"], common)
    return keep, np.searchsorted(common, d["index"][keep])


def problem_n_nums(data, common):
    """The number count of each common problem; every tag must agree on it."""
    found = []
    for d in data.values():
        keep, pos = positions(d, common)
        n = np.zeros(len(common), dtype=int)
        n[pos] = d["n_nums"][keep]
        found.append(n)
    if any((n != found[0]).any() for n in found):
        raise SystemExit("the tags disagree on the number count of a problem: were they sampled on one split?")
    return found[0]


def problem_means(d, common, width):
    """(per-problem means of the products in the formulas, completions per problem); M and M_all are histograms of m
    of shape [problems, width], M over valid-final completions only."""
    keep, pos = positions(d, common)
    V, H, C, m, h = (d[k][keep] for k in ("V", "H", "C", "m", "h"))
    n = np.bincount(pos, minlength=len(common))

    def mean(w):
        return np.bincount(pos, weights=np.asarray(w, dtype=float), minlength=len(common)) / n

    def hist(w):
        cells = np.bincount(pos * width + m, weights=np.asarray(w, dtype=float), minlength=len(common) * width)
        return cells.reshape(-1, width) / n[:, None]

    cols = {"V": mean(V), "Vh": mean(V * h), "Vm": mean(V * m), "VH": mean(V & H), "CVH": mean(C & V & H),
            "CV_noH": mean(C & V & ~H), "C": mean(C), "H": mean(H), "h": mean(h), "m": mean(m),
            "M": hist(V), "M_all": hist(np.ones(len(m)))}
    if "T" in d:
        cols["F"] = mean(~d["T"][keep])
    return cols, n


def means(cols, idx=None):
    """Problem-weighted mean of every column: one value, or one per resample of idx (leading axis)."""
    flat = [c.reshape(len(c), -1) for c in cols.values()]
    mu = np.concatenate(flat, axis=1)
    mu = mu.mean(axis=0) if idx is None else passk.resample_means(mu, idx)
    parts = np.split(mu, np.cumsum([f.shape[1] for f in flat])[:-1], axis=-1)
    return {k: p if cols[k].ndim > 1 else p[..., 0] for k, p in zip(cols, parts)}


def hit_share(a, M):
    """Q(a, M) = sum_k M(k) (1 - (1 - a)^k), for a of any leading shape."""
    return (M * (1 - (1 - np.asarray(a)[..., None]) ** np.arange(M.shape[-1]))).sum(axis=-1)


def factors(mu):
    """v, a, M, q, s, e, Q, rho (and the all-completion hit share against its Q) from problem-weighted means."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = {"pass_at_1": mu["C"], "v": mu["V"], "a": mu["Vh"] / mu["Vm"], "q": mu["VH"] / mu["V"],
             "s": mu["CVH"] / mu["VH"], "e": mu["CV_noH"], "M": mu["M"] / np.asarray(mu["V"])[..., None]}
        f["Q"] = hit_share(f["a"], f["M"])
        f["rho"] = f["q"] / f["Q"]
        f["hit_all"], f["Q_all"] = mu["H"], hit_share(mu["h"] / mu["m"], mu["M_all"])
        if "F" in mu:
            f["f"] = mu["F"]
    f["ok"] = np.all([np.isfinite(f[k]) & (f[k] > 0) for k in FACTORS], axis=0)
    return f


def shapley(log_q):
    """(phi_a, phi_M) from log_q[i][j] = log Q(a_i, M_j), 0 = base and 1 = model: the gain each player brings when it
    switches to the model, averaged over the two orders of switching."""
    return ((log_q[1][0] - log_q[0][0] + log_q[1][1] - log_q[0][1]) / 2,
            (log_q[0][1] - log_q[0][0] + log_q[1][1] - log_q[1][0]) / 2)


def terms(f0, f1):
    """(D, {term: value}) for model f1 against base f0; the five terms sum to D = Delta log(v q s)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        log_q = [[np.log(hit_share(fa["a"], fm["M"])) for fm in (f0, f1)] for fa in (f0, f1)]
        out = {k: np.log(f1[k]) - np.log(f0[k]) for k in ("v", "rho", "s")}
        out["a"], out["M"] = shapley(log_q)
        total = np.log(f1["v"] * f1["q"] * f1["s"]) - np.log(f0["v"] * f0["q"] * f0["s"])
    return total, {k: out[k] for k in TERMS}


def num(x):
    return float(x) if np.isfinite(x) else None


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if x.size else None


def gap(observed, predicted, boot):
    if not np.isfinite(observed - predicted):
        return None
    d = float(observed - predicted)
    return {"observed": float(observed), "Q": float(predicted), "gap": d, "ci95": ci(boot),
            "within_0.05": abs(d) <= TOLERANCE}


def describe(p, b, completions):
    out = {"completions": int(completions)}
    out |= {k: num(p[k]) for k in ("pass_at_1", "v", "a", "q", "s", "e", "Q", "rho")}
    finite = np.isfinite(p["M"]).all()
    out["m_mean"] = float(p["M"] @ np.arange(len(p["M"]))) if finite else None
    if "f" in p:
        out["p_finished"] = num(p["f"])
    out["m_dist"] = {str(k): float(x) for k, x in enumerate(p["M"]) if x > 0} if finite else None
    out["degenerate"] = {k: num(p[k]) for k in FACTORS if not (np.isfinite(p[k]) and p[k] > 0)}  # None: 0 / 0
    out["log"] = None
    if p["ok"]:
        out["log"] = {k: float(np.log(p[k])) for k in ("v", "Q", "rho", "s")} | {
            "vqs": float(np.log(p["v"] * p["q"] * p["s"]))}
    out["hit_vs_Q"] = {"valid_final": gap(p["q"], p["Q"], b["q"] - b["Q"]),
                       "all": gap(p["hit_all"], p["Q_all"], b["hit_all"] - b["Q_all"])}
    return out


def compare(p0, p1, b0, b1):
    """The decomposition of one model against the base in one stratum, with paired bootstrap CIs."""
    if not (p0["ok"] and p1["ok"]):
        return {"total": None, "terms": None, "share_v_plus_M": None}
    total, parts = terms(p0, p1)
    ok = b0["ok"] & b1["ok"]
    btotal, bparts = terms(b0, b1)
    btotal, bparts = btotal[ok], {k: x[ok] for k, x in bparts.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        bshare = {k: np.where(abs(btotal) > TINY, x / btotal, np.nan) for k, x in bparts.items()}

    def share(x):
        return float(x / total) if abs(total) > TINY else None

    return {"total": {"value": float(total), "ci95": ci(btotal)},
            "delta_log_pass_at_1": float(np.log(p1["pass_at_1"] / p0["pass_at_1"])),
            "terms": {k: {"value": float(parts[k]), "ci95": ci(bparts[k]), "share": share(parts[k]),
                          "share_ci95": ci(bshare[k])} for k in TERMS},
            "share_v_plus_M": {"value": share(parts["v"] + parts["M"]), "ci95": ci(bshare["v"] + bshare["M"])},
            "bootstrap_dropped": float(1 - ok.mean())} | ({"v_split": v_split(p0, p1, b0, b1, ok, total, btotal)}
                                                          if "f" in p0 else {})


def v_split(p0, p1, b0, b1, ok, total, btotal):
    """Delta log v as finishing within the cap (Delta log f) and the rest (Delta log(v / f)), --truncation-term."""
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, fn in (("finish", lambda p: np.log(p["f"])), ("v_per_finished", lambda p: np.log(p["v"] / p["f"]))):
            value, boot = fn(p1) - fn(p0), (fn(b1) - fn(b0))[ok]
            out[name] = {"value": num(value), "ci95": ci(boot),
                         "share": float(value / total) if abs(total) > TINY and np.isfinite(value) else None,
                         "share_ci95": ci(np.where(abs(btotal) > TINY, boot / btotal, np.nan))}
    return out


def build(args):
    tags = list(dict.fromkeys([args.base, *args.models]))
    data = {t: load(args.attempts_dir, t, args.score, getattr(args, "truncation_term", False)) for t in tags}
    common = common_problems(data, args.intersect)
    n_nums = problem_n_nums(data, common)
    width = 1 + max(int(d["m"][positions(d, common)[0]].max(initial=0)) for d in data.values())
    cols, sizes = {}, {}
    for t, d in data.items():
        cols[t], sizes[t] = problem_means(d, common, width)
    idx = passk.bootstrap_indices(len(common), args.bootstrap, args.seed, groups=n_nums)

    report = {"score": args.score, "base": args.base, "models": tags[1:], "attempts_dir": str(args.attempts_dir),
              "bootstrap": args.bootstrap, "seed": args.seed, "intersect": args.intersect,
              "problems": {"used": len(common), "per_tag": {t: len(np.unique(d["index"])) for t, d in data.items()}},
              "strata": {}}
    for name, k in STRATA.items():
        mask = np.ones(len(common), bool) if k is None else n_nums == k
        if not mask.any():
            continue
        sub = passk.subset(idx, mask)
        point, boot = {}, {}
        for t in tags:
            c = {key: v[mask] for key, v in cols[t].items()}
            point[t], boot[t] = factors(means(c)), factors(means(c, sub))
        report["strata"][name] = {
            "problems": int(mask.sum()),
            "tags": {t: describe(point[t], boot[t], sizes[t][mask].sum()) for t in tags},
            "vs_base": {t: compare(point[args.base], point[t], boot[args.base], boot[t]) for t in tags[1:]},
        }
    return report


def fmt(x, spec):
    return format(x, spec) if x is not None else format("-", spec.split(".")[0].replace("+", ""))


def fmt_ci(c):
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]" if c else "-"


def show(report):
    base = report["base"]
    print(f"score {report['score']}; problem-weighted means; CIs from {report['bootstrap']} paired problem-level "
          f"bootstrap resamples (seed {report['seed']})\n"
          f"q-Q: valid-final hit share minus Q(a, M); all: E[H] - Q(a', M') over all completions")
    for name, st in report["strata"].items():
        print(f"\n{name}: {st['problems']} problems")
        print(f"  {'':12}{'compl':>6}{'pass@1':>7}{'v':>6}{'a':>6}{'m':>6}{'q':>6}{'Q':>6}{'rho':>6}{'s':>6}{'e':>6}"
              f"{'q-Q':>7}{'all':>7}")
        for tag, r in st["tags"].items():
            gaps = [g["gap"] if g else None for g in r["hit_vs_Q"].values()]
            print(f"  {tag:12}{r['completions']:>6}{r['pass_at_1']:>7.3f}{fmt(r['v'], '>6.3f')}{fmt(r['a'], '>6.3f')}"
                  f"{fmt(r['m_mean'], '>6.2f')}{fmt(r['q'], '>6.3f')}{fmt(r['Q'], '>6.3f')}{fmt(r['rho'], '>6.2f')}"
                  f"{fmt(r['s'], '>6.3f')}{r['e']:>6.3f}{fmt(gaps[0], '>+7.3f')}{fmt(gaps[1], '>+7.3f')}")
        for tag, c in st["vs_base"].items():
            if c["total"] is None:
                why = "; ".join(f"{t}: " + ", ".join(f"{k} = 0" if x == 0 else f"{k} undefined" for k, x in
                                                   st["tags"][t]["degenerate"].items())
                                for t in (base, tag) if st["tags"][t]["degenerate"])
                print(f"  {tag} vs {base}: logs undefined ({why})")
                continue
            t = c["total"]
            print(f"  {tag} vs {base}: Delta log(vqs) {t['value']:+.3f} {fmt_ci(t['ci95'])}, Delta log pass@1 "
                  f"{c['delta_log_pass_at_1']:+.3f}; {c['bootstrap_dropped']:.1%} of resamples dropped")
            print(f"    {'term':6}{'value':>8}{'95% CI':>17}{'share':>8}{'95% CI':>17}")
            for k, x in c["terms"].items():
                print(f"    {k:6}{x['value']:>+8.3f}{fmt_ci(x['ci95']):>17}{fmt(x['share'], '>+8.2f')}"
                      f"{fmt_ci(x['share_ci95']):>17}")
            for k, x in c.get("v_split", {}).items():
                print(f"    {'v: ' + k:6}{fmt(x['value'], '>+8.3f')}{fmt_ci(x['ci95']):>17}{fmt(x['share'], '>+8.2f')}"
                      f"{fmt_ci(x['share_ci95']):>17}")
            vm = c["share_v_plus_M"]
            print(f"    {'v+M':6}{'':>8}{'':>17}{fmt(vm['value'], '>+8.2f')}{fmt_ci(vm['ci95']):>17}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--score", choices=sorted(SCORES), default="strict")
    ap.add_argument("--attempts-dir", type=Path, default=data / "analysis" / "attempts")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--intersect", action="store_true", help="restrict every tag to the problems they all have")
    ap.add_argument("--truncation-term", action="store_true",
                    help="also split Delta log v into finishing within the cap and the rest (needs truncated)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
