#!/usr/bin/env python
"""Training seeds as the unit of replication: per-seed differences from a reference, the seed mean and its intervals,
the late-change statistic (decision rule 7) and the Holm-adjusted confirmatory endpoints (decision rule 8).

python scripts/seed_report.py --base base+base-s1+base-s2 --seeds main-400 main-s1-400 g4-400 --out seeds.json
python scripts/seed_report.py --base direct-base --seeds direct-400 direct-s1-400 \
    --late-from direct-200 direct-s1-200 --score lenient --out direct_seeds.json
python scripts/seed_report.py --endpoints docs/confirmatory_endpoints.json --out confirmatory.json
python scripts/seed_report.py --base base+base-s1 --seeds main-400 main-s1-400 --ablation g16=g16-400,g16-s1-400 \
    g4=g4-400 beta0.04=beta0.04-400 --out ablations.json
python scripts/seed_report.py --trend 128=len128-400:base-L128 128=len128-s1-400:base-L128 1024=main-400:base \
    1024=main-s1-400:base --trend-k 128 --out trend.json

A tag spec "a+b+c" pools eval seeds of one model (grpo_passk/evalset.py), e.g. the base sampled with eight eval seeds.
Each --seeds entry is one training run's checkpoint (itself possibly pooled over eval seeds). The seeds must be
replicates of one training recipe (plan A09: main, main-s1, long-s2..s4, all G 8 and beta 0); runs whose
run_config.json differs in anything but the seed, the run length and the save interval (G, beta, loss, cap, ...) are
refused (evalset.recipe_differences) unless --allow-mixed-recipes: those are ablation contrasts, not replicates.
Per stratum (all, 3 and 4 numbers) and k = 1 .. the smallest n ("all" gives the number counts the shares of
--all-weights, default 245 : 255, decision rule 1; within one number count every problem weighs the same):
- per seed, d_s(k) = pass@k(seed) - pass@k(--base) with a paired percentile 95% CI over problems (shared bootstrap
  indices, stratified by number count, so every seed and the reference are resampled alike), and the simultaneous 95%
  band over every k (passk.simultaneous_band): the k up to which the band has the seed ahead at every k
  ("ahead through K"), the k ranges where the reference is ahead, and whether the band certifies a crossover. The
  band covers k = 1 .. the smallest n, but what it certifies is read at k <= n/2 of the smallest n (claim_k_max;
  decision rule 3, as in passk_report.py): "certified" holds passk.band_ranges there, and the printed ranges and the
  's of S seeds' verdicts come from it. ahead_through, model_ahead, ref_ahead and certified_crossover read the
  whole band;
- the seed mean of d_s with: a t-interval on S - 1 df (between-seed spread: the seeds are the replicates, for the same
  problems); the problem-bootstrap interval of the seed mean (the same problems resampled for every seed: new problems,
  the same seeds); and a combined interval for new problems and new seeds, mean +- t(df) sqrt(sd^2 / S + se^2), sd
  the between-seed SD, se the bootstrap SE of the seed mean and df the Welch-Satterthwaite degrees of freedom of that
  sum (S - 1 for the seed part, problems - 1 for the problem part, so df lies between the two). It is NOT
  conservative with few seeds: when the seed spread is as large as the problem SE or larger, a seed SD that comes out
  low by chance also raises df and lowers the critical value (simulated size at 0.05: about 0.12 with S = 2, 0.08 with
  S = 3). The seed-level test therefore rejects only when the combined AND the seeds-only t test reject:
  p_seed_level = max(p_combined, p_t), and seed_level_ci95 is the envelope of the two intervals (simulated size at
  most about 0.06 for S = 2..5; tests/test_seed_report.py). Two-sided p-values of each (t, combined, bootstrap,
  seed level);
- per-seed band verdicts as "s of S seeds" at k <= claim_k_max: ahead up to k, seed ahead at k, reference ahead at k,
  certified crossover.
--late-from TAG... (one per --seeds entry, same order) adds the late change, d_s(k) = pass@k(seed) - pass@k(from),
with the same intervals. Decision rule 7 as registered: 'narrowing' only if the problem-bootstrap interval of the seed
mean at k = --late-k (default 128) lies below zero (rule7.narrowing). That interval holds the training seeds fixed
(these runs, new problems), so the printed text claims "narrowing with training" only when the seed-level interval
(rule 4: t over seeds, and the combined one) lies below zero as well (rule7.narrowing_over_seeds); when only the
bootstrap one does, it reads "narrowing in these S runs (problem bootstrap); over training seeds: change of x
[seed-level interval]"; otherwise "change of x [lo, hi]" with the three intervals.

--ablation NAME=TAG[,TAG...] (plan A09) sets each ablation arm (runs of one other recipe: G, beta, loss, cap, ...)
against the --seeds replicates, per stratum at the shown k: the contrast mean(arm d) - mean(seed d), d the difference
from --base, with the pooled between-seed SD (the seeds and every arm with two or more runs, pooled over their
degrees of freedom), SE = sd sqrt(1 / runs + 1 / S) and a t-interval on the pooled df; the effect is claimed only if
that interval excludes zero ("arm higher" / "arm lower"), otherwise "not resolved". The paired problem-bootstrap CI of
the contrast (these runs, new problems) is given beside it; the arm's runs must share one recipe, and the keys in which
it differs from the seeds are listed.

--trend CAP=MODEL:BASE ... (plan R06, F4) is the cap dose-response test, alone: per pair the 4-number difference
pass@k(MODEL) - pass@k(BASE) at k = --trend-k (128), BASE sampled at the same cap; Spearman's rank correlation of
those differences with log cap (average ranks for ties) and its two-sided permutation p-value (exact over every
permutation for up to 8 pairs, else --trend-permutations random ones, seed --seed).

--endpoints FILE runs the confirmatory family instead (docs/confirmatory_endpoints.json is decision rule 8): a JSON
list of endpoints, or {"endpoints": [...], notes}, each {"name", "kind": "vs_base" | "late", "k", "score", "stratum"
(default 4_numbers), and "base" + "seeds" (vs_base) or "from" + "to" (late, paired by position)}. Seeds whose tags
lack counts.json are left out and listed; an endpoint with no seed (or no base) is 'missing' and enters Holm as p = 1,
so the adjustment is the one for the whole family. With two or more seeds the p-value is the seed-level one,
max(p_combined, p_t) (see above: the combined test alone rejects a true zero about 12% of the time with two seeds),
with a single seed the problem-bootstrap one (p_source says which); Holm at --alpha (default 0.05) over all endpoints
of the file decides 'reject'. p_holm_combined (the combined test alone, the rule before 11/21) and p_holm_t (the
seeds-only t-test on S - 1 df; with two seeds it has one degree of freedom) are given beside it. An endpoint's seeds
must be replicates of one recipe as above ("mixed_recipes_ok": true in the endpoint lifts that).
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from grpo_passk import evalset, inference, passk


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def first_false(mask):
    """Number of leading True values (the k up to which a band has the model ahead, for k = 1, 2, ...)."""
    mask = np.asarray(mask, bool)
    return int(mask.argmin()) if not mask.all() else int(mask.size)


def seed_mean_stats(means, boots, problems, alpha=0.05):
    """Seed-level arrays per k from per-seed mean differences [S, K] and their resampled means [S, B, K] over the given
    number of problems; stats_at turns one column into the intervals and p-values."""
    means, boots = np.asarray(means, float), np.asarray(boots, float)
    boot_mean = boots.mean(axis=0)
    out = {"S": means.shape[0], "problems": int(problems), "alpha": alpha, "mean": means.mean(axis=0),
           "se_problems": boot_mean.std(axis=0), "boot_ci": np.quantile(boot_mean, [alpha / 2, 1 - alpha / 2], axis=0),
           "p_boot": inference.bootstrap_p(boot_mean), "boot_mean": boot_mean}
    if out["S"] >= 2:
        out["sd_seeds"] = means.std(axis=0, ddof=1)
    return out


def _p_t(t, df):
    """Two-sided t p-value; an infinite t (zero spread) gives 0, an undefined one (0 / 0) gives 1."""
    if np.isnan(t):
        return 1.0
    return 0.0 if np.isinf(t) else inference.t_two_sided_p(float(t), df)


def stats_at(st, j):
    """The seed-level statistics of column j as plain numbers: bootstrap interval, t-interval on S - 1 df, combined
    interval on Welch-Satterthwaite df, and their p-values."""
    s, alpha = st["S"], st["alpha"]
    mean, se = float(st["mean"][j]), float(st["se_problems"][j])
    out = {"S": s, "mean": _f(mean), "se_problems": _f(se), "boot_ci95": [_f(st["boot_ci"][0][j]),
                                                                          _f(st["boot_ci"][1][j])],
           "p_boot": _f(st["p_boot"][j])}
    if s >= 2:
        sd = float(st["sd_seeds"][j])
        crit = inference.t_ppf(1 - alpha / 2, s - 1)
        comb = math.sqrt(sd ** 2 / s + se ** 2)
        df = inference.satterthwaite_df([sd ** 2 / s, se ** 2], [s - 1, st["problems"] - 1])
        crit_c = inference.t_ppf(1 - alpha / 2, df) if np.isfinite(df) else crit
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat, c_stat = np.float64(mean) / (sd / math.sqrt(s)), np.float64(mean) / comb
        out |= {"sd_seeds": _f(sd), "t_crit": crit,
                "t_ci95": [_f(mean - crit * sd / math.sqrt(s)), _f(mean + crit * sd / math.sqrt(s))],
                "combined_se": _f(comb), "combined_df": _f(df), "combined_crit": crit_c,
                "combined_ci95": [_f(mean - crit_c * comb), _f(mean + crit_c * comb)],
                "p_t": _p_t(t_stat, s - 1), "p_combined": _p_t(c_stat, df if np.isfinite(df) else s - 1)}
        out["p_seed_level"] = max(out["p_t"], out["p_combined"])
        out["seed_level_ci95"] = seed_level_ci(out)
    return out


def seed_level_ci(x):
    """The envelope of the t and combined intervals: 0 lies outside it exactly when both tests reject."""
    lo = [v for v in (x["t_ci95"][0], x["combined_ci95"][0]) if v is not None]
    hi = [v for v in (x["t_ci95"][1], x["combined_ci95"][1]) if v is not None]
    return [min(lo) if len(lo) == 2 else None, max(hi) if len(hi) == 2 else None]


def paired_differences(pairs, idx, mask, kmax, w=None):
    """Per pair (a, b): d = pass@k(a) - pass@k(b) per problem of the stratum for k = 1..kmax, its (w-weighted) mean
    and resamples."""
    sub = passk.subset(idx, mask)
    every = np.arange(1, kmax + 1)
    out = []
    for a, b in pairs:
        d = passk.per_problem(a["counts"][mask], a["n"], every) - passk.per_problem(b["counts"][mask], b["n"], every)
        out.append((passk.wmean(d, w), passk.resample_means(d, sub, w)))
    return out


def claim_k(kmax):
    """The largest k a claim is read at: n/2 of the smallest n (decision rule 3), at least 1."""
    return max(1, kmax // 2)


def band_verdict(mean, boot, ks, claim):
    """The simultaneous band over k = 1..K; whole-band fields, and "certified" (passk.band_ranges) at k <= claim."""
    lo, hi, crit = passk.simultaneous_band(mean, boot)
    every = np.arange(1, len(mean) + 1)
    return {"band_crit": crit, "ahead_through": first_false(lo > 0), "model_ahead": passk.runs(every, lo > 0),
            "ref_ahead": passk.runs(every, hi < 0), "certified_crossover": passk.certified_crossover(lo, hi),
            "claim_k_max": claim, "certified": passk.band_ranges(every[:claim], lo[:claim], hi[:claim]),
            "band": {k: [float(lo[k - 1]), float(hi[k - 1])] for k in ks},
            "half_width": {k: float((hi[k - 1] - lo[k - 1]) / 2) for k in ks}}


def verdict_counts(verdicts, ks, claim):
    """'s of S seeds' tables from what each seed's band certifies at k <= claim (n/2)."""
    s = len(verdicts)
    cert = [v["certified"] for v in verdicts]
    at = [k for k in ks if k <= claim]
    return {"S": s, "claim_k_max": claim,
            "ahead_through_k": {k: sum(c["ahead_up_to"] >= k for c in cert) for k in at},
            "seed_ahead_at_k": {k: sum(v["band"][k][0] > 0 for v in verdicts) for k in at},
            "ref_ahead_at_k": {k: sum(v["band"][k][1] < 0 for v in verdicts) for k in at},
            "certified_crossover": sum(c["certified_crossover"] for c in cert),
            "ref_ahead_somewhere": sum(bool(c["behind"]) for c in cert),
            "ahead_through_min": min(c["ahead_up_to"] for c in cert),
            "ahead_through_max": max(c["ahead_up_to"] for c in cert)}


def show_ks(kmax, extra=(64, 128)):
    return sorted(set(passk.default_ks(kmax)) | {k for k in extra if k <= kmax})


def seeds_block(seed_sets, ref, idx, masks, shares=passk.ALL_SHARES, ks_extra=(64, 128)):
    """Per stratum: per-seed differences from ref, band verdicts, seed-level statistics."""
    kmax = min([ref["n"]] + [s["n"] for s in seed_sets])
    ks = show_ks(kmax, ks_extra)
    claim = claim_k(kmax)
    out = {"ref": ref["tag"], "ref_n": ref["n"], "k_max": kmax, "claim_k_max": claim, "ks": ks, "strata": {}}
    for name, m in masks.items():
        w = passk.mask_weights(ref["n_nums"], m, shares)
        diffs = paired_differences([(s, ref) for s in seed_sets], idx, m, kmax, w)
        every = np.arange(1, kmax + 1)
        ref_curve = passk.wmean(passk.per_problem(ref["counts"][m], ref["n"], every), w)
        per_seed, verdicts = {}, []
        for s, (mean, boot) in zip(seed_sets, diffs):
            plo, phi = np.quantile(boot, [0.025, 0.975], axis=0)
            v = band_verdict(mean, boot, ks, claim)
            verdicts.append(v)
            per_seed[s["tag"]] = {"n": s["n"], "pass_at_k": {k: float(ref_curve[k - 1] + mean[k - 1]) for k in ks},
                                  "d": {k: {"mean": float(mean[k - 1]),
                                            "ci95": [float(plo[k - 1]), float(phi[k - 1])]} for k in ks}} | v
        st = seed_mean_stats([d[0] for d in diffs], [d[1] for d in diffs], m.sum())
        mean_band = band_verdict(st["mean"], st["boot_mean"], ks, claim)
        out["strata"][name] = {"problems": int(m.sum()), "ref_pass_at_k": {k: float(ref_curve[k - 1]) for k in ks},
                               "seeds": per_seed, "seed_mean": {k: stats_at(st, k - 1) for k in ks},
                               "seed_mean_band": mean_band, "verdicts": verdict_counts(verdicts, ks, claim)}
    return out


def rule7(x, per_seed, late_k):
    """Decision rule 7 at late_k from the seed-mean statistics x: the registered verdict (problem-bootstrap interval
    below zero) and the seed-level one, and the text that claims no more than both support."""
    lo, hi = x["boot_ci95"]
    s = len(per_seed)
    seeds_lo, seeds_hi = x.get("seed_level_ci95") or [None, None]
    over_seeds = seeds_hi is not None and seeds_hi < 0
    if hi < 0 and over_seeds:
        text = "narrowing with training"
    elif hi < 0:
        text = (f"narrowing in {f'these {s} runs' if s > 1 else 'this run'} (problem bootstrap {_ci(lo, hi)}); "
                + (f"over training seeds: change of {x['mean']:+.3f} {_ci(seeds_lo, seeds_hi)} (t and combined), "
                   f"not resolved" if s > 1 else "one run: nothing is said about training seeds"))
    else:
        text = f"change of {x['mean']:+.3f} {_ci(lo, hi)}" + (
            f" (problem bootstrap); t {_ci(*x['t_ci95'])}, combined {_ci(*x['combined_ci95'])}" if s > 1 else "")
    return {"k": late_k, "mean": x["mean"], "boot_ci95": [lo, hi], "narrowing": hi < 0,
            "seed_level_ci95": [seeds_lo, seeds_hi], "narrowing_over_seeds": bool(hi < 0 and over_seeds),
            "seeds_below_zero": sum(v[late_k]["ci95"][1] < 0 for v in per_seed.values()), "S": s, "text": text}


def late_block(from_sets, to_sets, idx, masks, late_k, shares=passk.ALL_SHARES, ks_extra=(64, 128)):
    """Per stratum: the paired change from the earlier checkpoint to the later one, per seed and seed-averaged."""
    kmax = min(s["n"] for s in from_sets + to_sets)
    ks = show_ks(kmax, ks_extra)
    out = {"from": [s["tag"] for s in from_sets], "to": [s["tag"] for s in to_sets], "k_max": kmax, "ks": ks,
           "late_k": late_k, "strata": {}}
    for name, m in masks.items():
        diffs = paired_differences(list(zip(to_sets, from_sets)), idx, m, kmax,
                                   passk.mask_weights(from_sets[0]["n_nums"], m, shares))
        per_seed = {}
        for a, b, (mean, boot) in zip(from_sets, to_sets, diffs):
            plo, phi = np.quantile(boot, [0.025, 0.975], axis=0)
            per_seed[f"{a['tag']} -> {b['tag']}"] = {k: {"mean": float(mean[k - 1]),
                                                       "ci95": [float(plo[k - 1]), float(phi[k - 1])]} for k in ks}
        st = seed_mean_stats([d[0] for d in diffs], [d[1] for d in diffs], m.sum())
        row = {"problems": int(m.sum()), "per_seed": per_seed, "seed_mean": {k: stats_at(st, k - 1) for k in ks}}
        if late_k <= kmax:
            row["rule7"] = rule7(stats_at(st, late_k - 1), per_seed, late_k)
        out["strata"][name] = row
    return out


def load_all(evals, specs, score):
    sets = evalset.align([evalset.load(evals, spec, score) for spec in specs])
    for s in sets:
        if s["subset"]:
            print(f"note: {s['tag']} was sampled on a subset of the eval split ({len(s['index'])} problems)")
    return sets


def ablation_block(arms, seed_sets, ref, idx, masks, shares=passk.ALL_SHARES, alpha=0.05, ks_extra=(64, 128)):
    """Per arm and stratum: the contrast of the arm's mean difference from ref with the seeds', on the pooled
    between-seed SD (plan A09)."""
    every_set = seed_sets + [s for sets in arms.values() for s in sets]
    kmax = min([ref["n"]] + [s["n"] for s in every_set])
    ks = show_ks(kmax, ks_extra)
    out = {"ref": ref["tag"], "seeds": [s["tag"] for s in seed_sets], "k_max": kmax, "ks": ks, "arms": {}}
    groups = {"seeds": seed_sets} | arms
    for name, sets in arms.items():
        out["arms"][name] = {"runs": [s["tag"] for s in sets],
                             "differs_in": sorted(evalset.recipe_differences(
                                 [sets[0]["model"], seed_sets[0]["model"]])), "strata": {}}
    for stratum, m in masks.items():
        w = passk.mask_weights(ref["n_nums"], m, shares)
        diffs = {g: paired_differences([(s, ref) for s in sets], idx, m, kmax, w) for g, sets in groups.items()}
        means = {g: np.array([d[0] for d in ds]) for g, ds in diffs.items()}          # [runs, K]
        boots = {g: np.mean([d[1] for d in ds], axis=0) for g, ds in diffs.items()}    # [B, K] of the group mean
        dfs = {g: len(v) - 1 for g, v in means.items() if len(v) >= 2}
        df = sum(dfs.values())
        with np.errstate(invalid="ignore"):
            pooled_var = (sum(dfs[g] * means[g].var(axis=0, ddof=1) for g in dfs) / df) if df else None
        crit = inference.t_ppf(1 - alpha / 2, df) if df else None
        for name in arms:
            a, b = means[name], means["seeds"]
            rows = {}
            for k in ks:
                j = k - 1
                c = float(a[:, j].mean() - b[:, j].mean())
                lo_b, hi_b = np.quantile(boots[name][:, j] - boots["seeds"][:, j], [alpha / 2, 1 - alpha / 2])
                row = {"arm": float(a[:, j].mean()), "seeds": float(b[:, j].mean()), "contrast": c,
                       "arm_runs": a[:, j].tolist(), "boot_ci95": [float(lo_b), float(hi_b)]}
                if df:
                    sd = math.sqrt(float(pooled_var[j]))
                    se = sd * math.sqrt(1 / len(a) + 1 / len(b))
                    lo, hi = c - crit * se, c + crit * se
                    row |= {"pooled_sd": sd, "df": df, "se": se, "t_ci95": [lo, hi],
                            "verdict": "arm higher" if lo > 0 else "arm lower" if hi < 0 else "not resolved"}
                else:
                    row |= {"pooled_sd": None, "df": 0, "se": None, "t_ci95": None,
                            "verdict": "not resolved (no group has two runs: no between-seed SD)"}
                rows[k] = row
            out["arms"][name]["strata"][stratum] = rows
    return out


def spearman(x, y):
    """Spearman's rank correlation with average ranks for ties (Pearson on the ranks); None if a side is constant."""
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for value in np.unique(v):
            r[v == value] = r[v == value].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def permutation_p(x, y, permutations, seed):
    """Two-sided permutation p-value of Spearman's rho: the share of relabelings with |rho| at least the observed
    one (exact over every permutation for up to 8 values, else random ones counted as (1 + hits) / (1 + draws))."""
    import itertools
    observed = spearman(x, y)
    if observed is None:
        return None, None
    y = np.asarray(y, dtype=float)
    if len(y) <= 8:
        rhos = [spearman(x, y[list(p)]) for p in itertools.permutations(range(len(y)))]
        hits = sum(r is not None and abs(r) >= abs(observed) - 1e-12 for r in rhos)
        return observed, hits / len(rhos)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        r = spearman(x, rng.permutation(y))
        hits += r is not None and abs(r) >= abs(observed) - 1e-12
    return observed, (1 + hits) / (1 + permutations)


def trend_block(items, evals, score, k, bootstrap, seed, permutations):
    """The cap dose-response (plan R06): per CAP=MODEL:BASE the 4-number difference at k, then Spearman with log cap."""
    pairs = []
    for item in items:
        cap, _, rest = item.partition("=")
        model, _, base = rest.partition(":")
        if not cap or not model or not base:
            raise SystemExit(f"--trend takes CAP=MODEL:BASE, got {item!r}")
        pairs.append((int(cap), model, base))
    rows = []
    for cap, model, base in pairs:
        b, m = evalset.align([evalset.load(evals, base, score), evalset.load(evals, model, score)])
        mask = b["n_nums"] == 4
        if k > min(b["n"], m["n"]):
            raise SystemExit(f"--trend-k {k} is above n of {model} or {base}")
        d = (passk.per_problem(m["counts"][mask], m["n"], [k]) - passk.per_problem(b["counts"][mask], b["n"], [k]))
        idx = passk.bootstrap_indices(int(mask.sum()), bootstrap, seed)
        lo, hi = np.quantile(passk.resample_means(d, idx), [0.025, 0.975])
        rows.append({"cap": cap, "model": model, "base": base, "model_cap": m["sampling"].get("max_tokens"),
                     "base_cap": b["sampling"].get("max_tokens"), "d": float(d.mean()), "ci95": [float(lo), float(hi)]})
    rho, p = permutation_p(np.log([r["cap"] for r in rows]), [r["d"] for r in rows], permutations, seed)
    return {"k": k, "stratum": "4_numbers", "score": score, "pairs": rows, "spearman_log_cap": rho,
            "permutation_p": p, "exact": len(rows) <= 8, "permutations": None if len(rows) <= 8 else permutations}


def check_recipes(models, what, allow):
    """SystemExit when the training runs behind these checkpoints are not replicates of one recipe (unless allow);
    returns the differences (empty for replicates)."""
    diff = evalset.recipe_differences(models)
    if diff and not allow:
        lines = "; ".join(f"{k}: " + ", ".join(f"{Path(run).name} {v}" for run, v in runs.items())
                          for k, runs in diff.items())
        raise SystemExit(f"{what}: the runs are not seeds of one recipe ({lines}). Training seeds are replicates "
                         f"(plan A09); G, beta, loss or cap are ablation contrasts. Pass --allow-mixed-recipes "
                         f"(endpoint: \"mixed_recipes_ok\": true) to treat them as replicates anyway.")
    return diff


def build(args):
    specs = [args.base, *args.seeds, *(args.late_from or [])]
    if args.late_from and len(args.late_from) != len(args.seeds):
        raise SystemExit(f"--late-from needs one tag per --seeds entry ({len(args.seeds)}), got {len(args.late_from)}")
    sets = load_all(args.evals, specs, args.score)
    ref, seed_sets = sets[0], sets[1:1 + len(args.seeds)]
    mixed = check_recipes([s["model"] for s in seed_sets], "--seeds", args.allow_mixed_recipes)
    masks = evalset.strata(ref["n_nums"])
    if args.all_weights and (unshared := sorted(set(ref["n_nums"].tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    idx = passk.bootstrap_indices(len(ref["counts"]), args.bootstrap, args.seed, groups=ref["n_nums"])
    report = {"score": args.score, "base": args.base, "seeds": args.seeds, "bootstrap": args.bootstrap,
              "seed": args.seed, "all_weights": passk.describe_shares(ref["n_nums"], args.all_weights),
              "strata": {name: int(m.sum()) for name, m in masks.items()},
              "recipes_differ": mixed,
              "sampling": {s["tag"]: s["sampling"] | {"n": s["n"]} for s in sets},
              "vs_base": seeds_block(seed_sets, ref, idx, masks, args.all_weights)}
    if args.late_from:
        report["late"] = late_block(sets[1 + len(args.seeds):], seed_sets, idx, masks, args.late_k,
                                    args.all_weights)
    if args.ablation:
        arms = {}
        for item in args.ablation:
            name, _, tags = item.partition("=")
            if not name or not tags:
                raise SystemExit(f"--ablation takes NAME=TAG[,TAG...], got {item!r}")
            arms[name] = evalset.align([ref] + [evalset.load(args.evals, t, args.score) for t in tags.split(",")])[1:]
            check_recipes([s["model"] for s in arms[name]], f"--ablation {name}", False)
        report["ablation"] = ablation_block(arms, seed_sets, ref, idx, masks, args.all_weights)
    return report


def endpoint(spec, evals, bootstrap, seed, shares=passk.ALL_SHARES):
    """One confirmatory endpoint: the seed-mean difference at k with its intervals and p-value."""
    score, stratum, k = spec.get("score", "strict"), spec.get("stratum", "4_numbers"), int(spec["k"])
    if spec["kind"] == "vs_base":
        pairs = [(t, spec["base"]) for t in spec["seeds"]]
    elif spec["kind"] == "late":
        if len(spec["from"]) != len(spec["to"]):
            raise SystemExit(f"endpoint {spec['name']}: 'from' and 'to' need the same length")
        pairs = list(zip(spec["to"], spec["from"]))
    else:
        raise SystemExit(f"endpoint {spec['name']}: kind is vs_base or late, got {spec['kind']}")
    have = [(a, b) for a, b in pairs if evalset.exists(evals, a) and evalset.exists(evals, b)]
    out = {"name": spec["name"], "kind": spec["kind"], "k": k, "score": score, "stratum": stratum,
           "pairs": [f"{a} vs {b}" for a, b in pairs],
           "missing": [f"{a} vs {b}" for a, b in pairs if (a, b) not in have],
           "S": len(have)}
    if spec.get("note"):
        out["note"] = spec["note"]
    if not have:
        return out | {"status": "missing", "p": None, "p_source": None}
    loaded = {}
    for t in dict.fromkeys(x for pair in have for x in pair):
        loaded[t] = evalset.load(evals, t, score)
    aligned = dict(zip(loaded, evalset.align(list(loaded.values()))))
    mixed = check_recipes([aligned[a]["model"] for a, _ in have], f"endpoint {spec['name']}",
                          spec.get("mixed_recipes_ok", False))
    out["recipes_differ"] = mixed
    first = aligned[have[0][1]]
    masks = evalset.strata(first["n_nums"])
    if stratum not in masks:
        raise SystemExit(f"endpoint {spec['name']}: no problems in stratum {stratum}")
    m = masks[stratum]
    kmax = min(aligned[t]["n"] for t in aligned)
    if k > kmax:
        return out | {"status": f"k {k} above the smallest n {kmax}", "p": None, "p_source": None}
    idx = passk.bootstrap_indices(len(first["counts"]), bootstrap, seed, groups=first["n_nums"])
    sub = passk.subset(idx, m)
    w = passk.mask_weights(first["n_nums"], m, shares)
    means, boots, per = [], [], {}
    for a, b in have:
        d = (passk.per_problem(aligned[a]["counts"][m], aligned[a]["n"], [k])
             - passk.per_problem(aligned[b]["counts"][m], aligned[b]["n"], [k]))
        means.append(passk.wmean(d, w))
        boots.append(passk.resample_means(d, sub, w))
        per[f"{a} vs {b}"] = float(passk.wmean(d, w)[0])
    st = stats_at(seed_mean_stats(means, boots, m.sum()), 0)
    if len(have) >= 2:
        p, p_c, p_t = st["p_seed_level"], st["p_combined"], st["p_t"]
        source = "seed level: max of combined (Welch-Satterthwaite df) and seeds-only t (S - 1 df)"
    else:
        p, p_c, p_t, source = st["p_boot"], st["p_boot"], st["p_boot"], "problem bootstrap (one seed)"
    status = "complete" if len(have) == len(pairs) else f"partial ({len(have)} of {len(pairs)} seeds)"
    return out | {"status": status, "per_seed": per, "stats": st, "p": p, "p_combined": p_c, "p_t_seeds": p_t,
                  "p_source": source}


def build_endpoints(args):
    specs = json.loads(args.endpoints.read_text())
    notes = {}
    if isinstance(specs, dict):  # {"endpoints": [...], and any notes on how the family was chosen}
        notes = {k: v for k, v in specs.items() if k != "endpoints"}
        specs = specs["endpoints"]
    rows = [endpoint(s, args.evals, args.bootstrap, args.seed, args.all_weights) for s in specs]
    adj = inference.holm([np.nan if r["p"] is None else r["p"] for r in rows])
    adj_c = inference.holm([np.nan if r.get("p_combined") is None else r["p_combined"] for r in rows])
    adj_t = inference.holm([np.nan if r.get("p_t_seeds") is None else r["p_t_seeds"] for r in rows])
    for r, a, ac, at in zip(rows, adj, adj_c, adj_t):
        r["p_holm"], r["p_holm_combined"], r["p_holm_t"] = float(a), float(ac), float(at)
        r["reject"] = bool(r["p"] is not None and a <= args.alpha)
        r["reject_combined"] = bool(r["p"] is not None and ac <= args.alpha)
        r["reject_t"] = bool(r["p"] is not None and at <= args.alpha)
    return {"endpoints_file": str(args.endpoints), "notes": notes, "alpha": args.alpha, "family_size": len(rows),
            "bootstrap": args.bootstrap, "seed": args.seed, "all_weights": args.all_weights and
            {f"{g}_numbers": v for g, v in args.all_weights.items()}, "endpoints": rows}


def _ci(lo, hi):
    return "[-, -]" if lo is None or hi is None else f"[{lo:+.3f}, {hi:+.3f}]"


def _ranges(runs):
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) or "-"


def show(report, stratum):
    vb = report["vs_base"]
    if stratum not in vb["strata"]:
        stratum = "all"
    r = vb["strata"][stratum]
    ks = vb["ks"]
    weights = report.get("all_weights")
    print(f"score {report['score']}; reference {vb['ref']} (n {vb['ref_n']}); {len(report['seeds'])} seeds; "
          f"{stratum} ({r['problems']} problems); k up to {vb['k_max']}"
          + (f"; 'all' weighs {weights}" if stratum == "all" else ""))
    if report.get("recipes_differ"):
        print(f"seeds of different recipes (--allow-mixed-recipes): {', '.join(report['recipes_differ'])}")
    print(f"{'pass@k':24}" + "".join(f"{'@' + str(k):>8}" for k in ks))
    print(f"{'reference':24}" + "".join(f"{r['ref_pass_at_k'][k]:>8.3f}" for k in ks))
    for tag, s in r["seeds"].items():
        print(f"{tag[:24]:24}" + "".join(f"{s['pass_at_k'][k]:>8.3f}" for k in ks))
    print(f"difference from the reference per seed, mean [pointwise 95% CI]; what the simultaneous band certifies at "
          f"k <= {vb['claim_k_max']} (n/2, no claim beyond): ahead up to k, k where the reference is ahead, crossover")
    for tag, s in r["seeds"].items():
        cells = "  ".join(f"@{k} {s['d'][k]['mean']:+.3f} {_ci(*s['d'][k]['ci95'])}" for k in ks if k in (1, 64, 128)
                          or k == vb["k_max"])
        c = s["certified"]
        print(f"  {tag[:22]:22} {cells} | ahead up to {c['ahead_up_to']}, ref ahead {_ranges(c['behind'])}, "
              f"crossover {'yes' if c['certified_crossover'] else 'no'}")
    print("seed mean: mean, problem bootstrap (these seeds), t-interval (S - 1 df), combined (new problems and seeds), "
          "p seed level = max(p combined, p t)")
    for k in ks:
        x = r["seed_mean"][k]
        line = f"  @{k:<5} {x['mean']:+.3f}  boot {_ci(*x['boot_ci95'])}"
        if x["S"] >= 2:
            df = f"{x['combined_df']:.0f}" if x["combined_df"] is not None else "-"
            line += (f"  t {_ci(*x['t_ci95'])}  combined {_ci(*x['combined_ci95'])} (df {df})  sd {x['sd_seeds']:.3f}"
                     f"  p {x['p_seed_level']:.2g}")
        print(line)
    v = r["verdicts"]
    print(f"band verdicts at k <= {v['claim_k_max']} (s of {v['S']} seeds ahead up to k): " + ", ".join(
        f"k<={k}: {v['ahead_through_k'][k]}" for k in v["ahead_through_k"]) + f"; reference ahead somewhere "
        f"{v['ref_ahead_somewhere']}, certified crossover {v['certified_crossover']}; ahead up to k = "
        f"{v['ahead_through_min']}-{v['ahead_through_max']}; seed mean ahead up to "
        f"{r['seed_mean_band']['certified']['ahead_up_to']}")
    if "late" in report:
        lt = report["late"]
        lr = lt["strata"].get(stratum) or lt["strata"]["all"]
        print(f"late change {', '.join(f'{a}->{b}' for a, b in zip(lt['from'], lt['to']))}")
        for k in lt["ks"]:
            x = lr["seed_mean"][k]
            print(f"  @{k:<5} {x['mean']:+.3f}  boot {_ci(*x['boot_ci95'])}"
                  + (f"  t {_ci(*x['t_ci95'])}  combined {_ci(*x['combined_ci95'])}" if x["S"] >= 2 else ""))
        if "rule7" in lr:
            q = lr["rule7"]
            print(f"  rule 7 at k = {q['k']} (registered: problem-bootstrap interval below zero: "
                  f"{'yes' if q['narrowing'] else 'no'}; seed level below zero: "
                  f"{'yes' if q['narrowing_over_seeds'] else 'no'}): {q['text']}; seeds with their own CI below "
                  f"zero: {q['seeds_below_zero']} of {q['S']}")


def show_ablation(report, stratum):
    ab = report["ablation"]
    print(f"\nablation contrasts against the seeds ({', '.join(ab['seeds'])}), {stratum}: arm - seeds of the "
          f"difference from {ab['ref']}; t-interval on the pooled between-seed SD; problem bootstrap beside it")
    for name, arm in ab["arms"].items():
        rows = arm["strata"].get(stratum) or arm["strata"]["all"]
        print(f"  {name} ({', '.join(arm['runs'])}; differs in {', '.join(arm['differs_in']) or 'nothing recorded'})")
        for k, r in rows.items():
            if k in (1, 64, 128) or k == ab["k_max"]:
                t = "-" if r["t_ci95"] is None else _ci(*r["t_ci95"])
                print(f"    @{k:<5} {r['contrast']:+.3f}  t {t} (df {r['df']})  boot {_ci(*r['boot_ci95'])}  "
                      f"{r['verdict']}")


def show_trend(report):
    t = report["trend"]
    print(f"cap dose-response (R06): 4-number pass@{t['k']} difference to the base at the same cap, {t['score']}")
    for r in t["pairs"]:
        print(f"  cap {r['cap']:>5}  {r['model'][:28]:28} - {r['base'][:28]:28} {r['d']:+.3f} {_ci(*r['ci95'])}")
    rho = "-" if t["spearman_log_cap"] is None else f"{t['spearman_log_cap']:+.3f}"
    p = "-" if t["permutation_p"] is None else f"{t['permutation_p']:.3g}"
    print(f"  Spearman rho with log cap {rho}, permutation p {p} "
          f"({'exact' if t['exact'] else str(t['permutations']) + ' random permutations'})")


def show_endpoints(report):
    print(f"confirmatory family: {report['family_size']} endpoints, Holm at {report['alpha']}; p = max(p combined, "
          f"p seeds-only t) with two or more seeds (one seed: bootstrap); estimate with the envelope of the t and "
          f"combined intervals")
    for r in report["endpoints"]:
        st = r.get("stats")
        est = "-" if st is None else (f"{st['mean']:+.3f} seed level {_ci(*st['seed_level_ci95'])}" if r["S"] >= 2
                                      else f"{st['mean']:+.3f} boot {_ci(*st['boot_ci95'])}")
        p = "-" if r["p"] is None else f"{r['p']:.2g}"
        print(f"  {r['name'][:46]:46} {r['status'][:22]:22} S={r['S']} {est}  p {p}  Holm {r['p_holm']:.2g}"
              f" {'REJECT' if r['reject'] else '      '}  (combined alone: Holm {r['p_holm_combined']:.2g}"
              f"{' REJECT' if r['reject_combined'] else ''}; seeds-only t: Holm {r['p_holm_t']:.2g}"
              f"{' REJECT' if r['reject_t'] else ''})")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="reference tag spec (a+b pools eval seeds)")
    ap.add_argument("--seeds", nargs="*", default=[], help="one tag spec per training seed")
    ap.add_argument("--late-from", nargs="*", help="earlier checkpoint per --seeds entry, same order (late change)")
    ap.add_argument("--late-k", type=int, default=128, help="k of the rule-7 verdict (default 128)")
    ap.add_argument("--endpoints", type=Path, help="JSON list of confirmatory endpoints (replaces --base/--seeds)")
    ap.add_argument("--alpha", type=float, default=0.05, help="family-wise level of the Holm correction")
    ap.add_argument("--score", choices=sorted(evalset.FIELDS), default="strict")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--allow-mixed-recipes", action="store_true",
                    help="accept --seeds from runs that differ in G, beta, loss, cap, ... (not replicates)")
    ap.add_argument("--ablation", nargs="*", help="NAME=TAG[,TAG...]: ablation arm against the --seeds (plan A09)")
    ap.add_argument("--trend", nargs="*", help="CAP=MODEL:BASE pairs of the cap dose-response test (plan R06)")
    ap.add_argument("--trend-k", type=int, default=128, help="k of the trend test (default 128)")
    ap.add_argument("--trend-permutations", type=int, default=20000, help="random permutations above 8 pairs")
    ap.add_argument("--show", default="4_numbers", help="stratum printed on stdout (the JSON has all)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.endpoints:
        report = build_endpoints(args)
    elif args.trend:
        report = {"trend": trend_block(args.trend, args.evals, args.score, args.trend_k, args.bootstrap, args.seed,
                                       args.trend_permutations)}
    elif args.base and args.seeds:
        report = build(args)
    else:
        ap.error("give --base and --seeds, --trend, or --endpoints")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist()) + "\n")
    if args.endpoints:
        show_endpoints(report)
    elif args.trend:
        show_trend(report)
    else:
        show(report, args.show)
        if "ablation" in report:
            show_ablation(report, args.show)
    return report


if __name__ == "__main__":
    main()
