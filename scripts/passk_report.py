#!/usr/bin/env python
"""pass@k curves and paired comparisons, from the counts.json files of sample_eval.py.

python scripts/passk_report.py --base base --base2 base-s1 --kernel-base base-t1 --models main-50 main-400 --out r.json
python scripts/passk_report.py --base base --ref main-400 --models beta0.04-400 g16-400 --out ablations.json
python scripts/passk_report.py --base base-n2048 --models main-400-n2048 --max-k 2048 \
    --floor analysis/guessing_floor_k2048.json --template-prior analysis/template_prior_k2048.json --out pooled.json

Every number is given per number count (3_numbers, 4_numbers) and for all problems. The eval set doubled the
4-number stratum (500 problems where the proportional draw gives 255), so every mean, fraction, curve and CI over
"all" gives each number count its --all-weights share (default 3:245,4:255, the proportional draw; "problems" weighs
every problem the same, the unweighted mean); counts (problems, gained, lost, above luck) stay plain counts.
Per model:
- pass@k at every k up to n (printed at 1, 2, 4, ...) with a 95% percentile CI over problems (bootstrap_ci), the
  headline columns pass@1 and pass@(n/2) with their CIs (claims stop at k = n/2), the outcome mix, Cover@tau
  (problems with c/n >= tau), and coverage above luck: problems whose c, given their valid samples (div_by_zero,
  wrong_value or correct), is unlikely (binomial p < --luck-alpha, default 1e-4, a Bonferroni bound for ~500
  problems) if each valid sample were a uniform draw over all expressions, i.e. at the guessing floor's hit rate. The
  median lift is (c/valid)/floor over problems with a valid sample, and the pooled lift per null is the hit rate of
  all valid final answers over the null's;
- against --ref (default the base), paired with shared bootstrap indices stratified by number count: d_k = model - ref
  at every k with a simultaneous 95% band, and what the band certifies at k <= n/2: the k ranges where it has the
  model ahead or behind, "ahead up to K", "behind from k", and whether it certifies a crossover (the model ahead at
  some k1, the reference at some k2 > k1) or a reverse one; d at k = n/2 with its pointwise CI and band; gained/lost
  problems (same n only). The point crossover k* (never_ahead, rl_ahead_throughout) and its bootstrap shares stay in
  the JSON for old readers but are not printed: a tie counts as a crossover and noise alone moves it;
- the paired difference model - null at every k up to min(n, --max-k) against each target-blind curve (floor, prior
  sampler, greedy template list), with the same band and certified ranges;
- the sampling-efficiency gap against the base, and a transition table against --kernel-base (meant to be the base
  at the rollout temperature 1.0): problems binned by its p = c/n at 0 | 1/64 | 1/8 = 1/G | 1/2 | 1, with the model's
  mean q, the fraction lost (q = 0) and the fraction improved (q > p).
--base2 is the base sampled again with another seed (a shared seed is refused: it repeats the samples); its gained/lost
against --base is the noise floor for every model's gained/lost. Without a second sample, the split-half noise floor
is exact: the expected gained (= lost) count, and its 95% range, when the base's own n samples are split at random
into two halves of n/2 (passk.split_half_noise), i.e. the noise floor of two samples of n/2 each. --score lenient
reads the lenient verifier's counts. Pooled tags (scripts/pool_counts.py) load like any other; --max-k (default 256)
sets how far the floor, prior sampler and greedy list go (the greedy list only as far as its file was written).
Tags sampled with another prompt style, temperature, top-p or token cap than the base are listed at the top. A tag
sampled on another problem file than the fixed eval split (sample_eval.py --eval-file) is refused: the floor and the
template nulls are those of the fixed split's problems.

Above-luck coverage is tested against up to three target-blind nulls, each at least as strong as the one before:
floor (the uniform guesser), prior (the larger of the floor and template_prior.py's guesser, which draws the
expression shapes that solve training problems) and own (the larger of those and the model's own answer shapes on
the other problems, template_null.py; only for tags that have the file). The pass@k table also shows the prior
sampler and the greedy template list (k distinct target-blind guesses). Against --ref, the change in each
above-luck fraction gets a paired 95% CI. --valid-k K (default 128) repeats the analysis on valid samples only, on
the problems where every tag has at least K: pass@K over valid samples, and above-luck coverage at exactly K valid
samples (hypergeometric thinning), so a model that is valid more often gets no more power from it. --gained-out
writes the eval indices that some --models tag solves and --ref never does, for resampling both at a larger n
(reach_report.py --sets compares the resamples); --lost-out the mirror, the indices --ref solves and some --models
tag never does. Both are plain JSON lists for sample_eval.py --indices-file; the report JSON records which tags and
reference made them.
"""
import argparse
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from grpo_passk import floor, passk
from grpo_passk.countdown import CORRECT, DIV_BY_ZERO, OUTCOMES, WRONG_VALUE, fixed_split_only

KERNEL_EDGES = [0, 1 / 64, 1 / 8, 1 / 2, 1]
TAUS = {"1/64": 1 / 64, "0.1": 0.1, "0.5": 0.5}
VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)  # a well-formed expression over exactly the problem's numbers
FIELDS = {"strict": ("c", "outcomes"), "lenient": ("c_lenient", "outcomes_lenient")}
NULLS = ("floor", "prior", "own")  # each null's rate is the largest of itself and the ones before it
CURVE_NULLS = ("floor", "prior_sampler", "greedy_list")  # the target-blind pass@k curves (model - null)
SHARES = passk.ALL_SHARES  # "all" weights: the proportional draw of the eval split (README)
MAX_K = 256  # the null curves' default reach (the fixed value of the earlier version)


def load(evals, tag, score="strict"):
    path = evals / tag / "counts.json"
    meta = json.loads(path.read_text())
    c_key, o_key = FIELDS[score]
    if any(c_key not in p or o_key not in p for p in meta["problems"]):
        raise SystemExit(f"{path} has no {c_key}/{o_key}: it was sampled before sample_eval.py stored the {score} "
                         f"score. Resample it, or use --score strict.")
    meta["tag"] = tag
    meta["counts"] = np.array([p[c_key] for p in meta["problems"]])
    meta["mix"] = [p[o_key] for p in meta["problems"]]
    meta["valid"] = np.array([sum(mix.get(o, 0) for o in VALID) for mix in meta["mix"]])
    meta["n_nums"] = np.array([p["n_nums"] for p in meta["problems"]])
    return meta


def strata(meta):
    """Masks for all problems and each number count present (a --limit subset may hold only one count)."""
    masks = {"all": np.ones(len(meta["counts"]), bool), "3_numbers": meta["n_nums"] == 3,
             "4_numbers": meta["n_nums"] == 4}
    return {name: m for name, m in masks.items() if m.any()}


class Strata:
    """The strata of a report and the weights of their means. Within one number count every problem weighs the same;
    a mask that holds several counts ("all", or "all" cut to the valid-only problems) gives each count its share of
    `shares` (None: every problem the same)."""

    def __init__(self, meta, shares):
        self.n_nums, self.shares = meta["n_nums"], shares
        self.masks = strata(meta)

    def items(self):
        return self.masks.items()

    def weights(self, mask):
        """Weights of the problems in mask (summing to 1), or None when they all weigh the same."""
        return passk.mask_weights(self.n_nums, mask, self.shares)

    def mean(self, values, mask):
        """The (weighted) mean over the problems in mask of per-problem values (any trailing shape)."""
        values, w = np.asarray(values, dtype=float)[mask], self.weights(mask)
        return values.mean(axis=0) if w is None else np.tensordot(w, values, axes=1)

    def describe(self):
        """What "all" means, for the report."""
        if self.shares is None:
            return "problems"
        present = sorted(set(self.n_nums.tolist()))
        total = sum(self.shares[g] for g in present)
        return {f"{g}_numbers": self.shares[g] / total for g in present}


def parse_shares(text):
    """--all-weights: "problems" (None) or number count:share pairs such as "3:245,4:255" (passk.shares_arg)."""
    return passk.shares_arg(text)


def null_matrix(name, rate, greedy_k, k_max):
    """[problems, k_max]: per-problem pass@k = 1..k_max of a target-blind curve (floor / prior sampler: k draws at
    the hit rate; greedy list: solved by its first k templates)."""
    ks = np.arange(1, k_max + 1)
    if name == "greedy_list":
        return (np.nan_to_num(greedy_k, nan=np.inf)[:, None] <= ks).astype(float)
    with np.errstate(divide="ignore"):  # a rate of 1 gives log 0 = -inf, i.e. pass@k = 1
        return -np.expm1(ks * np.log1p(-np.minimum(rate, 1.0))[:, None])


def load_floor(path, base, st, max_k=MAX_K):
    """(per-problem hit rate of the guessing floor, its exact pass@k per stratum at 1, 2, 4, ..., max_k), or
    (None, None) without the file. The curve needs only each problem's hits and total, so it goes to any k."""
    if not path.exists():
        print(f"no guessing floor at {path}: run scripts/guessing_floor.py; above-luck coverage skipped")
        return None, None
    fl = json.loads(path.read_text())
    by_index = {p["index"]: p for p in fl["problems"]}
    if not all(p["index"] in by_index for p in base["problems"]):
        print(f"{path} does not cover these problems: above-luck coverage skipped")
        return None, None
    hits = [by_index[p["index"]] for p in base["problems"]]
    rate = np.array([h["hits"] / h["total"] for h in hits])
    exact = lru_cache(maxsize=None)(floor.pass_at_k)
    ks = passk.default_ks(max_k)
    values = {k: np.array([exact(h["hits"], h["total"], k) for h in hits]) for k in ks}  # per problem
    curves = {name: {"pass_at_k": {k: float(st.mean(v, m)) for k, v in values.items()}} for name, m in st.items()}
    return rate, curves


def by_index(path, base, key="rate"):
    """Per-problem values of a JSON file with a problems list, in the base's problem order, or None."""
    rows = {p["index"]: p.get(key) for p in json.loads(path.read_text())["problems"]}
    if not all(p["index"] in rows for p in base["problems"]):
        print(f"{path} does not cover these problems: skipped")
        return None
    return np.array([np.nan if rows[p["index"]] is None else rows[p["index"]] for p in base["problems"]])


def load_prior(path, base, st, max_k=MAX_K):
    """(per-problem hit rate of the prior null, greedy_k, the greedy list's reach, its curves per stratum), or
    (None, None, None, None) without the file. The prior sampler goes to any k; the greedy list only as far as
    template_prior.py wrote it (its ks; a problem it does not solve by then has greedy_k null)."""
    if not path.exists():
        print(f"no template prior at {path}: run scripts/template_prior.py; the prior null is skipped")
        return None, None, None, None
    rate, greedy_k = by_index(path, base), by_index(path, base, "greedy_k")
    if rate is None:
        return None, None, None, None
    reach = max(json.loads(path.read_text()).get("ks") or [MAX_K])
    if reach < max_k:
        print(f"{path} has the greedy template list up to k = {reach} only: run scripts/template_prior.py "
              f"--max-k {max_k} for more")
    ks = passk.default_ks(max_k)
    sampler = {k: 1 - (1 - rate) ** k for k in ks}
    listed = {k: greedy_k <= k for k in ks if k <= reach}
    curves = {name: {"prior_sampler": {k: float(st.mean(v, m)) for k, v in sampler.items()},
                     "greedy_list": {k: float(st.mean(v, m)) for k, v in listed.items()}} for name, m in st.items()}
    return rate, greedy_k, min(reach, max_k), curves


def null_rates(meta, floor_rate, prior_rate, own_dir, score):
    """Per-problem hit rates of the nulls, each the largest of itself and the weaker ones: floor <= prior <= own."""
    rates = {}
    if floor_rate is not None:
        rates["floor"] = floor_rate
        if prior_rate is not None:
            rates["prior"] = np.maximum(floor_rate, prior_rate)
            path = own_dir / (f"{meta['tag']}.json" if score == "strict" else f"{meta['tag']}.{score}.json")
            if path.exists() and (own := by_index(path, meta)) is not None:
                rates["own"] = np.fmax(rates["prior"], own)
    return rates


def coverage(meta, m, alpha, w=None):
    """Cover@tau, validity and above-luck coverage over the problems in m; w (Strata.weights) weighs the means and
    fractions, the median lift (lower weighted median) and the pooled lift; the above-luck count stays a count."""
    c, valid, n = meta["counts"][m], meta["valid"][m], meta["n"]
    if w is None:
        out = {"cover_at": {name: passk.cover_at(c, n, tau) for name, tau in TAUS.items()},
               "mean_validity": float(np.mean(valid / n))}
    else:
        out = {"cover_at": {name: float(np.average(c / n >= tau, weights=w)) for name, tau in TAUS.items()},
               "mean_validity": float(np.average(valid / n, weights=w))}
    if "floor" in meta["luck"]:
        rate = meta["rates"]["floor"][m]
        ok = (valid > 0) & (rate > 0)
        lift = c[ok] / valid[ok] / rate[ok]
        hit = meta["luck"]["floor"][m]
        if w is None:
            frac = {null: float(h[m].mean()) for null, h in meta["luck"].items()}
            median = float(np.median(lift)) if ok.any() else None
            pooled = {null: float(c.sum() / (r[m] * valid).sum()) if (r[m] * valid).sum() > 0 else None
                      for null, r in meta["rates"].items()}
        else:
            frac = {null: float(np.average(h[m], weights=w)) for null, h in meta["luck"].items()}
            median = passk.weighted_median(lift, w[ok]) if ok.any() else None
            pooled = {null: float((w * c).sum() / (w * r[m] * valid).sum()) if (w * r[m] * valid).sum() > 0 else None
                      for null, r in meta["rates"].items()}
        out |= {"above_luck": int(hit.sum()), "above_luck_frac": frac["floor"], "median_lift": median,
                "above_luck_by_null": frac, "pooled_lift": pooled}
    return out


def valid_only(meta, m, k, alpha, w=None):
    """pass@k over the valid samples and above-luck coverage at exactly k valid samples, on the problems in m (means
    weighted by w, Strata.weights of m)."""
    c, valid = meta["counts"][m], meta["valid"][m]
    if not m.any():
        return {"problems": 0}
    mean = np.mean if w is None else (lambda x: np.average(x, weights=w))
    return {"problems": int(m.sum()),
            "pass_at_k": {j: float(mean(passk.pass_at_k_valid(c, valid, j))) for j in passk.default_ks(k)},
            "above_luck": {null: float(mean(passk.above_luck_at(c, valid, rate[m], k, alpha)))
                           for null, rate in meta["rates"].items()}}


def describe(meta, st, idx, alpha, common=None, valid_k=0):
    n, ks = meta["n"], passk.default_ks(meta["n"])
    half = n // 2
    every = passk.per_problem(meta["counts"], n, range(1, n + 1))
    out = {"n": n, "prompt_style": (meta.get("prompt") or {}).get("style"), "sampling": meta.get("sampling"),
           "pass_at_k": {}, "pass_at_k_ci": {}, "headline": {}, "curve": {}, "outcomes": {}, "coverage": {}}
    tokens = np.array([p["mean_tokens"] for p in meta["problems"]], dtype=float)
    truncated = np.array([p["truncated"] for p in meta["problems"]], dtype=float) / n
    for name, m in st.items():
        w = st.weights(m)
        cur = st.mean(every, m)
        out["pass_at_k"][name] = {k: float(cur[k - 1]) for k in ks}
        out["curve"][name] = cur.tolist()
        ci_ks = sorted(set(ks) | ({half} if half else set()))
        lo, hi = passk.bootstrap_ci(every[m][:, np.array(ci_ks) - 1], passk.subset(idx, m), weights=w)
        ci = {k: [float(a), float(b)] for k, a, b in zip(ci_ks, lo, hi)}
        out["pass_at_k_ci"][name] = {k: ci[k] for k in ks}
        if half:
            out["headline"][name] = {"k": half, "pass_at_1": {"mean": float(cur[0]), "ci95": ci[1]},
                                     "pass_at_k": {"mean": float(cur[half - 1]), "ci95": ci[half]}}
        if w is None:
            mix = Counter()
            for keep, row in zip(m, meta["mix"]):
                if keep:
                    mix.update(row)
            out["outcomes"][name] = {o: mix[o] / sum(mix.values()) for o in OUTCOMES}
        else:
            shares = np.array([[row.get(o, 0) for o in OUTCOMES] for keep, row in zip(m, meta["mix"]) if keep], float)
            out["outcomes"][name] = dict(zip(OUTCOMES, map(float, w @ (shares / shares.sum(axis=1, keepdims=True)))))
        out["coverage"][name] = coverage(meta, m, alpha, w)
        out.setdefault("mean_tokens_by_stratum", {})[name] = float(st.mean(tokens, m))
        out.setdefault("truncated_by_stratum", {})[name] = float(st.mean(truncated, m))
        if common is not None:
            out.setdefault("valid_only", {"k": valid_k, "strata": {}})["strata"][name] = \
                valid_only(meta, m & common, valid_k, alpha, st.weights(m & common))
    every_problem = np.ones(len(tokens), bool)
    if st.weights(every_problem) is None:
        out["mean_tokens"] = float(np.mean([p["mean_tokens"] for p in meta["problems"]]))
        out["truncated"] = sum(p["truncated"] for p in meta["problems"]) / (n * len(meta["problems"]))
    else:  # an "all" number: reweighted like the "all" stratum
        out["mean_tokens"] = float(st.mean(tokens, every_problem))
        out["truncated"] = float(st.mean(truncated, every_problem))
    return out


def gained_lost(meta, ref, masks):
    lost, gained = passk.solved_sets(ref["counts"], meta["counts"], ref["n"], meta["n"])
    return {name: {"gained": int(gained[m].sum()), "lost": int(lost[m].sum())} for name, m in masks.items()}


def crossover_shares(outcomes):
    counts, total = Counter(outcomes), len(outcomes)
    stars = sorted(k for k in counts if isinstance(k, int))
    return {passk.NEVER_AHEAD: counts[passk.NEVER_AHEAD] / total,
            passk.AHEAD_THROUGHOUT: counts[passk.AHEAD_THROUGHOUT] / total,
            "k_star": {k: counts[k] / total for k in stars}}


def _ratio_boot(values, keep, idx):
    """(mean over the problems in keep, its value in every resample of idx: NaN where a resample keeps none)."""
    w = np.asarray(keep, dtype=float)
    with np.errstate(invalid="ignore"):
        boot = passk.resample_means(np.where(keep, values, 0.0), idx) / passk.resample_means(w, idx)
    return (float(values[keep].mean()) if w.any() else None), boot


def paired_ci(values, keep, idx, groups=None, shares=None):
    """Mean of per-problem values over the problems in keep, with a 95% percentile CI over the resamples idx.

    With groups (number counts) and shares, as for a reweighted "all", each group's mean over its kept problems is
    weighted by its share, in the estimate and in every resample (idx must be stratified by groups).
    """
    keep = np.asarray(keep, dtype=bool)
    if shares is None or groups is None or len(np.unique(groups[keep])) < 2:
        mean, boot = _ratio_boot(values, keep, idx)
        lo, hi = np.nanquantile(boot, [0.025, 0.975]) if keep.any() else (np.nan, np.nan)
        return {"mean": mean, "ci95": [float(lo), float(hi)]}
    parts = [(shares[g], *_ratio_boot(values[groups == g], keep[groups == g], passk.subset(idx, groups == g)))
             for g in np.unique(groups[keep]).tolist()]
    total = sum(share for share, _, _ in parts)
    mean = sum(share * m for share, m, _ in parts) / total
    boot = sum(share * b for share, _, b in parts) / total
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return {"mean": float(mean), "ci95": [float(lo), float(hi)]}


def band_summary(d, idx, st, m, ks, claim_k):
    """Band, pointwise CIs and certified ranges of d (per problem [problems, K], k = 1..K) over stratum m.

    The band covers k = 1..K at once; what it certifies is read at k <= claim_k (n/2: no claim beyond it).
    """
    boot = passk.resample_means(d[m], passk.subset(idx, m), st.weights(m))
    mean = st.mean(d, m)
    lo, hi, crit = passk.simultaneous_band(mean, boot)
    plo, phi = np.quantile(boot, [0.025, 0.975], axis=0)
    every = np.arange(1, d.shape[1] + 1)
    at = {k: {"mean": float(mean[k - 1]), "ci95": [float(plo[k - 1]), float(phi[k - 1])],
              "band": [float(lo[k - 1]), float(hi[k - 1])]} for k in ks}
    certified = passk.band_ranges(every[:claim_k], lo[:claim_k], hi[:claim_k]) if claim_k else None
    return {"mean": mean, "lo": lo, "hi": hi, "crit": crit, "boot": boot, "at": at, "certified": certified}


def compare(meta, ref, idx, st, alpha, common=None, valid_k=0):
    """Paired differences d_k = model - ref at every k up to the smaller n; claims at k <= n/2."""
    n = min(meta["n"], ref["n"])
    every = np.arange(1, n + 1)
    d = passk.per_problem(meta["counts"], meta["n"], every) - passk.per_problem(ref["counts"], ref["n"], every)
    sets = gained_lost(meta, ref, st.masks) if meta["n"] == ref["n"] else {}
    out = {"ref": ref["tag"], "n": n, "ks": passk.default_ks(n), "claim_k_max": n // 2, "strata": {}}
    for name, m in st.items():
        sub = passk.subset(idx, m)
        groups = st.n_nums[m]
        b = band_summary(d, idx, st, m, out["ks"], n // 2)
        mean, lo, hi = b["mean"], b["lo"], b["hi"]
        out["strata"][name] = {
            "d_k": {"mean": mean.tolist(), "lo": lo.tolist(), "hi": hi.tolist()},
            "band_crit": b["crit"],
            "at": b["at"],
            "certified": b["certified"],
            "crossover": passk.crossovers(mean[None], every)[0],
            "crossover_bootstrap": crossover_shares(passk.crossovers(b["boot"], every)),
            "certified_crossover": passk.certified_crossover(lo, hi),
            "model_ahead": passk.runs(every, lo > 0),
            "ref_ahead": passk.runs(every, hi < 0),
            "above_luck_change": {null: paired_ci(hit[m].astype(float) - ref["luck"][null][m], np.ones(m.sum(), bool),
                                                  sub, groups, st.shares)
                                  for null, hit in meta["luck"].items() if null in ref["luck"]},
        } | sets.get(name, {})
        if n // 2:
            out["strata"][name]["headline"] = {"k": n // 2} | passk_at(mean, b, n // 2)
        if common is not None:
            keep, c, v, rc, rv = common[m], meta["counts"][m], meta["valid"][m], ref["counts"][m], ref["valid"][m]
            out["strata"][name]["valid_only_change"] = {
                "pass_at_k": paired_ci(np.nan_to_num(passk.pass_at_k_valid(c, v, valid_k)
                                                     - passk.pass_at_k_valid(rc, rv, valid_k)), keep, sub,
                                       groups, st.shares),
                "above_luck": {null: paired_ci(np.nan_to_num(
                    passk.above_luck_at(c, v, rate[m], valid_k, alpha)
                    - passk.above_luck_at(rc, rv, ref["rates"][null][m], valid_k, alpha)), keep, sub,
                    groups, st.shares)
                    for null, rate in meta["rates"].items() if null in ref["rates"]}}
    return out


def passk_at(mean, b, k):
    """d at one k: mean, pointwise 95% CI and band, from band_summary's output."""
    boot = b["boot"][:, k - 1]
    return {"mean": float(mean[k - 1]), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
            "band": [float(b["lo"][k - 1]), float(b["hi"][k - 1])]}


def vs_nulls(meta, nulls, idx, st):
    """model - null at every k up to min(n, the null's reach), for each target-blind curve, with band and CIs."""
    n = meta["n"]
    every = passk.per_problem(meta["counts"], n, range(1, n + 1))
    out = {}
    for name, (matrix, reach) in nulls.items():
        k_max = min(n, reach)
        d = every[:, :k_max] - matrix[:, :k_max]
        ks = sorted(set(passk.default_ks(k_max)) | ({n // 2} if 0 < n // 2 <= k_max else set()))
        out[name] = {"k_max": k_max, "claim_k_max": min(k_max, n // 2), "strata": {}}
        for s, m in st.items():
            b = band_summary(d, idx, st, m, ks, min(k_max, n // 2))
            out[name]["strata"][s] = {"d_k": {"mean": b["mean"].tolist(), "lo": b["lo"].tolist(),
                                              "hi": b["hi"].tolist()},
                                      "band_crit": b["crit"], "at": b["at"], "certified": b["certified"]}
    return out


def kernel(meta, kbase, st):
    p, q = kbase["counts"] / kbase["n"], meta["counts"] / meta["n"]
    return {"kernel_base": kbase["tag"], "edges": KERNEL_EDGES,
            "strata": {name: passk.transition_table(p[m], q[m], KERNEL_EDGES, st.weights(m)) for name, m in st.items()}}


def split_half(meta, st):
    """The split-half noise floor of one tag: expected gained (= lost) count and its 95% range per stratum, when its
    n samples are split at random into two halves of n // 2."""
    probs = passk.split_half_noise(meta["counts"], meta["n"])
    return {"tag": meta["tag"], "n": meta["n"], "half": meta["n"] // 2,
            "strata": {name: {"expected": float(probs[m].sum()),
                              "range95": passk.pmf_interval(passk.poisson_binomial(probs[m]))}
                       for name, m in st.items()}}


def seeds(meta):
    """The eval seeds behind a tag (a pooled tag lists several)."""
    seed = (meta.get("sampling") or {}).get("seed")
    return set(seed if isinstance(seed, list) else [seed]) - {None}


def index_out(path, kind, ref, tags, metas, base):
    """Write the eval indices gained (some tag solves them, ref never does) or lost (ref solves them, some tag never
    does) by the tags sampled with ref's n; return what the report records about the file."""
    found, used = set(), []
    for tag in tags:
        if tag != ref and metas[tag]["n"] == metas[ref]["n"]:
            lost, gained = passk.solved_sets(metas[ref]["counts"], metas[tag]["counts"], metas[ref]["n"],
                                             metas[tag]["n"])
            found |= {p["index"] for p, keep in zip(base["problems"], gained if kind == "gained" else lost) if keep}
            used.append(tag)
    path.write_text(json.dumps(sorted(found)) + "\n")
    if kind == "gained":
        print(f"{len(found)} problems gained by some model vs {ref} -> {path}")
    else:
        print(f"{len(found)} problems lost by some model vs {ref} ({ref} solves them, the model never) -> {path}")
    return {"path": str(path), "kind": kind, "ref": ref, "tags": used, "problems": len(found)}


def se_gap(base, meta, st, m):
    """Sampling-efficiency gap over stratum m: base pass@n_base minus the model's pass@1 (weighted like the stratum)."""
    if st.weights(m) is None:
        return passk.se_gap(base["counts"][m], base["n"], meta["counts"][m], meta["n"])
    gap = passk.per_problem(base["counts"], base["n"], [base["n"]])[:, 0] - meta["counts"] / meta["n"]
    return float(st.mean(gap, m))


def build(args):
    tags = list(dict.fromkeys([args.base, *args.models] + [t for t in (args.ref, args.base2, args.kernel_base) if t]))
    metas = {t: load(args.evals, t, args.score) for t in tags}
    base = metas[args.base]
    for tag, m in metas.items():
        fixed_split_only(m, tag)  # the floor and the template nulls are read by eval index
        if m["eval_split"]["sha256"] != base["eval_split"]["sha256"] or \
                [p["index"] for p in m["problems"]] != [p["index"] for p in base["problems"]]:
            raise SystemExit(f"{tag} was not sampled on the same problems as {args.base}")
    if args.base2:
        if metas[args.base2]["n"] != base["n"]:
            raise SystemExit(f"--base2 {args.base2} needs the same n as {args.base} for gained/lost")
        if shared := seeds(base) & seeds(metas[args.base2]):
            raise SystemExit(f"--base2 {args.base2} was sampled with the same seed as {args.base} "
                             f"({', '.join(map(str, sorted(shared)))}): it repeats the same samples, so it is no "
                             f"noise floor")
    st = Strata(base, args.all_weights)
    if args.all_weights and (missing := sorted(set(base["n_nums"].tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {missing}-number problems")
    idx = passk.bootstrap_indices(len(base["counts"]), args.bootstrap, args.seed, groups=base["n_nums"])
    rate, floor_curves = load_floor(args.floor, base, st, args.max_k)
    prior_rate, greedy_k, reach, prior_curves = load_prior(args.template_prior, base, st, args.max_k)
    curve_nulls = {}
    if rate is not None:
        curve_nulls["floor"] = (null_matrix("floor", rate, None, args.max_k), args.max_k)
    if prior_rate is not None:
        curve_nulls["prior_sampler"] = (null_matrix("prior_sampler", prior_rate, None, args.max_k), args.max_k)
        curve_nulls["greedy_list"] = (null_matrix("greedy_list", None, greedy_k, reach), reach)
    for meta in metas.values():
        meta["rates"] = null_rates(meta, rate, prior_rate, args.template_null, args.score)
        meta["luck"] = {null: passk.above_luck(meta["counts"], meta["valid"], r, args.luck_alpha)[0]
                        for null, r in meta["rates"].items()}
    common = None
    if args.valid_k and args.valid_k > min(m["n"] for m in metas.values()):
        print(f"--valid-k {args.valid_k} is above some tag's n: valid-only analysis skipped")
    elif args.valid_k:
        common = np.logical_and.reduce([m["valid"] >= args.valid_k for m in metas.values()])
    ref, kbase = args.ref or args.base, args.kernel_base or args.base

    report = {"score": args.score, "base": args.base, "ref": ref, "base2": args.base2, "kernel_base": kbase,
              "bootstrap": args.bootstrap, "seed": args.seed, "luck_alpha": args.luck_alpha,
              "all_weights": st.describe(), "max_k": args.max_k,
              "strata": {name: int(m.sum()) for name, m in st.items()}, "models": {}}
    if floor_curves:
        report["guessing_floor"] = floor_curves
    if prior_curves:
        report["template_prior"] = prior_curves
    report["nulls"] = {tag: sorted(m["rates"]) for tag, m in metas.items()}
    if common is not None:
        report["valid_only"] = {"k": args.valid_k,
                                "problems": {name: int((m & common).sum()) for name, m in st.items()}}
    if args.base2:
        report["noise_floor"] = gained_lost(metas[args.base2], base, st.masks)
    if base["n"] >= 2:
        report["split_half_noise"] = split_half(base, st)
    for tag, meta in metas.items():
        r = describe(meta, st, idx, args.luck_alpha, common, args.valid_k)
        if tag != args.base:
            r["se_gap"] = {name: se_gap(base, meta, st, m) for name, m in st.items()}
        if tag != ref:
            r["vs_ref"] = compare(meta, metas[ref], idx, st, args.luck_alpha, common, args.valid_k)
        if tag != kbase:
            r["kernel"] = kernel(meta, metas[kbase], st)
        if curve_nulls:
            r["vs_nulls"] = vs_nulls(meta, curve_nulls, idx, st)
        report["models"][tag] = r
    if args.gained_out:
        report["gained_out"] = index_out(args.gained_out, "gained", ref, args.models, metas, base)
    if args.lost_out:
        report["lost_out"] = index_out(args.lost_out, "lost", ref, args.models, metas, base)
    return report


def _ranges(runs):
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) or "-"


def _setting(r):
    s = r.get("sampling") or {}
    return f"{r['prompt_style']} T={s.get('temperature')} top-p={s.get('top_p')} max-tokens={s.get('max_tokens')}"


def _ci(x):
    return "-" if x["mean"] is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"


def _all_weights(report):
    w = report.get("all_weights")
    if isinstance(w, dict):
        return '"all" gives ' + " and ".join(f"{name} {share:.3f}" for name, share in w.items()) + " (--all-weights)"
    return '"all" weighs every problem the same' + (" (--all-weights problems)" if w else " (older report format)")


def _cert(c):
    """X: certified crossover (model ahead, then behind); R: reverse (behind, then ahead); -: neither."""
    return "X" if c["certified_crossover"] else "R" if c["certified_reverse"] else "-"


def _pci(x, sign="+"):
    return f"{x['mean']:{sign}.3f} [{x['ci95'][0]:{sign}.3f}, {x['ci95'][1]:{sign}.3f}]"


def show(report):
    models, noise, split = report["models"], report.get("noise_floor"), report.get("split_half_noise")
    print(f"score {report['score']}; differences vs {report['ref']}; "
          f"noise floor {report['base'] + ' vs ' + report['base2'] if noise else 'not measured (no --base2)'}"
          + (f"; split-half noise floor of {split['tag']} at {split['half']} samples per side" if split else ""))
    print(_all_weights(report) + "; counts (problems, gained, lost, above luck) are not reweighted")
    base = _setting(models[report["base"]])
    if odd := [f"{tag} ({_setting(r)})" for tag, r in models.items() if _setting(r) != base]:
        print(f"sampled unlike {report['base']} ({base}): " + ", ".join(odd))
    print("columns: what the simultaneous 95% band of d_k = model - ref certifies at k <= n/2 (no claim beyond):\n"
          "X = certified crossover (model ahead, then behind), R = reverse (behind, then ahead), and the k where the\n"
          "model is ahead / behind; gained/lost vs ref (noise: base vs base2); above-luck fraction against the\n"
          "floor / prior / own-template null; Cover@1/64; mean validity. The point crossover k* is not printed.")
    for name, size in report["strata"].items():
        print(f"\npass@k, {name} ({size} problems)")
        rows = [(tag, r["pass_at_k"][name]) for tag, r in models.items()]
        if "guessing_floor" in report:
            rows.append(("guessing floor", report["guessing_floor"][name]["pass_at_k"]))
        if "template_prior" in report:
            rows += [("prior sampler", report["template_prior"][name]["prior_sampler"]),
                     ("template list", report["template_prior"][name]["greedy_list"])]
        ks = sorted({int(k) for _, c in rows for k in c})
        print(f"{'':16}" + "".join(f"{'@' + str(k):>7}" for k in ks))
        for tag, c in rows:
            c = {int(k): v for k, v in c.items()}
            print(f"{tag:16}" + "".join(f"{c[k]:>7.3f}" if k in c else f"{'':>7}" for k in ks))
        print(f"  headline: pass@1 and pass@(n/2) [95% CI over problems]; d = model - {report['ref']} at n/2 "
              f"[95% CI] (band)")
        for tag, r in models.items():
            h = r.get("headline", {}).get(name)
            if not h:
                continue
            line = (f"  {tag:14} n {r['n']:<5} @1 {_pci(h['pass_at_1'], '')}  @{h['k']} {_pci(h['pass_at_k'], '')}")
            v = r.get("vs_ref", {}).get("strata", {}).get(name, {}).get("headline")
            if v:
                line += f"  d@{v['k']} {_pci(v)} ({v['band'][0]:+.3f}, {v['band'][1]:+.3f})"
            print(line)
        print(f"{'':16}{'cert':>5} {'ahead (k<=n/2)':>16} {'behind (k<=n/2)':>16} {'gain/lost':>10}{'(noise)':>9}"
              f" {'luck f/p/o':>14} {'@1/64':>6} {'valid':>6}")
        for tag, r in models.items():
            cov, v = r["coverage"][name], r.get("vs_ref", {}).get("strata", {}).get(name)
            cols = f"{'':>5} {'':>16} {'':>16} {'':>10}{'':>9}"
            if v and v.get("certified"):
                c = v["certified"]
                gl = f"{v['gained']}/{v['lost']}" if "gained" in v else "n differs"
                nf = f"({noise[name]['gained']}/{noise[name]['lost']})" if noise else ""
                cols = f"{_cert(c):>5} {_ranges(c['ahead']):>16} {_ranges(c['behind']):>16} {gl:>10}{nf:>9}"
            luck = "/".join(f"{cov.get('above_luck_by_null', {}).get(null, np.nan):.2f}".replace("nan", "-")
                            for null in NULLS)
            print(f"{tag:16}{cols} {luck:>14} {cov['cover_at']['1/64']:>6.2f} {cov['mean_validity']:>6.2f}")
        if split:
            sh = split["strata"][name]
            print(f"  split-half noise floor: {split['tag']}'s {split['n']} samples split into two halves of "
                  f"{split['half']}: expected gained = lost {sh['expected']:.1f} (95% range {sh['range95'][0]}-"
                  f"{sh['range95'][1]})")
        nulls = [(tag, r["vs_nulls"]) for tag, r in models.items() if r.get("vs_nulls")]
        if nulls:
            print("  model - target-blind curve at k = 1 and min(n/2, reach) [95% CI]; band-certified k with the model "
                  "ahead / behind (k <= n/2)")
            for tag, vn in nulls:
                for null, out in vn.items():
                    sn, kc = out["strata"][name], out["claim_k_max"]
                    if not kc:
                        continue
                    c = sn["certified"]
                    print(f"  {tag:14} {null:13} @1 {sn['at'][1]['mean']:+.3f}  @{kc} {_pci(sn['at'][kc])}"
                          f"  ahead {_ranges(c['ahead'])}  behind {_ranges(c['behind'])}")
        changes = [(tag, r["vs_ref"]["strata"][name]) for tag, r in models.items() if "vs_ref" in r]
        if changes and any(v["above_luck_change"] for _, v in changes):
            print(f"  change in above-luck fraction vs {report['ref']} [95% CI]")
            for tag, v in changes:
                print(f"  {tag:14}" + "".join(f"  {null} {_ci(v['above_luck_change'][null])}" for null in NULLS
                                              if null in v["above_luck_change"]))
        if "valid_only" in report:
            k = report["valid_only"]["k"]
            print(f"  valid samples only, {report['valid_only']['problems'][name]} problems with >= {k} valid samples "
                  f"in every tag: pass@{k} over valid samples and above-luck fraction at {k} valid samples")
            for tag, r in models.items():
                vo, v = r["valid_only"]["strata"][name], r.get("vs_ref", {}).get("strata", {}).get(name, {})
                if not vo["problems"]:
                    continue
                ch = v.get("valid_only_change")
                print(f"  {tag:14} pass@{k} {vo['pass_at_k'][k]:.3f}"
                      + (f" {_ci(ch['pass_at_k'])}" if ch else "")
                      + "".join(f"  {null} {vo['above_luck'][null]:.3f}"
                                + (f" {_ci(ch['above_luck'][null])}" if ch and null in ch["above_luck"] else "")
                                for null in NULLS if null in vo["above_luck"]))
    kern = [(tag, r["kernel"]["strata"]["all"]) for tag, r in models.items() if "kernel" in r]
    if kern:
        print(f"\nkernel by {report['kernel_base']} p, all problems: per bin mean q / lost (q = 0) / improved (q > p)")
        print(f"{'':16}" + "".join(f"{row['bin'] + ' n=' + str(row['problems']):>18}" for row in kern[0][1]))
        for tag, rows in kern:
            print(f"{tag:16}" + "".join(f"{'-':>18}" if row["mean_q"] is None else
                                        f" {row['mean_q']:>7.2f}{row['lost']:>5.2f}{row['improved']:>5.2f}"
                                        for row in rows))
    for tag, r in models.items():
        mix = " ".join(f"{o} {v:.2f}" for o, v in r["outcomes"]["all"].items())
        print(f"{tag}: {mix}; mean tokens {r['mean_tokens']:.0f}, truncated {r['truncated']:.2f}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--ref", help="reference for the paired differences (default --base)")
    ap.add_argument("--base2", help="the base sampled with another seed: base-vs-base gained/lost as the noise floor")
    ap.add_argument("--kernel-base", help="tag whose c/n bins the transition table (default --base)")
    ap.add_argument("--score", choices=sorted(FIELDS), default="strict")
    ap.add_argument("--luck-alpha", type=float, default=1e-4)
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--floor", type=Path, default=data / "analysis" / "guessing_floor.json")
    ap.add_argument("--template-prior", type=Path, default=data / "analysis" / "template_prior.json")
    ap.add_argument("--template-null", type=Path, default=data / "analysis" / "template_null",
                    help="directory of template_null.py files (own-template null per tag)")
    ap.add_argument("--valid-k", type=int, default=128,
                    help="valid-only analysis at this many valid samples per problem (0: off)")
    ap.add_argument("--gained-out", type=Path,
                    help="write the eval indices gained by any --models tag (to resample at a larger n)")
    ap.add_argument("--lost-out", type=Path,
                    help="write the eval indices that --ref solves and some --models tag never does")
    ap.add_argument("--max-k", type=int, default=MAX_K,
                    help="the floor, prior sampler and greedy list go to this k (the greedy list only as far as its "
                         "file; model - null differences stop at min(n, this))")
    ap.add_argument("--all-weights", type=parse_shares, default=SHARES,
                    help="number count:share of every 'all' number (default 3:245,4:255, the proportional draw); "
                         "'problems' weighs every problem the same (the unweighted mean)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.max_k < 1:
        ap.error("--max-k must be at least 1")

    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist()) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
