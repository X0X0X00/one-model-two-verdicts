#!/usr/bin/env python
"""Split the change in log pass@1 into answer format, persistence (depth) and proposal quality (plan item A05).

python scripts/search_decompose.py --base base --models main-400 main-s1-400 g4-400 g16-400 g16-s1-400 \\
    --seeds main-400 main-s1-400 g4-400 g16-400 g16-s1-400 --out search_decompose.json
python scripts/search_decompose.py --attempts-dir $GRPO_PASSK_DATA/analysis/attempts_v2 --base base --models main-400
python scripts/search_decompose.py --base base --models main-400 --recall 0.8 0.95   # extractor recall sensitivity

Reads the .npz of scripts/analyze_attempts.py (first_hit, n_attempts, the verdicts, truncated, the candidates), so
the extractor never runs again; --attempts-dir picks the extractor (analysis/attempts for v1, attempts_v2 for v2).
The search inside a completion is read as a sequence of candidates (grpo_passk/search.py): persistence c_j (the
chance to write candidate j after j - 1 misses) and hazard h_j (the chance that candidate j hits when it is written),
from which P(hit) = P(some candidate hits). Every mean is problem-weighted; in "all" the number counts get the shares of
--all-weights (default 245 : 255, decision rule 1) and within one count every problem weighs the same. With
s = P(correct | hit) and
e = P(correct, no hit),
  pass@1 = P(hit) s + e,
and for each model against --base the change in log pass@1 splits exactly into
  format       Delta log s: answering with the hit, in the required form. Under the strict score it holds the answer
               format the lenient score forgives; under the lenient score only selection is left;
  persistence  phi_c and proposal phi_h: the two-player Shapley split of Delta log P(hit) between the persistence
               curve and the hazard curve (search.shapley);
  residual     Delta log pass@1 - Delta log(P(hit) s): correct answers without an extracted hit (extractor misses).
Hazards of base and model are compared only at ranks 1..R, R = --support-rank (4) or less where the base has fewer
than --min-at-risk completions at risk. Beyond R the base's hazard has to be extrapolated where the trained model's
persistence is combined with it, two ways: "model" (the base proposes as well as the trained model there: no
proposal difference beyond R) and "last" (the base keeps its hazard at rank R; hazards fall with rank, so this credits
the base with more than it shows at R + 1, ...); the split is reported for both and as their range. The lenient score comes first and the strict score beside it; only format and residual differ between them.

First-hit curves: per tag, at every rank the completions and problems at risk, c_j, h_j and F(j) = 1 - prod (1 - h_i)
from the pooled hazards (None from the first rank nobody reaches), and the problem-stratified F(j): each problem's own
curve, averaged over the problems where it is defined, with that share of problems as its support (printed as "-"
below a support of 0.5: in direct mode, with one candidate per sample, only problems where every sample hits stay
defined beyond rank 1). Against the base, F(j) is compared at ranks 1-4 only, on the problems where both curves are defined
(common support), as a relative difference. Beyond rank 4 each tag is compared with the target-blind template list
only (analysis/template_prior.json: the list hits by rank j on a problem iff its greedy_k <= j).

Decision rule 9 (fixed before extractor v2 ran): "about as good as the base" requires the seed-mean relative difference
of the stratified first-hit probability within --margin-rank (4) candidates to lie within --margin (20%) with its 95%
CI. The problem-bootstrap CI holds the training seeds fixed (these runs, new problems), and decision rule 4 reads seed
means with a t-interval on S - 1 df, so the verdict needs both inside the margin (about_as_good;
about_as_good_problems_only is the bootstrap CI alone). When only the bootstrap CI is inside, the text says "about as
good as the base in these S runs" and that it is not resolved over training seeds; otherwise the change is stated as
x% with the seed range, the problem-bootstrap CI and the t-interval over seeds. The same verdict is printed for the
pooled-hazard F, and whether all variants agree.

--seeds (training runs of one configuration: replicates of one recipe, e.g. main, main-s1 and long-s2..s4 at step 400;
runs whose run_config.json, found through --evals/<tag>/counts.json, differs in G, beta, loss, cap, ... are refused
unless --allow-mixed-recipes, as in seed_report.py) get a seed mean of every term (bootstrap CI:
the mean in each resample; t-interval over seeds) and a pooled model (their completions taken together). CIs are 95%
percentiles of a problem-level bootstrap stratified by number count with the same indices for every tag, so every
comparison is paired. --recall BASE MODEL (the extractor recall measured by the annotation, A11) thins the candidates
of the tag with the higher recall at random to the lower one before anything is computed. Beside the split, the
registered scripts/decompose.py table (H2: validity and breadth explain more than half of the gain; refuted if the
v + M share is at most 0.5) is printed with the reason the two differ.
"""
import argparse
import importlib.util
import json
import os
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from grpo_passk import evalset, passk, search

SCORES = {"lenient": ("CL", "HCL"), "strict": ("C", "HC")}  # lenient first
STRATA = {"4_numbers": 4, "3_numbers": 3, "all": None}
TERMS = ("format", "persistence", "proposal", "residual")
EXTRAPOLATIONS = ("model", "last")
LIST_RANKS = (1, 2, 3, 4, 6, 8, 12, 16)
WHY = ("decompose.py (registered) treats the candidates of a completion as m independent draws at one pooled hit rate "
       "a, takes the distribution M of m over every valid-final completion as breadth and v (a valid final answer) as "
       "a factor of its own; search_decompose.py follows the order of the candidates, so a completion that stops at "
       "its first hit is not counted as less breadth (persistence is only measured while no candidate has hit), "
       "proposal quality is the hit chance of the j-th candidate written after j - 1 misses, and validity is part of "
       "the format term P(correct | hit). The two splits answer different questions and their shares need not agree.")


def problem_columns(d, common, width):
    """(per-problem means, raw at-risk and hit counts) of one tag on the common problems."""
    keep = np.isin(d["index"], common)
    pos = np.searchsorted(common, d["index"][keep])
    n = np.bincount(pos, minlength=len(common))
    at, hit, _ = search.rank_counts(d["n_attempts"][keep], d["first_hit"][keep], pos, len(common), width)

    def mean(x):
        return np.bincount(pos, weights=np.asarray(x, dtype=float), minlength=len(common)) / n

    H, C, CL, T = (d[k][keep].astype(bool) for k in ("any_hit", "correct", "correct_lenient", "truncated"))
    m, length = d["n_attempts"][keep], d["length"][keep]
    cols = {"AT": at / n[:, None], "HIT": hit / n[:, None], "H": mean(H), "C": mean(C), "CL": mean(CL),
            "HC": mean(H & C), "HCL": mean(H & CL), "m": mean(m), "m0": mean(m == 0), "T": mean(T),
            "fin": mean(~T), "Cfin": mean(C & ~T), "CLfin": mean(CL & ~T), "len": mean(length)}
    return cols, {"at": at, "hit": hit, "n": n}


def means(cols, idx=None, w=None):
    """Problem-weighted mean of every column (w: passk.mask_weights, None = equal): one value, or one per resample of
    idx (leading axis)."""
    flat = [np.asarray(c, dtype=float).reshape(len(c), -1) for c in cols.values()]
    mu = np.concatenate(flat, axis=1)
    mu = passk.wmean(mu, w) if idx is None else passk.resample_means(mu, idx, w)
    parts = np.split(mu, np.cumsum([f.shape[1] for f in flat])[:-1], axis=-1)
    return {k: p if np.ndim(cols[k]) > 1 else p[..., 0] for k, p in zip(cols, parts)}


def split(mu0, mu1, early, extrapolation, score):
    """{term: value} of one model against the base (any leading resample shape), and the total."""
    C, HC = SCORES[score]
    h0, c0 = search.curves(mu0["AT"], mu0["HIT"])
    h1, c1 = search.curves(mu1["AT"], mu1["HIT"])
    proposal, persistence = search.shapley(h0, c0, h1, c1, early, extrapolation)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = np.log(mu1[C] / mu0[C])
        fmt = np.log(mu1[HC] / mu1["H"]) - np.log(mu0[HC] / mu0["H"])
        residual = total - np.log(mu1["H"] / mu0["H"]) - fmt
    return {"total": total, "format": fmt, "persistence": persistence, "proposal": proposal, "residual": residual}


def num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if x.size else None


def summarize_split(point, boot):
    """Values, CIs, shares of the total and their CIs, from the point split and the resampled one."""
    total = point["total"]
    out = {"total": {"value": num(total), "ci95": ci(boot["total"])}, "terms": {}}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in TERMS:
            share = point[k] / total if np.isfinite(total) and total != 0 else np.nan
            out["terms"][k] = {"value": num(point[k]), "ci95": ci(boot[k]), "share": num(share),
                               "share_ci95": ci(boot[k] / boot["total"])}
    return out


def mean_of_splits(splits):
    """Elementwise mean of a list of split dicts (the seed mean; one split is returned as it is)."""
    return {k: np.mean([s[k] for s in splits], axis=0) for k in splits[0]}


def term_ranges(by):
    """Per term: its range and its share's range over the extrapolations, and the envelope of their CIs."""
    out = {}
    for k in TERMS:
        vals = [by[e]["terms"][k]["value"] for e in EXTRAPOLATIONS]
        shares = [by[e]["terms"][k]["share"] for e in EXTRAPOLATIONS]
        cis = [by[e]["terms"][k]["ci95"] for e in EXTRAPOLATIONS if by[e]["terms"][k]["ci95"]]
        out[k] = {"range": [min(vals), max(vals)] if None not in vals else None,
                  "share_range": [min(shares), max(shares)] if None not in shares else None,
                  "ci95_envelope": [min(c[0] for c in cis), max(c[1] for c in cis)] if cis else None}
    return out


def decomposition(mu0, mus, b0, bs, early, seeds=None):
    """Per score: the split of the models in mus against the base under each extrapolation and the range of each term
    over them. With seeds (one name per model) it is the seed mean of the terms, with each seed's value and a
    t-interval over the seeds."""
    out = {}
    for score in SCORES:
        by = {}
        for ext in EXTRAPOLATIONS:
            pts = [split(mu0, mu, early, ext, score) for mu in mus]
            s = summarize_split(mean_of_splits(pts), mean_of_splits([split(b0, b, early, ext, score) for b in bs]))
            if seeds:
                for k in ("total",) + TERMS:
                    vals = [num(p[k]) for p in pts]
                    target = s["total"] if k == "total" else s["terms"][k]
                    target["per_seed"] = dict(zip(seeds, vals))
                    target["t95"] = search.t_interval(vals)
            by[ext] = s
        out[score] = {"total": by["model"]["total"], "terms": term_ranges(by), "by_extrapolation": by}
    return out


def describe(mu, raw, width, table_ranks, w=None):
    """Descriptive numbers of one tag in one stratum, and its first-hit curves (problem weights w, None = equal)."""
    h, c = search.curves(mu["AT"], mu["HIT"])
    F = search.first_hit_curve(h)
    Fp, Dp = search.km_per_problem(raw["at"], raw["hit"])
    ranks = list(range(1, min(table_ranks, width) + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        strat = passk.wmean(Fp * Dp, w) / passk.wmean(Dp, w)
        out = {
            "completions": int(raw["n"].sum()),
            "pass_at_1": {"lenient": num(mu["CL"]), "strict": num(mu["C"])},
            "p_hit": num(mu["H"]), "p_hit_identity_error": num(abs(search.p_hit(h, c) - mu["H"])),
            "selection": {"lenient": num(mu["HCL"] / mu["H"]), "strict": num(mu["HC"] / mu["H"])},
            "e": {"lenient": num(mu["CL"] - mu["HCL"]), "strict": num(mu["C"] - mu["HC"])},
            "candidates_per_sample": num(mu["m"]), "p_no_candidate": num(mu["m0"]),
            "p_truncated": num(mu["T"]), "mean_tokens": num(mu["len"]),
            "p_correct_given_finished": {"lenient": num(mu["CLfin"] / mu["fin"]), "strict": num(mu["Cfin"] / mu["fin"])},
            "first_candidate_hit_rate": num(h[0]),
            "curve": {"rank": ranks,
                      "at_risk_completions": [int(x) for x in raw["at"].sum(axis=0)[: len(ranks)]],
                      "at_risk_share": [num(x) for x in mu["AT"][: len(ranks)]],
                      "at_risk_problems": [int(x) for x in (raw["at"] > 0).sum(axis=0)[: len(ranks)]],
                      "persistence": [num(x) for x in c[: len(ranks)]],
                      "hazard": [num(x) if raw["at"][:, j].sum() else None for j, x in enumerate(h[: len(ranks)])],
                      "first_hit_pooled": [num(x) if raw["at"][:, j].sum() else None
                                           for j, x in enumerate(F[: len(ranks)])],
                      "first_hit_stratified": [num(x) for x in strat[: len(ranks)]],
                      "stratified_support": [num(x) for x in passk.wmean(Dp, w)[: len(ranks)]]},
        }
    return out


def vs_list(Fp, Dp, greedy_k, width, idx=None, w=None):
    """At LIST_RANKS: the tag's stratified F(j) minus the template list's on the problems where F(j) is defined."""
    rows = []
    for j in LIST_RANKS:
        if j > width:
            break
        d, f, lst = Dp[:, j - 1], Fp[:, j - 1], (greedy_k <= j).astype(float)
        cols = np.stack([d * f, d * lst, d], axis=1)
        mu = passk.wmean(cols, w)
        row = {"rank": j, "problems": int(d.sum()), "list_all_problems": float(passk.wmean(lst, w))}
        row["tag"] = num(mu[0] / mu[2]) if mu[2] else None
        row["list"] = num(mu[1] / mu[2]) if mu[2] else None
        row["diff"] = num((mu[0] - mu[1]) / mu[2]) if mu[2] else None
        if idx is not None and mu[2]:
            b = passk.resample_means(cols, idx, w)
            with np.errstate(divide="ignore", invalid="ignore"):
                row["diff_ci95"] = ci((b[:, 0] - b[:, 1]) / b[:, 2])
        rows.append(row)
    return rows


def first_hit_vs_base(raw0, raw1, mu0, mu1, b0, b1, idx, ranks, w=None):
    """Relative difference of F(j) against the base at ranks 1..ranks: stratified (common support) and pooled."""
    F0, D0 = search.km_per_problem(raw0["at"], raw0["hit"])
    F1, D1 = search.km_per_problem(raw1["at"], raw1["hit"])
    out = {"rank": list(range(1, ranks + 1)), "stratified": [], "pooled": []}
    pt0, pt1 = (search.first_hit_curve(search.curves(m["AT"], m["HIT"])[0]) for m in (mu0, mu1))
    bt0, bt1 = (search.first_hit_curve(search.curves(m["AT"], m["HIT"])[0]) for m in (b0, b1))
    for j in range(ranks):
        d = (D0[:, j] & D1[:, j]).astype(float)
        cols = np.stack([d * F1[:, j], d * F0[:, j], d], axis=1)
        mu = passk.wmean(cols, w)
        boot = passk.resample_means(cols, idx, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = mu[0] / mu[1] - 1 if mu[1] else np.nan
            out["stratified"].append({"rank": j + 1, "common_problems": int(d.sum()), "base": num(mu[1] / mu[2]),
                                      "model": num(mu[0] / mu[2]), "rel_diff": num(rel),
                                      "rel_diff_ci95": ci(boot[:, 0] / boot[:, 1] - 1),
                                      "_boot": boot[:, 0] / boot[:, 1] - 1})
            reached = raw0["at"][:, j].sum() > 0 and raw1["at"][:, j].sum() > 0
            boot_rel = bt1[:, j] / bt0[:, j] - 1 if reached else np.full(len(bt0), np.nan)
            out["pooled"].append({"rank": j + 1, "base": num(pt0[j]) if reached else None,
                                  "model": num(pt1[j]) if reached else None,
                                  "rel_diff": num(pt1[j] / pt0[j] - 1) if reached else None,
                                  "rel_diff_ci95": ci(boot_rel), "_boot": boot_rel})
    return out


def _pct(c):
    return f"{c[0]:+.1%} to {c[1]:+.1%}" if c else "-"


def verdict(values, boot_mean, margin, t95):
    """Decision rule 9 on one statistic: the seed values, the bootstrap of their mean (these seeds, new problems), the
    t-interval over seeds (rule 4), the margin. about_as_good needs both intervals inside the margin."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"seed_mean": None, "range": None, "ci95": None, "t95": None, "within_margin": False,
                "within_margin_t95": False, "about_as_good": False, "text": "undefined"}
    mean = float(np.mean(vals))
    c = ci(boot_mean)
    inside = c is not None and -margin <= c[0] and c[1] <= margin
    inside_t = t95 is not None and -margin <= t95[0] and t95[1] <= margin
    s = len(vals)
    if c is None:
        text = "undefined"
    elif inside and inside_t:
        text = (f"about as good as the base (seed mean {mean:+.1%}; 95% CI over problems {_pct(c)}, t-interval over "
                f"{s} seeds {_pct(t95)}; both within {margin:.0%})")
    elif inside:
        text = (f"about as good as the base in these {s} run{'s' if s > 1 else ''} (seed mean {mean:+.1%}; 95% CI "
                f"over problems {_pct(c)}, within {margin:.0%}); "
                + (f"over training seeds not resolved (t-interval {_pct(t95)} reaches past {margin:.0%})" if t95 else
                   "one run: nothing is said about training seeds"))
    else:
        text = (f"{'rise' if mean > 0 else 'fall'} of {abs(mean):.1%} (seed mean; seeds {min(vals):+.1%} to "
                f"{max(vals):+.1%}; 95% CI over problems {_pct(c)}"
                + (f"; t-interval over {s} seeds {_pct(t95)})" if t95 else ")"))
    return {"seed_mean": mean, "range": [min(vals), max(vals)], "ci95": c, "t95": t95,
            "within_margin": bool(inside), "within_margin_t95": bool(inside_t),
            "about_as_good": bool(inside and inside_t), "text": text}


def registered(args, models):
    """The registered decompose.py split (share of v + M, H2) for the same tags, per score and stratum."""
    path = Path(__file__).resolve().parent / "decompose.py"
    spec = importlib.util.spec_from_file_location("decompose", path)
    dec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dec)
    out = {}
    for score in SCORES:
        rep = dec.build(SimpleNamespace(base=args.base, models=models, score=score, attempts_dir=args.attempts_dir,
                                        bootstrap=args.bootstrap, seed=args.seed, intersect=args.intersect))
        out[score] = {}
        for name, st in rep["strata"].items():
            out[score][name] = {}
            for tag, c in st["vs_base"].items():
                vm = c["share_v_plus_M"]
                out[score][name][tag] = {
                    "delta_log_vqs": c["total"]["value"] if c["total"] else None,
                    "share_v_plus_M": vm["value"] if vm else None, "share_v_plus_M_ci95": vm["ci95"] if vm else None,
                    "H2": None if not vm or vm["value"] is None else "refuted" if vm["value"] <= 0.5 else "supported"}
    return out


def strip_boot(x):
    """x without the private resample arrays (keys starting with _)."""
    if isinstance(x, dict):
        return {k: strip_boot(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, list):
        return [strip_boot(v) for v in x]
    return x


def seed_recipes(evals, seeds, allow):
    """The recipe differences of the seeds' training runs (their counts.json's model); SystemExit unless allow."""
    models = []
    for t in seeds:
        path = Path(evals) / t / "counts.json"
        if path.exists():
            models.append(json.loads(path.read_text()).get("model"))
    diff = evalset.recipe_differences(models)
    if diff and not allow:
        raise SystemExit(f"--seeds are not seeds of one recipe (they differ in {', '.join(diff)}): training seeds are "
                         f"replicates (plan A09); pass --allow-mixed-recipes to average them anyway")
    return diff


def build(args):
    seeds = list(args.seeds or [])
    mixed = seed_recipes(args.evals, seeds, args.allow_mixed_recipes) if len(seeds) > 1 else {}
    tags = list(dict.fromkeys([args.base, *args.models, *seeds]))
    models = tags[1:]
    data = {t: search.load_attempts(args.attempts_dir / f"{t}.npz") for t in tags}
    extractors = sorted({d["extractor"] for d in data.values()})
    if len(extractors) > 1:
        raise SystemExit(f"the tags were extracted with different extractors ({extractors}): use one --attempts-dir")
    if args.recall:
        rb, rm = args.recall
        rng = np.random.default_rng(args.seed)
        for t in tags:
            keep = min(1.0, rm / rb) if t == args.base else min(1.0, rb / rm)
            if keep < 1:
                data[t] = search.thin(data[t], keep, rng)
    sets = {t: np.unique(d["index"]) for t, d in data.items()}
    common = reduce(np.intersect1d, sets.values())
    if any(len(s) != len(common) for s in sets.values()):
        if not args.intersect:
            raise SystemExit("the tags cover different problems: pass --intersect to keep the common ones")
    if not len(common):
        raise SystemExit("the tags have no problem in common")
    n_nums = np.zeros(len(common), dtype=int)
    for d in data.values():
        keep = np.isin(d["index"], common)
        n = np.zeros(len(common), dtype=int)
        n[np.searchsorted(common, d["index"][keep])] = d["n_nums"][keep]
        if n_nums.any() and (n != n_nums).any():
            raise SystemExit("the tags disagree on the number count of a problem: were they sampled on one split?")
        n_nums = n
    width = 1 + max(int(np.where(d["first_hit"] < 0, d["n_attempts"], d["first_hit"] + 1).max(initial=0))
                    for d in data.values())
    width = max(width, args.margin_rank, max(LIST_RANKS))
    cols, raw = {}, {}
    for t, d in data.items():
        cols[t], raw[t] = problem_columns(d, common, width)
    pooled = None
    if len(seeds) > 1:
        pooled = f"pooled({'+'.join(seeds)})"
        cols[pooled] = {k: np.mean([cols[s][k] for s in seeds], axis=0) for k in cols[seeds[0]]}
        raw[pooled] = {k: np.sum([raw[s][k] for s in seeds], axis=0) for k in raw[seeds[0]]}
    greedy = None
    if args.template_prior and args.template_prior.exists():
        gk = {p["index"]: p.get("greedy_k") for p in json.loads(args.template_prior.read_text())["problems"]}
        if all(int(i) in gk for i in common):  # greedy_k None: no template solves the problem, the list never hits
            greedy = np.array([np.inf if gk[int(i)] is None else gk[int(i)] for i in common], dtype=float)
    idx = passk.bootstrap_indices(len(common), args.bootstrap, args.seed, groups=n_nums)

    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    report = {"attempts_dir": str(args.attempts_dir), "extractor": extractors[0], "base": args.base, "models": models,
              "all_weights": passk.describe_shares(n_nums, args.all_weights), "recipes_differ": mixed,
              "seeds": seeds, "pooled": pooled, "bootstrap": args.bootstrap, "seed": args.seed,
              "support_rank": args.support_rank, "min_at_risk": args.min_at_risk, "margin": args.margin,
              "margin_rank": args.margin_rank, "recall": args.recall, "intersect": args.intersect,
              "problems": {"used": len(common), "per_tag": {t: len(s) for t, s in sets.items()}},
              "registered_why_they_differ": WHY, "strata": {}}
    for name, k in STRATA.items():
        mask = np.ones(len(common), bool) if k is None else n_nums == k
        if not mask.any():
            continue
        sub = passk.subset(idx, mask)
        w = passk.mask_weights(n_nums, mask, args.all_weights)
        point, boot, rawm = {}, {}, {}
        for t in cols:
            c = {key: v[mask] for key, v in cols[t].items()}
            point[t], boot[t] = means(c, w=w), means(c, sub, w)
            rawm[t] = {key: v[mask] for key, v in raw[t].items()}
        base_at = rawm[args.base]["at"].sum(axis=0)
        support = max([j for j in range(1, min(args.support_rank, width) + 1) if base_at[j - 1] >= args.min_at_risk],
                      default=1)
        early = np.arange(1, width + 1) <= support
        lk = greedy[mask] if greedy is not None else None
        st = {"problems": int(mask.sum()), "base_support_rank": support,
              "tags": {t: describe(point[t], rawm[t], width, args.table_ranks, w) for t in cols},
              "vs_base": {}}
        if lk is not None:
            for t in cols:
                Fp, Dp = search.km_per_problem(rawm[t]["at"], rawm[t]["hit"])
                st["tags"][t]["vs_list"] = vs_list(Fp, Dp, lk, width, sub, w)
        others = [t for t in cols if t != args.base]
        fh = {}
        for t in others:
            fh[t] = first_hit_vs_base(rawm[args.base], rawm[t], point[args.base], point[t], boot[args.base], boot[t],
                                      sub, args.margin_rank, w)
            st["vs_base"][t] = {"decomposition": decomposition(point[args.base], [point[t]], boot[args.base],
                                                               [boot[t]], early),
                                "first_hit": fh[t]}
        if len(seeds) > 1:
            sd = {"seeds": seeds,
                  "decomposition": decomposition(point[args.base], [point[s] for s in seeds], boot[args.base],
                                                 [boot[s] for s in seeds], early, seeds),
                  "first_hit": {}}
            for kind in ("stratified", "pooled"):
                rows = []
                for j in range(args.margin_rank):
                    vals = [fh[s][kind][j]["rel_diff"] for s in seeds]
                    bm = np.mean([fh[s][kind][j]["_boot"] for s in seeds], axis=0)
                    rows.append({"rank": j + 1, "per_seed": dict(zip(seeds, vals)),
                                 **verdict(vals, bm, args.margin, search.t_interval(vals))})
                sd["first_hit"][kind] = rows
            decision = {kind: sd["first_hit"][kind][args.margin_rank - 1] for kind in ("stratified", "pooled")}
            categories = {decision[kd]["within_margin"] for kd in decision} | \
                {decision[kd]["within_margin_t95"] for kd in decision}
            sd["decision_rule_9"] = {
                "statistic": f"seed-mean relative difference of the stratified first-hit probability within "
                             f"{args.margin_rank} candidates, common support, 95% problem-bootstrap CI and t-interval "
                             f"over seeds",
                "margin": args.margin, "verdict": decision["stratified"]["text"],
                "about_as_good": decision["stratified"]["about_as_good"],
                "about_as_good_problems_only": decision["stratified"]["within_margin"],
                "pooled_hazard_verdict": decision["pooled"]["text"],
                "all_variants_agree": len(categories) == 1}
            st["seed_mean"] = sd
        report["strata"][name] = st
    if args.registered:
        report["registered"] = registered(args, models)
        report["registered_all_weights"] = "problems"  # decompose.py is the registered script and stays unchanged
    return strip_boot(report)


def fmt(x, spec):
    return format(x, spec) if x is not None else format("-", spec.split(".")[0].replace("+", ""))


def fci(c, spec="+.2f"):
    return f"[{format(c[0], spec)}, {format(c[1], spec)}]" if c else "-"


def show(report):
    print(f"extractor {report['extractor']}; base {report['base']}; problem-weighted ('all': "
          f"{report.get('all_weights', 'problems')}); {report['bootstrap']} paired "
          f"problem-bootstrap resamples (seed {report['seed']})" +
          (f"; recall sensitivity {report['recall']}" if report["recall"] else ""))
    for name, st in report["strata"].items():
        print(f"\n=== {name}: {st['problems']} problems; base hazards compared up to rank {st['base_support_rank']}")
        print(f"  {'tag':22}{'p@1 len':>8}{'strict':>7}{'P(hit)':>7}{'s len':>6}{'s str':>6}{'m':>6}{'trunc':>6}"
              f"{'tok':>5}{'c|fin L':>8}{'c|fin S':>8}{'h1':>6}{'F4 str':>7}")
        for t, r in st["tags"].items():
            print(f"  {t[:22]:22}{fmt(r['pass_at_1']['lenient'], '>8.3f')}{fmt(r['pass_at_1']['strict'], '>7.3f')}"
                  f"{fmt(r['p_hit'], '>7.3f')}{fmt(r['selection']['lenient'], '>6.3f')}"
                  f"{fmt(r['selection']['strict'], '>6.3f')}{fmt(r['candidates_per_sample'], '>6.2f')}"
                  f"{fmt(r['p_truncated'], '>6.3f')}{fmt(r['mean_tokens'], '>5.0f')}"
                  f"{fmt(r['p_correct_given_finished']['lenient'], '>8.3f')}"
                  f"{fmt(r['p_correct_given_finished']['strict'], '>8.3f')}{fmt(r['first_candidate_hit_rate'], '>6.3f')}"
                  f"{fmt(r['curve']['first_hit_stratified'][3] if len(r['curve']['rank']) > 3 else None, '>7.3f')}")
        print("  first-hit curve by rank: at-risk completions (share) | c_j | h_j | F pooled | F stratified")
        for t, r in st["tags"].items():
            cv = r["curve"]
            strat = [x if s is not None and s >= 0.5 else None
                     for x, s in zip(cv["first_hit_stratified"], cv["stratified_support"])]
            print(f"  {t[:22]:22}" + "  ".join(
                f"{j}:{cv['at_risk_completions'][j - 1]}({fmt(cv['at_risk_share'][j - 1], '.2f')})"
                f" {fmt(cv['persistence'][j - 1], '.2f')} {fmt(cv['hazard'][j - 1], '.3f')}"
                f" {fmt(cv['first_hit_pooled'][j - 1], '.3f')} {fmt(strat[j - 1], '.3f')}"
                for j in cv["rank"][:4]))
        print("  stratified F(j) minus the target-blind list [95% CI] (problems where F(j) is defined)")
        for t, r in st["tags"].items():
            if "vs_list" in r:
                print(f"  {t[:22]:22}" + "  ".join(f"{x['rank']}:{fmt(x['diff'], '+.3f')}{fci(x.get('diff_ci95'), '+.3f')}"
                                                   f"({x['problems']})"
                                                   for x in r["vs_list"] if x["rank"] in (1, 4, 8, 16)))
        for t, v in st["vs_base"].items():
            print(f"\n  {t} vs {report['base']}: stratified first-hit rel. diff at ranks 1-4 (common problems) / pooled")
            print("    " + "  ".join(f"{x['rank']}: {fmt(x['rel_diff'], '+.1%')} {fci(x['rel_diff_ci95'], '+.0%')} "
                                     f"n={x['common_problems']}" for x in v["first_hit"]["stratified"]))
            print("    " + "  ".join(f"{x['rank']}: {fmt(x['rel_diff'], '+.1%')} {fci(x['rel_diff_ci95'], '+.0%')}"
                                     for x in v["first_hit"]["pooled"]))
            show_split(v["decomposition"])
        if "seed_mean" in st:
            sd = st["seed_mean"]
            print(f"\n  seed mean over {', '.join(sd['seeds'])}")
            show_split(sd["decomposition"], t95=True)
            d = sd["decision_rule_9"]
            print(f"  decision rule 9 ({d['statistic']}): {d['verdict']}")
            print(f"    pooled hazards: {d['pooled_hazard_verdict']}; all variants agree: {d['all_variants_agree']}")
    if "registered" in report:
        print("\nregistered decompose.py, 4-number problems: Delta log(vqs), share of v + M [95% CI], H2")
        for score, strata in report["registered"].items():
            for tag, r in strata.get("4_numbers", {}).items():
                print(f"  {score:8}{tag[:24]:24}{fmt(r['delta_log_vqs'], '+7.3f')}  {fmt(r['share_v_plus_M'], '+.2f')} "
                      f"{fci(r['share_v_plus_M_ci95'])}  {r['H2']}")
        print("  why they differ: " + report["registered_why_they_differ"])


def show_split(dec, t95=False):
    for score, s in dec.items():
        t = s["total"]
        print(f"    {score}: Delta log pass@1 {fmt(t['value'], '+.3f')} {fci(t['ci95'])}" +
              (f" t95 {fci(t.get('t95'))}" if t95 else ""))
        for k in TERMS:
            parts = []
            for e in EXTRAPOLATIONS:
                x = s["by_extrapolation"][e]["terms"][k]
                parts.append(f"{e}: {fmt(x['value'], '+.3f')} {fci(x['ci95'])} share {fmt(x['share'], '+.2f')} "
                             f"{fci(x['share_ci95'])}" + (f" t95 {fci(x.get('t95'))}" if t95 else ""))
            if k in ("format", "residual"):
                parts = parts[:1]  # the same under both extrapolations
            print(f"      {k:12}" + " | ".join(parts))


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the reference tag")
    ap.add_argument("--models", nargs="*", default=[], help="tags compared with the base")
    ap.add_argument("--seeds", nargs="*", default=[], help="training seeds of one configuration: seed mean and pooled")
    ap.add_argument("--attempts-dir", type=Path, default=data / "analysis" / "attempts",
                    help="analyze_attempts.py output (analysis/attempts_v2 for extractor v2)")
    ap.add_argument("--template-prior", type=Path, default=data / "analysis" / "template_prior.json",
                    help="greedy_k per problem for the target-blind list (skipped without the file or a problem)")
    ap.add_argument("--support-rank", type=int, default=4, help="compare base and model hazards up to this rank")
    ap.add_argument("--min-at-risk", type=int, default=200,
                    help="a rank enters the comparison only with this many base completions at risk")
    ap.add_argument("--margin", type=float, default=0.2, help="decision rule 9: equivalence margin (relative)")
    ap.add_argument("--margin-rank", type=int, default=4, help="decision rule 9: first hit within this many candidates")
    ap.add_argument("--table-ranks", type=int, default=16, help="ranks listed in the first-hit curves")
    ap.add_argument("--recall", type=float, nargs=2, metavar=("BASE", "MODEL"),
                    help="extractor recall of base and model traces: thin the higher one to the lower")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--evals", type=Path, default=data / "evals",
                    help="counts.json of the --seeds tags (their model, for the recipe check)")
    ap.add_argument("--allow-mixed-recipes", action="store_true",
                    help="average --seeds from runs that differ in G, beta, loss, cap, ... (not replicates)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--intersect", action="store_true", help="restrict every tag to the problems they all have")
    ap.add_argument("--no-registered", dest="registered", action="store_false",
                    help="skip the registered decompose.py table")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.recall and not all(0 < r <= 1 for r in args.recall):
        ap.error("--recall values must be in (0, 1]")
    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
