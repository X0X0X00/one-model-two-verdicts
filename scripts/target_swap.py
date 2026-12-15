#!/usr/bin/env python
"""Target sensitivity: does a model's answer (or first candidate) change when only the target changes?

python scripts/target_swap.py --base direct-base:direct-base-swap --models direct-400:direct-swap-400 \\
    direct-s1-400:direct-s1-swap-400 --out OUT/target_swap_direct.json
python scripts/target_swap.py --base base:base-swap --models main-400:main-swap-400 main-s1-400:main-s1-swap-400 \\
    --out OUT/target_swap_reason.json

Each pair is ORIGINAL:TWIN, two eval tags of one model: ORIGINAL sampled on the fixed eval split, TWIN on the
target-swap twins (sample_eval.py --eval-file splits/countdown_eval_swap.jsonl; make_target_swap.py): the same numbers
in the same order with another target. ORIGINAL may list several tags, comma-separated (one checkpoint sampled with
several seeds); their samples are pooled. Per problem and per extractor, every sample gives one answer or none:
- final: the canonical form (attempts.canonical) of the final answer when it is valid, i.e. a well-formed expression
  over exactly the numbers (div_by_zero, wrong_value or correct; whether it is valid does not depend on the target);
- v1: the canonical form of the first full candidate expression in the completion (attempts.extract_attempts);
- v2: the same under extractor v2, which also folds a chain of partial steps using every number once into one
  candidate (attempts.extract_attempts(..., extractor="v2"); scripts/analyze_attempts.py --extractor v2);
- eq_line: the first line that contains "=", whitespace-normalized (no extractor; a line that restates the target,
  "target = 48", depends on the target too, so the share of these lines holding the target is reported).
Default: final for direct-prompt tags, all four otherwise (--extractors). With p and q the answer distributions on a
problem and on its twin, the cross collision C = sum p q is estimated from all pairs of one original and one twin
answer, and the within collision W = (sum p^2 + sum q^2) / 2 from the pairs of distinct samples of each side (both
unbiased). Target sensitivity S = 1 - mean C / mean W over the problem pairs (each needs at least 2 answers on both
sides). A sampler blind to the target has p = q, so S = 0 in expectation; one whose answers on the twin never match
those on the original has S = 1. The per-pair mean of 1 - C / W (pairs with W > 0) is given beside it.
Also per model: pass@1 on the twins against the originals (the twins are meant to be as hard as their originals;
paired difference), and the share of pairs whose modal answers are the same. Each model's S is compared with the base
pair's on the same resampled problems (paired 95% CI from a problem bootstrap stratified by number count and by
membership of the headline set). The headline set leaves out the twins that countdown_eval_swap.meta.json lists as
left out (hit count outside [0.5, 2] times the original's); "all_twins" keeps them. Problems without a twin are not
sampled on the twin side. 4_numbers (the primary stratum, decision rule 1) is printed first; "all" and "all_twins"
mix the number counts, so every mean and ratio in them gives each count the share of --all-weights (default
245 : 255; a problem weighs share / problems of its count among those that enter the mean); counts stay counts.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from grpo_passk import passk
from grpo_passk.attempts import canonical, extract_attempts
from grpo_passk.countdown import (CORRECT, DIV_BY_ZERO, EVAL_SPLIT, WRONG_VALUE, final_expression, fixed_split_only,
                                  load_eval, parse_expression)

SWAP_SPLIT = EVAL_SPLIT.with_name("countdown_eval_swap.jsonl")
VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)
EXTRACTORS = ("final", "v1", "v2", "eq_line")


def first_eq_line(text):
    for line in text.splitlines():
        if "=" in line:
            return " ".join(line.split())
    return None


def answers(completion, outcome, nums, target, extractors):
    """{extractor: the sample's answer or None}."""
    out = {}
    if "final" in extractors:
        out["final"] = canonical(parse_expression(final_expression(completion))) if outcome in VALID else None
    for e in ("v1", "v2"):
        if e in extractors:
            found = extract_attempts(completion, nums, target, extractor=e)
            out[e] = found[0]["key"] if found else None
    if "eq_line" in extractors:
        out["eq_line"] = first_eq_line(completion)
    return out


def _problem(job):
    """(index, {extractor: Counter of answers}, {extractor: samples whose answer holds the target}, correct, n)."""
    row, nums, target, extractors = job
    counts = {e: Counter() for e in extractors}
    mention = {e: 0 for e in extractors}
    pattern = re.compile(rf"(?<![\d.]){target}(?![\d.])")
    for text, outcome in zip(row["completions"], row["outcomes"], strict=True):
        for e, a in answers(text, outcome, nums, target, extractors).items():
            if a is not None:
                counts[e][a] += 1
                mention[e] += bool(pattern.search(a)) if e == "eq_line" else 0
    return row["index"], counts, mention, sum(o == CORRECT for o in row["outcomes"]), len(row["outcomes"])


def read_side(evals, tags, problems, extractors, workers):
    """Pooled per-problem answer counts of tags (on the problems given, {index: (nums, target)})."""
    out = {}
    for tag in tags:
        with gzip.open(evals / tag / "samples.jsonl.gz", "rt") as f:
            jobs = ((row, *problems[row["index"]], extractors) for row in map(json.loads, f)
                    if row["index"] in problems)
            if workers > 1:
                with Pool(workers) as pool:
                    results = list(pool.imap(_problem, jobs, chunksize=8))
            else:
                results = list(map(_problem, jobs))
        for index, counts, mention, correct, n in results:
            cur = out.setdefault(index, {"counts": {e: Counter() for e in extractors},
                                         "mention": dict.fromkeys(extractors, 0), "correct": 0, "n": 0})
            for e in extractors:
                cur["counts"][e].update(counts[e])
                cur["mention"][e] += mention[e]
            cur["correct"] += correct
            cur["n"] += n
    if missing := set(problems) - set(out):
        raise SystemExit(f"{','.join(tags)}: {len(missing)} problems are missing from the samples")
    return out


def collisions(p, q):
    """(cross, within) collision estimates of two answer Counters, or None when a side has fewer than 2 answers."""
    na, nb = sum(p.values()), sum(q.values())
    if na < 2 or nb < 2:
        return None
    cross = sum(c * q[a] for a, c in p.items()) / (na * nb)
    within = (sum(c * (c - 1) for c in p.values()) / (na * (na - 1))
              + sum(c * (c - 1) for c in q.values()) / (nb * (nb - 1))) / 2
    return cross, within


def modal(counter):
    return max(counter.items(), key=lambda kv: kv[1])[0] if counter else None


def read_meta(path):
    if not path.exists():
        raise SystemExit(f"no {path}: that tag has not been sampled yet")
    return json.loads(path.read_text())


def settings(meta):
    s = meta.get("sampling") or {}
    return {"prompt_style": (meta.get("prompt") or {}).get("style"), "temperature": s.get("temperature"),
            "top_p": s.get("top_p"), "max_tokens": s.get("max_tokens")}


def load_pair(args, spec, swap_sha):
    orig, _, twin = spec.partition(":")
    if not orig or not twin:
        raise SystemExit(f"a pair is ORIGINAL[,ORIGINAL...]:TWIN, got {spec!r}")
    tags = orig.split(",")
    metas = {t: read_meta(args.evals / t / "counts.json") for t in tags + [twin]}
    for t in tags:
        fixed_split_only(metas[t], t)
    recorded = (metas[twin].get("eval_split") or {}).get("sha256")
    if recorded != swap_sha:
        raise SystemExit(f"{twin} was not sampled on {args.swap_file.name} (sha256 {recorded}, expected {swap_sha})")
    styles = {t: settings(m) for t, m in metas.items()}
    if len({json.dumps(s, sort_keys=True) for s in styles.values()}) > 1:
        print(f"warning: {spec} mixes sampling settings: {styles}")
    return {"spec": spec, "orig": tags, "twin": twin, "settings": styles[twin],
            "n": {"orig": sum(metas[t]["n"] for t in tags), "twin": metas[twin]["n"]}}


def measure(pair, args, twins, originals, extractors):
    """Per-problem arrays over the twin problems (in twins order)."""
    a = read_side(args.evals, pair["orig"], originals, extractors, args.workers)
    b = read_side(args.evals, [pair["twin"]], {i: (t["nums"], t["target"]) for i, t in twins.items()},
                  extractors, args.workers)
    order = list(twins)
    out = {"pass1_orig": np.array([a[i]["correct"] / a[i]["n"] for i in order]),
           "pass1_twin": np.array([b[i]["correct"] / b[i]["n"] for i in order]), "by": {}}
    for e in extractors:
        cw = [collisions(a[i]["counts"][e], b[i]["counts"][e]) for i in order]
        ok = np.array([x is not None for x in cw])
        out["by"][e] = {
            "ok": ok, "cross": np.array([x[0] if x else 0.0 for x in cw]),
            "within": np.array([x[1] if x else 0.0 for x in cw]),
            "same_modal": np.array([modal(a[i]["counts"][e]) is not None
                                    and modal(a[i]["counts"][e]) == modal(b[i]["counts"][e]) for i in order]),
            # per side: samples with an answer, all samples, answers that hold the target
            "sides": {side: (np.array([sum(x[i]["counts"][e].values()) for i in order], dtype=float),
                             np.array([x[i]["n"] for i in order], dtype=float),
                             np.array([x[i]["mention"][e] for i in order], dtype=float))
                      for side, x in (("orig", a), ("twin", b))}}
    return out


def factor(keep, n_nums, shares):
    """Per-problem weights over the problems in keep (0 elsewhere): 1 when keep holds one number count (or shares is
    None), else each count's share divided by its problems in keep (decision rule 1), so that a weighted sum over keep
    divided by the weights' sum is the share-weighted mean."""
    v = keep.astype(float)
    groups = np.unique(n_nums[keep]).tolist()
    if shares is None or len(groups) < 2:
        return v
    total = sum(shares[g] for g in groups)
    for g in groups:
        m = keep & (n_nums == g)
        v[m] = shares[g] / total / m.sum()
    return v * keep.sum()


def side_summary(by, keep, extractor, n_nums=None, shares=None):
    """Share of samples with an answer (mean over problems) and, for eq_line, the share of answers holding the
    target, on each side, over the problems in keep."""
    v = factor(keep, n_nums, shares) if n_nums is not None else keep.astype(float)
    answered = {side: float((v[keep] * got[keep] / n[keep]).sum() / v[keep].sum())
                for side, (got, n, _) in by["sides"].items()}
    out = {"answered": answered}
    if extractor == "eq_line":
        out["holds_target"] = {side: float((v[keep] * held[keep]).sum() / max(1e-300, (v[keep] * got[keep]).sum()))
                               if got[keep].sum() else 0.0 for side, (got, _, held) in by["sides"].items()}
    return out


def resampled(values, keep, w):
    """Weighted sums of values over the problems in keep, per row of w ([rows, problems])."""
    return w[:, keep] @ values[keep]


def ci(value, boot):
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [0.025, 0.975]) if boot.size else (np.nan, np.nan)
    return {"value": None if value is None or not np.isfinite(value) else float(value),
            "ci95": [float(lo), float(hi)]}


def sensitivity(m, keep, w, n_nums=None, shares=None):
    """S, per-pair mean S, mean C and W, all with the first row of w the point estimate; "all" share-weighted."""
    k = keep & m["ok"]
    if n_nums is not None:
        w = w * factor(k, n_nums, shares)[None, :]
    cross, within = resampled(m["cross"], k, w), resampled(m["within"], k, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = 1 - cross / within
        pos = k & (m["within"] > 0)
        per = 1 - np.where(pos, m["cross"], 0) / np.where(pos, m["within"], 1)
        per_mean = resampled(per, pos, w) / w[:, pos].sum(axis=1)
        count = w[:, k].sum(axis=1)
    return {"S": s, "S_pair_mean": per_mean, "cross": cross / count, "within": within / count}


def build(args):
    meta = json.loads(args.swap_meta.read_text())
    swap_sha = hashlib.sha256(args.swap_file.read_bytes()).hexdigest()
    if swap_sha != meta["swap_split"]["sha256"]:
        raise SystemExit(f"{args.swap_file} does not match the sha256 in {args.swap_meta}")
    left_out = set(meta["headline"]["left_out"])
    eval_problems = {p["index"]: p for p in load_eval()}
    twins = {}
    for t in map(json.loads, args.swap_file.read_text().splitlines()):
        p = eval_problems.get(t["index"])
        if p is None or p["nums"] != t["nums"] or p["target"] != t["orig_target"] or t["target"] == p["target"]:
            raise SystemExit(f"twin {t['index']} does not match its eval problem")
        twins[t["index"]] = t
    originals = {i: (eval_problems[i]["nums"], eval_problems[i]["target"]) for i in twins}
    pairs = {spec: load_pair(args, spec, swap_sha) for spec in [args.base] + args.models}
    base_style = pairs[args.base]["settings"]["prompt_style"]
    extractors = args.extractors or (["final"] if base_style == "direct" else list(EXTRACTORS))

    order = list(twins)
    n_nums = np.array([len(twins[i]["nums"]) for i in order])
    headline = np.array([i not in left_out for i in order])
    masks = {"4_numbers": headline & (n_nums == 4), "3_numbers": headline & (n_nums == 3), "all": headline,
             "all_twins": np.ones(len(order), bool)}
    masks = {k: v for k, v in masks.items() if v.any()}
    idx = passk.bootstrap_indices(len(order), args.bootstrap, args.seed, groups=n_nums * 2 + headline)
    w = np.vstack([np.ones(len(order)), np.bincount((idx + len(order) * np.arange(len(idx))[:, None]).ravel(),
                                                    minlength=idx.size).reshape(idx.shape)])
    report = {"swap_file": str(args.swap_file), "swap_sha256": swap_sha, "headline_rule": meta["headline"]["rule"],
              "left_out": sorted(left_out & set(order)), "no_twin": meta.get("no_twin", []),
              "extractors": extractors, "bootstrap": args.bootstrap, "seed": args.seed, "base": args.base,
              "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "strata": {k: int(v.sum()) for k, v in masks.items()}, "models": {}}
    measured = {spec: measure(pair, args, twins, originals, extractors) for spec, pair in pairs.items()}
    stats = {}
    for spec, m in measured.items():
        out = {"orig": pairs[spec]["orig"], "twin": pairs[spec]["twin"], "n": pairs[spec]["n"],
               "settings": pairs[spec]["settings"], "strata": {}}
        for name, keep in masks.items():
            wv = w * factor(keep, n_nums, args.all_weights)[None, :]
            count = wv[:, keep].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                p_orig = resampled(m["pass1_orig"], keep, wv) / count
                p_twin = resampled(m["pass1_twin"], keep, wv) / count
            row = {"problems": int(keep.sum()), "pass_at_1": {"orig": float(p_orig[0]), "twin": float(p_twin[0]),
                                                              "twin_minus_orig": ci(p_twin[0] - p_orig[0],
                                                                                    p_twin[1:] - p_orig[1:])},
                   "extractors": {}}
            for e in extractors:
                s = sensitivity(m["by"][e], keep, w, n_nums, args.all_weights)
                stats[(spec, name, e)] = s
                by = m["by"][e]
                both = keep & by["ok"]
                vs = factor(both, n_nums, args.all_weights)
                row["extractors"][e] = {
                    "pairs": int((keep & by["ok"]).sum()), "S": ci(s["S"][0], s["S"][1:]),
                    "S_pair_mean": ci(s["S_pair_mean"][0], s["S_pair_mean"][1:]),
                    "cross": float(s["cross"][0]), "within": float(s["within"][0]),
                    "same_modal": float((vs[both] * by["same_modal"][both]).sum() / vs[both].sum())
                    if both.any() else None,
                } | side_summary(by, keep, e, n_nums, args.all_weights)
            out["strata"][name] = row
        report["models"][spec] = out
    for spec in args.models:
        for name in masks:
            for e in extractors:
                mine, base = stats[(spec, name, e)], stats[(args.base, name, e)]
                report["models"][spec]["strata"][name]["extractors"][e]["S_minus_base"] = ci(
                    mine["S"][0] - base["S"][0], mine["S"][1:] - base["S"][1:])
    return report


def _ci(x, fmt="{:+.3f}"):
    if x["value"] is None:
        return "-"
    return f"{fmt.format(x['value'])} [{fmt.format(x['ci95'][0])}, {fmt.format(x['ci95'][1])}]"


def show(report):
    print(f"target sensitivity S = 1 - cross / within collision (0 = blind to the target, 1 = answers never shared "
          f"with the twin); headline: {report['headline_rule']} ({report['strata'].get('4_numbers', 0)} four-number "
          f"twins; 'all' {report['strata'].get('all', 0)} twins weighs {report.get('all_weights', 'problems')}), "
          f"all_twins: every twin; base {report['base']}")
    for name, size in report["strata"].items():
        print(f"\n{name} ({size} problem pairs)")
        for spec, r in report["models"].items():
            row = r["strata"][name]
            p = row["pass_at_1"]
            print(f"  {spec}: pass@1 original {p['orig']:.3f}, twin {p['twin']:.3f}, "
                  f"twin - original {_ci(p['twin_minus_orig'])}")
            for e, x in row["extractors"].items():
                diff = f"  minus base {_ci(x['S_minus_base'])}" if "S_minus_base" in x else ""
                same = "-" if x["same_modal"] is None else f"{x['same_modal']:.2f}"
                held = (f"  holds target {x['holds_target']['orig']:.2f}/{x['holds_target']['twin']:.2f}"
                        if "holds_target" in x else "")
                print(f"    {e:8} {x['pairs']:>4} pairs  S {_ci(x['S'])}{diff}  per-pair {_ci(x['S_pair_mean'])}"
                      f"  C {x['cross']:.3f} W {x['within']:.3f}  same modal {same}{held}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="ORIGINAL[,ORIGINAL...]:TWIN of the base model")
    ap.add_argument("--models", nargs="*", default=[], help="ORIGINAL[,ORIGINAL...]:TWIN of each trained model")
    ap.add_argument("--extractors", nargs="+", choices=EXTRACTORS,
                    help="default: final for direct-prompt tags, all four otherwise")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--swap-file", type=Path, default=SWAP_SPLIT)
    ap.add_argument("--swap-meta", type=Path, help="default: the swap file's .meta.json")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="processes for reading the samples")
    ap.add_argument("--out", type=Path, help="JSON report")
    args = ap.parse_args(argv)
    args.swap_meta = args.swap_meta or args.swap_file.with_suffix(".meta.json")
    report = build(args)
    show(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
