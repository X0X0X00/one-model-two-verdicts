#!/usr/bin/env python
"""What was within the base's reach: problems solved only by the model or only by the base at matched n, per-problem
exact tests, zero-count bounds, and the resample sets of gained and lost problems (SETS).

python scripts/reach_report.py --pair t0.6 base+base-s1+base-s2+base-s3 \
    main-400+main-seed1-400+main-seed2-400+main-seed3-400 --reach-base base+base-s1 --out reach.json
python scripts/reach_report.py --pair t0.6 BASE MODEL --pair t1.0 BASE_T1 MODEL_T1 --union both t0.6 t1.0 --sets \
    --out reach.json

A tag spec "a+b+c" pools eval seeds of one model (grpo_passk/evalset.py). For each --pair LABEL BASE MODEL, per
stratum (all, 3 and 4 numbers):
- model-only (base 0 of n, model at least once), base-only, both and neither; matched means the same n on both sides
  (with different n the side with more samples finds more problems, so the counts are flagged unmatched);
- the split-half noise floor: when a side pools an even number of eval seeds, its first half of the seeds against its
  second half (problems solved only in one half, at n / 2), the model's halves against the base's halves at n / 2,
  and the expectation of the one-half-only count if each problem's n samples were split at random into two halves
  (inference.split_half_expected: from one pooled sample, no second sample needed);
- per-problem conditional exact tests (Fisher, hypergeometric tails with lgamma) in both directions, model rate higher
  and base rate higher, with Benjamini-Hochberg at --fdr over the problems of the stratum (500 for 4 numbers);
- zero counts: a side with 0 of n has a rate below 3 / n (rule of three; the exact one-sided 95% bound
  1 - 0.05 ** (1 / n) is given too); for each model-only problem the exact one-sided 95% lower bound of the rate ratio
  model / base, conditional on the total count (inference.rate_ratio_lower); likewise base / model for base-only;
- the not-new-reach rule: 'not new reach' may be written only if model-only <= certified losses, where a certified
  loss is a base-only problem whose base-higher test survives Benjamini-Hochberg (checked at every pair; the paper
  needs it at both temperatures).
--union LABEL PAIR_A PAIR_B reports the model of PAIR_A against the union of both pairs' bases (solved in either base
sample): reach at T 0.6, T 1.0 or both. Set counts only; the base side has more samples, so it is never matched.

--sets (default E7 X4-reason X4-direct) adds the resample sets. Each index file under --analysis is rebuilt from the
n = 256 tags it was made from (the rule is recorded in SETS below) and the report says whether the rebuild matches
the file; then the n = 2048 resamples of the base and of each model on that set are compared as above, on the whole
set and on each model's own part of it (the problems that model gained, or lost, at n = 256), with pass@k on the set.
--reach-base SPEC adds a second base sample for the gained sets (E7): within reach = solved by the resampled base
or by SPEC. Each count is labeled by its sample's temperature and n, because reach is defined at T 0.6, at T 1.0
or their union: with the resampled base at T 0.6 (n 2048), SPEC should be the base at T 1.0 pooled to n 2048
(base-t1+base-t1-s1+...); then the three counts are reach at T 0.6, at T 1.0 and in their union. When both samples
have the same temperature the union is a larger sample at one temperature, not the union of the two temperatures, and
the report says so (c6_union False).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import evalset, inference, passk

SETS = {
    "E7": {"file": "gained.json", "rule": "gained", "score": "strict", "ref": "base",
           "models": ["main-50", "main-100", "main-200", "main-400"],
           "built_by": "scripts/passk_report.py --base base --models main-50 main-100 main-200 main-400 --gained-out: "
                       "problems with base c = 0 of 256 and c > 0 of 256 in at least one of the models",
           "base": "base-gained", "resampled": {"main-gained-400": "main-400"}},
    "X4-reason": {"file": "lost_reason_20261120.json", "rule": "lost", "score": "strict", "ref": "base",
                  "models": ["main-400", "main-s1-400", "g16-s1-400"],
                  "built_by": "selected without a script (the rule is rebuilt here): problems with base c > 0 of 256 "
                              "and c = 0 of 256 in at least one of the models",
                  "base": "base-lost",
                  "resampled": {"main-lost-400": "main-400", "main-s1-lost-400": "main-s1-400",
                                "g16-s1-lost-400": "g16-s1-400"}},
    "X4-direct": {"file": "lost_direct_20261120.json", "rule": "lost", "score": "strict", "ref": "direct-base",
                  "models": ["direct-400"],
                  "built_by": "selected without a script (the rule is rebuilt here): problems with direct-base c > 0 "
                              "of 256 and direct-400 c = 0 of 256",
                  "base": "direct-base-lost", "resampled": {"direct-lost-400": "direct-400"}},
}
SHOW_KS = (1, 16, 256)


def set_counts(base_c, model_c):
    b, m = np.asarray(base_c) > 0, np.asarray(model_c) > 0
    return {"model_only": int((m & ~b).sum()), "base_only": int((b & ~m).sum()), "both": int((b & m).sum()),
            "neither": int((~b & ~m).sum()), "solved_base": int(b.sum()), "solved_model": int(m.sum())}


def exact_block(cb, nb, cm, nm, fdr, alpha):
    """Exact tests both ways with BH, zero-count bounds and rate-ratio lower bounds for one stratum."""
    cb, cm = np.asarray(cb, int), np.asarray(cm, int)
    p_model, p_base = inference.exact_two_counts(cm, nm, cb, nb)
    rej_m, adj_m = inference.benjamini_hochberg(p_model, fdr)
    rej_b, adj_b = inference.benjamini_hochberg(p_base, fdr)
    model_only, base_only = (cm > 0) & (cb == 0), (cb > 0) & (cm == 0)
    rr_model = np.array([inference.rate_ratio_lower(a, nm, b, nb, alpha) if mo else np.nan
                         for a, b, mo in zip(cm, cb, model_only)])
    rr_base = np.array([inference.rate_ratio_lower(b, nb, a, nm, alpha) if bo else np.nan
                        for a, b, bo in zip(cm, cb, base_only)])
    rule3_b, exact_b = inference.zero_bound(nb, alpha)
    rule3_m, exact_m = inference.zero_bound(nm, alpha)
    out = {"fdr": fdr, "problems": int(len(cb)),
           "model_higher": {"raw_p_below_0.05": int((p_model < 0.05).sum()), "bh": int(rej_m.sum()),
                            "bh_model_only": int((rej_m & model_only).sum())},
           "base_higher": {"raw_p_below_0.05": int((p_base < 0.05).sum()), "bh": int(rej_b.sum()),
                           "bh_base_only": int((rej_b & base_only).sum())},
           "zero_bounds": {"base_zero": int((cb == 0).sum()), "base_rate_below": rule3_b, "base_exact_95": exact_b,
                           "model_zero": int((cm == 0).sum()), "model_rate_below": rule3_m, "model_exact_95": exact_m},
           "rate_ratio_lower_95": {
               "model_only": _rr_summary(rr_model[model_only]), "base_only": _rr_summary(rr_base[base_only])}}
    rows = {"p_model_higher": p_model, "p_base_higher": p_base, "bh_model_higher": rej_m, "bh_base_higher": rej_b,
            "rr_lower_model_only": rr_model, "rr_lower_base_only": rr_base}
    return out, rows


def _rr_summary(rr):
    rr = np.asarray(rr, float)
    if not rr.size:
        return {"problems": 0, "above_1": 0, "median": None, "min": None, "max": None}
    return {"problems": int(rr.size), "above_1": int((rr > 1).sum()), "median": float(np.median(rr)),
            "min": float(rr.min()), "max": float(rr.max())}


def halves(spec):
    """(first half, second half) of a pooled spec with an even number of tags, else None."""
    tags = spec.split("+")
    if len(tags) < 2 or len(tags) % 2:
        return None
    h = len(tags) // 2
    return "+".join(tags[:h]), "+".join(tags[h:])


def noise_floor(evals, base, model, score, masks):
    """Split-half noise floor: observed (seed halves) and expected (random split of the pooled samples)."""
    out = {"expected_one_half_only": {
        side["tag"]: {name: inference.split_half_expected(side["counts"][m], side["n"]) if side["n"] % 2 == 0
                      else None for name, m in masks.items()} for side in (base, model)}}
    hb, hm = halves(base["tag"]), halves(model["tag"])
    loaded = {}
    for label, h in (("base", hb), ("model", hm)):
        if h:
            a, b = evalset.align([base] + [evalset.load(evals, t, score) for t in h])[1:]
            loaded[label] = (a, b)
            out[f"{label}_halves"] = {"first": h[0], "second": h[1], "n": a["n"],
                                      "strata": {name: {"only_first": set_counts(b["counts"][m], a["counts"][m])
                                                        ["model_only"],
                                                        "only_second": set_counts(a["counts"][m], b["counts"][m])
                                                        ["model_only"]} for name, m in masks.items()}}
    if len(loaded) == 2 and loaded["base"][0]["n"] == loaded["model"][0]["n"]:
        (ba, bb), (ma, mb) = loaded["base"], loaded["model"]
        out["model_vs_base_halves"] = {"n": ba["n"], "strata": {
            name: {"first": set_counts(ba["counts"][m], ma["counts"][m]),
                   "second": set_counts(bb["counts"][m], mb["counts"][m])} for name, m in masks.items()}}
    return out


def pair_block(evals, label, base_spec, model_spec, score, fdr, alpha):
    base, model = evalset.align([evalset.load(evals, base_spec, score), evalset.load(evals, model_spec, score)])
    masks = evalset.strata(base["n_nums"])
    out = {"label": label, "base": base_spec, "model": model_spec, "n_base": base["n"], "n_model": model["n"],
           "matched": base["n"] == model["n"], "sampling": {"base": base["sampling"], "model": model["sampling"]},
           "strata": {}}
    rows_all = None
    for name, m in masks.items():
        ex, rows = exact_block(base["counts"][m], base["n"], model["counts"][m], model["n"], fdr, alpha)
        counts = set_counts(base["counts"][m], model["counts"][m])
        certified = ex["base_higher"]["bh_base_only"]
        out["strata"][name] = {"problems": int(m.sum()), "counts": counts, "exact": ex,
                               "c6": {"model_only": counts["model_only"], "certified_losses": certified,
                                      "not_new_reach_allowed": bool(out["matched"]
                                                                    and counts["model_only"] <= certified)}}
        if name == "all":
            rows_all = rows
    out["noise_floor"] = noise_floor(evals, base, model, score, masks)
    out["problems"] = [{"index": int(i), "n_nums": int(k), "c_base": int(b), "c_model": int(c),
                        "p_model_higher": float(pm), "p_base_higher": float(pb)}
                       for i, k, b, c, pm, pb in zip(base["index"], base["n_nums"], base["counts"], model["counts"],
                                                      rows_all["p_model_higher"], rows_all["p_base_higher"])]
    return out, base, model


def union_block(label, pa, pb, loaded):
    (base_a, model_a), (base_b, _) = loaded[pa], loaded[pb]
    base_a, model_a, base_b = evalset.align([base_a, model_a, base_b])
    masks = evalset.strata(base_a["n_nums"])
    reach = (base_a["counts"] > 0) | (base_b["counts"] > 0)
    return {"label": label, "pairs": [pa, pb], "model": model_a["tag"], "bases": [base_a["tag"], base_b["tag"]],
            "n_model": model_a["n"], "n_bases": [base_a["n"], base_b["n"]], "matched": False,
            "strata": {name: set_counts(reach[m].astype(int), model_a["counts"][m]) for name, m in masks.items()}}


def rebuild(evals, spec):
    """The index list a set's rule gives on the n = 256 tags, in eval order, and each model's own part of it."""
    ref = evalset.load(evals, spec["ref"], spec["score"])
    own, union = {}, np.zeros(len(ref["counts"]), bool)
    for t in spec["models"]:
        _, m = evalset.align([ref, evalset.load(evals, t, spec["score"])])
        lost, gained = passk.solved_sets(ref["counts"], m["counts"], ref["n"], m["n"])
        mask = gained if spec["rule"] == "gained" else lost
        own[t] = [int(i) for i in ref["index"][mask]]
        union |= mask
    return [int(i) for i in ref["index"][union]], own, ref


def curve_on(s, ks):
    return {k: float(passk.curve(s["counts"], s["n"], [k])[0]) for k in ks if k <= s["n"]}


def resample_set(evals, name, spec, analysis, fdr, alpha, reach_base=None):
    path = analysis / spec["file"]
    listed = json.loads(path.read_text())
    rebuilt, own, ref = rebuild(evals, spec)
    out = {"set": name, "index_file": str(path), "problems": len(listed), "rule": spec["rule"],
           "score_of_rule": spec["score"], "built_by": spec["built_by"], "rebuilt_from": [spec["ref"]] + spec["models"],
           "reproduced": sorted(listed) == sorted(rebuilt),
           "only_in_file": sorted(set(listed) - set(rebuilt)), "only_in_rebuild": sorted(set(rebuilt) - set(listed)),
           "own_part": {t: len(v) for t, v in own.items()}}
    base = evalset.load(evals, spec["base"], "strict")
    if sorted(base["index"].tolist()) != sorted(listed):
        raise SystemExit(f"{spec['base']} was not sampled on the problems of {path}")
    out["base"] = {"tag": spec["base"], "n": base["n"], "sampling": base["sampling"]}
    out["scores"] = {}
    for score in ("strict", "lenient"):
        b = evalset.load(evals, spec["base"], score)
        ks = sorted({*SHOW_KS, b["n"] // 2, b["n"]})
        blk = {"base": {"solved": int((b["counts"] > 0).sum()), "pass_at_k": curve_on(b, ks),
                        "mean_tokens": float(b["mean_tokens"].mean()),
                        "truncated": float(b["truncated"].sum() / (b["n"] * len(b["counts"])))}, "models": {}}
        if reach_base and spec["rule"] == "gained":
            extra = evalset.restrict(evalset.load(evals, reach_base, score), b["index"])
            t_b, t_x = (x["sampling"].get("temperature") for x in (b, extra))
            blk["reach"] = {"resampled_base": int((b["counts"] > 0).sum()), "extra_base": reach_base,
                            "extra_base_n": extra["n"], "extra_base_solved": int((extra["counts"] > 0).sum()),
                            "union": int(((b["counts"] > 0) | (extra["counts"] > 0)).sum()),
                            "neither": int(((b["counts"] == 0) & (extra["counts"] == 0)).sum()),
                            "resampled_base_setting": {"temperature": t_b, "n": b["n"]},
                            "extra_base_setting": {"temperature": t_x, "n": extra["n"]},
                            "c6_union": t_b != t_x}
        for tag, source in spec["resampled"].items():
            m = evalset.align([b, evalset.load(evals, tag, score)])[1]
            parts = {"set": np.ones(len(b["counts"]), bool)}
            if source in own:
                parts["own"] = np.isin(b["index"], own[source])
            row = {"source": source, "n": m["n"], "matched": m["n"] == b["n"],
                   "solved": int((m["counts"] > 0).sum()), "pass_at_k": curve_on(m, ks),
                   "mean_tokens": float(m["mean_tokens"].mean()),
                   "truncated": float(m["truncated"].sum() / (m["n"] * len(m["counts"]))), "parts": {}}
            for part, mask in parts.items():
                ex, rows = exact_block(b["counts"][mask], b["n"], m["counts"][mask], m["n"], fdr, alpha)
                row["parts"][part] = {"problems": int(mask.sum()), "counts": set_counts(b["counts"][mask],
                                                                                         m["counts"][mask]),
                                      "exact": ex}
            row["per_problem"] = [{"index": int(i), "n_nums": int(k), "c_base": int(cb), "c_model": int(cm)}
                                  for i, k, cb, cm in zip(b["index"], b["n_nums"], b["counts"], m["counts"])]
            blk["models"][tag] = row
        out["scores"][score] = blk
    return out


def build(args):
    report = {"fdr": args.fdr, "alpha": args.alpha, "score": args.score, "pairs": {}, "unions": {}, "sets": {}}
    loaded = {}
    for label, base_spec, model_spec in args.pair or []:
        if label in report["pairs"]:
            raise SystemExit(f"--pair label {label} given twice")
        report["pairs"][label], b, m = pair_block(args.evals, label, base_spec, model_spec, args.score, args.fdr,
                                                  args.alpha)
        loaded[label] = (b, m)
    for label, pa, pb in args.union or []:
        if pa not in loaded or pb not in loaded:
            raise SystemExit(f"--union {label}: pairs {pa} and {pb} must be given with --pair")
        report["unions"][label] = union_block(label, pa, pb, loaded)
    for name in args.sets:
        report["sets"][name] = resample_set(args.evals, name, SETS[name], args.analysis, args.fdr, args.alpha,
                                            args.reach_base)
    return report


def show(report, stratum):
    for label, p in report["pairs"].items():
        r = p["strata"].get(stratum) or p["strata"]["all"]
        c, ex, nf = r["counts"], r["exact"], p["noise_floor"]
        print(f"pair {label}: {p['model']} (n {p['n_model']}) vs {p['base']} (n {p['n_base']}), "
              f"{'matched' if p['matched'] else 'UNMATCHED n'}, {stratum} ({r['problems']} problems), "
              f"score {report['score']}")
        print(f"  model-only {c['model_only']}, base-only {c['base_only']}, both {c['both']}, neither {c['neither']}"
              f"; solved: model {c['solved_model']}, base {c['solved_base']}")
        print(f"  exact tests, BH at {ex['fdr']}: model higher {ex['model_higher']['bh']} "
              f"({ex['model_higher']['bh_model_only']} model-only), base higher {ex['base_higher']['bh']} "
              f"({ex['base_higher']['bh_base_only']} base-only); unadjusted p < 0.05: "
              f"{ex['model_higher']['raw_p_below_0.05']} / {ex['base_higher']['raw_p_below_0.05']}")
        z, rr = ex["zero_bounds"], ex["rate_ratio_lower_95"]
        print(f"  zero counts: base 0 of {p['n_base']} on {z['base_zero']} problems (rate < {z['base_rate_below']:.2g})"
              f", model 0 of {p['n_model']} on {z['model_zero']} (rate < {z['model_rate_below']:.2g}); rate-ratio "
              f"lower bound > 1: {rr['model_only']['above_1']} of {rr['model_only']['problems']} model-only, "
              f"{rr['base_only']['above_1']} of {rr['base_only']['problems']} base-only")
        print(f"  not-new-reach rule: model-only {r['c6']['model_only']} vs certified losses "
              f"{r['c6']['certified_losses']} -> 'not new reach' "
              f"{'allowed' if r['c6']['not_new_reach_allowed'] else 'not allowed'}")
        exp = nf["expected_one_half_only"]
        print("  noise floor at n/2: expected one-half-only " + ", ".join(
            f"{t} {v.get(stratum, v.get('all')):.1f}" for t, v in exp.items() if v.get(stratum) is not None))
        for side in ("base_halves", "model_halves"):
            if side in nf:
                h = nf[side]["strata"].get(stratum) or nf[side]["strata"]["all"]
                print(f"    {side}: {nf[side]['first']} vs {nf[side]['second']} (n {nf[side]['n']}): only first "
                      f"{h['only_first']}, only second {h['only_second']}")
        if "model_vs_base_halves" in nf:
            h = nf["model_vs_base_halves"]["strata"].get(stratum) or nf["model_vs_base_halves"]["strata"]["all"]
            print(f"    model halves vs base halves (n {nf['model_vs_base_halves']['n']}): model-only "
                  f"{h['first']['model_only']} / {h['second']['model_only']}, base-only {h['first']['base_only']} / "
                  f"{h['second']['base_only']}")
    for label, u in report["unions"].items():
        r = u["strata"].get(stratum) or u["strata"]["all"]
        print(f"union {label}: {u['model']} vs {' | '.join(u['bases'])}: model-only {r['model_only']}, "
              f"base-union-only {r['base_only']}, both {r['both']}, neither {r['neither']}")
    for name, s in report["sets"].items():
        print(f"set {name}: {s['problems']} problems from {Path(s['index_file']).name}; rule '{s['rule']}' "
              f"rebuilt from {', '.join(s['rebuilt_from'])}: {'reproduced' if s['reproduced'] else 'NOT reproduced'}")
        for score, blk in s["scores"].items():
            b = blk["base"]
            print(f"  {score}: {s['base']['tag']} solves {b['solved']} (pass@k "
                  + " ".join(f"@{k} {v:.3f}" for k, v in b["pass_at_k"].items()) + ")"
                  + (f"; {_reach(blk['reach'], s['base']['tag'])}" if "reach" in blk else ""))
            for tag, row in blk["models"].items():
                for part, x in row["parts"].items():
                    c, ex = x["counts"], x["exact"]
                    print(f"    {tag} [{part}, {x['problems']}]: solves {c['solved_model']}, model-only "
                          f"{c['model_only']}, base-only {c['base_only']}, both {c['both']}, neither {c['neither']};"
                          f" BH model higher {ex['model_higher']['bh']}, base higher {ex['base_higher']['bh']};"
                          f" model 0 of {row['n']} on {ex['zero_bounds']['model_zero']}")


def _reach(r, tag):
    """The reach counts, each labeled with its sample's temperature and n."""
    a, x = r["resampled_base_setting"], r["extra_base_setting"]
    text = (f"reach: {tag} at T {a['temperature']} (n {a['n']}) {r['resampled_base']}, {r['extra_base']} at "
            f"T {x['temperature']} (n {x['n']}) {r['extra_base_solved']}, ")
    if r["c6_union"]:
        return text + f"union of the two temperatures {r['union']}"
    return text + (f"either {r['union']} (both at T {a['temperature']}: a larger sample at one temperature, not the "
                   f"union of T 0.6 and T 1.0; give the T 1.0 base as --reach-base)")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=3, action="append", metavar=("LABEL", "BASE", "MODEL"),
                    help="a comparison at matched n (tag specs; a+b pools eval seeds)")
    ap.add_argument("--union", nargs=3, action="append", metavar=("LABEL", "PAIR_A", "PAIR_B"),
                    help="model of PAIR_A against the union of the two pairs' bases")
    ap.add_argument("--sets", nargs="*", choices=sorted(SETS), default=sorted(SETS),
                    help="resample sets to report (default all; none: --sets with no value)")
    ap.add_argument("--reach-base",
                    help="second base sample for the reach of the gained sets (tag spec on the full eval set)")
    ap.add_argument("--score", choices=sorted(evalset.FIELDS), default="strict", help="score of the --pair counts")
    ap.add_argument("--fdr", type=float, default=0.05, help="Benjamini-Hochberg level of the per-problem tests")
    ap.add_argument("--alpha", type=float, default=0.05, help="one-sided level of the zero-count and ratio bounds")
    ap.add_argument("--show", default="4_numbers", help="stratum printed on stdout (the JSON has all)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--analysis", type=Path, default=data / "analysis", help="directory of the sets' index files")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if not (args.pair or args.sets):
        ap.error("nothing to report: give --pair or --sets")
    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist()) + "\n")
    show(report, args.show)
    return report


if __name__ == "__main__":
    main()
