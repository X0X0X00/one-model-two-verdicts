#!/usr/bin/env python
"""Direct-mode answers: is the trained one-shot answer better informed, or only more concentrated on a few shapes?

python scripts/template_null.py --tags direct-base direct-400 --out-dir OUT/template_null      # first, per tag
python scripts/direct_shapes.py --null-dir OUT/template_null --ref direct-base --tags direct-50 direct-400 \\
    --groups direct-400-x2=direct-400,direct-seed1-400 --out OUT/direct_shapes.json

Each tag (and each group of tags, e.g. one checkpoint sampled with several seeds, pooled) is described per number
count and for all problems ("all" gives the number counts the shares of --all-weights, default 245 : 255, decision
rule 1: every mean, share and lift, and the median as a weighted median; counts stay counts; 4_numbers, the primary
stratum, is printed first):
- the pooled lift of its valid final answers over two target-blind nulls: sum c / sum(r * valid), the correct answers
  over those expected if every valid answer hit at the null's rate r. "prior" is the larger of the guessing floor and
  template_prior.py's rate, "own" the larger of that and template_null.py's leave-one-out rate from the model's own
  answer shapes on the other problems (the file in --null-dir). These are passk_report.py's pooled_lift. A group sums
  c and r * valid over its tags, each tag against its own template_null file. A lift of 1 is what a sampler blind to
  the target gets; 95% CIs come from a problem bootstrap stratified by number count.
- the answers themselves. A valid final answer (div_by_zero, wrong_value or correct) is identified by its canonical
  form (grpo_passk/attempts.canonical: reordering and regrouping + - chains and * / chains gives the same answer).
  Per problem: the modal answer (ties go to the one sampled first), its share of all samples and of the valid ones,
  whether it is correct, the number of distinct valid answers in canonical form (distinct_valid: mean and median over
  the problems with a valid answer) and their effective number exp(entropy). Also the distinct final-answer strings
  (answer_strings: attempts.final_answer_strings, the final answer of every sample, valid or not, whitespace removed;
  mean and median over all problems, a problem without an answer counting 0): this is the "distinct final answers per
  problem" of decision rule 6 and of dynamics.py --answers. The two differ: a verify-then-answer reason model that
  writes one correct answer has 1 distinct valid answer while its malformed and wrong final strings still vary. Per
  tag also the
  effective number of shapes from the template_null summary (exp(entropy) of the rank templates of all valid answers,
  each problem weighted equally; for a group, the mean over its tags), the validity and the truncation rate.
- with --ref (a tag or group): the paired difference of each lift from the reference's on the same resamples; how
  often the reference's modal answer is correct against the model's (paired CI); on how many of the problems the
  model solves (c > 0) or answers correctly with its modal answer the reference's modal answer was already correct;
  how often the two modal answers are the same; and on the lost problems (solved by the reference, never by the
  model; same n only), whether the model repeats one wrong answer: its modal share and number of distinct answers.
--score lenient reads the lenient verifier's counts, outcomes and answers and the <tag>.lenient.json null files.
Writes --out (JSON) and prints the tables; a tag sampled on another problem file than the fixed eval split is refused.
"""
import argparse
import gzip
import json
import os
from collections import Counter
from math import exp, log
from pathlib import Path

import numpy as np

from grpo_passk import passk
from grpo_passk.attempts import canonical, final_answer_strings
from grpo_passk.countdown import CORRECT, DIV_BY_ZERO, WRONG_VALUE, final_expression, fixed_split_only, parse_expression

VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)  # a well-formed expression over exactly the problem's numbers
FIELDS = {"strict": ("c", "outcomes"), "lenient": ("c_lenient", "outcomes_lenient")}
NULLS = ("prior", "own")
REPEAT = 0.5  # a lost problem "repeats one wrong answer" when its modal answer is at least this share of the samples


def answer_key(text):
    """Canonical form of a valid final answer text (the verifier already parsed it)."""
    return canonical(parse_expression(text))


def read_samples(evals, tag, score, index, n):
    """Per problem (in the order of index): {key: [count, first spelling, correct]} of the valid final answers, and the
    set of final-answer strings of all samples (attempts.final_answer_strings)."""
    o_key, lenient = FIELDS[score][1], score == "lenient"
    rows, strings = {}, {}
    with gzip.open(evals / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if len(r["completions"]) != n:
                raise SystemExit(f"{tag}: problem {r['index']} has {len(r['completions'])} samples, counts.json n {n}")
            answers = {}
            for text, o in zip(r["completions"], r[o_key], strict=True):
                if o in VALID:
                    expr = final_expression(text, lenient=lenient)
                    row = answers.setdefault(answer_key(expr), [0, " ".join(expr.split()), o == CORRECT])
                    row[0] += 1
            rows[r["index"]] = answers
            strings[r["index"]] = {a for a in final_answer_strings(r["completions"], lenient) if a is not None}
    if set(rows) != set(index):
        raise SystemExit(f"{tag}: samples.jsonl.gz and counts.json hold different problems")
    return [rows[i] for i in index], [strings[i] for i in index]


def load_tag(evals, tag, score):
    meta = json.loads((evals / tag / "counts.json").read_text())
    fixed_split_only(meta, tag)  # the floor and the template nulls are read by eval index
    c_key, o_key = FIELDS[score]
    if any(c_key not in p or o_key not in p for p in meta["problems"]):
        raise SystemExit(f"{tag}: counts.json has no {c_key}/{o_key}; use --score strict")
    index = [p["index"] for p in meta["problems"]]
    n = meta["n"]
    answers, strings = read_samples(evals, tag, score, index, n)
    return {"tags": [tag], "n": n, "index": index, "model": meta.get("model"), "pooled": "pooled_from" in meta,
            "prompt_style": (meta.get("prompt") or {}).get("style"), "sampling": meta.get("sampling"),
            "n_nums": np.array([p["n_nums"] for p in meta["problems"]]),
            "c": np.array([p[c_key] for p in meta["problems"]], dtype=float),
            "valid": np.array([sum(p[o_key].get(o, 0) for o in VALID) for p in meta["problems"]], dtype=float),
            "truncated": np.array([p["truncated"] for p in meta["problems"]], dtype=float),
            "answers": answers, "strings": strings}


def read_rates(path, index, key="rate"):
    """Per-problem values of a JSON file with a problems list, in the order of index (None -> NaN)."""
    rows = {p["index"]: p.get(key) for p in json.loads(path.read_text())["problems"]}
    if not all(i in rows for i in index):
        raise SystemExit(f"{path} does not cover these problems")
    return np.array([np.nan if rows[i] is None else rows[i] for i in index], dtype=float)


def floor_rates(path, index):
    rows = {p["index"]: p["hits"] / p["total"] for p in json.loads(path.read_text())["problems"]}
    if not all(i in rows for i in index):
        raise SystemExit(f"{path} does not cover these problems")
    return np.array([rows[i] for i in index])


def add_nulls(entry, floor, prior, null_dir, score):
    """Expected hits under each null, sum over the entry's tags of r * valid, and the shape summaries."""
    tag = entry["tags"][0]
    path = null_dir / (f"{tag}.json" if score == "strict" else f"{tag}.{score}.json")
    if not path.exists():
        raise SystemExit(f"no own-shape null at {path}: run scripts/template_null.py --tags {tag} "
                         f"--out-dir {null_dir}" + (" --score lenient" if score == "lenient" else ""))
    null = json.loads(path.read_text())
    if null.get("score", "strict") != score:
        raise SystemExit(f"{path} was made with --score {null.get('score')}, not {score}")
    prior_rate = np.maximum(floor, prior)
    own_rate = np.fmax(prior_rate, read_rates(path, entry["index"]))
    entry["expected"] = {"prior": prior_rate * entry["valid"], "own": own_rate * entry["valid"]}
    entry["shapes"] = [null["summary"]]


def _setting(entry):
    return {k: v for k, v in (entry["sampling"] or {}).items() if k != "seed"}


def pool(name, members):
    """One entry from several eval seeds of one model, sampled on the same problems: counts, expected hits and answers
    summed. Refused, as grpo_passk/pooling.py and scripts/pool_counts.py refuse it: members that differ in model or in
    any sampling setting but the seed, a repeated seed, and a tag that pool_counts.py already pooled."""
    first = members[0]
    for m in members[1:]:
        if m["index"] != first["index"]:
            raise SystemExit(f"group {name}: {m['tags'][0]} and {first['tags'][0]} hold different problems")
        if m["prompt_style"] != first["prompt_style"]:
            raise SystemExit(f"group {name}: {m['tags'][0]} was sampled with another prompt style")
        if m["model"] != first["model"] or _setting(m) != _setting(first):
            raise SystemExit(f"group {name}: {m['tags'][0]} differs from {first['tags'][0]} in the model or a "
                             f"sampling setting other than the seed")
    if len(members) > 1 and (pooled := [m["tags"][0] for m in members if m["pooled"]]):
        raise SystemExit(f"group {name}: {', '.join(pooled)} is itself pooled (pool_counts.py); list its source tags")
    seeds = [str((m["sampling"] or {}).get("seed")) for m in members]
    if len(set(seeds)) < len(seeds):
        raise SystemExit(f"group {name}: repeated sampling seed in {seeds} (the same seed repeats the samples)")
    answers = []
    for rows in zip(*(m["answers"] for m in members)):
        merged = {}
        for row in rows:
            for key, (count, text, correct) in row.items():
                merged.setdefault(key, [0, text, correct])[0] += count
        answers.append(merged)
    return {"tags": [t for m in members for t in m["tags"]], "n": sum(m["n"] for m in members),
            "index": first["index"], "prompt_style": first["prompt_style"],
            "sampling": [m["sampling"] for m in members], "n_nums": first["n_nums"],
            "c": sum(m["c"] for m in members), "valid": sum(m["valid"] for m in members),
            "truncated": sum(m["truncated"] for m in members), "answers": answers,
            "strings": [set().union(*rows) for rows in zip(*(m["strings"] for m in members))],
            "expected": {null: sum(m["expected"][null] for m in members) for null in NULLS},
            "shapes": [s for m in members for s in m["shapes"]]}


def entropy_number(counts):
    total = sum(counts)
    return exp(-sum(c / total * log(c / total) for c in counts if c)) if total else 0.0


def per_problem(entry):
    """Modal answer, its shares, correctness, distinct and effective number of answers, distinct answer strings, per
    problem."""
    rows = []
    for i, answers, strings in zip(entry["index"], entry["answers"], entry["strings"]):
        if answers:
            key, (count, text, correct) = max(answers.items(), key=lambda kv: kv[1][0])  # first of the tied
            counts = [a[0] for a in answers.values()]
            rows.append({"index": i, "modal": text, "modal_share": count / entry["n"],
                         "modal_share_valid": count / sum(counts), "modal_correct": bool(correct),
                         "distinct": len(answers), "effective": entropy_number(counts), "key": key,
                         "answer_strings": len(strings)})
        else:
            rows.append({"index": i, "modal": None, "modal_share": 0.0, "modal_share_valid": None,
                         "modal_correct": False, "distinct": 0, "effective": 0.0, "key": None,
                         "answer_strings": len(strings)})
    return rows


def ratio_ci(num, den, sub, w=None):
    """sum(w num) / sum(w den) with a 95% percentile CI over the resamples sub, and the resampled ratios."""
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = passk.resample_means(num, sub, w) / passk.resample_means(den, sub, w)
    top, bottom = passk.wmean(num, w), passk.wmean(den, w)
    value = float(top / bottom) if bottom > 0 else None
    lo, hi = np.nanquantile(boot, [0.025, 0.975]) if np.isfinite(boot).any() else (np.nan, np.nan)
    return {"value": value, "ci95": [float(lo), float(hi)]}, boot


def mean_ci(values, sub, w=None):
    boot = passk.resample_means(values, sub, w)
    return {"value": float(passk.wmean(values, w)), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}


def wstats(values, mask, n_nums, shares):
    """(weighted mean, weighted median) of per-problem values over the problems in mask; (None, None) if none."""
    if not mask.any():
        return None, None
    v, w = np.asarray(values, dtype=float)[mask], passk.mask_weights(n_nums, mask, shares)
    return float(passk.wmean(v, w)), float(np.median(v)) if w is None else passk.weighted_median(v, w)


def boot_ci(value, boot):
    lo, hi = np.nanquantile(boot, [0.025, 0.975]) if np.isfinite(boot).any() else (np.nan, np.nan)
    return {"value": value, "ci95": [float(lo), float(hi)]}


def describe(entry, masks, idx, shares=passk.ALL_SHARES):
    rows = per_problem(entry)
    n_nums = entry["n_nums"]
    share = np.array([r["modal_share"] for r in rows])
    share_valid = np.array([np.nan if r["modal_share_valid"] is None else r["modal_share_valid"] for r in rows])
    right = np.array([r["modal_correct"] for r in rows], dtype=float)
    distinct = np.array([r["distinct"] for r in rows], dtype=float)
    strings = np.array([r["answer_strings"] for r in rows], dtype=float)
    effective = np.array([r["effective"] for r in rows])
    answered = distinct > 0
    out, boots = {}, {}
    for name, m in masks.items():
        sub = passk.subset(idx, m)
        w = passk.mask_weights(n_nums, m, shares)
        lifts = {}
        for null in NULLS:
            lifts[null], boots[(name, null)] = ratio_ci(entry["c"][m], entry["expected"][null][m], sub, w)
        a = m & answered
        dist_mean, dist_median = wstats(distinct, a, n_nums, shares)
        str_mean, str_median = wstats(strings, m, n_nums, shares)
        out[name] = {
            "problems": int(m.sum()), "pass_at_1": float(passk.wmean(entry["c"][m] / entry["n"], w)),
            "validity": float(passk.wmean(entry["valid"][m] / entry["n"], w)),
            "truncated": float(passk.wmean(entry["truncated"][m] / entry["n"], w)),
            "pooled_lift": lifts,
            "modal_share": float(passk.wmean(share[m], w)),
            "modal_share_valid": wstats(share_valid, a, n_nums, shares)[0],
            "modal_correct": mean_ci(right[m], sub, w),
            "distinct_valid": {"mean": dist_mean, "median": dist_median},
            "answer_strings": {"mean": str_mean, "median": str_median},
            "effective_answers": wstats(effective, a, n_nums, shares)[0],
            "problems_answered": int(a.sum()),
        }
        width = {"3_numbers": "3_numbers", "4_numbers": "4_numbers"}.get(name)
        shapes = [s[width] for s in entry["shapes"] if width in s] if width else []
        if shapes:
            out[name]["effective_shapes"] = float(np.mean([s["effective_templates"] for s in shapes]))
            out[name]["shapes"] = float(np.mean([s["templates"] for s in shapes]))
            top = shapes[0]["top"][0] if shapes[0]["top"] else None
            out[name]["top_shape"] = top and {"template": top["template"], "share": top["share"],
                                              "solves": top["solves"]}
    return {"tags": entry["tags"], "n": entry["n"], "prompt_style": entry["prompt_style"],
            "sampling": entry["sampling"], "strata": out}, rows, boots


def compare(entry, rows, boots, ref, ref_rows, ref_boots, masks, idx, shares=passk.ALL_SHARES):
    """Paired differences from the reference and the modal-answer and lost-problem comparisons."""
    out = {}
    right = np.array([r["modal_correct"] for r in rows], dtype=float)
    ref_right = np.array([r["modal_correct"] for r in ref_rows], dtype=float)
    same = np.array([r["key"] is not None and r["key"] == q["key"] for r, q in zip(rows, ref_rows)])
    share = np.array([r["modal_share"] for r in rows])
    distinct = np.array([r["distinct"] for r in rows], dtype=float)
    solved = entry["c"] > 0
    lost = (ref["c"] > 0) & (entry["c"] == 0) if entry["n"] == ref["n"] else None
    for name, m in masks.items():
        sub = passk.subset(idx, m)
        w = passk.mask_weights(entry["n_nums"], m, shares)
        d = {}
        for null in NULLS:
            mine = passk.wmean(entry["c"][m], w) / passk.wmean(entry["expected"][null][m], w)
            theirs = passk.wmean(ref["c"][m], w) / passk.wmean(ref["expected"][null][m], w)
            d[null] = boot_ci(float(mine - theirs), boots[(name, null)] - ref_boots[(name, null)])
        o = {"lift_change": d, "modal_correct_change": mean_ci(right[m] - ref_right[m], sub, w),
             "same_modal": float(passk.wmean(same[m], w)),
             "solved": int(solved[m].sum()), "solved_ref_modal_correct": int((solved & (ref_right > 0))[m].sum()),
             "modal_correct": int(right[m].sum()),
             "modal_correct_ref_modal_correct": int(((right > 0) & (ref_right > 0))[m].sum())}
        if lost is None:
            o["lost"] = None  # gained/lost needs the same n
        else:
            k = lost & m
            share_mean, share_median = wstats(share, k, entry["n_nums"], shares)
            o["lost"] = {"problems": int(k.sum()), "modal_share_mean": share_mean, "modal_share_median": share_median,
                         "repeats_one_answer": wstats(share >= REPEAT, k, entry["n_nums"], shares)[0],
                         "distinct_median": wstats(distinct, k, entry["n_nums"], shares)[1]}
        out[name] = o
    return {"ref": ref["name"], "strata": out}


def parse_groups(items, ap):
    groups = {}
    for item in items:
        name, _, tags = item.partition("=")
        if not name or not tags:
            ap.error(f"--groups takes name=tag1,tag2,...; got {item!r}")
        groups[name] = [t for t in tags.split(",") if t]
    return groups


def build(args, groups):
    names = list(dict.fromkeys(args.tags + [t for tags in groups.values() for t in tags]
                               + ([args.ref] if args.ref and args.ref not in groups else [])))
    tags = {t: load_tag(args.evals, t, args.score) for t in names}
    first = next(iter(tags.values()))
    for t, e in tags.items():
        if e["index"] != first["index"]:
            raise SystemExit(f"{t} was not sampled on the same problems as {first['tags'][0]}")
    floor, prior = floor_rates(args.floor, first["index"]), read_rates(args.template_prior, first["index"])
    for e in tags.values():
        add_nulls(e, floor, prior, args.null_dir, args.score)
    entries = {t: tags[t] for t in args.tags}
    entries |= {g: pool(g, [tags[t] for t in members]) for g, members in groups.items()}
    if args.ref and args.ref not in entries:
        entries = {args.ref: tags[args.ref]} | entries
    n_nums = first["n_nums"]
    masks = {name: m for name, m in {"4_numbers": n_nums == 4, "3_numbers": n_nums == 3,
                                     "all": np.ones(len(n_nums), bool)}.items() if m.any()}
    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    idx = passk.bootstrap_indices(len(n_nums), args.bootstrap, args.seed, groups=n_nums)
    report = {"score": args.score, "ref": args.ref, "bootstrap": args.bootstrap, "seed": args.seed,
              "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "null_dir": str(args.null_dir), "groups": groups, "repeat_share": REPEAT,
              "strata": {name: int(m.sum()) for name, m in masks.items()}, "models": {}}
    done = {}
    for name, e in entries.items():
        e["name"] = name
        done[name] = describe(e, masks, idx, args.all_weights)
    for name, e in entries.items():
        r, rows, boots = done[name]
        if args.ref and name != args.ref:
            ref = entries[args.ref]
            r["vs_ref"] = compare(e, rows, boots, ref, done[args.ref][1], done[args.ref][2], masks, idx,
                                  args.all_weights)
        if args.per_problem:
            r["problems"] = [{k: v for k, v in row.items() if k != "key"} | {"n_nums": int(k)}
                             for row, k in zip(rows, e["n_nums"])]
        report["models"][name] = r
    return report


def _ci(x, fmt="{:.2f}"):
    if x["value"] is None:
        return "-"
    return f"{fmt.format(x['value'])} [{fmt.format(x['ci95'][0])}, {fmt.format(x['ci95'][1])}]"


def show(report):
    print(f"score {report['score']}; pooled lift = correct / expected under the null (1 = target-blind); "
          f"modal share of all samples; answers = distinct final-answer strings per problem, median over all problems "
          f"(decision rule 6); valid = distinct valid answers in canonical form, median over the problems with one; "
          f"effective numbers exp(entropy); 'all' weighs {report.get('all_weights', 'problems')}")
    for name, size in report["strata"].items():
        print(f"\n{name} ({size} problems)")
        print(f"{'':20}{'n':>6}{'valid':>6}{'trunc':>6}{'pass@1':>7}  {'lift prior [95% CI]':>22}"
              f"  {'lift own [95% CI]':>22}{'modal':>6}{'right':>6}{'answers':>8}{'valid':>6}{'eff':>6}{'shapes':>7}")
        for tag, r in report["models"].items():
            s = r["strata"][name]
            shapes = f"{s['effective_shapes']:.1f}" if "effective_shapes" in s else "-"
            dist = "-" if s["distinct_valid"]["median"] is None else f"{s['distinct_valid']['median']:.0f}"
            strings = "-" if s["answer_strings"]["median"] is None else f"{s['answer_strings']['median']:.0f}"
            eff = "-" if s["effective_answers"] is None else f"{s['effective_answers']:.1f}"
            print(f"{tag:20}{r['n']:>6}{s['validity']:>6.2f}{s['truncated']:>6.2f}{s['pass_at_1']:>7.3f}"
                  f"  {_ci(s['pooled_lift']['prior']):>22}  {_ci(s['pooled_lift']['own']):>22}"
                  f"{s['modal_share']:>6.2f}{s['modal_correct']['value']:>6.2f}{strings:>8}{dist:>6}{eff:>6}"
                  f"{shapes:>7}")
        changes = [(tag, r["vs_ref"]["strata"][name]) for tag, r in report["models"].items() if "vs_ref" in r]
        if changes:
            print(f"  vs {report['ref']}: lift change prior / own [95% CI]; modal answer correct, change [95% CI]; "
                  f"same modal answer; solved (ref modal right); modal right (ref modal right); lost: problems, "
                  f"median modal share, share repeating one answer (>= {report['repeat_share']})")
            for tag, v in changes:
                lost = v["lost"]
                lost_text = "n differs" if lost is None else (
                    f"{lost['problems']}" + ("" if not lost["problems"] else
                                             f" {lost['modal_share_median']:.2f} {lost['repeats_one_answer']:.2f}"))
                lift = "  ".join(_ci(v["lift_change"][null], "{:+.2f}") for null in NULLS)
                print(f"  {tag:18} {lift}"
                      f"  {_ci(v['modal_correct_change'], '{:+.3f}')}  {v['same_modal']:.2f}"
                      f"  {v['solved']} ({v['solved_ref_modal_correct']})  {v['modal_correct']}"
                      f" ({v['modal_correct_ref_modal_correct']})  lost {lost_text}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="*", default=[], help="eval tags described one by one")
    ap.add_argument("--groups", nargs="*", default=[],
                    help="name=tag1,tag2,...: tags sampled on the same problems (e.g. one checkpoint with several "
                         "seeds), described pooled")
    ap.add_argument("--ref", help="tag or group the others are compared with (e.g. direct-base)")
    ap.add_argument("--null-dir", type=Path, required=True, help="directory of template_null.py files")
    ap.add_argument("--score", choices=sorted(FIELDS), default="strict")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--floor", type=Path, default=data / "analysis" / "guessing_floor.json")
    ap.add_argument("--template-prior", type=Path, default=data / "analysis" / "template_prior.json")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES,
                    help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-problem", action="store_true", help="also write each problem's modal answer and counts")
    ap.add_argument("--out", type=Path, help="JSON report")
    args = ap.parse_args(argv)
    groups = parse_groups(args.groups, ap)
    if not args.tags and not groups:
        ap.error("give --tags or --groups")
    if clash := set(groups) & set(args.tags):
        ap.error(f"group names clash with tags: {sorted(clash)}")
    report = build(args, groups)
    show(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
