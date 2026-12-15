#!/usr/bin/env python
"""How a model searches inside one completion: the candidate expressions it tries, from the samples of sample_eval.py.

python scripts/analyze_attempts.py --tags base main-400
python scripts/analyze_attempts.py --probe $GRPO_PASSK_DATA/analysis/cpu_probe/cot_t06.jsonl
python scripts/analyze_attempts.py --tags base main-400 --extractor v2   # -> analysis/attempts_v2/

Writes $GRPO_PASSK_DATA/analysis/attempts/<tag>.json (a probe file is named after its stem). --extractor v2 adds the
chains of partial steps folded into one candidate (grpo_passk/attempts.py), writes to analysis/attempts_v2/ by default
and records "extractor": "v2" in the JSON; the default v1 writes what it always wrote. Per stratum (all, 3 and 4
numbers), over completions:
- attempts per completion m (grpo_passk/attempts.py; the final answer counts) and P(any attempt hits the target);
- selection: P(final answer correct | some attempt hit), strict and lenient;
- per-attempt hit rate a against the random guesser's g = hits / total for the same problems, weighted by attempts
  (lift = a / g: how much better than a uniform draw over expressions one written candidate is), and against the
  template prior's hit rate, max(g, prior) (lift_prior: better than a target-blind guess of a frequent shape;
  scripts/template_prior.py, skipped without its file);
- self-check accuracy of "expr = v" claims, and false claims of the target;
- internal pass@m: observed P(any hit) against 1 - (1 - a)^m per completion, with a pooled over the stratum or per
  problem, and against a guesser with the same m. The prediction assumes m independent draws. Observed below it means
  hits cluster in some completions (correlated attempts); observed above it is what stopping at the first hit does,
  since then the completions that hit write fewer attempts (m depends on the hits).

Next to <tag>.json it saves <tag>.npz, one entry per completion (problems in file order), for scripts/decompose.py:
index (eval index, -1 when a probe file has none), n_nums, g, n_attempts, n_hits, and the booleans any_hit, correct,
correct_lenient, valid, valid_lenient (the final answer is well-formed over exactly the numbers: div_by_zero,
wrong_value or correct), final_in_attempts. For scripts/search_decompose.py and search_diversity.py also, per
completion: first_hit (0-based position of the first candidate that hits, i.e. its rank - 1; -1 when none),
n_distinct (distinct candidates; the same as n_attempts, since candidates are deduplicated by canonical form),
n_mentions (candidates written, repeats included), length (generated tokens; -1 when the source has none) and truncated
(stopped at the token cap; False when the source has none). The ordered candidates sit in CSR form: those of
completion i are cand_ids[cand_offsets[i]:cand_offsets[i + 1]], in order of first appearance, as indices into
cand_keys (the canonical forms, numbered in order of first appearance in the file), with cand_hit (the candidate's
value is the target) and cand_chain (v2: first written as a folded chain) beside them. extractor holds "v1" or "v2".
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import floor
from grpo_passk.attempts import EXTRACTORS, summarize_completion
from grpo_passk.countdown import CORRECT, DIV_BY_ZERO, WRONG_VALUE, fixed_split_only, load_eval

FIELDS = ("n_attempts", "n_hits", "any_hit", "correct", "correct_lenient", "final_in_attempts", "final_tried_before",
          "n_claims", "n_claims_correct", "n_false_success", "valid", "valid_lenient")
ARRAYS = ("n_attempts", "n_hits", "any_hit", "correct", "correct_lenient", "valid", "valid_lenient",
          "final_in_attempts")
COUNTS = ("n_attempts", "n_hits")  # the other ARRAYS are booleans
EXTRA = ("n_distinct", "n_mentions")  # per-completion counts kept for the .npz only
VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)


def read_tag(evals, tag, extras=False):
    """(index, nums, target, completions) per problem; nums and target come from the eval split, so a tag sampled on
    another problem file is refused. extras adds the lengths and truncated lists (None when the file has none)."""
    fixed_split_only(json.loads((evals / tag / "counts.json").read_text()), tag)
    problems = {p["index"]: p for p in load_eval()}
    with gzip.open(evals / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            p = problems[r["index"]]
            yield (r["index"], p["nums"], p["target"], r["completions"]) + \
                ((r.get("lengths"), r.get("truncated")) if extras else ())


def read_probe(path, extras=False):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            yield (r.get("index"), r["nums"], r["target"], r["completions"]) + \
                ((r.get("lengths"), r.get("truncated")) if extras else ())


def problem_row(index, nums, target, completions, rates, prior=None, lengths=None, truncated=None, extractor="v1"):
    """Per-completion arrays of one problem; g comes from the floor file by eval index, else it is counted here.

    g_prior is max(g, the template prior's rate), or NaN when the prior file does not have the problem. lengths and
    truncated are the sample file's lists (-1 and False when they are missing or not one entry per completion: a CPU
    probe file stores truncated as a count); the candidates of each completion are kept in order under keys, hits and
    chains."""
    s = [summarize_completion(c, nums, target, extractor) for c in completions]
    for x in s:
        x["correct"], x["correct_lenient"] = x["outcome"] == CORRECT, x["outcome_lenient"] == CORRECT
        x["valid"], x["valid_lenient"] = x["outcome"] in VALID, x["outcome_lenient"] in VALID
    if index in rates:
        g = rates[index]
    else:
        hits, total = floor.count_hits(nums, target)
        g = hits / total
    g_prior = max(g, prior[index]) if prior and index in prior else float("nan")
    n = len(completions)
    return {"index": index, "n_nums": len(nums), "g": g, "g_prior": g_prior} | \
        {f: np.array([x[f] for x in s], dtype=int) for f in FIELDS + EXTRA} | \
        {"first_hit": np.array([-1 if x["first_hit"] is None else x["first_hit"] for x in s], dtype=int),
         "length": np.array(lengths if isinstance(lengths, list) and len(lengths) == n else [-1] * n, dtype=int),
         "truncated": np.array(truncated if isinstance(truncated, list) and len(truncated) == n else [False] * n,
                               dtype=bool),
         "keys": [x["keys"] for x in s], "hits": [x["hits"] for x in s], "chains": [x["chains"] for x in s]}


def fmt(x, spec):
    return format(x, spec) if x is not None else format("-", spec.split(".")[0])


def ratio(num, den):
    return float(num / den) if den else None


def stats(rows):
    cat = {f: np.concatenate([r[f] for r in rows]) for f in FIELDS}
    m, hit = cat["n_attempts"], cat["any_hit"].astype(bool)
    g = np.concatenate([np.full(len(r["n_attempts"]), r["g"]) for r in rows])
    a_problem = np.concatenate([np.full(len(r["n_attempts"]), ratio(r["n_hits"].sum(), r["n_attempts"].sum()) or 0.0)
                                for r in rows])
    a = ratio(cat["n_hits"].sum(), m.sum())
    g_matched = ratio((g * m).sum(), m.sum())
    gp = np.concatenate([np.full(len(r["n_attempts"]), r.get("g_prior", np.nan)) for r in rows])
    gp_matched = ratio((gp * m).sum(), m.sum()) if not np.isnan(gp).any() else None
    claims = cat["n_claims"].sum()
    return {
        "problems": len(rows),
        "completions": len(m),
        "attempts_per_completion": float(m.mean()),
        "attempts_hist": {str(k) if k < 10 else "10+": float(v) for k, v in
                          enumerate(np.bincount(np.minimum(m, 10), minlength=11) / len(m))},
        "p_any_hit": float(hit.mean()),
        "p_correct": float(cat["correct"].mean()),
        "p_correct_lenient": float(cat["correct_lenient"].mean()),
        "selection": ratio(cat["correct"][hit].sum(), hit.sum()),
        "selection_lenient": ratio(cat["correct_lenient"][hit].sum(), hit.sum()),
        "p_final_in_attempts": float(cat["final_in_attempts"].mean()),
        "p_final_tried_before": float(cat["final_tried_before"].mean()),
        "per_attempt_hit_rate": a,
        "guess_rate": g_matched,
        "guess_rate_problem_mean": float(np.mean([r["g"] for r in rows])),
        "lift": ratio(a, g_matched) if a is not None else None,
        "guess_rate_prior": gp_matched,
        "lift_prior": ratio(a, gp_matched) if a is not None and gp_matched else None,
        "claims_per_completion": float(cat["n_claims"].mean()),
        "self_check_accuracy": ratio(cat["n_claims_correct"].sum(), claims),
        "false_success_share_of_claims": ratio(cat["n_false_success"].sum(), claims),
        "p_false_success_claim": float((cat["n_false_success"] > 0).mean()),
        "internal_pass_at_m": {
            "observed": float(hit.mean()),
            "predicted_pooled_a": float(np.mean(1 - (1 - (a or 0.0)) ** m)),
            "predicted_per_problem_a": float(np.mean(1 - (1 - a_problem) ** m)),
            "guesser_same_m": float(np.mean(1 - (1 - g) ** m)),
        },
    }


def analyze(problems, rates, prior=None):
    return summarize([problem_row(*p, rates, prior) for p in problems])


def summarize(rows):
    strata = {"all": rows, "3_numbers": [r for r in rows if r["n_nums"] == 3],
              "4_numbers": [r for r in rows if r["n_nums"] == 4]}
    return {
        "strata": {name: stats(rs) for name, rs in strata.items() if rs},
        "problems": [{"index": r["index"], "n_nums": r["n_nums"], "g": r["g"], "completions": len(r["n_attempts"]),
                      "attempts": int(r["n_attempts"].sum()), "hits": int(r["n_hits"].sum()),
                      "any_hit": int(r["any_hit"].sum()), "correct": int(r["correct"].sum())} for r in rows],
    }


def completion_arrays(rows, extractor="v1"):
    """The per-completion arrays of the .npz; index, n_nums and g are repeated for each completion of a problem."""
    size = [len(r["n_attempts"]) for r in rows]
    out = {"index": np.repeat([-1 if r["index"] is None else r["index"] for r in rows], size).astype(np.int64),
           "n_nums": np.repeat([r["n_nums"] for r in rows], size).astype(np.int64),
           "g": np.repeat([r["g"] for r in rows], size).astype(float)}
    for f in ARRAYS:
        col = np.concatenate([r[f] for r in rows]) if rows else np.zeros(0, dtype=int)
        out[f] = col.astype(np.int64 if f in COUNTS else bool)
    for f, dtype in (("first_hit", np.int64), ("n_distinct", np.int64), ("n_mentions", np.int64),
                     ("length", np.int64), ("truncated", bool)):
        out[f] = (np.concatenate([r[f] for r in rows]) if rows else np.zeros(0)).astype(dtype)
    vocab, ids, hits, chains, offsets = {}, [], [], [], [0]
    for r in rows:
        for keys, h, c in zip(r["keys"], r["hits"], r["chains"]):
            ids += [vocab.setdefault(k, len(vocab)) for k in keys]
            hits += h
            chains += c
            offsets.append(len(ids))
    out |= {"cand_offsets": np.array(offsets, dtype=np.int64), "cand_ids": np.array(ids, dtype=np.int64),
            "cand_hit": np.array(hits, dtype=bool), "cand_chain": np.array(chains, dtype=bool),
            "cand_keys": np.array(list(vocab), dtype=str), "extractor": np.array(extractor)}
    return out


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="*", default=[], help="eval tags under --evals")
    ap.add_argument("--probe", nargs="*", type=Path, default=[], help="CPU probe JSONL files (nums, target, completions)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--floor", type=Path, default=data / "analysis" / "guessing_floor.json")
    ap.add_argument("--template-prior", type=Path, default=data / "analysis" / "template_prior.json")
    ap.add_argument("--out-dir", type=Path, help="default: analysis/attempts (v1) or analysis/attempts_v2 (v2)")
    ap.add_argument("--extractor", choices=EXTRACTORS, default="v1",
                    help="v1: full expressions only (the registered extractor); v2: also folded chains of steps")
    args = ap.parse_args(argv)
    if not args.tags and not args.probe:
        ap.error("give --tags or --probe")
    if args.out_dir is None:
        args.out_dir = data / "analysis" / ("attempts" if args.extractor == "v1" else f"attempts_{args.extractor}")

    rates = {}
    if args.floor.exists():
        rates = {p["index"]: p["hits"] / p["total"] for p in json.loads(args.floor.read_text())["problems"]}
    prior = {}
    if args.template_prior.exists():
        prior = {p["index"]: p["rate"] for p in json.loads(args.template_prior.read_text())["problems"]}
    sources = [(t, args.evals / t / "samples.jsonl.gz", read_tag(args.evals, t, extras=True)) for t in args.tags]
    sources += [(p.stem, p, read_probe(p, extras=True)) for p in args.probe]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, path, problems in sources:
        rows = [problem_row(*p[:4], rates, prior, *p[4:], extractor=args.extractor) for p in problems]
        report = {"source": str(path)} | ({"extractor": args.extractor} if args.extractor != "v1" else {}) | \
            summarize(rows)
        out = args.out_dir / f"{name}.json"
        out.write_text(json.dumps(report, indent=1) + "\n")
        np.savez_compressed(out.with_suffix(".npz"), **completion_arrays(rows, args.extractor))
        print(f"{name} -> {out} (+ .npz)")
        print(f"  {'':10}{'compl.':>7}{'m':>6}{'any hit':>8}{'correct':>8}{'select':>7}{'a':>7}{'g':>8}{'lift':>6}"
              f"{'lift_p':>7}{'self-chk':>9}{'false':>6}{'pred':>6}{'guess':>6}")
        for stratum, s in report["strata"].items():
            ipm = s["internal_pass_at_m"]
            print(f"  {stratum:10}{s['completions']:>7}{s['attempts_per_completion']:>6.2f}{s['p_any_hit']:>8.3f}"
                  f"{s['p_correct']:>8.3f}{fmt(s['selection'], '>7.3f')}{fmt(s['per_attempt_hit_rate'], '>7.3f')}"
                  f"{fmt(s['guess_rate'], '>8.4f')}{fmt(s['lift'], '>6.1f')}{fmt(s['lift_prior'], '>7.1f')}"
                  f"{fmt(s['self_check_accuracy'], '>9.3f')}"
                  f"{s['p_false_success_claim']:>6.3f}{ipm['predicted_per_problem_a']:>6.3f}{ipm['guesser_same_m']:>6.3f}")


if __name__ == "__main__":
    main()
