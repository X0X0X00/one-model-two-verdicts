#!/usr/bin/env python
"""Facts about the completions in release/qualitative/trace_pairs.md, for the appendix's reading of the trace pairs.

python scripts/trace_pair_facts.py      # -> $GRPO_PASSK_DATA/analysis/qualitative/trace_pair_facts.json

The file shows problems of three groups (base never solves / GRPO often; both often; base sometimes / GRPO never),
with two random completions of the base and of GRPO seed 0 at step 400 per problem (reasoning prompt, T 0.6; see
export_release_data.py). Each completion is read with the paper's extractor (extract_attempts, v2): its distinct
candidates, the rank of the first candidate whose value is the target, and a numeric claim of the target after a
candidate that misses it; countdown.verify gives its strict outcome, and the evaluation's samples.jsonl.gz its token
length and whether it was cut at the token cap. The report has one row per completion and a summary per model, for
all problems and per group: outcomes, truncation, candidates (median, min, max), and how many correct completions
answer with the first candidate that hits (the last candidate they try).
"""
import argparse
import gzip
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

from grpo_passk import countdown
from grpo_passk.attempts import extract_attempts

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"base": "base", "GRPO step 400": "main-400"}
HEAD = re.compile(r"(?m)^(## .*|### problem .*|\*\*(?:base|GRPO step 400), sample \d+\*\*)$")
PROBLEM = re.compile(r"### problem (\d+): numbers ([\d ]+), target (\d+) \(base (\d+)/(\d+), GRPO (\d+)/(\d+)\)")
GROUP = re.compile(r"## (.*?) \((\d+) problems in the split; (\d+) shown\)")


def read_pairs(path):
    """[(group, problem dict, tag, sample, completion)] and {group: (in split, shown)} of trace_pairs.md."""
    out, groups = [], {}
    group = problem = cur = None
    for part in HEAD.split(Path(path).read_text()):
        if m := GROUP.fullmatch(part):
            group = m.group(1)
            groups[group] = (int(m.group(2)), int(m.group(3)))
        elif m := PROBLEM.fullmatch(part):
            problem = {"index": int(m.group(1)), "nums": [int(x) for x in m.group(2).split()],
                       "target": int(m.group(3)), "c_base": int(m.group(4)), "c_main": int(m.group(6))}
        elif m := re.fullmatch(r"\*\*(base|GRPO step 400), sample (\d+)\*\*", part):
            cur = (MODELS[m.group(1)], int(m.group(2)))
        elif cur and (body := re.search(r"```\n(.*?)\n```", part, re.S)):
            out.append((group, problem, cur[0], cur[1], body.group(1)))
            cur = None
    return out, groups


def facts(completion, nums, target):
    atts = extract_attempts(completion, nums, target, extractor="v2")
    keys = list(dict.fromkeys(a["key"] for a in atts))
    hit = {a["key"] for a in atts if a["hit"]}
    first = next((i + 1 for i, k in enumerate(keys) if k in hit), None)
    return {"candidates": len(keys), "first_hit_rank": first,
            "false_success_claim": any(c["false_target"] for a in atts for c in a["claims"]),
            "outcome": countdown.verify(completion, nums, target)}


def summarize(rows):
    oc = Counter(r["outcome"] for r in rows)
    cands = [r["candidates"] for r in rows]
    correct = [r for r in rows if r["outcome"] == countdown.CORRECT]
    no_ans = [r for r in rows if r["outcome"] == countdown.NO_ANSWER]
    return {"completions": len(rows), "problems": len({r["index"] for r in rows}), "outcomes": dict(oc),
            "correct": len(correct), "answered_wrong": len(rows) - len(correct) - len(no_ans),
            "no_answer": len(no_ans), "truncated": sum(r["truncated"] for r in rows),
            "no_answer_truncated": sum(r["truncated"] for r in no_ans),
            "no_answer_not_truncated": sum(not r["truncated"] for r in no_ans),
            "truncated_after_hit": sum(r["truncated"] and r["first_hit_rank"] is not None for r in rows),
            "correct_truncated": sum(r["truncated"] for r in correct),
            "correct_answer_at_first_hit": sum(r["first_hit_rank"] == r["candidates"] for r in correct),
            "false_success_claim": sum(r["false_success_claim"] for r in rows),
            "candidates": {"median": statistics.median(cands), "min": min(cands), "max": max(cands)},
            "candidates_truncated": ({"min": min(r["candidates"] for r in rows if r["truncated"]),
                                      "max": max(r["candidates"] for r in rows if r["truncated"])}
                                     if any(r["truncated"] for r in rows) else None)}


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=str(ROOT / "release" / "qualitative" / "trace_pairs.md"))
    ap.add_argument("--evals", default=str(data / "evals"))
    ap.add_argument("--out", default=str(data / "analysis" / "qualitative" / "trace_pair_facts.json"))
    args = ap.parse_args(argv)
    pairs, groups = read_pairs(args.pairs)
    want = {}
    for _, p, tag, _, _ in pairs:
        want.setdefault(tag, set()).add(p["index"])
    meta = {}
    for tag, idx in want.items():
        with gzip.open(Path(args.evals) / tag / "samples.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["index"] in idx:
                    meta[(tag, r["index"])] = r
    rows = []
    for group, p, tag, j, text in pairs:
        s = meta[(tag, p["index"])]
        row = {"group": group, "index": p["index"], "nums": p["nums"], "target": p["target"], "model": tag,
               "sample": j, "tokens": s["lengths"][j], "truncated": bool(s["truncated"][j])}
        row |= facts(text, p["nums"], p["target"])
        if row["outcome"] != s["outcomes"][j]:
            raise SystemExit(f"problem {p['index']} {tag} sample {j}: the file's text reads {row['outcome']}, the "
                             f"evaluation recorded {s['outcomes'][j]}")
        rows.append(row)
    report = {"pairs": args.pairs, "groups": {g: {"in_split": a, "shown": b} for g, (a, b) in groups.items()},
              "models": {}}
    for tag in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == tag]
        report["models"][tag] = {"all": summarize(mine)} | {
            g: summarize([r for r in mine if r["group"] == g]) for g in groups}
    report["rows"] = rows
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    for tag, r in report["models"].items():
        a = r["all"]
        print(f"{tag}: {a['completions']} completions of {a['problems']} problems; correct {a['correct']} (at the "
              f"first hit {a['correct_answer_at_first_hit']}), answered wrong {a['answered_wrong']}, no answer "
              f"{a['no_answer']} ({a['no_answer_truncated']} cut at the cap); candidates median "
              f"{a['candidates']['median']} [{a['candidates']['min']}, {a['candidates']['max']}]")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
