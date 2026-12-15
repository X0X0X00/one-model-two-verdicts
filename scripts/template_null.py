#!/usr/bin/env python
"""The own-template null of each model: guess with the model's own answer shapes, blind to the target.

python scripts/template_null.py --tags base main-400      # -> $GRPO_PASSK_DATA/analysis/template_null/<tag>.json

For each tag, the valid final answers in evals/<tag>/samples.jsonl.gz become templates (grpo_passk/templates.py).
Problem x's null hit rate is the chance that a template drawn from the model's answers on the other problems with
the same number count (each problem weighted equally) solves x. passk_report.py reads these files with
--template-null and tests above-luck coverage against the largest of this rate, the guessing floor and the prior
null. --score lenient builds the templates from the lenient verifier's answers, to match passk_report --score lenient.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

from grpo_passk.countdown import CORRECT, DIV_BY_ZERO, WRONG_VALUE, final_expression, fixed_split_only, load_eval
from grpo_passk.templates import SLOTS, null_rates

VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)
OUTCOME_KEY = {"strict": "outcomes", "lenient": "outcomes_lenient"}


def read_answers(evals, tag, score):
    """[{index, nums, target, answers}] with the valid final answer texts of each problem; nums and target come from
    the eval split, so a tag sampled on another problem file is refused."""
    fixed_split_only(json.loads((evals / tag / "counts.json").read_text()), tag)
    problems = {p["index"]: p for p in load_eval()}
    out = []
    with gzip.open(evals / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            p = problems[r["index"]]
            answers = [final_expression(c, lenient=score == "lenient")
                       for c, o in zip(r["completions"], r[OUTCOME_KEY[score]], strict=True) if o in VALID]
            out.append({"index": r["index"], "nums": p["nums"], "target": p["target"], "answers": answers})
    return out


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--score", choices=sorted(OUTCOME_KEY), default="strict")
    ap.add_argument("--slots", choices=SLOTS, default="rank")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--out-dir", type=Path, default=data / "analysis" / "template_null")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for tag in args.tags:
        problems = read_answers(args.evals, tag, args.score)
        rates, summary = null_rates(problems, args.slots)
        out = args.out_dir / (f"{tag}.json" if args.score == "strict" else f"{tag}.{args.score}.json")
        out.write_text(json.dumps({
            "tag": tag, "score": args.score, "slots": args.slots,
            "summary": {f"{w}_numbers": s for w, s in summary.items()},
            "problems": [{"index": p["index"], "n_nums": len(p["nums"]), "valid": len(p["answers"]),
                          "rate": rates[p["index"]]} for p in problems]}, indent=1) + "\n")
        print(f"{tag} -> {out}")
        for w, s in summary.items():
            print(f"  {w} numbers: {s['templates']} templates, effective {s['effective_templates']:.1f}; most used: "
                  + ", ".join(f"{t['template']} ({t['share']:.2f}, solves {t['solves']:.2f})" for t in s["top"][:3]))


if __name__ == "__main__":
    main()
