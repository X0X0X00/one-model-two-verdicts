#!/usr/bin/env python
"""Write the target-swap twins of the eval problems to splits/ (run once; a rerun checks that nothing changed).

python scripts/make_target_swap.py [--force]

A twin has the numbers of an eval problem, in the same order, and another target. If a model's answers to a problem
and to its twin are as alike as two samples for one problem, the model does not read the target. Sample the twins
with sample_eval.py or eval_run.py --eval-file splits/countdown_eval_swap.jsonl, under tags of their own.

The twin's target is an integer that some expression over the numbers reaches (grpo_passk/floor.py), other than the
original target, inside the dataset's target range (10 to 100), and such that the twin is no row of the dataset in
any number order, so no model has trained on it. Among these it is the target whose hit count (expressions equal to
it) is closest to the original's in log ratio, then the one closest to the original target, then the smaller one: a
uniform guesser finds the twin about as hard as the original.

Rows: index (the eval index of the original, which is what pairs the two), nums, target (the twin's), orig_target,
hits and orig_hits (the two hit counts) and total (all expressions). 716 of the 745 eval problems get a twin: 216 of
the 245 with 3 numbers and all 500 with 4; 29 have no admissible target. All 716 are sampled, but the headline
comparison keeps only the 677 whose hit count is within a factor 2 of the original's (0.5 <= hits / orig_hits <= 2).
countdown_eval_swap.meta.json lists the 39 left out and the 29 without a twin, with the sha256 of both split files.
"""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from grpo_passk.countdown import COUNTDOWN_PARQUET, EVAL_SPLIT, load_eval, load_rows, problem_key
from grpo_passk.floor import expressions

SWAP_SPLIT = EVAL_SPLIT.with_name("countdown_eval_swap.jsonl")


def twin(problem, seen, low, high):
    """The twin row of one eval problem, or None when no target is admissible. seen holds the problem_key of every
    dataset row; low and high are the dataset's smallest and largest target."""
    nums, target = problem["nums"], problem["target"]
    hits, total = Counter(), 0
    for _, value in expressions(nums):
        total += 1
        if value is not None and value.denominator == 1:
            hits[int(value)] += 1
    # 2 and 1/2 of the original's hit count tie and the nearer target wins; 3/2 sorts just before 2/3, because 2/3 is
    # rounded down before the log is taken (this decides one twin, index 231814)
    candidates = [(abs(math.log(h / hits[target])), abs(t - target), t) for t, h in hits.items()
                  if low <= t <= high and t != target and problem_key(nums, t) not in seen]
    if not candidates:
        return None
    _, _, t = min(candidates)
    return {"index": problem["index"], "nums": nums, "target": t, "orig_target": target, "hits": hits[t],
            "orig_hits": hits[target], "total": total}


def in_headline(row):
    """A twin about as easy to guess as its original: 0.5 <= hits / orig_hits <= 2."""
    return row["orig_hits"] <= 2 * row["hits"] <= 4 * row["orig_hits"]


def build(data):
    """(text of the split file, text of its meta file) from the fixed eval split and the dataset under data."""
    manifest = json.loads((data / "data" / "manifest.json").read_text())["datasets"]["countdown"]
    source = next(f for f in manifest["files"] if f["file"] == COUNTDOWN_PARQUET)
    if hashlib.sha256((data / COUNTDOWN_PARQUET).read_bytes()).hexdigest() != source["sha256"]:
        raise SystemExit(f"{COUNTDOWN_PARQUET} does not match data/manifest.json")

    rows, problems = load_rows(data), load_eval()
    seen = {problem_key(r["nums"], r["target"]) for r in rows}  # train and eval rows alike
    low, high = min(r["target"] for r in rows), max(r["target"] for r in rows)
    twins = {p["index"]: twin(p, seen, low, high) for p in problems}
    kept = [t for t in twins.values() if t]
    lines = "".join(json.dumps(t) + "\n" for t in kept)
    meta = {
        "source": {"repo": manifest["repo"], "revision": manifest["revision"], **source},
        "eval_split": {"file": EVAL_SPLIT.name, "sha256": hashlib.sha256(EVAL_SPLIT.read_bytes()).hexdigest()},
        "swap_split": {"file": SWAP_SPLIT.name, "sha256": hashlib.sha256(lines.encode()).hexdigest()},
        "target_range": [low, high],
        "twins": {f"{m}_numbers": sum(len(t["nums"]) == m for t in kept) for m in (3, 4)},
        "no_twin": [i for i, t in twins.items() if not t],
        "headline": {"rule": "0.5 <= hits / orig_hits <= 2", "twins": sum(map(in_headline, kept)),
                     "left_out": [t["index"] for t in kept if not in_headline(t)]},
    }
    return lines, json.dumps(meta, indent=2) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing twin file that differs")
    args = ap.parse_args(argv)

    lines, meta_text = build(Path(os.environ["GRPO_PASSK_DATA"]))
    meta_path = SWAP_SPLIT.with_suffix(".meta.json")
    if SWAP_SPLIT.exists() and not args.force:
        if SWAP_SPLIT.read_text() != lines or meta_path.read_text() != meta_text:
            raise SystemExit(f"{SWAP_SPLIT} exists and differs from what this script makes now; --force to replace")
        print(f"{SWAP_SPLIT} unchanged")
    else:
        SWAP_SPLIT.write_text(lines)
        meta_path.write_text(meta_text)
        print(f"wrote {SWAP_SPLIT}")
    print(meta_text, end="")


if __name__ == "__main__":
    main()
