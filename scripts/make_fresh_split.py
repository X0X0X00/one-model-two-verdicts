#!/usr/bin/env python
"""Write a fresh Countdown confirmation split that no training run can have seen (11/24, before 11/26 GPU expiry).

python scripts/make_fresh_split.py [--seed 20261124] [--out splits/countdown_fresh.jsonl]

The training pool is the whole TinyZero Countdown-Tasks-3to4 file minus the fixed eval split, so every row of that
file may have been a training prompt. Fresh problems are therefore drawn the way the file looks: numbers uniform on
1..99, target uniform on 10..100, kept only if solvable (grpo_passk.floor finds at least one expression; every row of
the file is solvable) and if the problem (sorted numbers, target) is not in the file and not already drawn. Same
strata as the fixed split: 245 three-number and 500 four-number problems. Indices start at 10,000,000 so they never
collide with file rows. Also writes <out>.meta.json (seed, counts, rejection rates, sha256) and refuses to overwrite.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

from grpo_passk.countdown import load_rows, problem_key
from grpo_passk.floor import count_hits

QUOTA = {3: 245, 4: 500}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "splits" / "countdown_fresh.jsonl")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: not overwritten")
    seen = {problem_key(r["nums"], r["target"]) for r in load_rows(os.environ["GRPO_PASSK_DATA"])}
    rng = random.Random(a.seed)
    out, stats = [], {}
    for k, quota in QUOTA.items():
        tried = unsolvable = in_file = dup = 0
        drawn = 0
        while drawn < quota:
            tried += 1
            nums = [rng.randint(1, 99) for _ in range(k)]
            target = rng.randint(10, 100)
            key = problem_key(nums, target)
            if key in seen:
                in_file += 1 if tried else 0
                continue
            if count_hits(nums, target)[0] == 0:
                unsolvable += 1
                continue
            seen.add(key)
            out.append({"index": 10_000_000 + len(out), "nums": nums, "target": target})
            drawn += 1
        stats[k] = {"drawn": quota, "tried": tried, "unsolvable": unsolvable, "in_file_or_dup": in_file}
    text = "".join(json.dumps(p) + "\n" for p in out)
    a.out.write_text(text)
    meta = {"seed": a.seed, "strata": stats, "n": len(out), "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "rule": "nums uniform 1..99, target uniform 10..100, solvable, not in the training file"}
    Path(str(a.out).replace(".jsonl", ".meta.json")).write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))

if __name__ == "__main__":
    main()
