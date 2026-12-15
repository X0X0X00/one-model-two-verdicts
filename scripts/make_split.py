#!/usr/bin/env python
"""Write the fixed Countdown eval set to splits/ (run once; a rerun checks that nothing changed).

python scripts/make_split.py [--force]

Rows that differ only in the order of nums are one problem (77,584 rows share a problem with another row), so the
sample is drawn from distinct problems and training later drops every row of an eval problem, in any order.
Stratified by number count: 245 three-number and 500 four-number problems. The first version was 500 problems in
proportion to the rows (245 / 255). A random guesser already reaches pass@256 = 0.97 on three-number problems, so the
large-k results rest on the four-number stratum, and that stratum was doubled for statistical power. The draw is
sequential with the same seed, so the first version's 500 problems are all still in the set.
"""
import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from grpo_passk.countdown import COUNTDOWN_PARQUET, EVAL_SPLIT, load_rows, problem_key, train_rows

SEED = 4705
QUOTA = {3: 245, 4: 500}  # problems per number count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing split that differs")
    args = ap.parse_args()

    data = Path(os.environ["GRPO_PASSK_DATA"])
    manifest = json.loads((data / "data" / "manifest.json").read_text())["datasets"]["countdown"]
    source = next(f for f in manifest["files"] if f["file"] == COUNTDOWN_PARQUET)
    if hashlib.sha256((data / COUNTDOWN_PARQUET).read_bytes()).hexdigest() != source["sha256"]:
        raise SystemExit(f"{COUNTDOWN_PARQUET} does not match data/manifest.json")

    rows = load_rows(data)
    first = {}  # problem -> its first row
    for r in rows:
        first.setdefault(problem_key(r["nums"], r["target"]), r)
    strata = defaultdict(list)
    for r in first.values():
        strata[len(r["nums"])].append(r)
    rng = random.Random(SEED)
    picked = []
    for m in sorted(strata):
        picked += rng.sample(sorted(strata[m], key=lambda r: r["index"]), QUOTA[m])
    picked.sort(key=lambda r: (len(r["nums"]), r["index"]))
    lines = "".join(json.dumps({"index": r["index"], "nums": r["nums"], "target": r["target"]}) + "\n" for r in picked)

    train = train_rows(rows, picked)
    meta = {
        "source": {"repo": manifest["repo"], "revision": manifest["revision"], **source},
        "seed": SEED,
        "eval_problems": {f"{m}_numbers": QUOTA[m] for m in sorted(QUOTA)},
        "train_rows": len(train),
        "rows_dropped_from_train": len(rows) - len(train),
        "distinct_problems": len(first),
    }
    meta_text = json.dumps(meta, indent=2) + "\n"
    meta_path = EVAL_SPLIT.with_suffix(".meta.json")

    if EVAL_SPLIT.exists() and not args.force:
        if EVAL_SPLIT.read_text() != lines or meta_path.read_text() != meta_text:
            raise SystemExit(f"{EVAL_SPLIT} exists and differs from what this script makes now; --force to replace")
        print(f"{EVAL_SPLIT} unchanged")
    else:
        EVAL_SPLIT.parent.mkdir(exist_ok=True)
        EVAL_SPLIT.write_text(lines)
        meta_path.write_text(meta_text)
        print(f"wrote {EVAL_SPLIT}")
    print(meta_text, end="")


if __name__ == "__main__":
    main()
