#!/usr/bin/env python
"""Exact random-guessing floor on the eval set (see grpo_passk/floor.py), per problem and per stratum.

python scripts/guessing_floor.py [--out $GRPO_PASSK_DATA/analysis/guessing_floor.json]
python scripts/guessing_floor.py --max-k 2048      # -> analysis/guessing_floor_k2048.json, for pooled tags

The per-problem hits and totals do not depend on k; --max-k (default 256) sets the ks of the summary curves. Another
--max-k writes to its own file name by default, so analysis/guessing_floor.json and the reports made from it stay
as they are.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import floor
from grpo_passk.countdown import load_eval
from grpo_passk.passk import default_ks

MAX_K = 256
KS = default_ks(MAX_K)


def default_out(max_k):
    """analysis/guessing_floor.json at the default 256, analysis/guessing_floor_k<max_k>.json otherwise."""
    name = "guessing_floor.json" if max_k == MAX_K else f"guessing_floor_k{max_k}.json"
    return Path(os.environ["GRPO_PASSK_DATA"]) / "analysis" / name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-k", type=int, default=MAX_K, help="the summary curves go to this k (1, 2, 4, ..., max-k)")
    ap.add_argument("--out", type=Path, help="default: analysis/guessing_floor.json, or guessing_floor_k<max-k>.json")
    args = ap.parse_args(argv)
    if args.max_k < 1:
        ap.error("--max-k must be at least 1")
    ks = default_ks(args.max_k)
    args.out = args.out or default_out(args.max_k)

    problems = []
    for p in load_eval():
        hits, total = floor.count_hits(p["nums"], p["target"])
        problems.append({"index": p["index"], "n_nums": len(p["nums"]), "hits": hits, "total": total})

    summary = {}
    for name, keep in [("all", lambda p: True), ("3_numbers", lambda p: p["n_nums"] == 3),
                       ("4_numbers", lambda p: p["n_nums"] == 4)]:
        group = [p for p in problems if keep(p)]
        rates = np.array([p["hits"] / p["total"] for p in group])
        summary[name] = {
            "problems": len(group),
            "unsolvable": int((rates == 0).sum()),
            "median_hit_rate": float(np.median(rates)),
            "pass_at_k": {k: float(np.mean([floor.pass_at_k(p["hits"], p["total"], k) for p in group])) for k in ks},
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ks": ks, "summary": summary, "problems": problems}, indent=1) + "\n")
    print(f"wrote {args.out}")
    print(f"{'':10}{'problems':>9}{'unsolv.':>8}{'median p':>10}" + "".join(f"{'@' + str(k):>7}" for k in ks))
    for name, s in summary.items():
        print(f"{name:10}{s['problems']:>9}{s['unsolvable']:>8}{s['median_hit_rate']:>10.4f}"
              + "".join(f"{s['pass_at_k'][k]:>7.3f}" for k in ks))


if __name__ == "__main__":
    main()
