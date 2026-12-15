#!/usr/bin/env python
"""Draw a set of completions for two annotators to label by hand (docs/annotation_guide.md).

python scripts/annotation_sample.py --tags base main-400 --n 100 --seed 4705 --name main100
python scripts/annotation_sample.py --probe $GRPO_PASSK_DATA/analysis/cpu_probe/{cot_t06,eval_t06}.jsonl --n 24 \
    --name pilot

A source is an eval tag (evals/<tag>/samples.jsonl.gz of sample_eval.py) or a probe JSONL file (named after its stem).
The draw is stratified over source x number count: every stratum gets an equal share of n, and a stratum with fewer
traces than its share gives all it has, the rest being shared out among the others. Within a stratum the traces are
spread over problems (one per problem in random order, then a second one, ...), and a completion whose text was already
drawn for the same problem is skipped, since it would get the same labels. Everything follows from --seed and the
input files. The drawn traces are shuffled, so the annotation order does not reveal the stratum, and get ids t01, ...

Writes <out-root>/<name>/: traces.jsonl (id, source, index, sample = position among the problem's completions, nums,
target, completion), traces.md (what annotators read: id, numbers, target and the completion, nothing from the
extractor), sheet_template.csv (one row per id with nums and target, the label columns empty; every cell quoted) and
sample.json (the arguments and the traces available and drawn per stratum). An existing <name> is never overwritten.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from analyze_attempts import read_probe, read_tag  # noqa: E402

COLUMNS = ("id", "nums", "target", "candidates", "stepwise", "false_success", "final", "notes")


def load_strata(evals, tags, probes):
    """{(source, n_nums): [problem, ...]}, a problem being a list of (source, index, sample, nums, target, text) with
    distinct texts."""
    sources = [(t, read_tag(evals, t)) for t in tags] + [(Path(p).stem, read_probe(p)) for p in probes]
    names = [s for s, _ in sources]
    if len(set(names)) < len(names):
        raise SystemExit(f"two sources have the same name: {names}")
    strata = defaultdict(list)
    for source, problems in sources:
        for index, nums, target, completions in problems:
            first = {}
            for sample, text in enumerate(completions):
                first.setdefault(text, sample)
            strata[source, len(nums)].append([(source, index, s, nums, target, t) for t, s in first.items()])
    return dict(strata)


def allocate(sizes, n):
    """Traces per stratum: an equal share of n, or all a stratum has when that is fewer (the rest is shared out)."""
    quota, left = {}, n
    order = sorted(sizes, key=lambda s: (sizes[s], s))
    for i, s in enumerate(order):
        quota[s] = min(sizes[s], left // (len(order) - i))
        left -= quota[s]
    return quota


def draw(problems, k, rng):
    """k traces of one stratum, spread over its problems."""
    pools = [rng.sample(p, len(p)) for p in problems]
    rng.shuffle(pools)
    out = []
    while len(out) < k and any(pools):
        for pool in pools:
            if pool and len(out) < k:
                out.append(pool.pop())
    return out


def sample_traces(strata, n, seed):
    """The drawn traces as dicts with ids, in random order; and {stratum: (available, drawn)}."""
    rng = random.Random(seed)
    quota = allocate({s: sum(map(len, ps)) for s, ps in strata.items()}, n)
    drawn = [t for s in sorted(strata) for t in draw(strata[s], quota[s], rng)]
    rng.shuffle(drawn)
    width = max(2, len(str(len(drawn))))
    traces = [{"id": f"t{i + 1:0{width}d}", "source": src, "index": index, "sample": sample, "nums": nums,
               "target": target, "completion": text} for i, (src, index, sample, nums, target, text) in enumerate(drawn)]
    return traces, {s: (sum(map(len, ps)), quota[s]) for s, ps in strata.items()}


def render_md(name, traces):
    out = [f"# Annotation set {name}: {len(traces)} traces\n",
           "Label each trace in your copy of sheet_template.csv, following docs/annotation_guide.md.\n"]
    for t in traces:
        fence = "`" * max(3, 1 + max(map(len, re.findall("`+", t["completion"])), default=0))
        out.append(f"## {t['id']}\n\nNumbers: {', '.join(map(str, t['nums']))}    Target: {t['target']}\n\n"
                   f"{fence}text\n{t['completion']}\n{fence}\n")
    return "\n".join(out)


def write_set(out_dir, name, traces, args, counts):
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(out_dir / "traces.jsonl", "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in traces)
    (out_dir / "traces.md").write_text(render_md(name, traces))
    with open(out_dir / "sheet_template.csv", "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(COLUMNS)
        w.writerows([t["id"], " ".join(map(str, t["nums"])), t["target"], "", "", "", "", ""] for t in traces)
    meta = {"name": name, "seed": args.seed, "n": args.n, "tags": args.tags, "probe": [str(p) for p in args.probe],
            "strata": {f"{s}/{k}": {"available": a, "drawn": d} for (s, k), (a, d) in sorted(counts.items())}}
    (out_dir / "sample.json").write_text(json.dumps(meta, indent=1) + "\n")


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="*", default=[], help="eval tags under --evals")
    ap.add_argument("--probe", nargs="*", type=Path, default=[], help="probe JSONL files (nums, target, completions)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=4705)
    ap.add_argument("--name", required=True, help="name of the annotation set (a new directory under --out-root)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--out-root", type=Path, default=data / "analysis" / "annotation")
    args = ap.parse_args(argv)
    if not args.tags and not args.probe:
        ap.error("give --tags or --probe")
    out_dir = args.out_root / args.name
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: choose another --name (an annotation set is never overwritten)")

    traces, counts = sample_traces(load_strata(args.evals, args.tags, args.probe), args.n, args.seed)
    if len(traces) < args.n:
        print(f"only {len(traces)} distinct traces available, fewer than --n {args.n}")
    write_set(out_dir, args.name, traces, args, counts)
    for (source, k), (available, drawn) in sorted(counts.items()):
        print(f"  {source:24} {k} numbers: {drawn:4d} of {available}")
    print(f"{len(traces)} traces -> {out_dir}")


if __name__ == "__main__":
    main()
