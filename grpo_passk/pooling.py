"""Pool evals of one sampler that differ only in the seed: one sample of n = the sum of their n.

Eight n = 256 evals of the base (base, base-s1 .. base-s7) are 2048 independent samples per problem, so the counts add
up and pass@k of the sum is the unbiased estimator at n = 2048. Pooled in memory, nothing is written: per problem c,
c_lenient, truncated and the outcome mixes are summed and mean_tokens is weighted by n.

Refused: tags that differ in model, prompt, problem file, problem list, derived cut (cap_curve.py) or any sampling
setting but the seed, a repeated seed (the same seed repeats the same samples), and a tag that is itself pooled on
disk (scripts/pool_counts.py) among several: its seeds would count twice, so list its source tags instead.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from grpo_passk.countdown import OUTCOMES

SUMMED = ("c", "c_lenient", "truncated")
MIXES = ("outcomes", "outcomes_lenient")
SCORE_KEY = {"strict": "c", "lenient": "c_lenient"}
DERIVED_SAME = ("kind", "cap", "source_max_tokens", "tokenizer")  # what a cut must share to pool (cap_curve.py)


def settings(meta):
    """Everything that shapes a sample except the seed."""
    sampling = {k: v for k, v in (meta.get("sampling") or {}).items() if k != "seed"}
    derived = {k: v for k, v in (meta.get("derived") or {}).items() if k in DERIVED_SAME}
    return {"model": meta.get("model"), "prompt": meta.get("prompt"),
            "eval_split": (meta.get("eval_split") or {}).get("sha256"),
            "problems": [p["index"] for p in meta["problems"]], "sampling": sampling, "derived": derived}


def label(tags):
    """The name of a pooled group in reports: the first tag, and how many more."""
    return tags[0] if len(tags) == 1 else f"{tags[0]}+{len(tags) - 1}"


def pool(metas, tags):
    """One counts.json dict from several (same order as tags); a single tag is returned as it is."""
    if len(metas) == 1:
        return metas[0]
    if pooled := [t for t, m in zip(tags, metas) if "pooled_from" in m]:
        raise SystemExit(f"cannot pool {', '.join(tags)}: {', '.join(pooled)} is itself pooled (pool_counts.py); "
                         f"list its source tags instead")
    first = settings(metas[0])
    for tag, meta in zip(tags[1:], metas[1:]):
        other = settings(meta)
        if diff := [k for k in first if other[k] != first[k]]:
            raise SystemExit(f"cannot pool {tags[0]} and {tag}: they differ in {', '.join(diff)}")
    seeds = [(m.get("sampling") or {}).get("seed") for m in metas]
    if len(set(map(str, seeds))) < len(seeds):
        raise SystemExit(f"cannot pool {', '.join(tags)}: repeated sampling seed in {seeds}")
    n = sum(m["n"] for m in metas)
    summed = [k for k in SUMMED if all(k in p for m in metas for p in m["problems"])]
    mixes = [k for k in MIXES if all(k in p for m in metas for p in m["problems"])]
    rows = []
    for ps in zip(*(m["problems"] for m in metas), strict=True):
        row = {"index": ps[0]["index"], "n_nums": ps[0]["n_nums"]} | {k: sum(p[k] for p in ps) for k in summed}
        for k in mixes:
            mix = sum((Counter(p[k]) for p in ps), Counter())
            row[k] = {o: mix[o] for o in OUTCOMES}
        row["mean_tokens"] = sum(p["mean_tokens"] * m["n"] for p, m in zip(ps, metas)) / n
        rows.append(row)
    out = {k: v for k, v in metas[0].items() if k != "problems"}
    out |= {"n": n, "pooled_from": list(tags), "sampling": (metas[0].get("sampling") or {}) | {"seed": seeds},
            "problems": rows}
    return out


def load(evals, tags):
    """counts.json of evals/<tag> for one tag, or the pool of several."""
    tags = [tags] if isinstance(tags, str) else list(tags)
    metas = [json.loads((Path(evals) / t / "counts.json").read_text()) for t in tags]
    meta = pool(metas, tags)
    return meta | {"tag": label(tags), "tags": tags}


def arrays(meta, score="strict"):
    """(correct counts, number counts, mean generated tokens) per problem, as numpy arrays."""
    key = SCORE_KEY[score]
    if any(key not in p for p in meta["problems"]):
        raise SystemExit(f"{meta.get('tag')} has no {key}: it was sampled before sample_eval.py stored the {score} "
                         f"score. Resample it, or use --score strict.")
    rows = meta["problems"]
    return (np.array([p[key] for p in rows]), np.array([p["n_nums"] for p in rows]),
            np.array([p["mean_tokens"] for p in rows], dtype=float))


def strata(n_nums):
    """Masks for all problems and each number count present (a subset may hold only one count)."""
    n_nums = np.asarray(n_nums)
    masks = {"all": np.ones(len(n_nums), bool), "3_numbers": n_nums == 3, "4_numbers": n_nums == 4}
    return {name: m for name, m in masks.items() if m.any()}
