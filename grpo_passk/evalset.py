"""Per-problem counts of one eval tag, or of several eval seeds of one model summed in memory ("base+base-s1+...").

load(evals, spec) reads evals/<tag>/counts.json for each tag of the spec. Tags joined by "+" are pooled: their n and
their per-problem counts (strict and lenient correct, truncated) are summed, which is exact for pass@k because the
samples are independent draws of the same model. Pooling is refused when the tags differ in model, prompt, eval split,
problem list or any sampling setting other than the seed, or when a seed repeats (the same seed repeats the samples),
or when one of several tags is itself pooled on disk (scripts/pool_counts.py; list its source tags instead).
align() puts several loaded sets in the problem order of the first one and refuses sets with other problems.
recipe() reads the training recipe of a checkpoint (runs/<run>/run_config.json next to the checkpoint directory) and
recipe_differences() lists what differs between the runs given as training seeds: seeds are replicates of one recipe
(plan A09: main, main-s1 and long-s2..s4 at G 8, beta 0), and G, beta, loss or cap are ablation contrasts, not seeds.
"""
import json
from pathlib import Path

import numpy as np

FIELDS = {"strict": "c", "lenient": "c_lenient"}


def _read(evals, tag):
    path = Path(evals) / tag / "counts.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    return json.loads(path.read_text())


def _setting(meta):
    return {k: v for k, v in (meta.get("sampling") or {}).items() if k != "seed"}


def exists(evals, spec):
    """True when every tag of the spec has a counts.json."""
    return all((Path(evals) / t / "counts.json").exists() for t in spec.split("+"))


def load(evals, spec, score="strict"):
    """dict with tag (the spec), tags, n, index, n_nums, counts (by score), c, c_lenient (None if absent), truncated,
    mean_tokens (n-weighted), seeds, sampling, model, checkpoint_step, prompt, subset, eval_split."""
    tags = spec.split("+")
    metas = [_read(evals, t) for t in tags]
    if len(tags) > 1 and (pooled := [t for t, m in zip(tags, metas) if "pooled_from" in m]):
        raise SystemExit(f"cannot pool {spec}: {', '.join(pooled)} is itself pooled (pool_counts.py); list its source "
                         f"tags instead")
    first = metas[0]
    checks = {"model": lambda m: m.get("model"), "prompt": lambda m: m.get("prompt"),
              "eval split": lambda m: (m.get("eval_split") or {}).get("sha256"),
              "problems": lambda m: [p["index"] for p in m["problems"]],
              "sampling settings": _setting}
    for what, f in checks.items():
        bad = [t for t, m in zip(tags, metas) if f(m) != f(first)]
        if bad:
            raise SystemExit(f"cannot pool {spec}: {', '.join(bad)} differ from {tags[0]} in {what}")
    seeds = [(m.get("sampling") or {}).get("seed") for m in metas]
    if len(tags) > 1 and len(set(seeds)) < len(seeds):
        raise SystemExit(f"cannot pool {spec}: repeated eval seed in {seeds} (the same seed repeats the samples)")

    def summed(key):
        return np.sum([[p[key] for p in m["problems"]] for m in metas], axis=0).astype(int)

    has_lenient = all("c_lenient" in p for m in metas for p in m["problems"])
    if score not in FIELDS:
        raise ValueError(f"score is one of {sorted(FIELDS)}, got {score}")
    if score == "lenient" and not has_lenient:
        raise SystemExit(f"{spec} has no c_lenient: sampled before sample_eval.py stored the lenient score")
    n = sum(m["n"] for m in metas)
    out = {"tag": spec, "tags": tags, "n": n, "seeds": seeds,
           "index": np.array([p["index"] for p in first["problems"]]),
           "n_nums": np.array([p["n_nums"] for p in first["problems"]]),
           "c": summed("c"), "c_lenient": summed("c_lenient") if has_lenient else None,
           "truncated": summed("truncated"),
           "mean_tokens": np.sum([[p["mean_tokens"] * m["n"] for p in m["problems"]] for m in metas], axis=0) / n,
           "sampling": _setting(first) | {"seed": seeds if len(tags) > 1 else seeds[0]},
           "model": first.get("model"), "checkpoint_step": first.get("checkpoint_step"), "prompt": first.get("prompt"),
           "subset": first.get("subset"), "eval_split": first.get("eval_split"), "score": score}
    out["counts"] = out[FIELDS[score]]
    return out


def strata(n_nums):
    """Masks for all problems and each number count present."""
    n_nums = np.asarray(n_nums)
    masks = {"all": np.ones(len(n_nums), bool), "3_numbers": n_nums == 3, "4_numbers": n_nums == 4}
    return {name: m for name, m in masks.items() if m.any()}


ARRAYS = ("index", "n_nums", "c", "c_lenient", "truncated", "mean_tokens", "counts")


def restrict(s, index):
    """The rows of a loaded set for the given eval indices, in that order (SystemExit when one is missing)."""
    pos = {int(i): j for j, i in enumerate(s["index"])}
    missing = [int(i) for i in index if int(i) not in pos]
    if missing:
        raise SystemExit(f"{s['tag']} has no problem with eval index {missing[:5]}")
    take = np.array([pos[int(i)] for i in index], dtype=int)
    return s | {k: s[k][take] for k in ARRAYS if s.get(k) is not None}


def align(sets):
    """The loaded sets in the problem order of the first; SystemExit when one holds other problems."""
    order = sets[0]["index"]
    out = [sets[0]]
    for s in sets[1:]:
        if sorted(s["index"].tolist()) != sorted(order.tolist()):
            raise SystemExit(f"{s['tag']} was not sampled on the same problems as {sets[0]['tag']}")
        out.append(restrict(s, order))
    return out


# run_config.json args that do not change what a run learns: the name, the seed (that is what replicates vary), how
# long it runs and how often it saves (a long run's step 400 is a short run's), and engineering knobs.
RECIPE_IGNORE = ("run_name", "seed", "max_steps", "save_steps", "micro_batch", "vllm_gpu_memory_utilization",
                 "report_to", "output_root", "cpu")
RECIPE_DEFAULTS = {"loss_type": "grpo", "no_vllm_is": False}  # what train_grpo.py did before these flags existed


def recipe(model_path):
    """{"run": run directory, "args": the recipe} of a trained checkpoint (runs/<run>/checkpoint-N), or None when the
    model is not a checkpoint with a run_config.json (the base model)."""
    if not model_path or not Path(model_path).name.startswith("checkpoint-"):
        return None
    config = Path(model_path).parent / "run_config.json"
    if not config.exists():
        return None
    meta = json.loads(config.read_text())
    args = {k: v for k, v in (meta.get("args") or {}).items() if k not in RECIPE_IGNORE}
    for k, v in RECIPE_DEFAULTS.items():
        if args.get(k) is None:
            args[k] = v
    return {"run": str(Path(model_path).parent), "args": args | {"prompt": meta.get("prompt")}}


def recipe_differences(models):
    """{key: {run: value}} of the recipe keys on which the training runs behind the given checkpoint paths differ
    (checkpoints without a run_config.json are left out); empty when they are replicates of one recipe."""
    recipes = [r for r in map(recipe, models) if r is not None]
    keys = sorted({k for r in recipes for k in r["args"]})
    out = {}
    for k in keys:
        values = {r["run"]: r["args"].get(k) for r in recipes}
        if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
            out[k] = values
    return out
