#!/usr/bin/env python
"""The prior null: a target-blind guesser that knows which templates solve Countdown problems (grpo_passk/templates.py).

python scripts/template_prior.py      # -> $GRPO_PASSK_DATA/analysis/template_prior.json (CPU, about a minute)
python scripts/template_prior.py --max-k 2048   # -> analysis/template_prior_k2048.json, for pooled tags

The template probabilities come from a sample of training problems (the eval problems are already removed from
them), so the eval set does not choose its own null. For each number count and every template over its slots
(every order, tree shape and operator, canonical up to reordering), the script finds the training and eval problems
the template solves. It writes, per eval problem, the prior null's hit rate (the prior mass of the templates that
solve it, which passk_report.py uses for above-luck coverage) and greedy_k, the length of the shortest prefix of
the greedy list that solves it. Per stratum it writes:
- prior_sampler: pass@k of k independent draws from the prior;
- greedy_list: the share of eval problems solved by the first k templates of the greedy training list (k distinct
  guesses that never look at the target);
- the most likely templates, and the first templates of the greedy list.
--max-k (default 256) sets how long the greedy list and the curves are; greedy_k is null for a problem the list does
not solve by then. The list is built one template at a time, so a longer list starts with the shorter one and the
rates do not change. Another --max-k writes to its own file name by default, so analysis/template_prior.json and the
reports made from it stay as they are.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from grpo_passk import passk
from grpo_passk.countdown import load_eval, load_rows, problem_key, train_rows
from grpo_passk.templates import (SLOTS, all_templates, effective_number, greedy_list, hit_matrix, prior_weights,
                                  show, slot_values)

K_MAX = 256
NAMES = {3: "3_numbers", 4: "4_numbers"}


def distinct_train(data):
    """One row per training problem (rows that only reorder the numbers are the same problem), by number count."""
    seen, out = set(), {3: [], 4: []}
    for r in train_rows(load_rows(data), load_eval()):
        key = problem_key(r["nums"], r["target"])
        if key not in seen:
            seen.add(key)
            out[len(r["nums"])].append(r)
    return out


def default_out(data, max_k):
    """analysis/template_prior.json at the default 256, analysis/template_prior_k<max_k>.json otherwise."""
    return data / "analysis" / ("template_prior.json" if max_k == K_MAX else f"template_prior_k{max_k}.json")


def stratum(width, train, problems, slots, rng, per_width, k_max=K_MAX):
    keys, trees = zip(*all_templates(width))
    pick = rng.choice(len(train), size=min(per_width, len(train)), replace=False)
    train_values = [slot_values(train[i]["nums"], slots) for i in pick]
    train_hits = hit_matrix(trees, train_values, [train[i]["target"] for i in pick])
    hits = hit_matrix(trees, [slot_values(p["nums"], slots) for p in problems], [p["target"] for p in problems])
    weights = prior_weights(train_hits)
    rates = weights @ hits
    order = greedy_list(train_hits, k_max)
    cover = np.zeros((k_max, len(problems)), dtype=bool)               # [k, problems]
    if order:
        cover[:len(order)] = np.logical_or.accumulate(hits[order], axis=0)
        cover[len(order):] = cover[len(order) - 1]
    ks = np.arange(1, k_max + 1)
    sampler = 1 - (1 - rates[:, None]) ** ks                         # [problems, k]
    top = np.argsort(-weights)[:10]
    summary = {
        "problems": len(problems), "train_problems": len(pick), "templates": len(keys),
        "templates_solving_train": int((train_hits.any(axis=1)).sum()),
        "effective_templates": effective_number(weights),
        "eval_solvable": float(hits.any(axis=0).mean()),
        "top": [{"template": show(trees[j]), "key": keys[j], "prior": float(weights[j]),
                 "solves_train": float(train_hits[j].mean()), "solves_eval": float(hits[j].mean())} for j in top],
        "greedy": [{"template": show(trees[j]), "key": keys[j], "cover_eval": float(cover[i].mean())}
                   for i, j in enumerate(order[:16])],
    }
    return rates, sampler, cover.T, summary


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-per-width", type=int, default=20000, help="training problems sampled per number count")
    ap.add_argument("--slots", choices=SLOTS, default="rank")
    ap.add_argument("--seed", type=int, default=4705)
    ap.add_argument("--max-k", type=int, default=K_MAX, help="length of the greedy list and reach of the curves")
    ap.add_argument("--out", type=Path, help="default: analysis/template_prior.json, or template_prior_k<max-k>.json")
    args = ap.parse_args(argv)
    if args.max_k < 1:
        ap.error("--max-k must be at least 1")
    args.out = args.out or default_out(data, args.max_k)

    rng = np.random.default_rng(args.seed)
    train, problems = distinct_train(data), load_eval()
    out = {"slots": args.slots, "seed": args.seed, "ks": passk.default_ks(args.max_k), "strata": {}, "problems": []}
    curves = {}
    for width, name in NAMES.items():
        group = [p for p in problems if len(p["nums"]) == width]
        rates, sampler, cover, summary = stratum(width, train[width], group, args.slots, rng, args.train_per_width,
                                                 args.max_k)
        curves[name] = (sampler, cover)
        first = [int(row.argmax()) + 1 if row.any() else None for row in cover]
        out["problems"] += [{"index": p["index"], "n_nums": width, "rate": float(r), "greedy_k": k}
                            for p, r, k in zip(group, rates, first)]
        out["strata"][name] = summary
    curves["all"] = tuple(np.vstack([curves[n][i] for n in NAMES.values()]) for i in range(2))
    for name, (sampler, cover) in curves.items():
        out["strata"].setdefault(name, {})
        out["strata"][name] |= {
            "prior_sampler": {k: float(sampler[:, k - 1].mean()) for k in out["ks"]},
            "greedy_list": {k: float(cover[:, k - 1].mean()) for k in out["ks"]},
            "prior_sampler_curve": sampler.mean(axis=0).tolist(), "greedy_list_curve": cover.mean(axis=0).tolist()}
    order = {p["index"]: i for i, p in enumerate(problems)}
    out["problems"].sort(key=lambda p: order[p["index"]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")

    print(f"-> {args.out}")
    for name in (*NAMES.values(), "all"):
        s = out["strata"][name]
        head = (f": {s['problems']} eval problems, {s['train_problems']} training problems, {s['templates']} "
                f"templates, effective {s['effective_templates']:.0f}") if "top" in s else ""
        print(f"\n{name}{head}")
        for label in ("prior_sampler", "greedy_list"):
            print(f"  {label:14}" + " ".join(f"@{k}={v:.3f}" for k, v in s[label].items()))
        for t in s.get("top", [])[:5]:
            print(f"  prior {t['prior']:.3f}  solves train {t['solves_train']:.3f} eval {t['solves_eval']:.3f}  "
                  f"{t['template']}")


if __name__ == "__main__":
    main()
