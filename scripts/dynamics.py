#!/usr/bin/env python
"""Training dynamics: what the training log says at each step, joined with the evals of each checkpoint; the runs
given together are training seeds of one setting and get a seed mean.

python scripts/dynamics.py --runs main main-s1 --out dynamics_main.json
python scripts/dynamics.py --runs main main-s1 --attempts-dir DIR --answers --ref base+base-s1 --out dynamics.json

Training side, from runs/<run>/log_history.jsonl (one row per optimizer step; the closing summary row is skipped, a
step logged twice by a resume keeps its last row): reward, the outcome shares (countdown/<outcome>), mean completion
length, clipped ratio (share of completions cut at the token cap), entropy, frac_reward_zero_std (groups with no
reward spread, which carry no gradient) and the importance weight of the vLLM correction (mean, min, max). The full
per-step series is kept; at each checkpoint step s the report also gives the mean over steps s - --window + 1 .. s,
since one step holds only 256 rollouts (about +-0.07 of batch noise in the reward).

Eval side: every evals/<tag>/counts.json whose model is runs/<run>/checkpoint-<step> (the step is the counts.json
checkpoint_step). Per stratum (all, 3 and 4 numbers), strict and lenient: pass@1, pass@64, pass@128 (k <= n) with
pointwise 95% problem-bootstrap CIs (shared indices, stratified by number count), the share of problems solved at
least once in the n samples (breadth by coverage), the truncated share and mean tokens; candidates per sample (mean
n_attempts) and P(some candidate hits) when --attempts-dir holds <tag>.npz of scripts/analyze_attempts.py; with
--answers, distinct final answers per problem among the n samples (extractor-free breadth, from samples.jsonl.gz;
comparable only at the same n; attempts.final_answer_strings: the strict final answer with all whitespace removed,
the definition of decision rule 6 that direct_shapes.py and search_diversity.py share; before 11/21 this script
collapsed whitespace instead of removing it). "all" gives the number counts the shares of --all-weights (default
245 : 255, decision rule 1; the median is the weighted median); counts are not reweighted. Tags on a subset of
problems or on another problem file are listed as skipped.

The primary series of a run is its evals at --temperature (0.6), eval seed --eval-seed (0), n --n (256), the run's
training token cap (or --eval-cap) and its prompt style; the other evals of a checkpoint (eval seeds, other caps or
temperatures) are listed next to it. The seed mean (mean, SD, min, max over runs) is taken at the checkpoint steps
where every run has a primary eval. --ref adds reference tag specs (a+b pools eval seeds), e.g. the base.
"""
import argparse
import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from grpo_passk import evalset, passk
from grpo_passk.attempts import final_answer_strings
from grpo_passk.countdown import OUTCOMES, split_sha256

TRAIN = {"reward": "reward", "mean_length": "completions/mean_length", "clipped_ratio": "completions/clipped_ratio",
         "entropy": "entropy", "frac_reward_zero_std": "frac_reward_zero_std",
         "is_mean": "sampling/importance_sampling_ratio/mean", "is_min": "sampling/importance_sampling_ratio/min",
         "is_max": "sampling/importance_sampling_ratio/max", "step_time": "step_time"} | \
        {f"share_{o}": f"countdown/{o}" for o in OUTCOMES}
EVAL_KS = (1, 64, 128)
CHECKPOINT = re.compile(r"/runs/(?P<run>[^/]+)/checkpoint-(?P<step>\d+)/?$")


def read_log(path):
    """{step: row} of the training steps of a log_history.jsonl (rows without a reward are summaries)."""
    rows = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if "reward" in r and "step" in r:
                    rows[int(r["step"])] = r
    return dict(sorted(rows.items()))


def train_series(rows):
    steps = list(rows)
    return {"steps": steps, "series": {name: [rows[s].get(key) for s in steps] for name, key in TRAIN.items()}}


def window_mean(series, s, window):
    """Mean of each training metric over steps s - window + 1 .. s (None when no step of the window is logged)."""
    steps = np.array(series["steps"])
    keep = (steps > s - window) & (steps <= s)
    out = {"steps_in_window": int(keep.sum())}
    for name, values in series["series"].items():
        v = np.array([x for x, k in zip(values, keep) if k and x is not None], dtype=float)
        out[name] = float(v.mean()) if v.size else None
    return out


def find_tags(evals):
    """{run: [(step, tag, meta)]} over every counts.json whose model is a run's checkpoint."""
    found = {}
    for path in sorted(Path(evals).glob("*/counts.json")):
        meta = json.loads(path.read_text())
        m = CHECKPOINT.search(str(meta.get("model") or ""))
        if m:
            step = meta.get("checkpoint_step")
            step = int(m["step"]) if step is None else int(step)
            found.setdefault(m["run"], []).append((step, path.parent.name, meta))
    return found


def distinct_answers(evals, tag, masks, index, n_nums, shares=passk.ALL_SHARES):
    """Per stratum: mean and median number of distinct final answers (attempts.final_answer_strings, strict) per
    problem; index is the eval index of each problem in the order of the masks."""
    per = {}
    with gzip.open(Path(evals) / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            per[r["index"]] = len({a for a in final_answer_strings(r["completions"]) if a is not None})
    out = {}
    for name, m in masks.items():
        have = np.array([int(i) in per for i in index]) & m
        v = np.array([per[int(i)] for i in index[have]], dtype=float)
        w = passk.mask_weights(n_nums, have, shares)
        out[name] = ({"mean": float(passk.wmean(v, w)),
                      "median": float(np.median(v)) if w is None else passk.weighted_median(v, w)} if v.size else None)
    return out


def attempts_stats(path, index, masks, n_nums, shares=passk.ALL_SHARES):
    """Per stratum: candidates per sample and P(some candidate hits), each sample weighing its problem's weight
    divided by the problem's samples (in one number count: the plain mean over samples)."""
    z = np.load(path)
    pos = {int(i): j for j, i in enumerate(index)}
    which = np.array([pos.get(int(i), -1) for i in z["index"]])
    if (which < 0).any():
        return None
    samples = np.bincount(which, minlength=len(index))
    out = {"file": str(path)}
    for name, m in masks.items():
        keep = m[which]
        w = passk.mask_weights(n_nums, m, shares)
        if w is None:
            v = None
        else:
            per_problem = np.zeros(len(index))
            per_problem[m] = w
            v = per_problem[which[keep]] / samples[which[keep]]
            v = v / v.sum()
        out[name] = {"candidates_per_sample": float(passk.wmean(z["n_attempts"][keep], v)),
                     "p_some_candidate_hits": float(passk.wmean(z["any_hit"][keep], v)), "samples": int(keep.sum())}
    return out


def eval_stats(s, idx, masks, ks=EVAL_KS, shares=passk.ALL_SHARES):
    """pass@k with pointwise 95% CIs, coverage, truncated share and tokens of one loaded set, per stratum."""
    out = {}
    for name, m in masks.items():
        sub = passk.subset(idx, m)
        w = passk.mask_weights(s["n_nums"], m, shares)
        row = {}
        for score, key in (("strict", "c"), ("lenient", "c_lenient")):
            c = s[key]
            if c is None:
                continue
            use = [k for k in ks if k <= s["n"]]
            mat = passk.per_problem(c[m], s["n"], use)
            lo, hi = passk.bootstrap_ci(mat, sub, weights=w)
            mean = passk.wmean(mat, w)
            row[score] = {"pass_at_k": {k: {"mean": float(mean[j]), "ci95": [float(lo[j]), float(hi[j])]}
                                        for j, k in enumerate(use)},
                          "solved_any": float(passk.wmean(c[m] > 0, w))}
        row["truncated"] = float(passk.wmean(s["truncated"][m] / s["n"], w))
        row["mean_tokens"] = float(passk.wmean(s["mean_tokens"][m], w))
        out[name] = row
    return out


def setting(meta):
    smp = meta.get("sampling") or {}
    return {"n": meta["n"], "temperature": smp.get("temperature"), "top_p": smp.get("top_p"),
            "max_tokens": smp.get("max_tokens"), "seed": smp.get("seed"),
            "prompt_style": (meta.get("prompt") or {}).get("style")}


def run_config(runs_dir, run):
    path = Path(runs_dir) / run / "run_config.json"
    return json.loads(path.read_text()).get("args", {}) if path.exists() else {}


def build(args):
    found = find_tags(args.evals)
    fixed = split_sha256()
    loaded, report = {}, {"window": args.window, "bootstrap": args.bootstrap, "seed": args.seed, "runs": {},
                          "skipped_tags": {}, "refs": {}}
    first = None

    def load(spec):
        nonlocal first
        if spec not in loaded:
            s = evalset.load(args.evals, spec, "strict")
            if first is None:
                first = s
            loaded[spec] = evalset.align([first, s])[1]
        return loaded[spec]

    for run in args.runs:
        cfg = run_config(args.runs_dir, run)
        log = Path(args.runs_dir) / run / "log_history.jsonl"
        series = train_series(read_log(log)) if log.exists() else {"steps": [], "series": {}}
        cap = args.eval_cap or cfg.get("max_completion_length")
        style = cfg.get("prompt_style")
        checkpoints = {}
        for step, tag, meta in sorted(found.get(run, []), key=lambda x: (x[0], x[1])):
            if meta.get("subset"):
                report["skipped_tags"][tag] = f"subset of the eval split ({len(meta['problems'])} problems)"
                continue
            if split_sha256(meta) != fixed:
                report["skipped_tags"][tag] = "sampled on another problem file"
                continue
            st = setting(meta)
            primary = (st["temperature"] == args.temperature and st["seed"] == args.eval_seed and st["n"] == args.n
                       and st["max_tokens"] == cap and (style is None or st["prompt_style"] == style))
            cp = checkpoints.setdefault(step, {"step": step, "primary": None, "evals": {}})
            cp["evals"][tag] = {"setting": st}
            if primary and cp["primary"] is None:
                cp["primary"] = tag
        report["runs"][run] = {"config": {k: cfg.get(k) for k in ("prompt_style", "beta", "num_generations",
                                                                  "max_completion_length", "seed", "max_steps")},
                               "primary_setting": {"temperature": args.temperature, "seed": args.eval_seed,
                                                   "n": args.n, "max_tokens": cap, "prompt_style": style},
                               "train": series, "checkpoints": checkpoints}
    for run, r in report["runs"].items():
        for cp in r["checkpoints"].values():
            for tag in cp["evals"]:
                load(tag)
    for spec in args.ref or []:
        load(spec)
    if first is None:
        return report
    masks = evalset.strata(first["n_nums"])
    if args.all_weights and (unshared := sorted(set(first["n_nums"].tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    report["all_weights"] = passk.describe_shares(first["n_nums"], args.all_weights)
    idx = passk.bootstrap_indices(len(first["counts"]), args.bootstrap, args.seed, groups=first["n_nums"])
    stats = {}

    def stats_of(spec):
        if spec not in stats:
            s = loaded[spec]
            stats[spec] = eval_stats(s, idx, masks, shares=args.all_weights)
            if args.attempts_dir and "+" not in spec and (args.attempts_dir / f"{spec}.npz").exists():
                a = attempts_stats(args.attempts_dir / f"{spec}.npz", s["index"], masks, s["n_nums"], args.all_weights)
                if a:
                    stats[spec]["attempts"] = a
            if args.answers and "+" not in spec and (args.evals / spec / "samples.jsonl.gz").exists():
                stats[spec]["distinct_answers"] = distinct_answers(args.evals, spec, masks, s["index"], s["n_nums"],
                                                                   args.all_weights)
        return stats[spec]

    for run, r in report["runs"].items():
        for step, cp in r["checkpoints"].items():
            cp["train_window"] = window_mean(r["train"], step, args.window) if r["train"]["steps"] else None
            for tag, e in cp["evals"].items():
                e |= stats_of(tag)
    for spec in args.ref or []:
        report["refs"][spec] = {"setting": loaded[spec]["sampling"] | {"n": loaded[spec]["n"]}} | stats_of(spec)
    report["seed_mean"] = seed_mean(report["runs"], masks)
    return report


def flat(cp, stratum):
    """The numbers of one checkpoint's primary eval and training window, as name -> value."""
    out = dict((cp.get("train_window") or {}))
    out.pop("steps_in_window", None)
    if cp["primary"]:
        e = cp["evals"][cp["primary"]][stratum]
        for score in ("strict", "lenient"):
            if score in e:
                out |= {f"{score}_pass@{k}": v["mean"] for k, v in e[score]["pass_at_k"].items()}
                out[f"{score}_solved_any"] = e[score]["solved_any"]
        out |= {"truncated": e["truncated"], "mean_tokens": e["mean_tokens"]}
        a = cp["evals"][cp["primary"]].get("attempts", {}).get(stratum)
        if a:
            out |= {"candidates_per_sample": a["candidates_per_sample"],
                    "p_some_candidate_hits": a["p_some_candidate_hits"]}
        d = (cp["evals"][cp["primary"]].get("distinct_answers") or {}).get(stratum)
        if d:
            out["distinct_answers_mean"] = d["mean"]
    return out


def seed_mean(runs, masks):
    """Per stratum and checkpoint step where every run has a primary eval: mean, SD, min, max over the runs."""
    steps = sorted(set.intersection(*[{s for s, cp in r["checkpoints"].items() if cp["primary"]}
                                      for r in runs.values()])) if runs else []
    out = {"runs": list(runs), "steps": steps, "strata": {}}
    for name in masks:
        rows = {}
        for s in steps:
            vals = [flat(r["checkpoints"][s], name) for r in runs.values()]
            keys = set.intersection(*[set(v) for v in vals])
            row = {}
            for key in sorted(keys):
                x = np.array([v[key] for v in vals], dtype=float)
                if np.isnan(x).any():
                    continue
                row[key] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
                            "min": float(x.min()), "max": float(x.max()), "S": len(x)}
            rows[s] = row
        out["strata"][name] = rows
    return out


COLS = [("reward", "reward", "{:.2f}"), ("share_correct", "corr", "{:.2f}"), ("share_no_answer", "noans", "{:.2f}"),
        ("mean_length", "len", "{:.0f}"), ("clipped_ratio", "clip", "{:.2f}"), ("entropy", "ent", "{:.3f}"),
        ("frac_reward_zero_std", "zstd", "{:.2f}"), ("is_mean", "IS", "{:.2f}"), ("strict_pass@1", "p@1", "{:.3f}"),
        ("strict_pass@64", "p@64", "{:.3f}"), ("strict_pass@128", "p@128", "{:.3f}"),
        ("strict_solved_any", "solved", "{:.3f}"), ("truncated", "trunc", "{:.2f}"),
        ("candidates_per_sample", "cand", "{:.1f}"), ("distinct_answers_mean", "dist", "{:.1f}")]


def _row(values, fmt=lambda v: v):
    return "".join(f"{(f.format(fmt(values[k])) if values.get(k) is not None else '-'):>8}" for k, _, f in COLS)


def show(report, stratum):
    print(f"training metrics: mean over the {report['window']} steps up to each checkpoint; evals: primary series, "
          f"{stratum}, strict")
    header = f"{'step':>6}" + "".join(f"{h:>8}" for _, h, _ in COLS)
    for run, r in report["runs"].items():
        print(f"\n{run} {r['config']} primary eval {r['primary_setting']}")
        print(header + "  tag (other evals)")
        for s, cp in sorted(r["checkpoints"].items()):
            if stratum not in next(iter(cp["evals"].values()), {stratum: 0}):
                stratum = "all"
            others = [t for t in cp["evals"] if t != cp["primary"]]
            print(f"{s:>6}" + _row(flat(cp, stratum)) + f"  {cp['primary'] or '-'}"
                  + (f" ({', '.join(others)})" if others else ""))
    sm = report.get("seed_mean", {})
    if sm.get("steps") and len(sm["runs"]) > 1:
        print(f"\nseed mean over {', '.join(sm['runs'])} (range in the JSON)")
        print(header)
        for s in sm["steps"]:
            row = sm["strata"][stratum][s]
            print(f"{s:>6}" + _row({k: v["mean"] for k, v in row.items()}))
    for spec, r in report.get("refs", {}).items():
        e = r[stratum]["strict"]
        print(f"ref {spec} (n {r['setting']['n']}): " + " ".join(f"pass@{k} {v['mean']:.3f}"
                                                                 for k, v in e["pass_at_k"].items())
              + f" solved {e['solved_any']:.3f} truncated {r[stratum]['truncated']:.2f}")
    if report["skipped_tags"]:
        print("skipped: " + ", ".join(f"{t} ({why})" for t, why in report["skipped_tags"].items()))


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run names, read as training seeds of one setting")
    ap.add_argument("--window", type=int, default=25, help="training steps averaged up to each checkpoint")
    ap.add_argument("--temperature", type=float, default=0.6, help="temperature of the primary eval series")
    ap.add_argument("--eval-seed", type=int, default=0, help="eval seed of the primary eval series")
    ap.add_argument("--n", type=int, default=256, help="samples per problem of the primary eval series")
    ap.add_argument("--eval-cap", type=int, help="token cap of the primary eval series (default: the training cap)")
    ap.add_argument("--attempts-dir", type=Path, help="directory of analyze_attempts.py <tag>.npz files")
    ap.add_argument("--answers", action="store_true", help="count distinct final answers from samples.jsonl.gz")
    ap.add_argument("--ref", nargs="*", help="reference tag specs (a+b pools eval seeds), e.g. the base")
    ap.add_argument("--show", default="4_numbers", help="stratum printed on stdout (the JSON has all)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--runs-dir", type=Path, default=data / "runs")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist()) + "\n")
    show(report, args.show)
    return report


if __name__ == "__main__":
    main()
