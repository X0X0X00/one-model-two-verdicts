#!/usr/bin/env python
"""Evaluate the checkpoints of one training run with sample_eval.py.

python scripts/eval_run.py --run-dir runs/main --steps 50 100 200 --n 64
python scripts/eval_run.py --run-dir runs/main --steps 400 --n 256
python scripts/eval_run.py --run-dir runs/main --steps 400 --n 2048 --indices-file gained.json --tag-prefix main-gained
python scripts/eval_run.py --run-dir runs/main --steps 400 --eval-file splits/countdown_eval_swap.jsonl \
    --tag-prefix main-swap

Each checkpoint runs in its own process, because vLLM does not hand its GPU memory back within one. Tags are
<prefix>-<step> (the prefix defaults to the run directory's name); a tag whose counts.json exists is skipped, so a
rerun picks up where the last one stopped, but only if it was sampled with the settings asked for now (n, prompt,
sampling, seed, backend, problem file, problem subset). Otherwise nothing runs: a resample with --n 2048
--indices-file, or of the problems of another --eval-file, needs its own --tag-prefix. The problem file is compared by
its sha256, and a counts.json from before the field existed counts as the fixed eval split. --prompt-style defaults to
the style the run was trained with (run_config.json); other options left unset take sample_eval.py's defaults. A
checkpoint counts only once its trainer_state.json exists (Trainer writes it last), so a save still in progress is not
evaluated. A relative --run-dir that does not exist here is looked up under $GRPO_PASSK_DATA. The last lines are one
summary per checkpoint.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from grpo_passk.countdown import PROMPTS, load_eval, split_sha256

SAMPLE_EVAL = Path(__file__).resolve().parent / "sample_eval.py"
sys.path.append(str(SAMPLE_EVAL.parent))
import sample_eval  # noqa: E402  (its defaults decide whether an existing eval is the one asked for)

PASSTHROUGH = ["n", "prompt_style", "temperature", "top_p", "max_tokens", "seed", "backend", "limit", "tokenizer",
               "indices_file", "gpu_memory_utilization", "eval_file"]
SAMPLING = ["temperature", "top_p", "max_tokens", "seed", "backend"]


def parse_args(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="runs/<name>: absolute, or relative to here or $GRPO_PASSK_DATA")
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--tag-prefix", help="default: the run directory's name")
    ap.add_argument("--output-root", default=str(data / "evals"))
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    sample = ap.add_argument_group("passed to sample_eval.py when set")
    sample.add_argument("--n", type=int)
    sample.add_argument("--prompt-style", choices=sorted(PROMPTS))
    sample.add_argument("--temperature", type=float)
    sample.add_argument("--top-p", type=float)
    sample.add_argument("--max-tokens", type=int)
    sample.add_argument("--seed", type=int)
    sample.add_argument("--backend", choices=["vllm", "hf"])
    sample.add_argument("--limit", type=int)
    sample.add_argument("--tokenizer")
    sample.add_argument("--indices-file")
    sample.add_argument("--gpu-memory-utilization", type=float)
    sample.add_argument("--eval-file")
    return ap.parse_args(argv)


def resolve_run_dir(path):
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = Path(os.environ["GRPO_PASSK_DATA"]) / path
    if not path.is_dir():
        raise SystemExit(f"no run directory {path}")
    return path


def train_prompt_style(run_dir):
    config = run_dir / "run_config.json"
    return json.loads(config.read_text())["args"].get("prompt_style") if config.exists() else None


def settings_diff(meta, cmd):
    """{setting: (in counts.json, asked for by cmd)} for every setting that differs."""
    a = sample_eval.parse_args(cmd[2:])
    subset = a.indices_file or a.limit is not None
    problems = load_eval(a.eval_file)
    asked = {"n": a.n, "prompt_style": a.prompt_style, **{k: getattr(a, k) for k in SAMPLING},
             "eval_split_sha256": sample_eval.eval_split(a.eval_file)["sha256"],
             "indices": [p["index"] for p in sample_eval.select_problems(problems, a.indices_file, a.limit)]
             if subset else None}
    sampling = meta.get("sampling", {})
    have = {"n": meta.get("n"), "prompt_style": meta.get("prompt", {}).get("style"),
            **{k: sampling.get(k) for k in SAMPLING}, "eval_split_sha256": split_sha256(meta),
            "indices": (meta.get("subset") or {}).get("indices")}
    return {k: (have[k], asked[k]) for k in asked if have[k] != asked[k]}


def command(args, checkpoint, tag):
    cmd = [sys.executable, str(SAMPLE_EVAL), "--model", str(checkpoint), "--tag", tag,
           "--output-root", args.output_root]
    for name in PASSTHROUGH:
        value = getattr(args, name)
        if value is not None:
            cmd += ["--" + name.replace("_", "-"), str(value)]
    return cmd


def summary(tag, counts_path):
    meta = json.loads(counts_path.read_text())
    problems, n = meta["problems"], meta["n"]
    total = len(problems) * n
    lenient = sum(p.get("c_lenient", 0) for p in problems) / total
    return (f"{tag}: step {meta.get('checkpoint_step')}, {len(problems)} problems x {n}, "
            f"pass@1 {sum(p['c'] for p in problems) / total:.3f} (lenient {lenient:.3f}), "
            f"pass@{n} {sum(p['c'] > 0 for p in problems) / len(problems):.3f}, "
            f"mean tokens {sum(p['mean_tokens'] for p in problems) / len(problems):.0f}, "
            f"truncated {sum(p['truncated'] for p in problems) / total:.3f}")


def main(argv=None):
    args = parse_args(argv)
    run_dir = resolve_run_dir(args.run_dir)
    args.prompt_style = args.prompt_style or train_prompt_style(run_dir)
    prefix = args.tag_prefix or run_dir.resolve().name
    plan = [(run_dir / f"checkpoint-{step}", f"{prefix}-{step}") for step in dict.fromkeys(args.steps)]
    counts = {tag: Path(args.output_root) / tag / "counts.json" for _, tag in plan}
    missing = [str(ckpt) for ckpt, tag in plan
               if not counts[tag].exists() and not (ckpt / "trainer_state.json").is_file()]
    if missing:
        raise SystemExit("missing or unfinished checkpoints (no trainer_state.json; nothing was run): "
                         + " ".join(missing))
    for ckpt, tag in plan:
        if counts[tag].exists():
            diff = settings_diff(json.loads(counts[tag].read_text()), command(args, ckpt, tag))
            if diff:
                raise SystemExit(f"{counts[tag]} was sampled with other settings {diff} (nothing was run); "
                                 "pass another --tag-prefix")

    done = []
    try:
        for ckpt, tag in plan:
            if counts[tag].exists():
                print(f"{tag}: {counts[tag]} exists, skipped")
                done.append(tag)
                continue
            cmd = command(args, ckpt, tag)
            print("$ " + shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            rc = subprocess.run(cmd).returncode
            if rc:
                raise SystemExit(f"{tag}: sample_eval.py exited with {rc}; the checkpoints after it were not run")
            done.append(tag)
    finally:
        for tag in done:
            print(summary(tag, counts[tag]))


if __name__ == "__main__":
    main()
