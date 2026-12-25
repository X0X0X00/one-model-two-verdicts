#!/usr/bin/env python
"""GRPO on Countdown with TRL. The defaults are the main run; flags cover the ablations.

python scripts/train_grpo.py --run-name main
python scripts/train_grpo.py --run-name beta0.04 --beta 0.04
python scripts/train_grpo.py --run-name g16 --num-generations 16   # same rollouts per step, half the prompts
python scripts/train_grpo.py --run-name direct --prompt-style direct
python scripts/train_grpo.py --run-name dapo --loss-type dapo      # TRL's default loss instead of the per-response mean

Writes $GRPO_PASSK_DATA/runs/<run-name>/: checkpoint-50, -100, ..., -400, run_config.json (args, prompt text, eval
split sha256), log_history.jsonl (one line per log entry as it happens, so a crash keeps the logs), log_history.json at
the end. Each start or resume first rewrites the .jsonl from the checkpoint's history, so steps a resume redoes are not
listed twice (deduplicating by step instead would drop the last step's metrics: the final summary line shares its step).

Running the same command again resumes from the newest complete checkpoint (one with trainer_state.json, which
Trainer writes last). When that checkpoint already has --max-steps steps the run is finished: the command prints one
line and returns before the imports, writing nothing (Trainer itself would train one more step and save it). A run
directory that holds such a checkpoint and no run_config.json is a copy made by continue_from.sh that was never trained
on, not a finished run: the command stops and asks for a larger --max-steps. A different experiment under the same
name is refused; output root, logging, vLLM memory and micro-batch may change, and the model counts by its directory
name, so a run can move to another machine.
TRL loads a model path in fp32 and trains with bf16 autocast, so a checkpoint is fp32 weights plus Adam state
(about 7 GB for 0.6B). After each save, optimizer.pt is deleted from all but the newest checkpoint: only a resume
needs it. Rollouts come from colocated vLLM in bf16.

torch, transformers and trl are imported in main(): trl imports vLLM, and the tests only need the helpers.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from grpo_passk.countdown import (DEFAULT_PROMPT, EVAL_SPLIT, PROMPTS, build_messages, countdown_reward, load_eval,
                                  load_rows, train_rows)

PROMPT_ROOM = 256  # tokens for the prompt in vLLM's context (Countdown prompts are 83-238, "reason" up to 103)
# Args a resume may change: where files go, where logs go, and memory knobs (micro-batch only splits the same batch).
NOT_COMPARED = ("output_root", "report_to", "vllm_gpu_memory_utilization", "micro_batch")
# Flags added after the first runs, with the setting those runs trained with: a run_config.json written before a flag
# existed lacks its key and still names the same experiment.
ADDED_ARGS = {"loss_type": "grpo", "no_vllm_is": False}
_CHECKPOINT = re.compile(r"checkpoint-(\d+)")


def parse_args(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default=str(data / "models" / "Qwen3-0.6B"))
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default=DEFAULT_PROMPT)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--num-generations", type=int, default=8, help="group size G")
    ap.add_argument("--temperature", type=float, default=1.0, help="rollout temperature")
    ap.add_argument("--rollouts-per-step", type=int, default=256,
                    help="completions per optimizer step, fixed across G (prompts per step = this / G)")
    ap.add_argument("--micro-batch", type=int, default=8,
                    help="completions per forward/backward pass (32 x 1024 tokens x 152k-vocab logits risks OOM)")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--learning-rate", type=float, default=1e-6)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--loss-type", choices=["grpo", "dapo", "dr_grpo"], default="grpo",
                    help="what the summed token losses are divided by: grpo = each response's own length (a "
                         "per-response token mean), dapo = the tokens of the whole batch, dr_grpo = rollouts x "
                         "--max-completion-length")
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.3)
    ap.add_argument("--no-vllm-is", action="store_true",
                    help="switch off TRL's vLLM importance-sampling correction (on by default)")
    ap.add_argument("--report-to", default="none", help="e.g. wandb (WANDB_PROJECT defaults to grpo-passk)")
    ap.add_argument("--output-root", default=str(data / "runs"))
    ap.add_argument("--max-train-rows", type=int, help="use only the first N training rows (CPU tests)")
    ap.add_argument("--cpu", action="store_true", help="tiny-model CPU check: no vLLM, no bf16")
    args = ap.parse_args(argv)
    if args.rollouts_per_step % args.num_generations or args.rollouts_per_step % args.micro_batch:
        ap.error("--rollouts-per-step must be divisible by --num-generations and --micro-batch")
    return args


def make_config(args, output_dir):
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=str(output_dir),
        run_name=args.run_name,
        seed=args.seed,
        # One optimizer step = one generation batch of rollouts_per_step completions (steps_per_generation defaults
        # to gradient_accumulation_steps), and one policy update per batch (num_iterations=1).
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.rollouts_per_step // args.micro_batch,
        num_generations=args.num_generations,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="constant",
        # The loss: per-response token mean, group-normalized advantage, clipped ratio, k3 KL to the initial model.
        # --loss-type changes the first part only: dapo and dr_grpo sum the token losses of a micro-batch and divide
        # by one number for all responses, so a response weighs in proportion to its length.
        loss_type=args.loss_type,
        scale_rewards="group",
        epsilon=args.epsilon,
        beta=args.beta,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        max_completion_length=args.max_completion_length,
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=not args.cpu,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_length=args.max_completion_length + PROMPT_ROOM,
        vllm_importance_sampling_correction=not args.no_vllm_is,
        use_cpu=args.cpu,
        bf16=not args.cpu,
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_steps=1,
        report_to=args.report_to,
    )


def run_config(args):
    return {"args": vars(args), "prompt": PROMPTS[args.prompt_style],
            "eval_split": {"path": str(EVAL_SPLIT), "sha256": hashlib.sha256(EVAL_SPLIT.read_bytes()).hexdigest()}}


def experiment(config):
    """The part of a run_config.json that a resume must match."""
    args = ADDED_ARGS | {k: v for k, v in config["args"].items() if k not in NOT_COMPARED}
    args["model"] = Path(args["model"]).name
    return args | {"prompt": config.get("prompt"), "eval_split_sha256": config.get("eval_split", {}).get("sha256")}


def config_diff(old, new):
    """{setting: (old, new)} for every experiment setting that differs; empty when a resume is safe."""
    old, new = experiment(old), experiment(new)
    return {k: (old.get(k), new.get(k)) for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)}


def checkpoints(run_dir):
    """checkpoint-N directories, oldest first by N."""
    found = [(int(m[1]), p) for p in Path(run_dir).iterdir() if (m := _CHECKPOINT.fullmatch(p.name)) and p.is_dir()]
    return [p for _, p in sorted(found)]


def last_complete_checkpoint(run_dir):
    """Newest checkpoint with trainer_state.json, the file Trainer._save_checkpoint writes after the weights and the
    optimizer. transformers' get_last_checkpoint takes the highest number even if a crash cut that save short."""
    for p in reversed(checkpoints(run_dir)):
        if (p / "trainer_state.json").is_file():
            return p
        print(f"warning: ignoring {p}: no trainer_state.json, its save did not finish")
    return None


def checkpoint_step(checkpoint):
    """Optimizer steps behind a checkpoint: global_step in its trainer_state.json, where Trainer resumes."""
    return json.loads((Path(checkpoint) / "trainer_state.json").read_text())["global_step"]


def prune_optimizer_states(run_dir):
    """Delete optimizer.pt (Adam moments, 2/3 of a checkpoint) everywhere but the checkpoint a resume would use.
    Returns the deleted paths."""
    keep = last_complete_checkpoint(run_dir)
    if keep is None:
        return []
    removed = [p / "optimizer.pt" for p in checkpoints(run_dir) if p != keep and (p / "optimizer.pt").is_file()]
    for f in removed:
        f.unlink()
    return removed


def make_callbacks(run_dir):
    from transformers import TrainerCallback

    path = Path(run_dir) / "log_history.jsonl"

    class LogLines(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:  # the resumed checkpoint's history; drops lines of steps redone from here
                path.write_text("".join(json.dumps(e) + "\n" for e in state.log_history))

        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero:
                with open(path, "a") as f:
                    f.write(json.dumps({**logs, "step": state.global_step}) + "\n")

    class PruneOptimizerStates(TrainerCallback):
        # Trainer calls on_save right after _save_checkpoint, which ends with trainer_state.json (transformers 5.9).
        def on_save(self, args, state, control, **kwargs):
            if args.should_save:
                for f in prune_optimizer_states(run_dir):
                    print(f"deleted {f}")

    return [LogLines(), PruneOptimizerStates()]


def main(argv=None):
    args = parse_args(argv)  # before the imports below (~12 s): --help and bad flags answer at once
    output_dir = Path(args.output_root) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Also before the imports: a refused run name and a finished run answer at once.
    config_path = output_dir / "run_config.json"
    config = run_config(args)
    if config_path.exists():
        diff = config_diff(json.loads(config_path.read_text()), config)
        if diff:
            raise SystemExit(f"{output_dir} was started with other settings {diff}; use a new --run-name")
    last = last_complete_checkpoint(output_dir)
    if last and (done := checkpoint_step(last)) >= args.max_steps:  # Trainer would train step done + 1 and save it
        if not config_path.exists():  # scripts/continue_from.sh made this checkpoint; no run has started from it
            raise SystemExit(f"{last} has {done} steps and {output_dir} has no run_config.json: a copied checkpoint "
                             f"that was never trained on is not a finished run; pass --max-steps above {done}")
        print(f"{last} already has {done} of {args.max_steps} steps: nothing to train")
        return None

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from trl import GRPOTrainer

    os.environ.setdefault("WANDB_PROJECT", "grpo-passk")
    if not config_path.exists():
        config |= {"versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                                "trl": trl.__version__}}
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    if last:
        if not (last / "optimizer.pt").is_file():
            raise SystemExit(f"{last} has no optimizer.pt: resuming would restart Adam from zero")
        print(f"resuming from {last}")

    rows = train_rows(load_rows(os.environ["GRPO_PASSK_DATA"]), load_eval())
    if args.max_train_rows:
        rows = rows[: args.max_train_rows]
    dataset = Dataset.from_dict({
        "prompt": [build_messages(r["nums"], r["target"], args.prompt_style) for r in rows],
        "nums": [r["nums"] for r in rows],
        "target": [r["target"] for r in rows],
    })

    trainer = GRPOTrainer(model=args.model, reward_funcs=[countdown_reward], args=make_config(args, output_dir),
                          train_dataset=dataset, callbacks=make_callbacks(output_dir))
    trainer.train(resume_from_checkpoint=str(last) if last else None)  # the last step is always saved too
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1) + "\n")
    return trainer


if __name__ == "__main__":
    main()
