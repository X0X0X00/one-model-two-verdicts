#!/usr/bin/env python
"""Check the setup without touching a GPU. Set PYTHONPATH and GRPO_PASSK_DATA (see README) and run fetch_assets.py
and make_split.py first.

1. versions, data, the non-thinking chat template, GRPOConfig defaults the main run overrides;
2. two TRL GRPO steps on a tiny random Qwen3 with a reward that varies, so the loss and KL are real numbers;
3. the project pipeline on that tiny model: train_grpo.py --cpu (rerun, config guard, logs, optimizer pruning) ->
   sample_eval.py / eval_run.py --backend hf -> passk_report.py (strict and lenient) -> plot_passk.py ->
   analyze_attempts.py -> push_hf.py --dry-run. base_logprob.py needs correct samples, which a random tiny model does
   not write; tests/test_misc_scripts.py covers it with a fake eval.

vLLM generation is only imported here; it needs a GPU, so the first GPU run is its first real test.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import transformers
import trl
import vllm
from datasets import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from vllm import LLM, SamplingParams  # noqa: F401  (import check only)

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ["GRPO_PASSK_DATA"])
MODEL = DATA / "models" / "Qwen3-0.6B"

# GRPOConfig fields the main run relies on, and the value it needs where TRL's default differs.
PLAN = {
    "num_generations": 8,
    "epsilon": 0.2,
    "beta": 0.0,
    "temperature": 1.0,
    "max_completion_length": 1024,
    "learning_rate": 1e-6,
    "lr_scheduler_type": "constant",
    "loss_type": "grpo",
    "scale_rewards": "group",
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": True,
    "vllm_mode": "colocate",
    "chat_template_kwargs": {"enable_thinking": False},
}


def check_versions():
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), visible GPUs {torch.cuda.device_count()}")
    print(f"vllm {vllm.__version__}, trl {trl.__version__}, transformers {transformers.__version__}")


def check_data():
    manifest = json.loads((DATA / "data" / "manifest.json").read_text())
    rows = {f["file"]: f["rows"] for d in manifest["datasets"].values() for f in d["files"]}
    assert rows["data/countdown/data/train-00000-of-00001.parquet"] == 490364, rows
    assert rows["data/gsm8k/main/test-00000-of-00001.parquet"] == 1319, rows
    print(f"data ok: {rows}")


def check_chat_template(tok):
    messages = [{"role": "user", "content": "hi"}]
    off = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    on = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert off.endswith("<think>\n\n</think>\n\n") and not on.endswith("</think>\n\n"), (off, on)
    print("chat template ok: enable_thinking=False prefills an empty think block")


def check_config_fields():
    fields = GRPOConfig.__dataclass_fields__
    missing = [k for k in PLAN if k not in fields]
    assert not missing, f"GRPOConfig has no {missing}"
    for k, want in PLAN.items():
        default = fields[k].default
        print(f"  {k:24} default {default!r:12} needed {want!r}{'' if default == want else '  <- must be set'}")


def make_tiny(tok, tmp):
    cfg = AutoConfig.from_pretrained(MODEL)
    cfg.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 16, "layer_types": ["full_attention"] * 2})
    tiny = tmp / "tiny-qwen3"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(tiny)
    tok.save_pretrained(tiny)
    return tiny


def check_tiny_grpo(tok, tiny, tmp):
    prompts = [{"prompt": [{"role": "user", "content": f"Using [1, 2, {i}], make {i + 3}."}]} for i in range(8)]

    def reward(completions, **_):
        return [float(i % 2) for i in range(len(completions))]

    args = GRPOConfig(
        output_dir=str(tmp / "out"), use_cpu=True, max_steps=2, per_device_train_batch_size=4, num_generations=4,
        max_completion_length=8, loss_type="grpo", beta=0.04, temperature=1.0, top_k=0, top_p=1.0,
        chat_template_kwargs={"enable_thinking": False}, report_to="none", save_strategy="no", logging_steps=1,
    )
    trainer = GRPOTrainer(model=str(tiny), reward_funcs=[reward], args=args, train_dataset=Dataset.from_list(prompts),
                          processing_class=tok)
    loss = trainer.train().training_loss
    assert math.isfinite(loss), loss
    kl = [e["kl"] for e in trainer.state.log_history if "kl" in e]
    assert kl and all(math.isfinite(x) for x in kl), trainer.state.log_history
    print(f"tiny GRPO ok on CPU: 2 steps, loss {loss:.4f}, kl {kl}")


def run(script, *args, tmp):
    cmd = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    print("$", " ".join(cmd[1:]))
    out = subprocess.run(cmd, capture_output=True, text=True, env=os.environ | {"TMPDIR": str(tmp), "OMP_NUM_THREADS": "2"})
    if out.returncode:
        raise subprocess.CalledProcessError(out.returncode, cmd, out.stdout, out.stderr[-3000:])
    return out.stdout


def check_pipeline(tiny, tmp):
    runs, evals, analysis = tmp / "runs", tmp / "evals", tmp / "analysis"
    train = ["train_grpo.py", "--cpu", "--run-name", "tiny", "--model", tiny, "--output-root", runs,
             "--max-train-rows", 64, "--max-steps", 3, "--save-steps", 2, "--rollouts-per-step", 8, "--micro-batch", 4,
             "--num-generations", 4, "--max-completion-length", 16, "--beta", 0.04]
    run(*train, tmp=tmp)
    run_dir = runs / "tiny"
    ckpts = sorted(p.name for p in run_dir.glob("checkpoint-*"))
    assert ckpts == ["checkpoint-2", "checkpoint-3"], ckpts
    assert not (run_dir / "checkpoint-2" / "optimizer.pt").exists() and (run_dir / "checkpoint-3" / "optimizer.pt").exists()
    logs = json.loads((run_dir / "log_history.json").read_text())
    steps = [e for e in logs if "countdown/no_answer" in e]
    assert len(steps) == 3 and all("kl" in e and "entropy" in e for e in steps), logs
    lines = [json.loads(x) for x in (run_dir / "log_history.jsonl").read_text().splitlines()]
    assert lines == logs, "log_history.jsonl differs from log_history.json"
    config = json.loads((run_dir / "run_config.json").read_text())
    assert config["args"]["prompt_style"] == "reason" and "step by step" in config["prompt"], config
    # the same command again finds the run finished and trains nothing; a changed setting under the same name is
    # refused, a changed micro-batch (memory, not the experiment) is not
    mtime = (run_dir / "checkpoint-3" / "model.safetensors").stat().st_mtime
    rerun = [2 if i and train[i - 1] == "--micro-batch" else x for i, x in enumerate(train)]
    out = run(*rerun, tmp=tmp)
    assert "nothing to train" in out and "checkpoint-3" in out, out[-2000:]
    assert sorted(p.name for p in run_dir.glob("checkpoint-*")) == ckpts, "the rerun trained on"
    assert (run_dir / "checkpoint-3" / "model.safetensors").stat().st_mtime == mtime, "the rerun retrained"
    try:
        run(*train[:-1], 0.0, tmp=tmp)
        raise AssertionError("a changed config under the same run name was not refused")
    except subprocess.CalledProcessError as e:
        assert "other settings" in e.stderr, e.stderr

    # 3 three-number and 3 four-number problems, so every stratum is exercised
    split = [json.loads(x) for x in (ROOT / "splits" / "countdown_eval.jsonl").read_text().splitlines()]
    pick = [p["index"] for p in split if len(p["nums"]) == 3][:3] + [p["index"] for p in split if len(p["nums"]) == 4][:3]
    indices = tmp / "indices.json"
    indices.write_text(json.dumps(pick))
    common = ["--backend", "hf", "--tokenizer", tiny, "--n", 8, "--max-tokens", 16, "--indices-file", indices,
              "--output-root", evals]
    for tag, extra in [("base", []), ("base-s1", ["--seed", 1]), ("base-t1", ["--temperature", 1.0, "--top-p", 1.0]),
                       ("base-direct", ["--prompt-style", "direct"])]:
        run("sample_eval.py", "--model", tiny, "--tag", tag, *common, *extra, tmp=tmp)
    out = run("eval_run.py", "--run-dir", run_dir, "--steps", 2, 3, *common, tmp=tmp)
    again = run("eval_run.py", "--run-dir", run_dir, "--steps", 2, 3, *common, tmp=tmp)
    assert "skip" in again.lower(), again[-2000:]
    counts = json.loads((evals / "tiny-3" / "counts.json").read_text())
    assert counts["sampling"]["top_k"] == 0 and len(counts["problems"]) == 6, counts["sampling"]
    assert all("c_lenient" in p for p in counts["problems"]), counts["problems"][0]

    analysis.mkdir()
    nulls = analysis / "template_null"
    for score in ("strict", "lenient"):
        run("template_null.py", "--tags", "base", "tiny-3", "--evals", evals, "--score", score, "--out-dir", nulls,
            tmp=tmp)
    assert (nulls / "tiny-3.json").exists() and (nulls / "tiny-3.lenient.json").exists()
    for score in ("strict", "lenient"):
        report = analysis / f"report_{score}.json"
        print(run("passk_report.py", "--base", "base", "--base2", "base-s1", "--kernel-base", "base-t1",
                  "--models", "tiny-2", "tiny-3", "--evals", evals, "--bootstrap", 50, "--score", score,
                  "--template-null", nulls, "--valid-k", 4, "--gained-out", analysis / "gained.json",
                  "--out", report, tmp=tmp), end="")
        r = json.loads(report.read_text())
        vs = r["models"]["tiny-3"]["vs_ref"]
        assert r["score"] == score and set(r["strata"]) == {"all", "3_numbers", "4_numbers"}, r["strata"]
        assert vs["ks"] == [1, 2, 4, 8] and "gained" in vs["strata"]["all"] and "noise_floor" in r, vs["strata"]["all"]
        assert "above_luck" in r["models"]["tiny-3"]["coverage"]["4_numbers"], r["models"]["tiny-3"]["coverage"]
        assert "own" in r["nulls"]["tiny-3"] and "valid_only" in r and (analysis / "gained.json").exists(), r["nulls"]
    print(run("compute_matched.py", "--reason", "base", "--direct", "base-direct", "--evals", evals, "--bootstrap", 50,
              tmp=tmp), end="")
    run("plot_passk.py", analysis / "report_strict.json", "--out-dir", analysis / "plots", tmp=tmp)
    pngs = sorted(p.name for p in (analysis / "plots").glob("*.png"))
    assert {"passk_curves.png", "d_k.png", "steps.png", "kernel.png"} <= set(pngs), pngs
    run("analyze_attempts.py", "--tags", "base", "tiny-3", "--evals", evals, "--out-dir", analysis / "attempts", tmp=tmp)
    assert (analysis / "attempts" / "tiny-3.json").exists() and (analysis / "attempts" / "tiny-3.npz").exists()
    run("decompose.py", "--base", "base", "--models", "tiny-3", "--attempts-dir", analysis / "attempts", "--bootstrap", 50,
        "--out", analysis / "decompose.json", tmp=tmp)
    assert "tiny-3" in json.loads((analysis / "decompose.json").read_text())["models"]
    out = run("push_hf.py", "--repo", "nobody/dry-run", "--data-root", tmp, "runs/tiny", "evals/tiny-3", "--dry-run",
              tmp=tmp)
    assert "optimizer.pt" not in out and "model.safetensors" in out, out[-2000:]
    print("pipeline ok on CPU: train (3 steps, rerun, config guard, logs, pruning) -> sample + eval_run -> "
          "template nulls -> report (strict, lenient) -> compute-matched -> plots -> attempts -> decompose -> backup "
          "dry-run")


def main():
    check_versions()
    check_data()
    tok = AutoTokenizer.from_pretrained(MODEL)
    check_chat_template(tok)
    print("GRPOConfig:")
    check_config_fields()
    torch.set_num_threads(2)
    tmp = Path(tempfile.mkdtemp(prefix="smoke_", dir=DATA / "tmp"))
    try:
        tiny = make_tiny(tok, tmp)
        check_tiny_grpo(tok, tiny, tmp)
        check_pipeline(tiny, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
