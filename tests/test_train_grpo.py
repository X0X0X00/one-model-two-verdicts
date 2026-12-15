import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from grpo_passk.countdown import COUNTDOWN_PARQUET, DEFAULT_PROMPT, EVAL_SPLIT, PROMPTS

ROOT = Path(__file__).resolve().parent.parent
QWEN = Path(os.environ.get("GRPO_PASSK_DATA", "/nonexistent")) / "models" / "Qwen3-0.6B"
needs_qwen = pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="no local Qwen3-0.6B")
_spec = importlib.util.spec_from_file_location("train_grpo", ROOT / "scripts" / "train_grpo.py")
train_grpo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train_grpo)


def test_import_stays_light():
    # trl imports vLLM; the script must only import it inside main()
    code = ("import importlib.util, sys; sys.path.insert(0, '.');"
            "s = importlib.util.spec_from_file_location('t', 'scripts/train_grpo.py');"
            "s.loader.exec_module(importlib.util.module_from_spec(s));"
            "print(sorted(m for m in ('vllm', 'trl', 'transformers', 'torch') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def parse(tmp_path, monkeypatch, *argv):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    return train_grpo.parse_args(["--run-name", "x", *argv])


def test_parse_args_defaults(tmp_path, monkeypatch):
    args = parse(tmp_path, monkeypatch)
    assert args.prompt_style == DEFAULT_PROMPT
    assert (args.micro_batch, args.max_completion_length, args.rollouts_per_step, args.num_generations) == (
        8, 1024, 256, 8)
    assert args.model == str(tmp_path / "models" / "Qwen3-0.6B")
    assert args.output_root == str(tmp_path / "runs")
    assert (args.loss_type, args.no_vllm_is) == ("grpo", False)
    assert parse(tmp_path, monkeypatch, "--prompt-style", "direct").prompt_style == "direct"
    for bad in (["--prompt-style", "chatty"], ["--micro-batch", "7"], ["--num-generations", "6"],
                ["--loss-type", "bnpo"]):
        with pytest.raises(SystemExit):
            parse(tmp_path, monkeypatch, *bad)


def test_loss_type_and_vllm_is_reach_grpo_config(tmp_path, monkeypatch):
    def config(*argv):  # --cpu: transformers builds no bf16 config on a machine without a GPU
        return train_grpo.make_config(parse(tmp_path, monkeypatch, "--cpu", *argv), tmp_path / "x")

    default = config()
    assert (default.loss_type, default.vllm_importance_sampling_correction) == ("grpo", True)
    for loss in ("dapo", "dr_grpo"):
        assert config("--loss-type", loss).loss_type == loss
    assert config("--no-vllm-is").vllm_importance_sampling_correction is False
    a, b = default.to_dict(), config("--loss-type", "dapo", "--no-vllm-is").to_dict()
    assert {k for k in a if a[k] != b[k]} == {"loss_type", "vllm_importance_sampling_correction"}


def make_ckpt(run, step, complete=True, optimizer=True):
    d = run / f"checkpoint-{step}"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_text("w")
    if optimizer:
        (d / "optimizer.pt").write_text("adam")
    if complete:
        (d / "trainer_state.json").write_text("{}")
    return d


def test_last_complete_checkpoint(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    assert train_grpo.last_complete_checkpoint(run) is None
    for step in (9, 50, 100):
        make_ckpt(run, step)
    make_ckpt(run, 150, complete=False)
    (run / "checkpoint-200").write_text("not a directory")
    (run / "checkpoint-final").mkdir()
    assert [p.name for p in train_grpo.checkpoints(run)] == [
        "checkpoint-9", "checkpoint-50", "checkpoint-100", "checkpoint-150"]   # by number, not by name
    assert train_grpo.last_complete_checkpoint(run) == run / "checkpoint-100"
    assert "checkpoint-150" in capsys.readouterr().out

    only_partial = tmp_path / "partial"
    make_ckpt(only_partial, 50, complete=False)
    assert train_grpo.last_complete_checkpoint(only_partial) is None


def test_prune_optimizer_states(tmp_path):
    run = tmp_path / "run"
    make_ckpt(run, 50, complete=False)
    assert train_grpo.prune_optimizer_states(run) == []          # nothing a resume could use: keep everything
    for step in (100, 150):
        make_ckpt(run, step)
    make_ckpt(run, 200, complete=False)                          # a save cut short
    removed = train_grpo.prune_optimizer_states(run)
    assert sorted(f.parent.name for f in removed) == ["checkpoint-100", "checkpoint-200", "checkpoint-50"]
    assert [p.name for p in run.glob("checkpoint-*/optimizer.pt")] == ["optimizer.pt"]
    assert (run / "checkpoint-150" / "optimizer.pt").is_file()
    assert len(list(run.glob("checkpoint-*/model.safetensors"))) == 4
    assert train_grpo.prune_optimizer_states(run) == []


def test_run_config_records_prompt_and_split(tmp_path, monkeypatch):
    config = train_grpo.run_config(parse(tmp_path, monkeypatch, "--prompt-style", "direct"))
    assert config["prompt"] == PROMPTS["direct"]
    assert config["eval_split"]["sha256"] == hashlib.sha256(EVAL_SPLIT.read_bytes()).hexdigest()
    assert train_grpo.config_diff(json.loads(json.dumps(config)), config) == {}


def test_config_diff(tmp_path, monkeypatch):
    old = train_grpo.run_config(parse(tmp_path, monkeypatch, "--model", "/mnt/data/zhenhao/grpo-passk/models/Qwen3-0.6B"))
    moved = train_grpo.run_config(parse(
        tmp_path / "other", monkeypatch, "--model", "/workspace/grpo-passk/models/Qwen3-0.6B/", "--micro-batch", "4",
        "--report-to", "wandb", "--vllm-gpu-memory-utilization", "0.5"))
    assert moved["args"]["output_root"] != old["args"]["output_root"]
    assert train_grpo.config_diff(old, moved) == {}

    assert train_grpo.config_diff(old, train_grpo.run_config(parse(tmp_path, monkeypatch, "--beta", "0.04"))) == {
        "beta": (0.0, 0.04)}
    diff = train_grpo.config_diff(old, train_grpo.run_config(parse(tmp_path, monkeypatch, "--prompt-style", "direct")))
    assert set(diff) == {"prompt_style", "prompt"}
    diff = train_grpo.config_diff(old, train_grpo.run_config(parse(tmp_path, monkeypatch, "--model", "/x/Qwen3-1.7B")))
    assert diff == {"model": ("Qwen3-0.6B", "Qwen3-1.7B")}
    edited = json.loads(json.dumps(old))
    edited["prompt"] += " Be brief."
    edited["eval_split"]["sha256"] = "0" * 64
    assert set(train_grpo.config_diff(old, edited)) == {"prompt", "eval_split_sha256"}


# args of runs/len2k-s1/run_config.json, written on 11/20 before --loss-type and --no-vllm-is existed (the run was
# still training when they were added)
LEN2K_S1_ARGS = {
    "run_name": "len2k-s1", "model": "/mnt/data/zhenhao/grpo-passk/models/Qwen3-0.6B", "prompt_style": "reason",
    "beta": 0.0, "num_generations": 8, "temperature": 1.0, "rollouts_per_step": 256, "micro_batch": 4,
    "max_steps": 400, "save_steps": 50, "learning_rate": 1e-06, "epsilon": 0.2, "max_completion_length": 2048,
    "seed": 1, "vllm_gpu_memory_utilization": 0.3, "report_to": "none",
    "output_root": "/mnt/data/zhenhao/grpo-passk/runs", "max_train_rows": None, "cpu": False}


def test_config_diff_fills_flags_added_later(tmp_path, monkeypatch):
    old = {"args": LEN2K_S1_ARGS, "prompt": PROMPTS["reason"],
           "eval_split": {"path": "/home/zhenhao/grpo-passk/splits/countdown_eval.jsonl",
                          "sha256": hashlib.sha256(EVAL_SPLIT.read_bytes()).hexdigest()}}
    assert not set(train_grpo.ADDED_ARGS) & set(old["args"])
    command = ["--run-name", "len2k-s1", "--max-completion-length", "2048", "--micro-batch", "4", "--seed", "1"]

    def diff(*argv):
        return train_grpo.config_diff(old, train_grpo.run_config(parse(tmp_path, monkeypatch, *command, *argv)))

    assert diff() == {}                                           # the lane's own command: a restart resumes
    assert diff("--loss-type", "dapo") == {"loss_type": ("grpo", "dapo")}
    assert diff("--no-vllm-is") == {"no_vllm_is": (False, True)}
    assert diff("--seed", "2") == {"seed": (1, 2)}


def test_bad_flags_fail_before_heavy_imports(tmp_path):
    code = ("import importlib.util, sys; sys.path.insert(0, '.');"
            "s = importlib.util.spec_from_file_location('t', 'scripts/train_grpo.py');"
            "t = importlib.util.module_from_spec(s); s.loader.exec_module(t)\n"
            "try: t.main(['--run-name', 'x', '--micro-batch', '7'])\n"
            "except SystemExit: print(sorted(m for m in ('vllm', 'trl', 'torch') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "GRPO_PASSK_DATA": str(tmp_path)})
    assert out.stdout.strip() == "[]"


def test_log_lines_callback(tmp_path):
    log_lines, _ = train_grpo.make_callbacks(tmp_path)
    path = tmp_path / "log_history.jsonl"
    path.write_text("".join(json.dumps({"loss": x, "step": s}) + "\n" for x, s in [(1, 1), (2, 2), (3, 3), (9, 3)]))
    # resume from checkpoint-2 after a crash at step 3: the crashed attempt's step-3 lines must go
    state = SimpleNamespace(is_world_process_zero=True, global_step=2,
                            log_history=[{"loss": 1, "step": 1}, {"loss": 2, "step": 2}])
    log_lines.on_train_begin(None, state, None)
    state.global_step = 3
    log_lines.on_log(None, state, None, logs={"loss": 4.0})
    log_lines.on_log(None, state, None, logs={"train_runtime": 5.0})        # the summary shares the last step
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines == [{"loss": 1, "step": 1}, {"loss": 2, "step": 2}, {"loss": 4.0, "step": 3},
                     {"train_runtime": 5.0, "step": 3}]

    other = SimpleNamespace(is_world_process_zero=False, global_step=0, log_history=[])
    log_lines.on_train_begin(None, other, None)
    log_lines.on_log(None, other, None, logs={"loss": 0.0})
    assert len(path.read_text().splitlines()) == 4


def test_prune_callback_main_process_only(tmp_path):
    for step in (50, 100):
        make_ckpt(tmp_path, step)
    _, prune = train_grpo.make_callbacks(tmp_path)
    prune.on_save(SimpleNamespace(should_save=False), None, None)
    assert len(list(tmp_path.glob("checkpoint-*/optimizer.pt"))) == 2
    prune.on_save(SimpleNamespace(should_save=True), None, None)
    assert [p.parent.name for p in tmp_path.glob("checkpoint-*/optimizer.pt")] == ["checkpoint-100"]


_LOAD = ("import importlib.util, os, signal, sys;"
         "s = importlib.util.spec_from_file_location('t', 'scripts/train_grpo.py');"
         "t = importlib.util.module_from_spec(s); s.loader.exec_module(t)\n")
# main(), then the heavy modules it imported
THEN_MODULES = _LOAD + ("try: t.main(sys.argv[1:])\n"
                        "finally: print(sorted(m for m in ('vllm', 'trl', 'torch') if m in sys.modules))")
# main() with a callback that kills the process, as kill -9 would, when optimizer step 4 begins
KILLED_IN_STEP_4 = _LOAD + ("from transformers import TrainerCallback\n"
                            "class Kill(TrainerCallback):\n"
                            "    def on_step_begin(self, args, state, control, **kwargs):\n"
                            "        if state.global_step == 3: os.kill(os.getpid(), signal.SIGKILL)\n"
                            "callbacks = t.make_callbacks\n"
                            "t.make_callbacks = lambda run_dir: callbacks(run_dir) + [Kill()]\n"
                            "t.main(sys.argv[1:])")


def script(data, *argv, code=None):
    """scripts/train_grpo.py in a process of its own, as a queue line runs it; code stands in for the script."""
    cmd = [sys.executable, "-c", code] if code else [sys.executable, "scripts/train_grpo.py"]
    env = {**os.environ, "GRPO_PASSK_DATA": str(data), "PYTHONPATH": str(ROOT), "TMPDIR": str(data),
           "HF_HOME": str(data / "hf"), "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}
    return subprocess.run([*cmd, *map(str, argv)], cwd=ROOT, capture_output=True, text=True, env=env)


def snapshot(run):
    """Every path under a run directory with its size and modification time."""
    return {str(p.relative_to(run)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(run.rglob("*"))}


def test_finished_run_returns_before_heavy_imports(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "x"
    make_ckpt(run, 50, optimizer=False)
    last = make_ckpt(run, 100, optimizer=False)                  # pruned after its eval: no resume could use it
    (last / "trainer_state.json").write_text(json.dumps({"global_step": 100}))
    assert train_grpo.checkpoint_step(last) == 100
    config = train_grpo.run_config(parse(tmp_path, monkeypatch, "--max-steps", "100"))
    del config["args"]["loss_type"], config["args"]["no_vllm_is"]                # a run from before the two flags
    (run / "run_config.json").write_text(json.dumps(config))
    before = snapshot(run)

    out = script(tmp_path, "--run-name", "x", "--max-steps", 100, code=THEN_MODULES)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.splitlines() == [f"{last} already has 100 of 100 steps: nothing to train", "[]"]
    # another experiment under the finished run's name is refused as before, and as fast
    out = script(tmp_path, "--run-name", "x", "--max-steps", 100, "--loss-type", "dapo", code=THEN_MODULES)
    assert out.returncode == 1 and "other settings {'loss_type': ('grpo', 'dapo')}" in out.stderr, out.stderr[-2000:]
    assert out.stdout.strip() == "[]" and snapshot(run) == before


def test_copied_checkpoint_is_not_a_finished_run(tmp_path):
    # what scripts/continue_from.sh leaves: checkpoint-400 in a new run directory and nothing else. With --max-steps
    # at its default of 400 that is not a finished run (rc 0 would put the queue line into .done with nothing trained)
    run = tmp_path / "runs" / "x"
    last = make_ckpt(run, 400)
    (last / "trainer_state.json").write_text(json.dumps({"global_step": 400}))
    before = snapshot(run)
    for flags in ([], ["--max-steps", 300]):
        out = script(tmp_path, "--run-name", "x", *flags, code=THEN_MODULES)
        assert out.returncode == 1 and out.stdout.strip() == "[]", out.stderr[-2000:]
        assert out.stderr.strip().endswith(
            f"{last} has 400 steps and {run} has no run_config.json: a copied checkpoint that was never trained on is "
            "not a finished run; pass --max-steps above 400")
        assert snapshot(run) == before


def test_unfinished_run_goes_on_to_the_resume(tmp_path, monkeypatch, capsys):
    # needs no model: a run whose newest complete checkpoint is short of --max-steps is not reported as finished. It
    # goes on to the resume, which stops here at the missing optimizer.pt
    run = tmp_path / "runs" / "x"
    last = make_ckpt(run, 50, optimizer=False)
    (last / "trainer_state.json").write_text(json.dumps({"global_step": 50}))
    config = train_grpo.run_config(parse(tmp_path, monkeypatch, "--max-steps", "100"))
    (run / "run_config.json").write_text(json.dumps(config))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(GRPOTrainer=None, __version__="0"))  # trl imports vLLM
    monkeypatch.setenv("WANDB_PROJECT", "grpo-passk")  # main() sets it when it is missing
    with pytest.raises(SystemExit, match=re.escape(f"{last} has no optimizer.pt: resuming would restart Adam")):
        train_grpo.main(["--run-name", "x", "--max-steps", "100"])
    assert "nothing to train" not in capsys.readouterr().out
    assert json.loads((run / "run_config.json").read_text()) == config


@needs_qwen
def test_tiny_dapo_run_killed_resumed_rerun(tmp_path):
    """The three processes of a queue line and its retries on a tiny random Qwen3 (CPU, about 35 s): a 4-step
    --loss-type dapo run killed as step 4 begins, the same command again (resumes from checkpoint-2), and once more
    (finished: returns at once and writes nothing)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(QWEN)
    cfg.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 16, "layer_types": ["full_attention"] * 2})
    tiny = tmp_path / "tiny-qwen3"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(tiny)
    AutoTokenizer.from_pretrained(QWEN).save_pretrained(tiny)
    parquet = tmp_path / COUNTDOWN_PARQUET
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table({"nums": [[i + 1, i + 2, i + 3] for i in range(32)],
                             "target": [i + 100 for i in range(32)]}), parquet)
    command = ["--cpu", "--run-name", "tiny", "--model", tiny, "--loss-type", "dapo", "--max-steps", 4,
               "--save-steps", 2, "--rollouts-per-step", 4, "--micro-batch", 2, "--num-generations", 2,
               "--max-completion-length", 8]
    run = tmp_path / "runs" / "tiny"

    def logged_steps():
        return [json.loads(line)["step"] for line in (run / "log_history.jsonl").read_text().splitlines()]

    out = script(tmp_path, *command, code=KILLED_IN_STEP_4)
    assert out.returncode == -signal.SIGKILL, out.stderr[-2000:]
    assert [p.name for p in train_grpo.checkpoints(run)] == ["checkpoint-2"] and logged_steps() == [1, 2, 3]
    assert not (run / "log_history.json").exists()
    config = json.loads((run / "run_config.json").read_text())
    assert (config["args"]["loss_type"], config["args"]["no_vllm_is"]) == ("dapo", False)
    assert set(config["versions"]) == {"torch", "transformers", "trl"} and all(config["versions"].values())

    out = script(tmp_path, *command)
    assert out.returncode == 0, out.stderr[-2000:]
    assert f"resuming from {run / 'checkpoint-2'}" in out.stdout
    assert [p.name for p in train_grpo.checkpoints(run)] == ["checkpoint-2", "checkpoint-4"]
    assert [p.parent.name for p in run.glob("checkpoint-*/optimizer.pt")] == ["checkpoint-4"]
    assert train_grpo.checkpoint_step(run / "checkpoint-4") == 4
    assert logged_steps() == [1, 2, 3, 4, 4]                     # step 3 once; the summary shares the last step
    assert [e["step"] for e in json.loads((run / "log_history.json").read_text())] == [1, 2, 3, 4, 4]
    assert torch.load(run / "checkpoint-4" / "training_args.bin", weights_only=False).loss_type == "dapo"
    assert json.loads((run / "run_config.json").read_text()) == config

    before = snapshot(run)
    out = script(tmp_path, *command)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.splitlines() == [f"{run / 'checkpoint-4'} already has 4 of 4 steps: nothing to train"]
    assert snapshot(run) == before                               # the old code trained step 5 and saved checkpoint-5
