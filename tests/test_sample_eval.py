import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from grpo_passk import floor
from grpo_passk.countdown import CORRECT, EVAL_SPLIT, MALFORMED, NO_ANSWER, PROMPTS, load_eval

ROOT = Path(__file__).resolve().parent.parent
SWAP = ROOT / "splits" / "countdown_eval_swap.jsonl"
QWEN = Path(os.environ.get("GRPO_PASSK_DATA", "/nonexistent")) / "models" / "Qwen3-0.6B"
needs_qwen = pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="no local Qwen3-0.6B")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sample_eval = load_script("sample_eval")
eval_run = load_script("eval_run")


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN)


@needs_qwen
@pytest.mark.parametrize("style", sorted(PROMPTS))
def test_prompt_ids(tokenizer, style):
    problems = load_eval()[:2]
    for p, ids in zip(problems, sample_eval.prompt_ids(tokenizer, problems, style), strict=True):
        text = tokenizer.decode(ids)
        user = PROMPTS[style].format(nums=p["nums"], target=p["target"])
        assert text == f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@needs_qwen
def test_stop_token_ids(tmp_path):
    assert sample_eval.stop_token_ids(QWEN) == [151645, 151643]
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 7}))
    assert sample_eval.stop_token_ids(tmp_path) == [7]


@pytest.mark.parametrize("path, step", [
    ("runs/main/checkpoint-50", 50), ("runs/main/checkpoint-400/", 400), ("models/Qwen3-0.6B", None),
    ("runs/main/checkpoint-50-merged", None), ("runs/checkpoint-50/model", None)])
def test_checkpoint_step(path, step):
    assert sample_eval.checkpoint_step(path) == step


def test_score_strict_and_lenient():
    p = {"index": 3, "nums": [44, 19, 35], "target": 98}
    completions = [("<answer>44 + 19 + 35</answer>", 1024, False),  # stop token sampled as the last allowed token
                   ("so \\boxed{44 + 19 + 35}", 1024, True),
                   ("<answer>44 \\times 1 + 19 + 35 = 98</answer>", 20, False),
                   ("<answer>44 + 19 + 35 = 98</answer>", 5, False), ("no idea", 7, False)]
    row, record = sample_eval.score(p, completions)
    assert record["outcomes"] == [CORRECT, NO_ANSWER, MALFORMED, MALFORMED, NO_ANSWER]
    assert record["outcomes_lenient"][0] == record["outcomes_lenient"][1] == record["outcomes_lenient"][3] == CORRECT
    assert record["outcomes_lenient"][4] == NO_ANSWER
    assert (row["c"], row["c_lenient"], row["truncated"]) == (1, 3, 1)
    assert record["truncated"] == [False, True, False, False, False] and record["lengths"][:2] == [1024, 1024]
    assert row["outcomes"][NO_ANSWER] == 2 and sum(row["outcomes"].values()) == 5
    assert row["outcomes_lenient"][CORRECT] == 3 and sum(row["outcomes_lenient"].values()) == 5


def test_select_problems(tmp_path):
    problems = load_eval()
    picked = [problems[600]["index"], problems[5]["index"], problems[600]["index"]]
    path = tmp_path / "idx.json"
    path.write_text(json.dumps(picked))
    assert sample_eval.select_problems(problems, path) == [problems[5], problems[600]]   # eval split order
    assert sample_eval.select_problems(problems, path, limit=1) == [problems[5]]
    assert sample_eval.select_problems(problems, None, limit=3) == problems[:3]
    path.write_text(json.dumps([problems[0]["index"], -1]))
    with pytest.raises(SystemExit, match="not in the eval split"):
        sample_eval.select_problems(problems, path)


def test_run_meta(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    idx = tmp_path / "idx.json"
    args = sample_eval.parse_args(["--model", str(tmp_path / "runs/main/checkpoint-200"), "--tag", "t", "--backend",
                                   "hf", "--prompt-style", "direct", "--max-tokens", "700", "--indices-file", str(idx)])
    problems = load_eval()[:2]
    meta = sample_eval.run_meta(args, problems, [1, 2])
    assert meta["checkpoint_step"] == 200
    assert meta["prompt"] == {"style": "direct", "template": PROMPTS["direct"], "enable_thinking": False}
    assert meta["sampling"]["max_tokens"] == 700 and meta["sampling"]["max_model_len"] == 956
    assert meta["sampling"]["stop_token_ids"] == [1, 2] and meta["sampling"]["top_k"] == 0
    env = meta["environment"]
    assert env["torch"] and env["transformers"] and "vllm" not in env
    assert "gpu" in env and env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert meta["subset"] == {"indices_file": str(idx.resolve()), "limit": None,
                              "indices": [p["index"] for p in problems]}
    args = sample_eval.parse_args(["--model", "m", "--tag", "t"])
    assert args.max_tokens == 1024 and args.prompt_style == "reason"
    assert sample_eval.run_meta(args, problems, [1])["subset"] is None


def test_sample_vllm_call(monkeypatch):
    """No GPU here: a stand-in vllm module records what sample_vllm passes and returns canned outputs."""
    seen = {}

    class LLM:
        def __init__(self, **kwargs):
            seen["llm"] = kwargs

        def generate(self, prompts, params):
            seen["prompts"], seen["params"] = prompts, params
            out = [SimpleNamespace(text="a", token_ids=[1, 2, 3], finish_reason="stop"),
                   SimpleNamespace(text="b", token_ids=[4, 5, 6], finish_reason="length")]
            return [SimpleNamespace(outputs=out) for _ in prompts]

    vllm, inputs = ModuleType("vllm"), ModuleType("vllm.inputs")
    vllm.LLM, vllm.SamplingParams, inputs.TokensPrompt = LLM, dict, lambda prompt_token_ids: prompt_token_ids
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    args = sample_eval.parse_args(["--model", "ckpt", "--tag", "t", "--n", "2", "--max-tokens", "3",
                                   "--tokenizer", "tok"])
    assert sample_eval.sample_vllm(args, [[5, 6], [7]], [151645, 151643]) == [[("a", 3, False), ("b", 3, True)]] * 2
    assert seen["prompts"] == [[5, 6], [7]]
    assert seen["llm"] | {"gpu_memory_utilization": None} == {
        "model": "ckpt", "tokenizer": "tok", "generation_config": "tok", "dtype": "bfloat16", "seed": 0,
        "max_model_len": 3 + sample_eval.PROMPT_ROOM, "gpu_memory_utilization": None}
    assert seen["params"] == {"n": 2, "temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0,
                              "repetition_penalty": 1.0, "max_tokens": 3, "stop_token_ids": [151645, 151643]}


def make_tiny(path):
    """A random 2-layer Qwen3 whose own generation_config.json stops elsewhere than the base model's."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(QWEN)
    cfg.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 16, "layer_types": ["full_attention"] * 2})
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = 11
    model.save_pretrained(path)
    return path


@needs_qwen
def test_hf_backend_tiny(tmp_path):
    tiny = make_tiny(tmp_path / "checkpoint-7")
    sample_eval.main(["--backend", "hf", "--model", str(tiny), "--tokenizer", str(QWEN), "--tag", "tiny", "--n", "2",
                      "--limit", "2", "--max-tokens", "8", "--output-root", str(tmp_path / "evals")])
    out = tmp_path / "evals" / "tiny"
    meta = json.loads((out / "counts.json").read_text())
    assert meta["checkpoint_step"] == 7 and meta["sampling"]["stop_token_ids"] == [151645, 151643]
    assert [p["index"] for p in meta["problems"]] == meta["subset"]["indices"] == [p["index"] for p in load_eval()[:2]]
    for p in meta["problems"]:
        assert sum(p["outcomes"].values()) == sum(p["outcomes_lenient"].values()) == 2
        assert p["c_lenient"] >= p["c"] and 1 <= p["mean_tokens"] <= 8
    with gzip.open(out / "samples.jsonl.gz", "rt") as f:
        records = [json.loads(line) for line in f]
    assert all(len(r["completions"]) == len(r["outcomes_lenient"]) == len(r["truncated"]) == 2 for r in records)
    assert all(n == 8 for r in records for n, t in zip(r["lengths"], r["truncated"]) if t)
    assert [p["truncated"] for p in meta["problems"]] == [sum(r["truncated"]) for r in records]
    assert sorted(f.name for f in out.iterdir()) == ["counts.json", "samples.jsonl.gz"]
    with pytest.raises(SystemExit, match="already has counts.json"):
        sample_eval.main(["--backend", "hf", "--model", str(tiny), "--tokenizer", str(QWEN), "--tag", "tiny",
                          "--output-root", str(tmp_path / "evals")])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_eval_file_default_and_record(monkeypatch):
    """The default is the fixed split, recorded as it was before the option existed; another file is recorded by its
    resolved path and its sha256."""
    fixed = {"path": str(EVAL_SPLIT), "sha256": sha256(EVAL_SPLIT)}
    args = sample_eval.parse_args(["--model", "m", "--tag", "t"])
    assert args.eval_file == str(EVAL_SPLIT)
    assert sample_eval.run_meta(args, load_eval()[:1], [1])["eval_split"] == sample_eval.eval_split(EVAL_SPLIT) == fixed
    monkeypatch.chdir(ROOT)
    args = sample_eval.parse_args(["--model", "m", "--tag", "t", "--eval-file", "splits/countdown_eval_swap.jsonl"])
    recorded = sample_eval.run_meta(args, load_eval(args.eval_file)[:1], [1])["eval_split"]
    assert recorded == {"path": str(SWAP), "sha256": sha256(SWAP)} and recorded["sha256"] != fixed["sha256"]


@needs_qwen
def test_eval_file_problems_are_prompted_and_scored(tmp_path, monkeypatch):
    """Every sample answers the twin's target: all correct on the twin file, none on the fixed split, where the same
    indices are the originals; the prompts ask for the target of the file that was sampled."""
    twins, prompts = load_eval(SWAP)[:3], {}

    def solve_twins(args, ids, tokenizer, stop_ids):
        prompts[args.tag] = [tokenizer.decode(i) for i in ids]
        answers = [next(text for text, value in floor.expressions(t["nums"]) if value == t["target"]) for t in twins]
        return [[(f"<answer>{a}</answer>", 9, False)] * args.n for a in answers]

    monkeypatch.setattr(sample_eval, "sample_hf", solve_twins)
    for tag, extra in (("swap", ["--eval-file", str(SWAP)]), ("fixed", [])):
        sample_eval.main(["--backend", "hf", "--model", "m", "--tokenizer", str(QWEN), "--tag", tag, "--n", "2",
                          "--limit", "3", "--output-root", str(tmp_path), *extra])
    swap, fixed = (json.loads((tmp_path / tag / "counts.json").read_text()) for tag in ("swap", "fixed"))
    assert [p["index"] for p in swap["problems"]] == [p["index"] for p in fixed["problems"]] == \
        [t["index"] for t in twins] == swap["subset"]["indices"]
    assert [p["c"] for p in swap["problems"]] == [2, 2, 2] and [p["c"] for p in fixed["problems"]] == [0, 0, 0]
    assert swap["eval_split"] == {"path": str(SWAP), "sha256": sha256(SWAP)}
    assert fixed["eval_split"] == {"path": str(EVAL_SPLIT), "sha256": sha256(EVAL_SPLIT)}
    for t, on_swap, on_fixed in zip(twins, prompts["swap"], prompts["fixed"], strict=True):
        assert f"{t['nums']}, write an arithmetic expression that equals {t['target']}. " in on_swap
        assert f"{t['nums']}, write an arithmetic expression that equals {t['orig_target']}. " in on_fixed


def test_eval_file_problems_are_sampled_without_a_tokenizer(tmp_path, monkeypatch):
    """The counts of the test above with no model directory on disk: main() samples and scores the problems of
    --eval-file, and the fixed split without it."""
    twins, sampled = load_eval(SWAP)[:3], {}

    def no_prompts(tokenizer, problems, style):
        sampled[len(sampled)] = [(p["index"], p["target"]) for p in problems]
        return [[1]] * len(problems)

    def solve_twins(args, ids, tokenizer, stop_ids):
        answers = [next(text for text, value in floor.expressions(t["nums"]) if value == t["target"]) for t in twins]
        return [[(f"<answer>{a}</answer>", 9, False)] * args.n for a in answers]

    monkeypatch.setattr(sample_eval, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: None))
    monkeypatch.setattr(sample_eval, "stop_token_ids", lambda path: [1])
    monkeypatch.setattr(sample_eval, "prompt_ids", no_prompts)
    monkeypatch.setattr(sample_eval, "sample_hf", solve_twins)
    for tag, extra in (("swap", ["--eval-file", str(SWAP)]), ("fixed", [])):
        sample_eval.main(["--backend", "hf", "--model", "m", "--tag", tag, "--n", "2", "--limit", "3",
                          "--output-root", str(tmp_path), *extra])
    swap, fixed = (json.loads((tmp_path / tag / "counts.json").read_text()) for tag in ("swap", "fixed"))
    assert [p["c"] for p in swap["problems"]] == [2, 2, 2] and [p["c"] for p in fixed["problems"]] == [0, 0, 0]
    assert sampled == {0: [(t["index"], t["target"]) for t in twins],
                       1: [(t["index"], t["orig_target"]) for t in twins]}
    assert swap["eval_split"]["sha256"] == sha256(SWAP) and fixed["eval_split"]["sha256"] == sha256(EVAL_SPLIT)


@needs_qwen
def test_hf_backend_eval_file(tmp_path):
    """Tiny model, 4 problems: naming the fixed split with --eval-file gives the files of a run without the option;
    the twin file gives another split hash and nothing else new in the settings."""
    tiny = make_tiny(tmp_path / "checkpoint-7")
    for tag, extra in (("plain", []), ("fixed", ["--eval-file", str(EVAL_SPLIT)]),
                       ("swap", ["--eval-file", str(SWAP)])):
        sample_eval.main(["--backend", "hf", "--model", str(tiny), "--tokenizer", str(QWEN), "--tag", tag, "--n", "2",
                          "--limit", "4", "--max-tokens", "8", "--output-root", str(tmp_path / "evals"), *extra])
    plain, fixed, swap = (tmp_path / "evals" / tag for tag in ("plain", "fixed", "swap"))
    assert (plain / "counts.json").read_bytes() == (fixed / "counts.json").read_bytes()
    assert gzip.open(plain / "samples.jsonl.gz").read() == gzip.open(fixed / "samples.jsonl.gz").read()
    plain, swap = (json.loads((d / "counts.json").read_text()) for d in (plain, swap))
    assert plain["eval_split"] == {"path": str(EVAL_SPLIT), "sha256": sha256(EVAL_SPLIT)}
    assert swap["eval_split"] == {"path": str(SWAP), "sha256": sha256(SWAP)}
    assert swap["eval_split"]["sha256"] != plain["eval_split"]["sha256"]
    assert swap["subset"]["indices"] == [t["index"] for t in load_eval(SWAP)[:4]]
    assert len(swap["problems"]) == 4 and all(sum(p["outcomes"].values()) == 2 for p in swap["problems"])
    assert {k: v for k, v in swap.items() if k not in ("eval_split", "problems")} == \
        {k: v for k, v in plain.items() if k not in ("eval_split", "problems")}


def fake_counts(path, step, c, *options):
    """A 4-problem counts.json with the settings sample_eval.py records for these options."""
    a = sample_eval.parse_args(["--model", "m", "--tag", "t", *options])
    path.parent.mkdir(parents=True)
    problems = [{"index": i, "c": c, "c_lenient": c + 1, "mean_tokens": 300.0, "truncated": 0} for i in range(4)]
    path.write_text(json.dumps({"n": a.n, "checkpoint_step": step, "prompt": {"style": a.prompt_style},
                                "sampling": {k: getattr(a, k) for k in eval_run.SAMPLING}, "subset": None,
                                "problems": problems}))


def checkpoint(path):
    path.mkdir(parents=True)
    (path / "trainer_state.json").write_text("{}")


@pytest.fixture
def run_dir(data_dir):
    run = data_dir / "runs" / "main"
    for step in (50, 100):
        checkpoint(run / f"checkpoint-{step}")
    fake_counts(data_dir / "evals" / "main-50" / "counts.json", 50, 2, "--n", "4", "--temperature", "1.0")
    return run


def test_eval_run_dry_run_and_skip(run_dir, data_dir, capsys):
    eval_run.main(["--run-dir", "runs/main", "--steps", "50", "100", "--n", "4", "--temperature", "1.0", "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("main-50: ") and lines[0].endswith("exists, skipped")
    cmd = lines[1].split()
    assert lines[1].startswith("$ ") and cmd[cmd.index("--model") + 1] == str(run_dir / "checkpoint-100")
    assert cmd[cmd.index("--tag") + 1] == "main-100" and cmd[cmd.index("--n") + 1] == "4"
    assert cmd[cmd.index("--temperature") + 1] == "1.0" and "--top-p" not in cmd
    assert cmd[cmd.index("--output-root") + 1] == str(data_dir / "evals")
    assert lines[2] == "main-50: step 50, 4 problems x 4, pass@1 0.500 (lenient 0.750), pass@4 1.000, " \
                       "mean tokens 300, truncated 0.000"
    assert len(lines) == 3 and not (data_dir / "evals" / "main-100").exists()


def test_eval_run_missing_checkpoint(run_dir, capsys):
    with pytest.raises(SystemExit, match="checkpoint-200"):
        eval_run.main(["--run-dir", str(run_dir), "--steps", "50", "100", "200", "--dry-run"])
    assert capsys.readouterr().out == ""
    (run_dir / "checkpoint-150").mkdir()  # a save still in progress: no trainer_state.json yet
    with pytest.raises(SystemExit, match="unfinished.*checkpoint-150"):
        eval_run.main(["--run-dir", str(run_dir), "--steps", "100", "150", "--dry-run"])
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit, match="no run directory"):
        eval_run.main(["--run-dir", "runs/other", "--steps", "50"])


def test_eval_run_runs_each_checkpoint(run_dir, data_dir, monkeypatch, capsys):
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        tag = cmd[cmd.index("--tag") + 1]
        fake_counts(data_dir / "evals" / tag / "counts.json", int(tag.split("-")[-1]), 0, *cmd[2:])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(eval_run.subprocess, "run", fake_run)
    eval_run.main(["--run-dir", str(run_dir), "--steps", "50", "100", "--tag-prefix", "x", "--prompt-style", "direct"])
    assert [c[c.index("--tag") + 1] for c in calls] == ["x-50", "x-100"]
    assert all(c[c.index("--prompt-style") + 1] == "direct" for c in calls)
    out = capsys.readouterr().out.splitlines()
    assert out[-2].startswith("x-50: step 50, 4 problems x 256, pass@1 0.000") and out[-1].startswith("x-100: step 100")
    calls.clear()
    eval_run.main(["--run-dir", str(run_dir), "--steps", "50", "100", "--tag-prefix", "x", "--prompt-style", "direct"])
    assert calls == []

    monkeypatch.setattr(eval_run.subprocess, "run", lambda cmd: subprocess.CompletedProcess(cmd, 3))
    checkpoint(run_dir / "checkpoint-200")
    with pytest.raises(SystemExit, match="x-200: sample_eval.py exited with 3"):
        eval_run.main(["--run-dir", str(run_dir), "--steps", "50", "200", "--tag-prefix", "x", "--prompt-style",
                       "direct"])


def test_eval_run_refuses_other_settings(run_dir, tmp_path, capsys):
    """main-50 holds a full-split n=4, T=1.0 eval: any other request under that tag must not be reported as done."""
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps([load_eval()[0]["index"]]))
    for options in (["--n", "2048", "--indices-file", str(idx)], ["--n", "4"],
                    ["--n", "4", "--temperature", "1.0", "--prompt-style", "direct"],
                    ["--n", "4", "--temperature", "1.0", "--limit", "4"]):
        with pytest.raises(SystemExit, match="main-50/counts.json was sampled with other settings"):
            eval_run.main(["--run-dir", str(run_dir), "--steps", "100", "50", "--dry-run", *options])
        assert capsys.readouterr().out == ""


def record(path, **fields):
    """Add fields to a counts.json written by fake_counts."""
    path.write_text(json.dumps(json.loads(path.read_text()) | fields))


def test_eval_run_eval_file(run_dir, data_dir, capsys):
    """The problem file is one of a tag's settings, compared by content. main-50 has no eval_split field (written
    before --eval-file existed), which means the fixed split; so does the field of today's files, whatever the path."""
    main50 = data_dir / "evals" / "main-50" / "counts.json"
    done = ["--run-dir", "runs/main", "--steps", "50", "--n", "4", "--temperature", "1.0", "--dry-run"]
    copy = data_dir / "elsewhere" / "countdown_eval.jsonl"
    copy.parent.mkdir()
    copy.write_bytes(EVAL_SPLIT.read_bytes())
    for split in (None, sample_eval.eval_split(EVAL_SPLIT), sample_eval.eval_split(copy)):
        if split:
            record(main50, eval_split=split)
        for options in ([], ["--eval-file", str(EVAL_SPLIT)]):
            eval_run.main([*done, *options])
            lines = capsys.readouterr().out.splitlines()
            assert len(lines) == 2 and lines[0].endswith("exists, skipped") and lines[1].startswith("main-50: step 50")
        with pytest.raises(SystemExit, match="main-50/counts.json was sampled with other settings.*eval_split_sha256"):
            eval_run.main([*done, "--eval-file", str(SWAP)])
        assert capsys.readouterr().out == ""

    # the twins under a prefix of their own: the option reaches sample_eval.py, and the tag is done only for that file
    swap = ["--run-dir", "runs/main", "--tag-prefix", "main-swap", "--n", "4", "--temperature", "1.0", "--dry-run"]
    eval_run.main([*swap, "--steps", "100", "--eval-file", str(SWAP)])
    cmd = capsys.readouterr().out.split()
    assert cmd[cmd.index("--eval-file") + 1] == str(SWAP) and cmd[cmd.index("--tag") + 1] == "main-swap-100"
    counts = data_dir / "evals" / "main-swap-50" / "counts.json"
    fake_counts(counts, 50, 2, "--n", "4", "--temperature", "1.0")
    record(counts, eval_split=sample_eval.eval_split(SWAP))
    eval_run.main([*swap, "--steps", "50", "--eval-file", str(SWAP)])
    assert capsys.readouterr().out.splitlines()[0].endswith("exists, skipped")
    with pytest.raises(SystemExit, match="main-swap-50/counts.json was sampled with other settings"):
        eval_run.main([*swap, "--steps", "50"])
    assert capsys.readouterr().out == ""


def test_eval_run_subset_of_eval_file(run_dir, data_dir, capsys):
    """--limit selects from the file that is sampled: the first 17 twins are not the first 17 problems of the split."""
    fixed, twins = ([p["index"] for p in load_eval(f)[:17]] for f in (EVAL_SPLIT, SWAP))
    assert fixed != twins and fixed[:16] == twins[:16]
    counts = data_dir / "evals" / "main-swap-50" / "counts.json"
    fake_counts(counts, 50, 2, "--n", "4")
    argv = ["--run-dir", "runs/main", "--tag-prefix", "main-swap", "--steps", "50", "--n", "4", "--limit", "17",
            "--eval-file", str(SWAP), "--dry-run"]
    record(counts, eval_split=sample_eval.eval_split(SWAP), subset={"indices": twins})
    eval_run.main(argv)
    assert capsys.readouterr().out.splitlines()[0].endswith("exists, skipped")
    record(counts, subset={"indices": fixed})
    with pytest.raises(SystemExit, match="main-swap-50/counts.json was sampled with other settings.*indices"):
        eval_run.main(argv)


def test_eval_run_prompt_style_from_training(run_dir, capsys):
    (run_dir / "run_config.json").write_text(json.dumps({"args": {"prompt_style": "direct"}}))
    for options, style in (([], "direct"), (["--prompt-style", "reason"], "reason")):
        eval_run.main(["--run-dir", str(run_dir), "--steps", "100", "100", "--dry-run", *options])
        lines = capsys.readouterr().out.splitlines()
        cmd = lines[0].split()
        assert len(lines) == 1 and cmd[cmd.index("--prompt-style") + 1] == style
