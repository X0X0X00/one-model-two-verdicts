"""scripts/push_hf.py (dry run only: no network) and scripts/base_logprob.py (hf backend on a tiny random Qwen3)."""
import gzip
import importlib.util
import json
import math
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from grpo_passk import floor
from grpo_passk.countdown import PROMPTS, build_messages, load_eval

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get("GRPO_PASSK_DATA", Path(__file__).resolve().parents[1] / "data")) / "models" / "Qwen3-0.6B"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


push_hf = load_script("push_hf")
base_logprob = load_script("base_logprob")


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(push_hf, "HfApi", refuse)


CKPT_KEEP = ["model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "vocab.json", "merges.txt", "chat_template.jinja", "trainer_state.json"]
CKPT_DROP = ["optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin"]


def touch(path, size=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_push_hf_dry_run(tmp_path, no_network, capsys):
    run = tmp_path / "runs" / "tiny"
    for step in (2, 3):
        for name in CKPT_KEEP + CKPT_DROP:
            touch(run / f"checkpoint-{step}" / name, 1000 if name == "optimizer.pt" else 10)
    for name in ["run_config.json", "log_history.json", "log_history.jsonl", "notes.tmp"]:
        touch(run / name)
    for name in ["counts.json", "samples.jsonl.gz"]:
        touch(tmp_path / "evals" / "base" / name)
    for name in ["main.json", "fig.png", ".scratch.json", "probe/out.jsonl", "probe/out.log", "probe/state.pt"]:
        touch(tmp_path / "analysis" / name)

    entries = push_hf.main(["--repo", "someone/grpo-passk", "--data-root", str(tmp_path), "--dry-run",
                            "runs/tiny", "evals/base", str(tmp_path / "analysis")])
    assert [(e["path_in_repo"], e["kind"]) for e in entries] == [
        ("runs/tiny", "run"), ("evals/base", "results"), ("analysis", "results")]
    uploaded = {f"{e['path_in_repo']}/{rel}" for e in entries for rel, _ in e["files"]}
    assert uploaded == ({f"runs/tiny/checkpoint-{s}/{n}" for s in (2, 3) for n in CKPT_KEEP}
                        | {"runs/tiny/run_config.json", "runs/tiny/log_history.json", "runs/tiny/log_history.jsonl",
                           "evals/base/counts.json", "evals/base/samples.jsonl.gz", "analysis/main.json",
                           "analysis/fig.png", "analysis/probe/out.jsonl", "analysis/probe/out.log"})
    out = capsys.readouterr().out
    assert f"total: {len(uploaded)} files, {10 * len(uploaded)} B (dry run" in out
    assert "optimizer" not in out and "rng_state" not in out
    assert f"runs/tiny (run): 21 files, 210 B, {2 * len(CKPT_DROP) + 1} skipped" in out
    assert "analysis (results): 4 files, 40 B, 2 skipped" in out

    [ckpt] = push_hf.plan(["runs/tiny/checkpoint-3"], tmp_path)
    assert ckpt["kind"] == "checkpoint" and sorted(r for r, _ in ckpt["files"]) == sorted(CKPT_KEEP)
    [single] = push_hf.plan([str(run / "log_history.json")], tmp_path)
    assert single["kind"] == "file" and single["path_in_repo"] == "runs/tiny/log_history.json"
    touch(tmp_path / "hf" / "token")
    # runs/ as a whole would be filtered as results (configs without weights); hf/ is HF_HOME (the token)
    for bad in ["runs/tiny/checkpoint-3/optimizer.pt", str(tmp_path.parent), ".", "runs/missing", "runs", "hf/token",
                "hf"]:
        with pytest.raises(SystemExit):
            push_hf.plan([bad], tmp_path)


def test_push_hf_upload_with_fake_api(tmp_path, no_network, monkeypatch):
    for name in CKPT_KEEP + CKPT_DROP:
        touch(tmp_path / "runs" / "tiny" / "checkpoint-2" / name)
    touch(tmp_path / "analysis" / "main.json")
    calls = []

    class FakeApi:
        private = True

        def create_repo(self, repo_id, **kw):
            calls.append(("create_repo", repo_id, kw))

        def repo_info(self, repo_id, **kw):
            return SimpleNamespace(private=FakeApi.private)

        def upload_folder(self, **kw):
            kw["ignore_patterns"] += [".git"]  # huggingface_hub appends its defaults to the caller's list
            calls.append(("upload_folder", kw))

        def upload_file(self, **kw):
            calls.append(("upload_file", kw))

    monkeypatch.setattr(push_hf, "HfApi", FakeApi)
    never = list(push_hf.NEVER)
    argv = ["--repo", "me/grpo-passk", "--data-root", str(tmp_path), "runs/tiny", "analysis/main.json"]
    push_hf.main(argv)
    assert calls[0] == ("create_repo", "me/grpo-passk", {"private": True, "exist_ok": True, "repo_type": "model"})
    (_, folder), (_, single) = calls[1:]
    assert folder["path_in_repo"] == "runs/tiny" and folder["allow_patterns"] == push_hf.RUN
    assert single["path_in_repo"] == "analysis/main.json"
    assert push_hf.NEVER == never

    FakeApi.private, calls[:] = False, []
    with pytest.raises(SystemExit, match="public"):
        push_hf.main(argv)
    assert [c[0] for c in calls] == ["create_repo"]


def solution(problem):
    return next(text for text, value in floor.expressions(problem["nums"]) if value == problem["target"])


@pytest.fixture(scope="module")
def evals(tmp_path_factory):
    """Tag rl (direct prompt): problem a solved once strictly (plus a \\boxed{} answer), b never, c three times.
    Tag base (no prompt or sampling field, an older counts.json): a solved, c not. Tag old: a problem outside the
    eval split."""
    problems = load_eval()
    a, b, c = problems[0], problems[1], problems[-1]
    assert (len(a["nums"]), len(c["nums"])) == (3, 4)
    sa, sc = solution(a), solution(c)
    root = tmp_path_factory.mktemp("evals")
    tags = {
        "rl": ({"prompt": {"style": "direct", "template": PROMPTS["direct"]}, "sampling": {"temperature": 0.6}},
               [(a, [f"<answer>{sa}</answer>", "<answer>1 + 2</answer>", f"so \\boxed{{{sa}}}"]),
                (b, ["<answer>1</answer>"]), (c, [f"Try. <answer>{sc}</answer>"] * 3)]),
        "base": ({}, [(a, [f"<answer>{sa}</answer>"]), (b, []), (c, ["no idea"])]),
        "old": ({}, [({"index": -1}, ["<answer>1</answer>"])]),
    }
    for tag, (meta, rows) in tags.items():
        (root / tag).mkdir()
        (root / tag / "counts.json").write_text(json.dumps(meta))
        with gzip.open(root / tag / "samples.jsonl.gz", "wt") as f:
            for p, texts in rows:
                f.write(json.dumps({"index": p["index"], "completions": texts}) + "\n")
    return root, a, c, sa


def test_select_correct(evals):
    root, a, c, _ = evals
    style, sampling, problems = base_logprob.load_correct(root, "rl", cap=2)
    assert style == "direct" and sampling == {"temperature": 0.6}
    assert [(p["index"], len(p["texts"])) for p in problems] == [(a["index"], 1), (c["index"], 2)]
    _, _, problems = base_logprob.load_correct(root, "rl", lenient=True)
    assert [(p["index"], len(p["texts"])) for p in problems] == [(a["index"], 2), (c["index"], 3)]
    assert base_logprob.load_correct(root, "base")[:2] == ("reason", None)
    with pytest.raises(SystemExit):
        base_logprob.prompt_style({"prompt": {"style": "direct", "template": "an older wording {nums} {target}"}})
    with pytest.raises(SystemExit, match="not in"):
        base_logprob.load_correct(root, "old")


def test_base_logprob_args(monkeypatch, tmp_path):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    strict = base_logprob.parse_args(["--tag", "rl", "--ref-tag", "base"]).out
    lenient = base_logprob.parse_args(["--tag", "rl", "--ref-tag", "base", "--lenient"]).out
    assert strict.endswith("rl_vs_base.json") and lenient.endswith("rl_vs_base_lenient.json")
    for bad in (["--max-per-problem", "0"], ["--ref-tag", "rl"]):
        with pytest.raises(SystemExit):
            base_logprob.parse_args(["--tag", "rl", *bad])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    if not BASE.exists():
        pytest.skip(f"no {BASE}")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(BASE)
    cfg.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 16, "layer_types": ["full_attention"] * 2})
    path = tmp_path_factory.mktemp("tiny") / "tiny-qwen3"
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(path)
    return path


def test_base_logprob_hf_matches_manual(evals, tiny, tmp_path, capsys):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root, a, c, sa = evals
    out = tmp_path / "report.json"
    base_logprob.main(["--tag", "rl", "--ref-tag", "base", "--backend", "hf", "--model", str(tiny), "--tokenizer",
                       str(tiny), "--evals", str(root), "--max-per-problem", "2", "--out", str(out)])
    report = json.loads(out.read_text())
    assert "warning: rl was sampled with {'temperature': 0.6," in capsys.readouterr().out
    assert report["results"]["rl"]["sampling"] == {"temperature": 0.6}
    rows = {r["index"]: r for r in report["results"]["rl"]["problems"]}
    assert sorted(rows) == sorted([a["index"], c["index"]]) and rows[c["index"]]["completions"] == 2

    # by hand: the direct prompt, then each completion token from its own prefix, one forward pass per token
    tok = AutoTokenizer.from_pretrained(tiny)
    model = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32).eval()
    text = tok.apply_chat_template(build_messages(a["nums"], a["target"], "direct"), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    prompt = tok(text, add_special_tokens=False)["input_ids"]
    completion = tok(f"<answer>{sa}</answer>", add_special_tokens=False)["input_ids"]
    nll = 0.0
    for j, t in enumerate(completion):
        with torch.no_grad():
            logits = model(torch.tensor([prompt + completion[:j]])).logits[0, -1].double()
        nll -= torch.log_softmax(logits, -1)[t].item()
    row = rows[a["index"]]
    assert row["tokens"] == len(completion)
    assert row["nll"] == pytest.approx(nll / len(completion), rel=1e-5)
    assert row["ppl"] == pytest.approx(math.exp(row["nll"]))

    rl = report["results"]["rl"]["strata"]
    assert rl["all"]["problems"] == 2 and rl["3_numbers"]["problems"] == rl["4_numbers"]["problems"] == 1
    assert rl["all"]["nll"] == pytest.approx((rows[a["index"]]["nll"] + rows[c["index"]]["nll"]) / 2)
    assert report["results"]["base"]["prompt_style"] == "reason"
    paired = report["paired"]
    assert set(paired) == {"all", "3_numbers"} and paired["all"]["problems"] == 1
    base_a = report["results"]["base"]["problems"][0]
    assert paired["all"]["nll_diff"] == pytest.approx(row["nll"] - base_a["nll"])
