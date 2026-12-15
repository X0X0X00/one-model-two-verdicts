"""Every style in PROMPTS through the scripts that choose by prompt style: train_grpo.py (flag, run_config.json),
sample_eval.py (flag, prompt length, counts.json), eval_run.py (flag, the run's own style as the default) and
base_logprob.py (the prompt rebuilt from counts.json)."""
import importlib.util
import json
import os
import shlex
from pathlib import Path

import pytest

from grpo_passk.countdown import PROMPTS, load_eval

ROOT = Path(__file__).resolve().parent.parent
QWEN = Path(os.environ.get("GRPO_PASSK_DATA", "/nonexistent")) / "models" / "Qwen3-0.6B"
needs_qwen = pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="no local Qwen3-0.6B")
STYLES = sorted(PROMPTS)
OTHER = dict(zip(STYLES, STYLES[1:] + STYLES[:1]))  # some other style, for each style
# Shortest and longest eval prompt in tokens, chat template included (Qwen3-0.6B tokenizer).
PROMPT_TOKENS = {"direct": (84, 91), "reason": (96, 103), "persist": (121, 129), "shot": (231, 238)}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_grpo = load_script("train_grpo")
sample_eval = load_script("sample_eval")
eval_run = load_script("eval_run")
base_logprob = load_script("base_logprob")


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    return tmp_path


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN)


@pytest.mark.parametrize("style", STYLES)
def test_train_grpo_records_style(style):
    config = train_grpo.run_config(train_grpo.parse_args(["--run-name", "x", "--prompt-style", style]))
    assert config["args"]["prompt_style"] == style and config["prompt"] == PROMPTS[style]
    assert train_grpo.config_diff(json.loads(json.dumps(config)), config) == {}
    other = train_grpo.run_config(train_grpo.parse_args(["--run-name", "x", "--prompt-style", OTHER[style]]))
    assert set(train_grpo.config_diff(config, other)) == {"prompt_style", "prompt"}   # a resume would be refused


@pytest.mark.parametrize("style", STYLES)
def test_counts_json_prompt_field(style):
    """base_logprob.py takes the prompt field sample_eval.py writes; the template of another style is refused."""
    assert sample_eval.parse_args(["--model", "m", "--tag", "t", "--prompt-style", style]).prompt_style == style
    prompt = {"style": style, "template": PROMPTS[style], "enable_thinking": False}
    assert base_logprob.prompt_style({"prompt": prompt}) == style
    with pytest.raises(SystemExit, match="does not match"):
        base_logprob.prompt_style({"prompt": prompt | {"template": PROMPTS[OTHER[style]]}})


def test_prompt_room_holds_the_longest_style():
    """Without a tokenizer on disk: the lengths measured above still fit the room both scripts reserve."""
    assert max(longest for _, longest in PROMPT_TOKENS.values()) <= min(sample_eval.PROMPT_ROOM, train_grpo.PROMPT_ROOM)


@needs_qwen
@pytest.mark.parametrize("style", STYLES)
def test_eval_prompts_fit_prompt_room(tokenizer, style):
    """vLLM's context is the token cap plus PROMPT_ROOM, so that is the longest prompt a style may have."""
    lengths = [len(ids) for ids in sample_eval.prompt_ids(tokenizer, load_eval(), style)]
    assert (min(lengths), max(lengths)) == PROMPT_TOKENS[style]
    assert max(lengths) <= min(sample_eval.PROMPT_ROOM, train_grpo.PROMPT_ROOM)


@needs_qwen
@pytest.mark.parametrize("style", STYLES)
def test_base_logprob_rebuilds_prompt(tokenizer, style):
    problems = [p | {"texts": ["<answer>1 + 2</answer>", "no idea"]} for p in load_eval()[:2]]
    seqs = base_logprob.encode(tokenizer, problems, style)
    prompts = sample_eval.prompt_ids(tokenizer, problems, style)
    assert [prompt for prompt, _ in seqs] == [prompts[0]] * 2 + [prompts[1]] * 2


@pytest.mark.parametrize("style", STYLES)
def test_eval_run_style(style, data_dir, capsys):
    """The run's own style is the default, the flag overrides it, and a tag sampled with another style is not reused."""
    run = data_dir / "runs" / "main"
    for step in (50, 100):
        (run / f"checkpoint-{step}").mkdir(parents=True)
        (run / f"checkpoint-{step}" / "trainer_state.json").write_text("{}")
    (run / "run_config.json").write_text(json.dumps({"args": {"prompt_style": style}}))
    for options, want in (([], style), (["--prompt-style", OTHER[style]], OTHER[style])):
        eval_run.main(["--run-dir", str(run), "--steps", "100", "--dry-run", *options])
        cmd = shlex.split(capsys.readouterr().out)[3:]            # after "$ python sample_eval.py"
        assert cmd[cmd.index("--prompt-style") + 1] == want and sample_eval.parse_args(cmd).prompt_style == want

    a = sample_eval.parse_args(["--model", "m", "--tag", "t", "--prompt-style", style])
    counts = data_dir / "evals" / "main-50" / "counts.json"
    counts.parent.mkdir(parents=True)
    counts.write_text(json.dumps({"n": a.n, "checkpoint_step": 50, "prompt": {"style": style}, "subset": None,
                                  "sampling": {k: getattr(a, k) for k in eval_run.SAMPLING},
                                  "problems": [{"index": 0, "c": 1, "mean_tokens": 300.0, "truncated": 0}]}))
    eval_run.main(["--run-dir", str(run), "--steps", "50", "--dry-run"])
    assert capsys.readouterr().out.splitlines()[0].endswith("exists, skipped")
    with pytest.raises(SystemExit, match="sampled with other settings"):
        eval_run.main(["--run-dir", str(run), "--steps", "50", "--dry-run", "--prompt-style", OTHER[style]])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A random 2-layer Qwen3 (CPU)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(QWEN)
    cfg.update({"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 2, "head_dim": 16, "layer_types": ["full_attention"] * 2})
    path = tmp_path_factory.mktemp("tiny") / "tiny-qwen3"
    AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    return path


@needs_qwen
@pytest.mark.parametrize("style", ["persist", "shot"])
def test_sample_eval_prompt_control_on_cpu(style, tiny, data_dir):
    """The command of the prompt controls on a tiny model: sample_eval.py end to end, then base_logprob.py's read."""
    sample_eval.main(["--backend", "hf", "--model", str(tiny), "--tokenizer", str(QWEN), "--tag", f"base-{style}",
                      "--prompt-style", style, "--n", "2", "--limit", "2", "--max-tokens", "8",
                      "--output-root", str(data_dir / "evals")])
    meta = json.loads((data_dir / "evals" / f"base-{style}" / "counts.json").read_text())
    assert meta["prompt"] == {"style": style, "template": PROMPTS[style], "enable_thinking": False}
    assert meta["sampling"]["max_model_len"] == 8 + sample_eval.PROMPT_ROOM and len(meta["problems"]) == 2
    assert base_logprob.load_correct(data_dir / "evals", f"base-{style}")[0] == style
