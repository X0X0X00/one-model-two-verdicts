"""scripts/dynamics.py: training log per step joined with the evals of each checkpoint, seeds as replicates."""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import passk
from grpo_passk.countdown import OUTCOMES, split_sha256

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dynamics = script("dynamics")
N, N_NUMS = 16, np.array([3] * 4 + [4] * 8)
INDEX = list(range(1000, 1000 + len(N_NUMS)))


def write_counts(evals, tag, model, step, counts, seed=0, max_tokens=1024, temperature=0.6, subset=None, sha=None,
                 truncated=2):
    problems = []
    for i, c, k in zip(INDEX, counts, N_NUMS):
        mix = dict.fromkeys(OUTCOMES, 0) | {"correct": int(c), "no_answer": N - int(c)}
        problems.append({"index": i, "n_nums": int(k), "c": int(c), "c_lenient": int(c) + int(c < N), "outcomes": mix,
                         "outcomes_lenient": mix, "mean_tokens": 100.0 + c, "truncated": truncated})
    if subset:
        problems = problems[:subset]
    meta = {"model": model, "checkpoint_step": step, "n": N, "prompt": {"style": "reason"},
            "sampling": {"temperature": temperature, "top_p": 0.95, "max_tokens": max_tokens, "seed": seed},
            "eval_split": {"sha256": sha or split_sha256()}, "subset": {"indices": INDEX[:subset]} if subset else None,
            "problems": problems}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))


def write_run(runs, name, rewards, cap=1024, seed=0):
    (runs / name).mkdir(parents=True)
    (runs / name / "run_config.json").write_text(json.dumps({"args": {
        "prompt_style": "reason", "beta": 0.0, "num_generations": 8, "max_completion_length": cap, "seed": seed,
        "max_steps": len(rewards)}}))
    rows = []
    for step, r in enumerate(rewards, start=1):
        rows.append({"reward": r, "completions/mean_length": 100.0 * step, "completions/clipped_ratio": 0.1,
                     "entropy": 0.5, "frac_reward_zero_std": 0.2, "sampling/importance_sampling_ratio/mean": 0.9,
                     "sampling/importance_sampling_ratio/min": 0.0, "sampling/importance_sampling_ratio/max": 2.0,
                     "countdown/correct": r, "countdown/no_answer": 1 - r, "step_time": 1.0, "step": step})
    rows.insert(5, rows[4] | {"reward": -1.0})  # step 5 logged twice by a resume: the later row (below) wins
    rows[4], rows[5] = rows[5], rows[4]
    rows.append({"train_runtime": 10.0, "step": len(rewards)})  # the closing summary row has no reward
    (runs / name / "log_history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def data(tmp_path):
    runs, evals = tmp_path / "runs", tmp_path / "evals"
    rewards = [s / 10 for s in range(1, 11)]
    write_run(runs, "r1", rewards)
    write_run(runs, "r2", [r / 2 for r in rewards], seed=1)
    c = {s: np.minimum(np.arange(len(N_NUMS)) + s, N) for s in (4, 8)}
    for run, shift in (("r1", 0), ("r2", 2)):
        for step in (4, 8):
            write_counts(evals, f"{run}-{step}", str(runs / run / f"checkpoint-{step}"), step, c[step] - shift)
    write_counts(evals, "r1-seed1-8", str(runs / "r1" / "checkpoint-8"), 8, c[8], seed=1)
    write_counts(evals, "r1-L2k-8", str(runs / "r1" / "checkpoint-8"), 8, c[8], max_tokens=2048)
    write_counts(evals, "r1-gained-8", str(runs / "r1" / "checkpoint-8"), 8, c[8], subset=5)
    write_counts(evals, "r2-swap-8", str(runs / "r2" / "checkpoint-8"), 8, c[8], sha="0" * 64)
    write_counts(evals, "base", "/models/base", None, np.zeros(len(N_NUMS), int))
    write_counts(evals, "base-s1", "/models/base", None, np.ones(len(N_NUMS), int), seed=1)
    return tmp_path, c


def run(tmp_path, *argv):
    out = tmp_path / "dyn.json"
    report = dynamics.main(["--runs-dir", str(tmp_path / "runs"), "--evals", str(tmp_path / "evals"), "--n", str(N),
                            "--bootstrap", "200", "--out", str(out), *argv])
    assert json.loads(out.read_text())
    return report


def test_log_reading_and_window(data):
    tmp_path, _ = data
    rows = dynamics.read_log(tmp_path / "runs" / "r1" / "log_history.jsonl")
    assert list(rows) == list(range(1, 11)) and rows[5]["reward"] == 0.5
    report = run(tmp_path, "--runs", "r1", "--window", "4")
    tw = report["runs"]["r1"]["checkpoints"][8]["train_window"]
    assert tw["steps_in_window"] == 4 and tw["reward"] == pytest.approx(np.mean([0.5, 0.6, 0.7, 0.8]))
    assert tw["mean_length"] == pytest.approx(650.0) and tw["is_mean"] == pytest.approx(0.9)
    assert tw["share_correct"] == pytest.approx(tw["reward"])
    series = report["runs"]["r1"]["train"]
    assert series["steps"] == list(range(1, 11)) and series["series"]["reward"][4] == 0.5


def test_evals_primary_others_and_skipped(data):
    tmp_path, c = data
    report = run(tmp_path, "--runs", "r1", "r2")
    cp = report["runs"]["r1"]["checkpoints"][8]
    assert cp["primary"] == "r1-8" and set(cp["evals"]) == {"r1-8", "r1-seed1-8", "r1-L2k-8"}
    assert report["skipped_tags"] == {"r1-gained-8": "subset of the eval split (5 problems)",
                                      "r2-swap-8": "sampled on another problem file"}
    e = cp["evals"]["r1-8"]["4_numbers"]
    four = N_NUMS == 4
    assert e["strict"]["pass_at_k"][1]["mean"] == pytest.approx(float((c[8][four] / N).mean()))
    assert set(e["strict"]["pass_at_k"]) == {1}  # pass@64 and pass@128 need n >= k
    assert e["strict"]["solved_any"] == pytest.approx(float((c[8][four] > 0).mean()))
    assert e["truncated"] == pytest.approx(2 / N)
    lo, hi = e["strict"]["pass_at_k"][1]["ci95"]
    assert lo <= e["strict"]["pass_at_k"][1]["mean"] <= hi
    # the --eval-cap override makes the 2048-token eval the primary one
    report = run(tmp_path, "--runs", "r1", "--eval-cap", "2048")
    assert report["runs"]["r1"]["checkpoints"][8]["primary"] == "r1-L2k-8"
    assert report["runs"]["r1"]["checkpoints"][4]["primary"] is None


def test_seed_mean(data):
    tmp_path, c = data
    report = run(tmp_path, "--runs", "r1", "r2", "--window", "4")
    sm = report["seed_mean"]
    assert sm["steps"] == [4, 8]
    row = sm["strata"]["4_numbers"][8]
    four = N_NUMS == 4
    per_run = [float((c[8][four] / N).mean()), float(((c[8] - 2)[four] / N).mean())]
    assert row["strict_pass@1"]["mean"] == pytest.approx(np.mean(per_run))
    assert row["strict_pass@1"]["sd"] == pytest.approx(np.std(per_run, ddof=1))
    assert row["strict_pass@1"]["min"] == pytest.approx(min(per_run)) and row["strict_pass@1"]["S"] == 2
    assert row["reward"]["mean"] == pytest.approx(np.mean([0.65, 0.325]))


def test_attempts_answers_and_refs(data):
    tmp_path, c = data
    att = tmp_path / "attempts"
    att.mkdir()
    index = np.repeat(INDEX, N)
    n_attempts = np.repeat(np.arange(len(N_NUMS)), N)  # problem j: j candidates in each sample
    np.savez(att / "r1-8.npz", index=index, n_nums=np.repeat(N_NUMS, N), n_attempts=n_attempts,
             any_hit=n_attempts > 5)
    with gzip.open(tmp_path / "evals" / "r1-8" / "samples.jsonl.gz", "wt") as f:
        for j, i in enumerate(INDEX):  # problem j: answers 0..j (j + 1 distinct), the rest without an answer block
            completions = [f"<answer>{a % (j + 1)}</answer>" for a in range(N - 2)]
            completions += ["no answer", "<answer> 0 </answer>"]
            f.write(json.dumps({"index": i, "completions": completions}) + "\n")
    report = run(tmp_path, "--runs", "r1", "--attempts-dir", str(att), "--answers", "--ref", "base+base-s1")
    e = report["runs"]["r1"]["checkpoints"][8]["evals"]["r1-8"]
    four = N_NUMS == 4
    assert e["attempts"]["4_numbers"]["candidates_per_sample"] == pytest.approx(np.arange(len(N_NUMS))[four].mean())
    assert e["attempts"]["4_numbers"]["p_some_candidate_hits"] == pytest.approx((np.arange(len(N_NUMS))[four] > 5)
                                                                                .mean())
    distinct = np.minimum(np.arange(len(N_NUMS)) + 1, N - 2)
    assert e["distinct_answers"]["4_numbers"]["mean"] == pytest.approx(distinct[four].mean())
    assert "attempts" not in report["runs"]["r1"]["checkpoints"][4]["evals"]["r1-4"]  # no npz, no samples file
    assert "distinct_answers" not in report["runs"]["r1"]["checkpoints"][4]["evals"]["r1-4"]
    ref = report["refs"]["base+base-s1"]
    assert ref["setting"]["n"] == 2 * N
    assert ref["4_numbers"]["strict"]["pass_at_k"][1]["mean"] == pytest.approx(1 / (2 * N))
    assert passk.curve(np.ones(8, int), 2 * N, [1])[0] == pytest.approx(1 / (2 * N))


def test_all_is_reweighted_and_answers_ignore_whitespace(data):
    """Decision rule 1: "all" gives the 3- and 4-number problems 245 : 255 (review 11/21, stats issue 4); and a final
    answer is the same answer however it is spaced (attempts.final_answer_strings, rule 6's definition)."""
    tmp_path, c = data
    att = tmp_path / "attempts"
    att.mkdir()
    index = np.repeat(INDEX, N)
    n_attempts = np.repeat(np.arange(len(N_NUMS)), N)
    np.savez(att / "r1-8.npz", index=index, n_nums=np.repeat(N_NUMS, N), n_attempts=n_attempts,
             any_hit=n_attempts > 5)
    with gzip.open(tmp_path / "evals" / "r1-8" / "samples.jsonl.gz", "wt") as f:
        for j, i in enumerate(INDEX):  # j + 1 distinct answers, each also written with spaces
            completions = [f"<answer>{a % (j + 1)} + 1</answer>" for a in range(N // 2)]
            completions += [f"<answer>{a % (j + 1)}+1</answer>" for a in range(N // 2)]
            f.write(json.dumps({"index": i, "completions": completions}) + "\n")
    report = run(tmp_path, "--runs", "r1", "--attempts-dir", str(att), "--answers")
    assert report["all_weights"] == {"3_numbers": 0.49, "4_numbers": 0.51}
    e = report["runs"]["r1"]["checkpoints"][8]["evals"]["r1-8"]

    def mix(get):
        return 0.49 * get("3_numbers") + 0.51 * get("4_numbers")

    for k in e["all"]["strict"]["pass_at_k"]:
        assert e["all"]["strict"]["pass_at_k"][k]["mean"] == pytest.approx(
            mix(lambda s: e[s]["strict"]["pass_at_k"][k]["mean"]))
    for key in ("truncated", "mean_tokens"):
        assert e["all"][key] == pytest.approx(mix(lambda s: e[s][key]))
    assert e["all"]["lenient"]["solved_any"] == pytest.approx(mix(lambda s: e[s]["lenient"]["solved_any"]))
    for key in ("candidates_per_sample", "p_some_candidate_hits"):
        assert e["attempts"]["all"][key] == pytest.approx(mix(lambda s: e["attempts"][s][key]))
    distinct = np.minimum(np.arange(len(N_NUMS)) + 1, N // 2)
    assert e["distinct_answers"]["4_numbers"]["mean"] == pytest.approx(distinct[N_NUMS == 4].mean())
    assert e["distinct_answers"]["all"]["mean"] == pytest.approx(mix(lambda s: e["distinct_answers"][s]["mean"]))
    plain = run(tmp_path, "--runs", "r1", "--attempts-dir", str(att), "--answers", "--all-weights", "problems")
    p = plain["runs"]["r1"]["checkpoints"][8]["evals"]["r1-8"]
    assert p["all"]["mean_tokens"] == pytest.approx(np.mean(100.0 + c[8]))
    assert p["attempts"]["all"]["candidates_per_sample"] == pytest.approx(np.arange(len(N_NUMS)).mean())
    assert p["4_numbers"] == e["4_numbers"]
