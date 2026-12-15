"""scripts/make_target_swap.py, the twin file in splits/, and what the analysis scripts do with a tag sampled on it."""
import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path

import pytest

from grpo_passk import floor
from grpo_passk.countdown import (CORRECT, COUNTDOWN_PARQUET, EVAL_SPLIT, fixed_split_only, load_eval, load_rows,
                                  problem_key, split_sha256, verify)
from test_passk_stats import script, write_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("GRPO_PASSK_DATA", "/nonexistent"))
needs_dataset = pytest.mark.skipif(not (DATA / COUNTDOWN_PARQUET).exists(), reason="no local Countdown dataset")

make_target_swap = script("make_target_swap")
SWAP = make_target_swap.SWAP_SPLIT
META = SWAP.with_suffix(".meta.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_twins_are_valid():
    """Same numbers in the same order as the original, another target, and an expression the verifier accepts."""
    problems, twins = {p["index"]: p for p in load_eval()}, load_eval(SWAP)
    with_twin = {t["index"] for t in twins}
    assert [t["index"] for t in twins] == [i for i in problems if i in with_twin]  # eval order, each index once
    for t in twins:
        p = problems[t["index"]]
        assert list(t) == ["index", "nums", "target", "orig_target", "hits", "orig_hits", "total"]
        assert t["nums"] == p["nums"] and t["orig_target"] == p["target"] and t["target"] != p["target"]
        assert 0 < t["hits"] <= t["total"] and 0 < t["orig_hits"] <= t["total"]
        text = next(text for text, value in floor.expressions(t["nums"]) if value == t["target"])
        assert verify(f"<answer>{text}</answer>", t["nums"], t["target"]) == CORRECT
        assert verify(f"<answer>{text}</answer>", p["nums"], p["target"]) != CORRECT
    for t in twins[::25]:  # the stored hit counts are the guessing floor's
        assert floor.count_hits(t["nums"], t["target"]) == (t["hits"], t["total"])
        assert floor.count_hits(t["nums"], t["orig_target"]) == (t["orig_hits"], t["total"])


def test_meta_and_headline():
    problems, twins, meta = load_eval(), load_eval(SWAP), json.loads(META.read_text())
    assert meta["swap_split"] == {"file": SWAP.name, "sha256": sha256(SWAP)}
    assert meta["eval_split"] == {"file": EVAL_SPLIT.name, "sha256": sha256(EVAL_SPLIT)}
    assert meta["source"] == json.loads(EVAL_SPLIT.with_suffix(".meta.json").read_text())["source"]
    assert meta["twins"] == {"3_numbers": 216, "4_numbers": 500}
    assert meta["twins"] == {f"{m}_numbers": sum(len(t["nums"]) == m for t in twins) for m in (3, 4)}
    assert sorted(meta["no_twin"] + [t["index"] for t in twins]) == sorted(p["index"] for p in problems)
    assert len(meta["no_twin"]) == 29
    kept = [t for t in twins if 0.5 <= t["hits"] / t["orig_hits"] <= 2]
    assert kept == [t for t in twins if make_target_swap.in_headline(t)]
    assert len(kept) == meta["headline"]["twins"] == 677
    assert meta["headline"]["left_out"] == [t["index"] for t in twins if t not in kept]
    assert f"`{sha256(SWAP)}`" in (ROOT / "README.md").read_text()
    low, high = meta["target_range"]
    assert all(low <= t["target"] <= high for t in twins)


@pytest.mark.parametrize("hits, orig, kept", [(1, 2, True), (2, 1, True), (3, 3, True), (1, 3, False), (5, 2, False),
                                              (49, 98, True), (49, 99, False), (30, 1, False)])
def test_in_headline(hits, orig, kept):
    assert make_target_swap.in_headline({"hits": hits, "orig_hits": orig}) is kept


def test_twin_against_brute_force():
    """twin() against a search over every target in range that counts hits one target at a time."""
    rng = random.Random(0)
    low, high, found = 10, 60, 0
    for index in range(40):
        nums = [rng.randint(1, 30) for _ in range(3)]
        reachable = sorted({int(v) for _, v in floor.expressions(nums) if v is not None and v.denominator == 1
                            and low <= v <= high})
        if not reachable:
            continue
        target = rng.choice(reachable)
        seen = {problem_key(nums, target)} | {problem_key(nums, t) for t in rng.sample(reachable, len(reachable) // 2)}
        hits = {t: floor.count_hits(nums, t)[0] for t in range(low, high + 1)}
        best = min(((abs(math.log(h / hits[target])), abs(t - target), t) for t, h in hits.items()
                    if h and t != target and problem_key(nums, t) not in seen), default=None)
        row = make_target_swap.twin({"index": index, "nums": nums, "target": target}, seen, low, high)
        if best is None:
            assert row is None
            continue
        found += 1
        assert row == {"index": index, "nums": nums, "target": best[2], "orig_target": target,
                       "hits": hits[best[2]], "orig_hits": hits[target], "total": floor.count_hits(nums, target)[1]}
        assert problem_key(row["nums"], row["target"]) not in seen
    assert found > 20
    assert make_target_swap.twin({"index": 0, "nums": [1, 2, 3], "target": 6}, set(), 6, 6) is None


@needs_dataset
def test_generator_reproduces_the_committed_twins():
    """Deterministic: a fresh run writes the bytes in git. No twin is a dataset row in any number order."""
    lines, meta = make_target_swap.build(DATA)
    assert lines == SWAP.read_text() and meta == META.read_text()
    seen = {problem_key(r["nums"], r["target"]) for r in load_rows(DATA)}
    assert not any(problem_key(t["nums"], t["target"]) in seen for t in load_eval(SWAP))


def test_build_refuses_another_dataset(tmp_path):
    """The twins are made from the dataset file that data/manifest.json pins, and from no other."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = tmp_path / COUNTDOWN_PARQUET
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table({"nums": [[1, 2, 3]], "target": [6]}), parquet)
    files = [{"file": COUNTDOWN_PARQUET, "sha256": "0" * 64}]  # the sha256 of some other file
    manifest = {"datasets": {"countdown": {"repo": "r", "revision": "v", "files": files}}}
    (tmp_path / "data" / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match=f"{COUNTDOWN_PARQUET} does not match data/manifest.json"):
        make_target_swap.build(tmp_path)


def test_main_checks_and_force(tmp_path, monkeypatch, capsys):
    path = tmp_path / "swap.jsonl"
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    monkeypatch.setattr(make_target_swap, "SWAP_SPLIT", path)
    monkeypatch.setattr(make_target_swap, "build", lambda data: ("twins\n", "meta\n"))
    make_target_swap.main([])
    assert path.read_text() == "twins\n" and path.with_suffix(".meta.json").read_text() == "meta\n"
    assert capsys.readouterr().out == f"wrote {path}\nmeta\n"
    make_target_swap.main([])
    assert capsys.readouterr().out == f"{path} unchanged\nmeta\n"
    for changed in (path, path.with_suffix(".meta.json")):
        changed.write_text("edited\n")
        with pytest.raises(SystemExit, match="differs"):
            make_target_swap.main([])
        assert changed.read_text() == "edited\n"
        make_target_swap.main(["--force"])
        assert changed.read_text() != "edited\n" and capsys.readouterr().out == f"wrote {path}\nmeta\n"


def test_fixed_split_only():
    fixed, swap = sha256(EVAL_SPLIT), sha256(SWAP)
    assert split_sha256() == split_sha256({}) == split_sha256({"eval_split": {"sha256": fixed}}) == fixed != swap
    assert split_sha256({"eval_split": {"path": str(SWAP), "sha256": swap}}) == swap
    for meta in ({}, {"eval_split": {"sha256": fixed}}):  # a counts.json from before the field existed, and today's
        fixed_split_only(meta, "main-400")
    with pytest.raises(SystemExit, match="main-swap-400 was sampled on .*countdown_eval_swap.jsonl, not on the fixed"):
        fixed_split_only({"eval_split": {"path": str(SWAP), "sha256": swap}}, "main-swap-400")


def record_split(evals, tag, path):
    """Rewrite a tag's counts.json as sampled on this problem file."""
    counts = evals / tag / "counts.json"
    counts.write_text(json.dumps(json.loads(counts.read_text()) | {
        "eval_split": {"path": str(path), "sha256": sha256(path)}}))


@pytest.fixture
def twin_tags(tmp_path):
    """Tags a and b hold the first 20 twins (their indices are also the first 20 of the fixed split), each solved by
    one of two samples; both start as sampled on the fixed split."""
    twins = load_eval(SWAP)[:20]
    evals = tmp_path / "evals"
    for tag in ("a", "b"):
        write_eval(evals, tag, [1] * len(twins), 2, [len(t["nums"]) for t in twins], valid=[2] * len(twins))
        counts = evals / tag / "counts.json"
        meta = json.loads(counts.read_text())
        for row, t in zip(meta["problems"], twins, strict=True):
            row["index"] = t["index"]
        counts.write_text(json.dumps(meta))
        with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
            for t in twins:
                text = next(text for text, value in floor.expressions(t["nums"]) if value == t["target"])
                f.write(json.dumps({"index": t["index"], "completions": [f"<answer>{text}</answer>", "1 + 1 = 2"],
                                    "outcomes": ["wrong_value", "no_answer"],
                                    "outcomes_lenient": ["wrong_value", "no_answer"]}) + "\n")
    return evals


def run_consumers(evals, out):
    """The scripts that look problems, the floor or the template nulls up by eval index, on tags a and b."""
    none = str(out / "none.json")
    script("passk_report").main(["--evals", str(evals), "--base", "a", "--models", "b", "--bootstrap", "20",
                                 "--floor", none, "--template-prior", none, "--out", str(out / "report.json")])
    script("template_null").main(["--tags", "a", "--evals", str(evals), "--out-dir", str(out / "null")])
    script("analyze_attempts").main(["--tags", "a", "--evals", str(evals), "--floor", none, "--template-prior", none,
                                     "--out-dir", str(out / "attempts")])
    script("annotation_sample").main(["--tags", "a", "--evals", str(evals), "--n", "4", "--name", "set",
                                      "--out-root", str(out / "annotation")])
    script("base_logprob").load_correct(evals, "a")


def test_consumers_refuse_a_twin_tag(twin_tags, tmp_path, monkeypatch):
    """On the fixed split every script runs. Once the tags record the twin file, the same indices are other problems
    (the samples here solve the twins, not the originals) and every script stops instead of reading the originals."""
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    run_consumers(twin_tags, out)
    attempts = json.loads((out / "attempts" / "a.json").read_text())
    assert attempts["strata"]["all"]["p_correct"] == 0.0  # scored against the originals' targets
    made = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert {"report.json", "null/a.json", "attempts/a.json", "attempts/a.npz",
            "annotation/set/traces.jsonl"} <= set(made)

    for tag in ("a", "b"):
        record_split(twin_tags, tag, SWAP)
    refused = tmp_path / "refused"
    refused.mkdir()
    none = str(refused / "none.json")
    calls = [
        lambda: script("passk_report").main(["--evals", str(twin_tags), "--base", "a", "--models", "b", "--floor", none,
                                             "--template-prior", none, "--out", str(refused / "report.json")]),
        lambda: script("template_null").main(["--tags", "a", "--evals", str(twin_tags), "--out-dir", str(refused)]),
        lambda: script("analyze_attempts").main(["--tags", "a", "--evals", str(twin_tags), "--floor", none,
                                                 "--template-prior", none, "--out-dir", str(refused)]),
        lambda: script("annotation_sample").main(["--tags", "a", "--evals", str(twin_tags), "--name", "set",
                                                  "--out-root", str(refused)]),
        lambda: script("base_logprob").load_correct(twin_tags, "a"),
    ]
    for call in calls:
        with pytest.raises(SystemExit, match="a was sampled on .*countdown_eval_swap.jsonl, not on the fixed"):
            call()
    assert list(refused.iterdir()) == []


def test_compute_matched_needs_one_problem_file(twin_tags, capsys):
    """Equal indices are not enough: a tag on the fixed split and one on the twins are different problems."""
    matched = script("compute_matched")
    argv = ["--reason", "a", "--direct", "b", "--evals", str(twin_tags), "--bootstrap", "20"]
    assert set(matched.main(argv)["strata"]) == {"all", "3_numbers"}
    record_split(twin_tags, "b", SWAP)
    with pytest.raises(SystemExit, match="a and b were not sampled on the same problems"):
        matched.main(argv)
    record_split(twin_tags, "a", SWAP)  # both on the twins: nothing is looked up by index, so this is a fair pair
    assert set(matched.main(argv)["strata"]) == {"all", "3_numbers"}
