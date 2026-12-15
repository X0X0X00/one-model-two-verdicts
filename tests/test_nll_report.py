"""scripts/nll_report.py on synthetic base_logprob.py files: paired CIs, the temperature scale, length matching."""
import gzip
import json

import numpy as np
import pytest

from grpo_passk import floor
from grpo_passk.countdown import load_eval, split_sha256
from test_passk_stats import script

base_logprob = script("base_logprob")
PROBLEMS = [p for p in load_eval() if len(p["nums"]) == 3][:30] + [p for p in load_eval() if len(p["nums"]) == 4][:30]


def solution(p):
    return next(text for text, value in floor.expressions(p["nums"]) if value == p["target"])


def text(p, length):
    """A correct completion of `length` tokens under the fake tokenizer (one token per "~")."""
    return "~" * length + f"<answer>{solution(p)}</answer>"


def write_samples(evals, tag, lengths):
    """samples.jsonl.gz whose correct completions have the given token counts, with a wrong answer in between."""
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps({"eval_split": {"sha256": split_sha256()}}))
    with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
        for p in PROBLEMS:
            texts = [text(p, n) for n in lengths.get(p["index"], [])]
            texts = texts[:1] + ["~ <answer>1 + 1</answer>"] + texts[1:]
            f.write(json.dumps({"index": p["index"], "completions": texts, "lengths": [0] * len(texts),
                                "truncated": [False] * len(texts), "outcomes": [], "outcomes_lenient": []}) + "\n")


def rows_for(lengths, per_token):
    """base_logprob.py rows: completion j of problem i has lengths[i][j] tokens, each with NLL per_token(i, length)."""
    problems = [{"index": p["index"], "n_nums": len(p["nums"]), "texts": lengths[p["index"]]}
                for p in PROBLEMS if p["index"] in lengths]
    scores = [np.full(n, -per_token(p["index"], n)) for p in problems for n in p["texts"]]
    return base_logprob.per_problem(problems, scores)


def write_file(directory, tag, ref, rows, ref_rows):
    """A base_logprob.py report, the paired block computed as its main() does."""
    both = {r["index"] for r in rows} & {r["index"] for r in ref_rows}
    a, b = base_logprob.strata(rows, both), base_logprob.strata(ref_rows, both)
    report = {"tag": tag, "ref_tag": ref, "verifier": "strict", "max_per_problem": 16,
              "results": {tag: {"prompt_style": "reason", "sampling": {"temperature": 0.6},
                                "strata": base_logprob.strata(rows), "problems": rows},
                          ref: {"prompt_style": "reason", "sampling": {"temperature": 0.6},
                                "strata": base_logprob.strata(ref_rows), "problems": ref_rows}},
              "paired": {k: {"problems": a[k]["problems"], "nll_diff": a[k]["nll"] - b[k]["nll"]} for k in a}}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{tag}_vs_{ref}.json"
    path.write_text(json.dumps(report))
    return report


def run(tmp_path, monkeypatch, *extra):
    module = script("nll_report")
    monkeypatch.setattr(module, "token_counter", lambda path: lambda texts: [t.count("~") for t in texts])
    out = tmp_path / "nll.json"
    module.main(["--dir", str(tmp_path / "lp"), "--evals", str(tmp_path / "evals"), "--attempts-dir",
                 str(tmp_path / "attempts"), "--bootstrap", "300", "--out", str(out), *extra])
    return json.loads(out.read_text())


@pytest.fixture
def files(tmp_path):
    """base (ref), base-t1 (scale: +0.05 per problem), main-50 (+0.1) and main-400 (+0.1 + problem noise, and
    shorter completions whose per-token NLL depends only on length)."""
    rng = np.random.default_rng(0)
    idx = [p["index"] for p in PROBLEMS]
    base_len = {i: [150, 150, 50] for i in idx[:50]}
    noise = dict(zip(idx, rng.normal(0, 0.02, len(idx))))
    nll = lambda i, n: 0.2 if n > 100 else 0.5  # noqa: E731 (per-token NLL by length only)
    base = rows_for(base_len, nll)
    hot = rows_for({i: [150, 150, 50] for i in idx[5:55]}, lambda i, n: nll(i, n) + 0.05)
    main50 = rows_for({i: [150, 150, 50] for i in idx[:55]}, lambda i, n: nll(i, n) + 0.1)
    short = {i: [50, 50, 150] for i in idx[2:58]}
    main400 = rows_for(short, lambda i, n: nll(i, n) + 0.3 + noise[i])
    lp = tmp_path / "lp"
    reports = {"base-t1": write_file(lp, "base-t1", "base", hot, base),
               "main-50": write_file(lp, "main-50", "base", main50, base),
               "main-400": write_file(lp, "main-400", "base", main400, base)}
    ev = tmp_path / "evals"
    write_samples(ev, "base", base_len)
    write_samples(ev, "main-400", short)
    (tmp_path / "attempts").mkdir()
    (tmp_path / "attempts" / "main-400.json").write_text(json.dumps({"strata": {"all": {"attempts_per_completion":
                                                                                        9.5}}}))
    return tmp_path, reports, short, base_len


def test_paired_ci_matches_the_file(files, monkeypatch):
    tmp_path, reports, _, _ = files
    r = run(tmp_path, monkeypatch, "--scale", str(tmp_path / "lp" / "base-t1_vs_base.json"))
    assert set(r["pairs"]) == {"main-50_vs_base", "main-400_vs_base", "base-t1_vs_base"}
    plain = run(tmp_path, monkeypatch, "--scale", str(tmp_path / "lp" / "base-t1_vs_base.json"), "--all-weights",
                "problems")
    assert r["all_weights"] == {"3_numbers": 0.49, "4_numbers": 0.51} and plain["all_weights"] == "problems"
    for tag in ("main-50", "main-400"):
        for s, row in r["pairs"][f"{tag}_vs_base"]["strata"].items():
            d = row["nll_diff"]
            file = reports[tag]["paired"]
            if s == "all":  # decision rule 1: the strata's 245 : 255 mix; the file's plain mean under "problems"
                assert d["value"] == pytest.approx(0.49 * file["3_numbers"]["nll_diff"]
                                                   + 0.51 * file["4_numbers"]["nll_diff"])
                assert plain["pairs"][f"{tag}_vs_base"]["strata"]["all"]["nll_diff"]["value"] == pytest.approx(
                    file["all"]["nll_diff"])
            else:
                assert d["value"] == pytest.approx(file[s]["nll_diff"])
            assert row["problems"] == file[s]["problems"]
            assert d["ci95"][0] <= d["value"] <= d["ci95"][1]
    # a constant difference on every problem has a CI of zero width
    m50 = r["pairs"]["main-50_vs_base"]["strata"]["all"]["nll_diff"]
    assert m50["value"] == pytest.approx(0.1) and m50["ci95"] == pytest.approx([0.1, 0.1])


def test_scale_ratio(files, monkeypatch):
    tmp_path, _, _, _ = files
    r = run(tmp_path, monkeypatch, "--scale", str(tmp_path / "lp" / "base-t1_vs_base.json"))
    sc = r["pairs"]["main-50_vs_base"]["strata"]["all"]["scale"]
    assert sc["gap"]["value"] == pytest.approx(0.05)
    assert sc["ratio"]["value"] == pytest.approx(2.0) and sc["ratio"]["ci95"] == pytest.approx([2.0, 2.0])
    assert "scale" not in r["pairs"]["base-t1_vs_base"]["strata"]["all"]
    r = run(tmp_path, monkeypatch, "--scale", str(tmp_path / "lp" / "none.json"))
    assert "scale" not in r["pairs"]["main-50_vs_base"]["strata"]["all"]
    assert r["scales_missing"] == [str(tmp_path / "lp" / "none.json")]


def test_length_matching_removes_a_length_effect(files, monkeypatch):
    tmp_path, _, short, base_len = files
    r = run(tmp_path, monkeypatch, "--scale")
    lm = r["pairs"]["main-400_vs_base"]["length_matched"]
    assert lm["problems_left_out"] == 0 and lm["problems"] == len(set(short) & set(base_len))
    s = lm["strata"]["all"]
    # per token 0.5 at 50 tokens and 0.2 at 150, plus 0.3 + noise for main-400: matched by length the difference is
    # 0.3 + the completion-weighted noise; unmatched it also carries main-400's larger share of short completions
    common = sorted(set(short) & set(base_len))
    assert s["matched"]["value"] == pytest.approx(0.3, abs=0.01)
    assert s["unmatched"]["value"] > s["matched"]["value"] + 0.05
    assert s["completions"] == {"main-400": 3 * len(common), "base": 3 * len(common)}
    assert s["mean_tokens"]["main-400"] == pytest.approx(250 / 3) and s["mean_tokens"]["base"] == pytest.approx(350 / 3)
    assert [b["diff"] is not None for b in s["bins"]].count(True) == 2
    # without samples for a tag the length-matched version is skipped
    assert "skipped" in r["pairs"]["main-50_vs_base"]["length_matched"]


def test_steps_and_candidates(files, monkeypatch):
    tmp_path, _, _, _ = files
    r = run(tmp_path, monkeypatch, "--scale", "--no-length")
    steps = r["steps"]["main vs base"]
    assert [s["step"] for s in steps] == [50, 400]
    d50 = steps[0]["strata"]["all"]["nll_diff"]["value"]
    d400 = steps[1]["strata"]["all"]["nll_diff"]["value"]
    change = steps[1]["strata"]["all"]["change_from_previous"]
    assert change["value"] == pytest.approx(d400 - d50) and change["ci95"][0] <= change["value"] <= change["ci95"][1]
    assert steps[1]["candidates_per_completion"] == {"all": 9.5} and steps[0]["candidates_per_completion"] is None
    assert "base-t1 vs base" not in r["steps"] and "length_matched" not in r["pairs"]["main-50_vs_base"]


def test_token_counts_must_add_up(files, monkeypatch):
    tmp_path, _, short, base_len = files
    path = tmp_path / "lp" / "main-400_vs_base.json"
    report = json.loads(path.read_text())
    bad = report["results"]["main-400"]["problems"][0]
    bad["tokens"] += 1
    path.write_text(json.dumps(report))
    r = run(tmp_path, monkeypatch, "--scale")
    lm = r["pairs"]["main-400_vs_base"]["length_matched"]
    assert lm["problems_left_out"] == 1 and lm["problems"] == len(set(short) & set(base_len)) - 1
