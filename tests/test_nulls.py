import gzip
import json
from itertools import combinations
from math import comb

import numpy as np
import pytest

from grpo_passk import floor, passk
from grpo_passk.countdown import parse_expression
from grpo_passk.templates import (all_templates, effective_number, greedy_list, hit_matrix, null_rates, prior_weights,
                                  slot_values, templates)
from test_passk_stats import evals, report, script, write_eval  # noqa: F401 (fixture)


def keys(expr, nums, slots="rank"):
    return {k: w for w, k, _ in templates(parse_expression(expr), nums, slots)}


def test_templates_slots_and_canonical():
    assert keys("(71 - 57) + 34", [34, 57, 71]) == {"[+s0 -s1 +s2]": 1.0}
    assert keys("34 + 71 - 57", [71, 57, 34]) == keys("71 - (57 - 34)", [57, 34, 71])
    assert keys("71 - 57 + 34", [71, 57, 34], "position") == {"[+s0 -s1 +s2]": 1.0}
    assert keys("71 - 34 + 57", [34, 57, 71], "position") == {"[-s0 +s1 +s2]": 1.0}
    assert keys("71 - 34 + 57", [34, 57, 71]) == {"[-s0 +s1 +s2]": 1.0}
    assert keys("71 - 34 + 57", [71, 57, 34], "position") == {"[+s0 +s1 -s2]": 1.0}
    # a repeated number: each assignment of the copies to slots gets half the weight
    assert keys("5 - 5 + 3", [5, 3, 5]) == {"[+s0 +s1 -s2]": 0.5, "[+s0 -s1 +s2]": 0.5}
    assert keys("5 * 5 - 3", [5, 3, 5]) == {"[+(*s1 *s2) -s0]": 1.0}
    with pytest.raises(ValueError):
        templates(parse_expression("1 + 2"), [1, 2, 3])


def test_all_templates_match_the_exact_floor():
    """Every floor expression maps to one template; the templates that solve a problem are those of its solutions."""
    assert len(all_templates(3)) == 68
    rng = np.random.default_rng(0)
    trees3, trees4 = (dict(all_templates(w)) for w in (3, 4))
    for _ in range(25):
        width = int(rng.integers(3, 5))
        nums = [int(x) for x in rng.integers(1, 30, size=width)]
        exprs = list(floor.expressions(nums))
        start = int(rng.integers(len(exprs)))
        target = next(v for _, v in exprs[start:] + exprs if v is not None and v.denominator == 1)
        solving = {k for t, v in exprs if v == target for _, k, _ in templates(parse_expression(t), nums)}
        trees = trees3 if width == 3 else trees4
        hits = hit_matrix(list(trees.values()), [slot_values(nums)], [int(target)])[:, 0]
        assert {k for k, h in zip(trees, hits) if h} == solving


def test_prior_and_greedy():
    hits = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    assert prior_weights(hits) == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])
    assert greedy_list(hits, 10) == [0, 1]
    assert effective_number([1, 1, 0]) == pytest.approx(2) and effective_number([]) == 0


def test_own_template_null_leaves_the_problem_out():
    problems = [
        {"index": 1, "nums": [1, 2, 3], "target": 4, "answers": ["3 - 1 + 2", "3 - 1 + 2"]},  # s2 - s0 + s1 = 4
        {"index": 2, "nums": [2, 5, 9], "target": 6, "answers": ["9 - 5 + 2", "2 * 5 - 9"]},  # half s2 - s1 + s0 (hit)
        {"index": 3, "nums": [1, 4, 6], "target": 9, "answers": []},
    ]
    rates, summary = null_rates(problems)
    # templates: s2 - s0 + s1 (problem 1, weight 1); s2 - s1 + s0 and s0 * s1 - s2 (problem 2, a half each)
    # problem 1: only s2 - s0 + s1 hits (3 - 1 + 2 = 4), and it is its own, so problem 2's answers give 0
    # problem 2: only s2 - s1 + s0 hits (9 - 5 + 2 = 6), again its own
    # problem 3: s2 - s0 + s1 = 6 - 1 + 4 = 9 hits with problem 1's full weight, out of 2 answered problems
    assert rates == pytest.approx({1: 0.0, 2: 0.0, 3: 0.5})
    assert summary[3]["problems_with_valid"] == 2 and summary[3]["templates"] == 3


def test_valid_only_estimators_match_brute_force():
    c, v, g = np.array([0, 3, 10, 5, 2]), np.array([20, 20, 10, 4, 9]), np.full(5, 0.05)
    got = passk.pass_at_k_valid(c, v, 5)
    assert got[:3] == pytest.approx([0, 1 - comb(17, 5) / comb(20, 5), 1]) and np.isnan(got[3])
    luck = passk.above_luck_at(c, v, g, 5, alpha=0.01)
    for i in (0, 1, 2, 4):
        items = [1] * c[i] + [0] * (v[i] - c[i])
        draws = [sum(items[j] for j in s) for s in combinations(range(v[i]), 5)]
        assert luck[i] == pytest.approx(np.mean([passk.binom_sf(x, 5, 0.05) < 0.01 for x in draws]))
    assert np.isnan(luck[3])


def write_nulls(tmp_path, tags):
    """A template prior (rate 0.1 on 3-number, 0.002 on 4-number problems) and an own-template file per tag."""
    base = json.loads((tmp_path / "evals" / "base" / "counts.json").read_text())["problems"]
    prior = {"problems": [{"index": p["index"], "n_nums": p["n_nums"], "rate": 0.1 if p["n_nums"] == 3 else 0.002,
                           "greedy_k": 3 if p["n_nums"] == 3 else None} for p in base]}
    (tmp_path / "prior.json").write_text(json.dumps(prior))
    own = tmp_path / "own"
    own.mkdir()
    for tag in tags:
        (own / f"{tag}.json").write_text(json.dumps({"problems": [
            {"index": p["index"], "rate": 0.3 if p["n_nums"] == 3 else None} for p in base]}))
    return ["--template-prior", str(tmp_path / "prior.json"), "--template-null", str(own)]


def test_report_nulls_valid_only_and_gained(evals, capsys):  # noqa: F811
    args = write_nulls(evals, ["main-400"])
    gained = evals / "gained.json"
    r = report(evals, "--base", "base", "--models", "main-50", "main-400", "--valid-k", "16",
               "--gained-out", str(gained), *args)
    assert r["nulls"] == {"base": ["floor", "prior"], "main-50": ["floor", "prior"],
                          "main-400": ["floor", "own", "prior"]}
    m400 = r["models"]["main-400"]
    by_null = m400["coverage"]["3_numbers"]["above_luck_by_null"]
    assert by_null["floor"] >= by_null["prior"] >= by_null["own"]
    assert by_null["floor"] == m400["coverage"]["3_numbers"]["above_luck_frac"]
    prior = r["template_prior"]
    assert prior["3_numbers"]["greedy_list"]["4"] == 1.0 and prior["4_numbers"]["greedy_list"]["4"] == 0
    assert r["template_prior"]["3_numbers"]["prior_sampler"]["2"] == pytest.approx(1 - 0.9 ** 2)
    # the change in above-luck coverage is paired against the base, with a CI around it
    ch = m400["vs_ref"]["strata"]["all"]["above_luck_change"]
    assert set(ch) == {"floor", "prior"}
    assert ch["floor"]["mean"] == pytest.approx(m400["coverage"]["all"]["above_luck_frac"]
                                               - r["models"]["base"]["coverage"]["all"]["above_luck_frac"])
    assert ch["floor"]["ci95"][0] <= ch["floor"]["mean"] <= ch["floor"]["ci95"][1]
    # valid-only: problems where every tag has >= 16 valid samples
    rows = {t: json.loads((evals / "evals" / t / "counts.json").read_text())["problems"]
            for t in ("base", "main-50", "main-400")}
    valid = {t: np.array([p["outcomes"]["correct"] + p["outcomes"]["wrong_value"] for p in ps])
             for t, ps in rows.items()}
    keep = np.logical_and.reduce([v >= 16 for v in valid.values()])
    assert r["valid_only"]["problems"]["all"] == keep.sum()
    c = np.array([p["c"] for p in rows["main-400"]])
    vo = m400["valid_only"]["strata"]["all"]
    assert vo["pass_at_k"]["16"] == pytest.approx(np.mean(passk.pass_at_k_valid(c[keep], valid["main-400"][keep], 16)))
    vc = m400["vs_ref"]["strata"]["all"]["valid_only_change"]
    base_vo = r["models"]["base"]["valid_only"]["strata"]["all"]
    assert vc["pass_at_k"]["mean"] == pytest.approx(vo["pass_at_k"]["16"] - base_vo["pass_at_k"]["16"])
    # gained: solved by some model, never by the base
    cb = np.array([p["c"] for p in rows["base"]])
    union = {p["index"] for t in ("main-50", "main-400") for p, cb_ in zip(rows[t], cb) if p["c"] > 0 and cb_ == 0}
    assert json.loads(gained.read_text()) == sorted(union)
    out = capsys.readouterr().out
    assert "change in above-luck fraction" in out and "valid samples only" in out and "template list" in out


def test_report_without_template_files(evals, capsys):  # noqa: F811
    r = report(evals, "--base", "base", "--models", "main-400", "--template-prior", str(evals / "none.json"))
    assert r["nulls"]["main-400"] == ["floor"] and "template_prior" not in r and "valid_only" not in r
    assert "no template prior" in capsys.readouterr().out


def test_template_null_script(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    problems = [{"index": 1, "nums": [1, 2, 3], "target": 4}, {"index": 2, "nums": [2, 5, 9], "target": 6},
                {"index": 3, "nums": [1, 4, 6], "target": 9}]
    completions = {1: ["<answer>3 - 1 + 2</answer>", "no answer"],
                   2: ["<answer>9 - 5 + 2</answer>", "<answer>2*5-9</answer>"], 3: ["<answer>1 + 4</answer>"]}
    outcomes = {1: ["correct", "no_answer"], 2: ["correct", "wrong_value"], 3: ["wrong_numbers"]}
    (tmp_path / "evals" / "t").mkdir(parents=True)
    (tmp_path / "evals" / "t" / "counts.json").write_text("{}")  # read for the problem file the tag was sampled on
    with gzip.open(tmp_path / "evals" / "t" / "samples.jsonl.gz", "wt") as f:
        for p in problems:
            i = p["index"]
            f.write(json.dumps({"index": i, "completions": completions[i], "outcomes": outcomes[i],
                                "outcomes_lenient": outcomes[i]}) + "\n")
    module = script("template_null")
    monkeypatch.setattr(module, "load_eval", lambda: problems)
    module.main(["--tags", "t"])
    out = json.loads((tmp_path / "analysis" / "template_null" / "t.json").read_text())
    rates = {p["index"]: p["rate"] for p in out["problems"]}
    assert rates == pytest.approx({1: 0.0, 2: 0.0, 3: 0.5})
    assert [p["valid"] for p in out["problems"]] == [1, 2, 0]


def test_template_prior_stratum():
    module = script("template_prior")
    rng = np.random.default_rng(0)
    train = [{"nums": [1, 2, 3], "target": 4}, {"nums": [2, 5, 9], "target": 6}, {"nums": [1, 4, 6], "target": 9}]
    problems = [{"index": 7, "nums": [3, 4, 8], "target": 7}]   # 8 - 4 + 3 = s2 - s1 + s0, which solves training 2
    rates, sampler, cover, summary = module.stratum(3, train, problems, "rank", rng, 10)
    hits = hit_matrix([t for _, t in all_templates(3)], [slot_values(p["nums"]) for p in train],
                      [p["target"] for p in train])
    w = prior_weights(hits)
    solving = hit_matrix([t for _, t in all_templates(3)], [[3, 4, 8]], [7])[:, 0]
    assert rates[0] == pytest.approx(w[solving].sum()) and rates[0] > 0
    assert sampler.shape == (1, 256) and sampler[0, 0] == pytest.approx(rates[0])
    assert cover.shape == (1, 256) and summary["train_problems"] == 3 and summary["eval_solvable"] == 1.0


def test_compute_matched(evals, capsys):  # noqa: F811
    rng = np.random.default_rng(3)
    base = json.loads((evals / "evals" / "base" / "counts.json").read_text())
    n_nums = [p["n_nums"] for p in base["problems"]]
    write_eval(evals / "evals", "direct", rng.binomial(64, 0.05, size=len(n_nums)), 64, n_nums)
    for tag, tokens, style in (("base", 40.0, "reason"), ("direct", 5.0, "direct")):
        path = evals / "evals" / tag / "counts.json"
        meta = json.loads(path.read_text())
        meta["prompt"] = {"style": style}
        for p in meta["problems"]:
            p["mean_tokens"] = tokens
        path.write_text(json.dumps(meta))
    module = script("compute_matched")
    # "all" as the plain mean over the problems (the default reweighting is tested in test_budget.py)
    r = module.main(["--evals", str(evals / "evals"), "--a", "base", "--b", "direct", "--bootstrap", "100",
                     "--all-weights", "problems"])
    s = r["strata"]["all"]
    assert s["a_tokens"] == 40 and s["b_tokens"] == 5
    assert list(s["at_a_k"]) == [1, 2, 4, 8]                       # 8 reasoning samples = 64 direct ones
    row = s["at_a_k"][2]
    c = {t: np.array([p["c"] for p in json.loads((evals / "evals" / t / "counts.json").read_text())["problems"]])
         for t in ("base", "direct")}
    assert row["b_k"] == 16
    assert row["b"] == pytest.approx(passk.curve(c["direct"], 64, [16])[0])
    assert row["diff"] == pytest.approx(passk.curve(c["base"], 64, [2])[0] - row["b"])
    assert row["ci95"][0] <= row["diff"] <= row["ci95"][1]
    curves = passk.per_problem(c["direct"], 64, range(1, 65))
    assert module.interpolate(curves, 2.5) == pytest.approx((curves[:, 1] + curves[:, 2]) / 2)
    assert "a sample of A is 40 tokens, one of B 5" in capsys.readouterr().out


def test_report_pooled_lift(evals):  # noqa: F811
    r = report(evals, "--base", "base", "--models", "main-400", *write_nulls(evals, []))
    rows = json.loads((evals / "evals" / "main-400" / "counts.json").read_text())["problems"]
    three = [p for p in rows if p["n_nums"] == 3]
    c, v = sum(p["c"] for p in three), sum(p["outcomes"]["correct"] + p["outcomes"]["wrong_value"] for p in three)
    lift = r["models"]["main-400"]["coverage"]["3_numbers"]["pooled_lift"]
    assert lift["floor"] == pytest.approx(c / (v * 4 / 192)) and lift["prior"] == pytest.approx(c / (v * 0.1))
