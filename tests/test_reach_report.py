"""scripts/reach_report.py: model-only / base-only counts, exact tests, zero bounds, noise floor, resample sets."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import evalset, inference
from grpo_passk.countdown import OUTCOMES, split_sha256

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reach_report = script("reach_report")


def write_counts(evals, tag, counts, n, n_nums, seed=0, model="m", index=None, lenient=None, temperature=0.6):
    index = list(range(1000, 1000 + len(counts))) if index is None else list(index)
    lenient = counts if lenient is None else lenient
    problems = []
    for i, c, cl, k in zip(index, counts, lenient, n_nums):
        mix = dict.fromkeys(OUTCOMES, 0) | {"correct": int(c), "wrong_value": n - int(c)}
        problems.append({"index": int(i), "n_nums": int(k), "c": int(c), "c_lenient": int(cl), "outcomes": mix,
                         "outcomes_lenient": mix, "mean_tokens": 10.0, "truncated": 1})
    meta = {"model": model, "n": n, "prompt": {"style": "reason"},
            "sampling": {"temperature": temperature, "top_p": 0.95, "max_tokens": 1024, "seed": seed},
            "eval_split": {"sha256": split_sha256()}, "subset": None, "problems": problems}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))


# per problem, (base seed 0, base seed 1, model seed 0, model seed 1) correct counts out of 16 each
PATTERN = [(0, 0, 5, 5),    # model-only, strong
           (0, 0, 1, 0),    # model-only, one hit
           (3, 3, 0, 0),    # base-only
           (2, 2, 2, 2),    # both, equal
           (0, 0, 0, 0),    # neither
           (1, 0, 0, 1),    # both, one hit each, in opposite halves
           (16, 16, 0, 0)]  # base-only, certain
N_NUMS = np.array([3] * 7 + [4] * 21)
ROWS = np.array(PATTERN * 4)


@pytest.fixture
def evals(tmp_path):
    ev = tmp_path / "evals"
    for j, (tag, model, seed) in enumerate([("b0", "base", 0), ("b1", "base", 1), ("m0", "rl", 0), ("m1", "rl", 1)]):
        write_counts(ev, tag, ROWS[:, j], 16, N_NUMS, seed=seed, model=model)
    return ev


def run(evals, tmp_path, *argv):
    out = tmp_path / "reach.json"
    report = reach_report.main(["--evals", str(evals), "--out", str(out), *argv])
    assert json.loads(out.read_text())
    return report


def test_counts_tests_and_bounds(evals, tmp_path):
    report = run(evals, tmp_path, "--pair", "t", "b0+b1", "m0+m1", "--sets")
    p = report["pairs"]["t"]
    assert p["n_base"] == p["n_model"] == 32 and p["matched"]
    four = p["strata"]["4_numbers"]
    assert four["problems"] == 21
    assert four["counts"] == {"model_only": 6, "base_only": 6, "both": 6, "neither": 3, "solved_base": 12,
                              "solved_model": 12}
    cb, cm = ROWS[:, 0] + ROWS[:, 1], ROWS[:, 2] + ROWS[:, 3]
    up, down = inference.exact_two_counts(cm, 32, cb, 32)
    rows = p["problems"]
    assert [r["p_model_higher"] for r in rows] == pytest.approx(up.tolist())
    assert [r["p_base_higher"] for r in rows] == pytest.approx(down.tolist())
    m = N_NUMS == 4
    rej_m, _ = inference.benjamini_hochberg(up[m])
    rej_b, _ = inference.benjamini_hochberg(down[m])
    ex = four["exact"]
    assert ex["model_higher"]["bh"] == rej_m.sum() and ex["base_higher"]["bh"] == rej_b.sum()
    # the strong model-only problem (10 of 32 against 0 of 32) is certified; the one-hit one is not
    assert ex["model_higher"]["bh_model_only"] == 3 and ex["base_higher"]["bh_base_only"] == 6
    assert ex["zero_bounds"]["base_zero"] == 9 and ex["zero_bounds"]["base_rate_below"] == pytest.approx(3 / 32)
    rr = ex["rate_ratio_lower_95"]["model_only"]
    assert rr["problems"] == 6 and rr["above_1"] == 3
    assert rr["max"] == pytest.approx(inference.rate_ratio_lower(10, 32, 0, 32))
    c6 = four["c6"]
    assert c6 == {"model_only": 6, "certified_losses": 6, "not_new_reach_allowed": True}


def test_noise_floor(evals, tmp_path):
    report = run(evals, tmp_path, "--pair", "t", "b0+b1", "m0+m1", "--sets")
    nf = report["pairs"]["t"]["noise_floor"]
    cb = ROWS[:, 0] + ROWS[:, 1]
    assert nf["expected_one_half_only"]["b0+b1"]["all"] == pytest.approx(inference.split_half_expected(cb, 32))
    h = nf["base_halves"]["strata"]["all"]
    only_first = int(((ROWS[:, 0] > 0) & (ROWS[:, 1] == 0)).sum())
    only_second = int(((ROWS[:, 1] > 0) & (ROWS[:, 0] == 0)).sum())
    assert (h["only_first"], h["only_second"]) == (only_first, only_second) == (4, 0)
    mh = nf["model_halves"]["strata"]["all"]
    assert (mh["only_first"], mh["only_second"]) == (int(((ROWS[:, 2] > 0) & (ROWS[:, 3] == 0)).sum()),
                                                      int(((ROWS[:, 3] > 0) & (ROWS[:, 2] == 0)).sum())) == (4, 4)
    mvb = nf["model_vs_base_halves"]["strata"]["all"]["first"]
    assert mvb["model_only"] == int(((ROWS[:, 2] > 0) & (ROWS[:, 0] == 0)).sum())


def test_identical_samplers_find_nothing(evals, tmp_path):
    report = run(evals, tmp_path, "--pair", "same", "b0+b1", "b0+b1", "--sets")
    r = report["pairs"]["same"]["strata"]["all"]
    assert r["counts"]["model_only"] == r["counts"]["base_only"] == 0
    assert r["exact"]["model_higher"]["bh"] == r["exact"]["base_higher"]["bh"] == 0
    assert all(x["p_model_higher"] >= 0.5 and x["p_base_higher"] >= 0.5 for x in report["pairs"]["same"]["problems"])


def test_unmatched_and_union(evals, tmp_path):
    report = run(evals, tmp_path, "--pair", "a", "b0+b1", "m0", "--pair", "b", "b1", "m1", "--union", "u", "a", "b",
                 "--sets")
    a = report["pairs"]["a"]
    assert not a["matched"] and not a["strata"]["all"]["c6"]["not_new_reach_allowed"]
    u = report["unions"]["u"]["strata"]["all"]
    reach = (ROWS[:, 0] + ROWS[:, 1] > 0) | (ROWS[:, 1] > 0)
    assert u["model_only"] == int(((ROWS[:, 2] > 0) & ~reach).sum())
    assert u["base_only"] == int((reach & (ROWS[:, 2] == 0)).sum())
    with pytest.raises(SystemExit):
        run(evals, tmp_path, "--pair", "a", "b0", "m0", "--union", "u", "a", "zzz", "--sets")


@pytest.fixture
def sets(tmp_path, monkeypatch):
    """A small universe for the resample sets: n = 16 tags on 28 problems, n = 64 resamples on the selected ones."""
    rng = np.random.default_rng(5)
    ev, an = tmp_path / "evals", tmp_path / "analysis"
    an.mkdir()
    theta = rng.beta(0.6, 2.0, size=len(N_NUMS))
    base = rng.binomial(16, theta)
    m1, m2 = rng.binomial(16, theta ** 0.5), rng.binomial(16, np.where(theta > 0.3, theta ** 0.3, 0.0))
    index = np.arange(1000, 1000 + len(N_NUMS))
    for tag, c, model in (("b256", base, "base"), ("m1", m1, "rl1"), ("m2", m2, "rl2")):
        write_counts(ev, tag, c, 16, N_NUMS, model=model)
    gained = sorted(int(i) for i in index[(base == 0) & ((m1 > 0) | (m2 > 0))])
    lost = sorted(int(i) for i in index[(base > 0) & (m2 == 0)])
    (an / "gained.json").write_text(json.dumps(gained))
    (an / "lost.json").write_text(json.dumps(lost))
    for name, idx in (("gained", gained), ("lost", lost)):
        pick = np.isin(index, idx)
        shuffled = rng.permutation(np.flatnonzero(pick))  # resamples list the problems in another order
        write_counts(ev, f"b-{name}", rng.binomial(64, theta[shuffled]), 64, N_NUMS[shuffled], model="base",
                     index=index[shuffled])
        write_counts(ev, f"m2-{name}", rng.binomial(64, (theta ** 0.3)[shuffled]), 64, N_NUMS[shuffled],
                     model="rl2", index=index[shuffled])
    small = {"G": {"file": "gained.json", "rule": "gained", "score": "strict", "ref": "b256", "models": ["m1", "m2"],
                   "built_by": "test", "base": "b-gained", "resampled": {"m2-gained": "m2"}},
             "L": {"file": "lost.json", "rule": "lost", "score": "strict", "ref": "b256", "models": ["m2"],
                   "built_by": "test", "base": "b-lost", "resampled": {"m2-lost": "m2"}}}
    monkeypatch.setattr(reach_report, "SETS", small)
    return ev, an, base, m2, gained, lost


def test_resample_sets(sets, tmp_path):
    ev, an, base, m2, gained, lost = sets
    out = tmp_path / "sets.json"
    report = reach_report.main(["--evals", str(ev), "--analysis", str(an), "--sets", "G", "L", "--out", str(out)])
    g = report["sets"]["G"]
    assert g["reproduced"] and g["only_in_file"] == [] and g["problems"] == len(gained)
    assert g["own_part"] == {"m1": int(((base == 0) & (evalset.load(ev, "m1")["c"] > 0)).sum()),
                             "m2": int(((base == 0) & (m2 > 0)).sum())}
    b = evalset.restrict(evalset.load(ev, "b-gained"), gained)
    m = evalset.restrict(evalset.load(ev, "m2-gained"), gained)
    row = g["scores"]["strict"]["models"]["m2-gained"]
    assert row["parts"]["set"]["counts"]["model_only"] == int(((m["c"] > 0) & (b["c"] == 0)).sum())
    assert row["parts"]["own"]["problems"] == g["own_part"]["m2"]
    assert g["scores"]["strict"]["base"]["solved"] == int((b["c"] > 0).sum())
    assert g["scores"]["strict"]["base"]["pass_at_k"][64] == pytest.approx(float((b["c"] > 0).mean()))
    lo = report["sets"]["L"]
    assert lo["reproduced"] and lo["own_part"] == {"m2": len(lost)}
    # a hand-edited list is caught
    (an / "gained.json").write_text(json.dumps(gained + [9999]))
    with pytest.raises(SystemExit):  # the resampled tags do not hold problem 9999
        reach_report.main(["--evals", str(ev), "--analysis", str(an), "--sets", "G"])
    (an / "gained.json").write_text(json.dumps(gained[1:]))
    write_counts(ev, "b-short", [0] * (len(gained) - 1), 64, [4] * (len(gained) - 1), model="base",
                 index=gained[1:])
    reach_report.SETS["G"] = reach_report.SETS["G"] | {"base": "b-short", "resampled": {}}
    report = reach_report.main(["--evals", str(ev), "--analysis", str(an), "--sets", "G"])
    assert not report["sets"]["G"]["reproduced"] and report["sets"]["G"]["only_in_rebuild"] == [gained[0]]


def test_reach_base_union(sets, tmp_path):
    ev, an, base, m2, gained, lost = sets
    write_counts(ev, "b-big", np.where(np.arange(len(N_NUMS)) % 2 == 0, 1, 0), 64, N_NUMS, model="base", seed=3)
    report = reach_report.main(["--evals", str(ev), "--analysis", str(an), "--sets", "G", "--reach-base", "b-big"])
    reach = report["sets"]["G"]["scores"]["strict"]["reach"]
    b = evalset.restrict(evalset.load(ev, "b-gained"), gained)
    big = evalset.restrict(evalset.load(ev, "b-big"), gained)
    assert reach["union"] == int(((b["c"] > 0) | (big["c"] > 0)).sum())
    assert reach["union"] + reach["neither"] == len(gained)
    # both at one temperature: a larger sample, not C6's union of T 0.6 and T 1.0 (review 11/21, plan issue 6)
    assert reach["resampled_base_setting"] == {"temperature": 0.6, "n": 64} and not reach["c6_union"]


def test_reach_base_at_another_temperature_is_c6_union(sets, tmp_path, capsys):
    ev, an, base, m2, gained, lost = sets
    write_counts(ev, "b-t1", np.where(np.arange(len(N_NUMS)) % 3 == 0, 2, 0), 64, N_NUMS, model="base", seed=4,
                 temperature=1.0)
    report = reach_report.main(["--evals", str(ev), "--analysis", str(an), "--sets", "G", "--reach-base", "b-t1"])
    reach = report["sets"]["G"]["scores"]["strict"]["reach"]
    assert reach["c6_union"] and reach["extra_base_setting"] == {"temperature": 1.0, "n": 64}
    out = capsys.readouterr().out
    assert "b-gained at T 0.6 (n 64)" in out and "b-t1 at T 1.0 (n 64)" in out and "union of the two temperatures" in out
