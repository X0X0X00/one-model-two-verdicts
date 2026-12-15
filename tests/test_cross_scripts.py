"""One quantity, several scripts: pooled pass@k, truncation and token means must agree wherever they are computed.

Eval seeds are pooled three ways: on disk by scripts/pool_counts.py (read by passk_report.py), in memory by
grpo_passk/pooling.py (exchange_rate.py, compute_matched.py, cap_curve.py) and by grpo_passk/evalset.py (seed_report.py,
reach_report.py, dynamics.py). These tests run the scripts on the same synthetic seeds and compare what they report.
"""
import json

import numpy as np
import pytest

from grpo_passk import evalset, inference, passk, pooling, search
from test_passk_stats import script
from test_pool_counts import N_NUMS, write_seed

BASE = ("b", "b-s1", "b-s2", "b-s3")
MODEL = ("m", "m-s1", "m-s2", "m-s3")


@pytest.fixture
def pooled(tmp_path):
    """Four eval seeds of a base and of a trained model (n 16 each), each family also pooled on disk (n 64)."""
    rng = np.random.default_rng(11)
    theta = rng.beta(0.6, 2.0, size=len(N_NUMS))
    sharp = np.where(theta > np.median(theta), theta ** 0.3, theta / 4)
    evals = tmp_path / "evals"
    for tags, t, model in ((BASE, theta, "/models/base"), (MODEL, sharp, "/models/trained")):
        for seed, tag in enumerate(tags):
            write_seed(evals, tag, seed, 16, t, rng, model=model)
        script("pool_counts").main(["--evals", str(evals), "--output-root", str(evals), "--tags", *tags,
                                    "--out-tag", f"{tags[0]}-pool"])
    none = str(tmp_path / "none.json")
    # every script's default "all" is the 245 : 255 reweighting (decision rule 1), so "all" agrees too
    rep = script("passk_report").main(["--evals", str(evals), "--base", "b-pool", "--models", "m-pool",
                                       "--bootstrap", "50", "--floor", none, "--template-prior", none])
    return tmp_path, evals, rep


def test_three_poolings_give_the_same_counts(pooled):
    _, evals, _ = pooled
    for tags in (BASE, MODEL):
        disk = json.loads((evals / f"{tags[0]}-pool" / "counts.json").read_text())
        memory = pooling.load(evals, list(tags))
        spec = evalset.load(evals, "+".join(tags))
        assert disk["n"] == memory["n"] == spec["n"] == 64
        for key in ("c", "c_lenient", "truncated"):
            on_disk = [p[key] for p in disk["problems"]]
            assert on_disk == [p[key] for p in memory["problems"]] == spec[key].tolist()
        tokens = [p["mean_tokens"] for p in disk["problems"]]
        assert tokens == pytest.approx([p["mean_tokens"] for p in memory["problems"]], abs=1e-12)
        assert tokens == pytest.approx(spec["mean_tokens"].tolist(), abs=1e-12)


def test_pooled_pass_at_k_agrees_across_scripts(pooled):
    tmp_path, evals, rep = pooled
    ex = script("exchange_rate").main(["--evals", str(evals), "--base", *BASE, "--model", *MODEL,
                                       "--bootstrap", "50", "--out", str(tmp_path / "x.json")])
    seeds = script("seed_report").main(["--evals", str(evals), "--base", "+".join(BASE), "--seeds", "+".join(MODEL),
                                        "--bootstrap", "50", "--out", str(tmp_path / "s.json")])
    for name in ("all", "3_numbers", "4_numbers"):
        base, model = rep["models"]["b-pool"]["pass_at_k"][name], rep["models"]["m-pool"]["pass_at_k"][name]
        for k, row in ex["strata"][name]["at_k"].items():
            assert row["base"] == pytest.approx(base[int(k)], abs=1e-12)
            assert row["model"] == pytest.approx(model[int(k)], abs=1e-12)
        s = seeds["vs_base"]["strata"][name]
        for k, value in s["ref_pass_at_k"].items():
            assert value == pytest.approx(base[int(k)], abs=1e-12)
        for k, value in s["seeds"]["+".join(MODEL)]["pass_at_k"].items():
            assert value == pytest.approx(model[int(k)], abs=1e-12)
        # token means and truncation: passk_report's per-stratum means against exchange_rate and the summed counts
        assert ex["strata"][name]["base_tokens"] == pytest.approx(rep["models"]["b-pool"]["mean_tokens_by_stratum"][name])
        assert ex["strata"][name]["model_tokens"] == pytest.approx(rep["models"]["m-pool"]["mean_tokens_by_stratum"][name])
        m = pooling.strata(np.array(N_NUMS))[name]
        trunc = evalset.load(evals, "+".join(BASE))["truncated"][m]
        w = passk.mask_weights(np.array(N_NUMS), m)
        assert (w is None) == (name != "all")
        assert rep["models"]["b-pool"]["truncated_by_stratum"][name] == pytest.approx(passk.wmean(trunc, w) / 64)
    assert rep["all_weights"] == ex["all_weights"] == seeds["all_weights"]


def test_reach_counts_match_the_gained_and_lost_lists(pooled):
    tmp_path, evals, rep = pooled
    r = script("reach_report").main(["--evals", str(evals), "--pair", "p", "+".join(BASE), "+".join(MODEL),
                                     "--sets", "--out", str(tmp_path / "r.json")])
    expected = r["pairs"]["p"]["noise_floor"]["expected_one_half_only"]["+".join(BASE)]
    for name in ("all", "3_numbers", "4_numbers"):
        counts = r["pairs"]["p"]["strata"][name]["counts"]
        vs = rep["models"]["m-pool"]["vs_ref"]["strata"][name]
        assert (counts["model_only"], counts["base_only"]) == (vs["gained"], vs["lost"])
        # the split-half expectation: passk.split_half_noise in passk_report, inference.split_half_expected here
        assert expected[name] == pytest.approx(rep["split_half_noise"]["strata"][name]["expected"], rel=1e-9)


def test_two_t_implementations_agree():
    # grpo_passk/search.py (search_decompose.py) and grpo_passk/inference.py (seed_report.py) each carry a t quantile
    for df in (1, 2, 3, 4, 5, 10, 30, 47.36, 120):
        for q in (0.9, 0.95, 0.975, 0.995):
            assert search.t_quantile(q, df) == pytest.approx(inference.t_ppf(q, df), rel=1e-9)
        for t in (-3.0, -0.5, 0.0, 1.0, 2.5):
            assert search.t_cdf(t, df) == pytest.approx(inference.t_cdf(t, df), abs=1e-12)
    assert inference.t_ppf(0.975, 4) == pytest.approx(2.776445, abs=1e-6)


def test_a_pooled_tag_is_not_pooled_again(pooled):
    # pool_counts.py refuses a pooled source; the two in-memory poolings must too, or its seeds would count twice
    _, evals, _ = pooled
    with pytest.raises(SystemExit, match="itself pooled"):
        pooling.load(evals, ["b-pool", "b"])
    with pytest.raises(SystemExit, match="itself pooled"):
        evalset.load(evals, "b-pool+b")
    with pytest.raises(SystemExit, match="itself a pooled tag"):
        script("pool_counts").main(["--evals", str(evals), "--output-root", str(evals), "--tags", "b-pool", "b",
                                    "--out-tag", "again"])
    # one pooled tag alone reads like any other tag
    assert pooling.load(evals, ["b-pool"])["n"] == evalset.load(evals, "b-pool")["n"] == 64
