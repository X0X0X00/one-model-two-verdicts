"""What passk_report.py claims: band ranges instead of the point k*, reweighted "all", nulls, noise floors, k = n/2."""
import json

import numpy as np
import pytest

from grpo_passk import passk
from test_nulls import write_nulls
from test_passk_stats import evals, report, write_eval, write_floor  # noqa: F401 (fixture)

SHARES = {3: 245 / 500, 4: 255 / 500}


def counts(ev, tag, key="c"):
    rows = json.loads((ev / "evals" / tag / "counts.json").read_text())["problems"]
    return np.array([p[key] for p in rows]), np.array([p["n_nums"] for p in rows])


def test_band_ranges():
    ks = np.arange(1, 9)
    lo = np.array([0.1, 0.1, 0.05, -0.1, -0.2, -0.3, -0.3, -0.3])
    hi = np.array([0.3, 0.3, 0.2, 0.1, -0.01, -0.1, -0.1, -0.1])
    r = passk.band_ranges(ks, lo, hi)
    assert r["ahead"] == [[1, 3]] and r["behind"] == [[5, 8]] and r["k_max"] == 8
    assert r["ahead_up_to"] == 3 and r["behind_from"] == 5 and r["behind_up_to"] == 0 and r["ahead_from"] is None
    assert r["certified_crossover"] and not r["certified_reverse"]
    r = passk.band_ranges(ks, -hi, -lo)                                   # the mirror image: reference first
    assert r["behind_up_to"] == 3 and r["ahead_from"] == 5 and r["certified_reverse"] and not r["certified_crossover"]
    r = passk.band_ranges(ks, lo, hi + 1)                                 # never behind: ahead up to 3, no crossover
    assert r["ahead_up_to"] == 3 and r["behind"] == [] and r["behind_from"] is None and not r["certified_crossover"]
    r = passk.band_ranges(ks, np.full(8, 0.1), np.full(8, 0.2))
    assert r["ahead_up_to"] == 8 and r["ahead_from"] == 1


def test_weighted_bootstrap_is_the_share_weighted_mean():
    rng = np.random.default_rng(0)
    groups = np.array([3] * 7 + [4] * 13)
    values = rng.normal(size=(20, 4))
    idx = passk.bootstrap_indices(20, 300, seed=1, groups=groups)
    w = passk.stratum_weights(groups, {3: 245, 4: 255})
    assert w.sum() == pytest.approx(1) and w[0] == pytest.approx(SHARES[3] / 7) and w[-1] == pytest.approx(SHARES[4] / 13)
    per = {g: passk.resample_means(values[groups == g], passk.subset(idx, groups == g)) for g in (3, 4)}
    expected = SHARES[3] * per[3] + SHARES[4] * per[4]
    assert passk.resample_means(values, idx, w) == pytest.approx(expected)
    lo, hi = passk.bootstrap_ci(values, idx, weights=w)
    assert lo == pytest.approx(np.quantile(expected, 0.025, axis=0)) and hi == pytest.approx(np.quantile(expected, 0.975, axis=0))
    assert passk.bootstrap_ci(values, idx)[0] == pytest.approx(np.quantile(passk.resample_means(values, idx), 0.025, axis=0))
    assert passk.stratum_weights(groups) == pytest.approx(np.full(20, 1 / 20))
    assert passk.stratum_weights(groups[groups == 4], {3: 245, 4: 255}) == pytest.approx(np.full(13, 1 / 13))
    assert passk.weighted_median([1.0, 2.0, 3.0, 10.0], [0.1, 0.1, 0.1, 0.7]) == 10.0
    assert passk.weighted_median([1.0, 2.0, 3.0, 10.0], [0.25] * 4) == 2.0


def test_all_is_reweighted(evals):  # noqa: F811
    args = ["--base", "base", "--base2", "base-s1", "--kernel-base", "base-t1", "--models", "main-400", *write_nulls(
        evals, ["main-400"]), "--valid-k", "16"]
    r = report(evals, *args)
    old = report(evals, *args, "--all-weights", "problems")
    assert r["all_weights"] == pytest.approx({"3_numbers": SHARES[3], "4_numbers": SHARES[4]})
    assert old["all_weights"] == "problems"
    c, n_nums = counts(evals, "main-400")
    cb, _ = counts(evals, "base")
    three = n_nums == 3

    def mix(x):
        return SHARES[3] * x[three].mean() + SHARES[4] * x[~three].mean()

    m, mo = r["models"]["main-400"], old["models"]["main-400"]
    assert m["pass_at_k"]["all"]["1"] == pytest.approx(mix(c / 64))
    assert mo["pass_at_k"]["all"]["1"] == pytest.approx((c / 64).mean())       # the old "all": every problem the same
    for name in ("3_numbers", "4_numbers"):                                     # strata do not change
        assert m["pass_at_k"][name] == mo["pass_at_k"][name] and m["coverage"][name] == mo["coverage"][name]
        assert m["vs_ref"]["strata"][name]["d_k"] == mo["vs_ref"]["strata"][name]["d_k"]
    for k in (1, 8, 64):
        assert m["curve"]["all"][k - 1] == pytest.approx(SHARES[3] * m["curve"]["3_numbers"][k - 1]
                                                         + SHARES[4] * m["curve"]["4_numbers"][k - 1])
    d = np.array(m["vs_ref"]["strata"]["all"]["d_k"]["mean"])
    d3, d4 = (np.array(m["vs_ref"]["strata"][s]["d_k"]["mean"]) for s in ("3_numbers", "4_numbers"))
    assert d == pytest.approx(SHARES[3] * d3 + SHARES[4] * d4)
    cov = m["coverage"]
    assert cov["all"]["mean_validity"] == pytest.approx(SHARES[3] * cov["3_numbers"]["mean_validity"]
                                                        + SHARES[4] * cov["4_numbers"]["mean_validity"])
    assert cov["all"]["above_luck"] == cov["3_numbers"]["above_luck"] + cov["4_numbers"]["above_luck"]  # a count
    assert m["outcomes"]["all"]["correct"] == pytest.approx(mix(c / 64))
    assert m["se_gap"]["all"] == pytest.approx(mix((cb > 0).astype(float)) - mix(c / 64))
    assert m["mean_tokens_by_stratum"]["4_numbers"] == 5.0
    ch, ch3, ch4 = (m["vs_ref"]["strata"][s]["above_luck_change"]["floor"] for s in ("all", "3_numbers", "4_numbers"))
    assert ch["mean"] == pytest.approx(SHARES[3] * ch3["mean"] + SHARES[4] * ch4["mean"])
    assert ch["ci95"][0] <= ch["mean"] <= ch["ci95"][1]
    # gained / lost and the noise floor are counts: the same under either weighting
    assert r["noise_floor"] == old["noise_floor"]
    assert m["vs_ref"]["strata"]["all"]["lost"] == mo["vs_ref"]["strata"]["all"]["lost"]
    kern = m["kernel"]["strata"]["all"]
    assert [row["problems"] for row in kern] == [row["problems"] for row in mo["kernel"]["strata"]["all"]]


def test_old_fields_stay_and_point_label_is_not_printed(evals, capsys):  # noqa: F811
    r = report(evals, "--base", "base", "--models", "main-50", "main-400")
    out = capsys.readouterr().out
    vs = r["models"]["main-400"]["vs_ref"]["strata"]["4_numbers"]
    for key in ("d_k", "band_crit", "at", "crossover", "crossover_bootstrap", "certified_crossover", "model_ahead",
                "ref_ahead", "gained", "lost", "above_luck_change"):
        assert key in vs
    assert "boot nev" not in out and "point crossover k* is not printed" in out
    # the certified ranges stop at n/2 = 32 and agree with the full-range runs of the band
    c = vs["certified"]
    every = np.arange(1, 65)
    lo, hi = np.array(vs["d_k"]["lo"]), np.array(vs["d_k"]["hi"])
    assert c["k_max"] == 32 and c["ahead"] == passk.runs(every[:32], lo[:32] > 0)
    assert c["behind"] == passk.runs(every[:32], hi[:32] < 0)
    assert c["certified_crossover"] == passk.certified_crossover(lo[:32], hi[:32])
    assert f"{c['ahead'][0][0]}-{c['ahead'][0][1]}" in out


def test_headline_and_single_model_ci(evals):  # noqa: F811
    r = report(evals, "--base", "base", "--models", "main-400")
    for tag in ("base", "main-400"):
        m = r["models"][tag]
        h = m["headline"]["4_numbers"]
        assert h["k"] == 32 and h["pass_at_k"]["mean"] == pytest.approx(m["curve"]["4_numbers"][31])
        assert h["pass_at_1"]["mean"] == pytest.approx(m["pass_at_k"]["4_numbers"]["1"])
        for x in (h["pass_at_1"], h["pass_at_k"]):
            assert x["ci95"][0] <= x["mean"] <= x["ci95"][1] and x["ci95"][0] < x["ci95"][1]
        for k, (lo, hi) in m["pass_at_k_ci"]["all"].items():
            assert lo <= m["pass_at_k"]["all"][k] <= hi
    vs = r["models"]["main-400"]["vs_ref"]["strata"]["4_numbers"]
    assert vs["headline"]["k"] == 32 and vs["headline"]["mean"] == pytest.approx(vs["d_k"]["mean"][31])
    assert vs["headline"]["band"] == pytest.approx([vs["d_k"]["lo"][31], vs["d_k"]["hi"][31]])
    lo, hi = vs["headline"]["ci95"]
    assert vs["headline"]["band"][0] <= lo <= vs["headline"]["mean"] <= hi <= vs["headline"]["band"][1]


def test_lost_out_mirrors_gained_out(evals):  # noqa: F811
    lost, gained = evals / "lost.json", evals / "gained.json"
    r = report(evals, "--base", "base", "--models", "main-50", "main-400", "--lost-out", str(lost),
               "--gained-out", str(gained))
    cb, _ = counts(evals, "base")
    rows = json.loads((evals / "evals" / "base" / "counts.json").read_text())["problems"]
    index = np.array([p["index"] for p in rows])
    expect_lost, expect_gained = set(), set()
    for tag in ("main-50", "main-400"):
        c, _ = counts(evals, tag)
        expect_lost |= set(index[(cb > 0) & (c == 0)].tolist())
        expect_gained |= set(index[(cb == 0) & (c > 0)].tolist())
    assert json.loads(lost.read_text()) == sorted(expect_lost) and len(expect_lost) > 0
    assert json.loads(gained.read_text()) == sorted(expect_gained)
    assert r["lost_out"] == {"path": str(lost), "kind": "lost", "ref": "base", "tags": ["main-50", "main-400"],
                             "problems": len(expect_lost)}
    assert r["gained_out"]["problems"] == len(expect_gained)
    assert r["models"]["main-400"]["vs_ref"]["strata"]["all"]["lost"] <= len(expect_lost)


def test_split_half_noise_floor_in_report(evals):  # noqa: F811
    r = report(evals, "--base", "base", "--models", "main-400")
    cb, n_nums = counts(evals, "base")
    sh = r["split_half_noise"]
    assert sh["tag"] == "base" and sh["n"] == 64 and sh["half"] == 32
    probs = passk.split_half_noise(cb, 64)
    for name, m in (("all", np.ones(len(cb), bool)), ("4_numbers", n_nums == 4)):
        assert sh["strata"][name]["expected"] == pytest.approx(probs[m].sum())
        lo, hi = sh["strata"][name]["range95"]
        assert lo <= sh["strata"][name]["expected"] <= hi


def test_target_blind_sampler_is_level_with_its_null(tmp_path):
    """A model that samples k times at the prior's hit rate is a target-blind sampler: model - prior sampler is zero
    in expectation at every k, so the band certifies nothing; against the weaker floor it is ahead."""
    rng = np.random.default_rng(8)
    n_nums = np.array([3] * 100 + [4] * 200)
    prior_rate = np.where(n_nums == 3, rng.uniform(0.02, 0.3, 300), rng.uniform(0.0005, 0.03, 300))
    ev = tmp_path / "evals"
    write_eval(ev, "base", rng.binomial(128, prior_rate), 128, n_nums)
    write_eval(ev, "blind", rng.binomial(128, prior_rate), 128, n_nums)
    write_floor(tmp_path / "floor.json", n_nums)
    prior = [{"index": 1000 + i, "n_nums": int(k), "rate": float(r), "greedy_k": None}
             for i, (k, r) in enumerate(zip(n_nums, prior_rate))]
    (tmp_path / "prior.json").write_text(json.dumps({"ks": passk.default_ks(256), "problems": prior}))
    r = report(tmp_path, "--base", "base", "--models", "blind", "--template-prior", str(tmp_path / "prior.json"),
               "--valid-k", "0")
    for tag in ("base", "blind"):
        vn = r["models"][tag]["vs_nulls"]["prior_sampler"]
        assert vn["k_max"] == 128 and vn["claim_k_max"] == 64
        for name in ("all", "3_numbers", "4_numbers"):
            c = vn["strata"][name]["certified"]
            assert c["ahead"] == [] and c["behind"] == [], (tag, name, c)
            at = vn["strata"][name]["at"]["64"]
            assert at["band"][0] <= 0 <= at["band"][1]
        floor = r["models"][tag]["vs_nulls"]["floor"]["strata"]["4_numbers"]["certified"]
        assert floor["ahead_up_to"] == 64                          # the floor is far weaker than the prior here
    vs = r["models"]["blind"]["vs_ref"]["strata"]["all"]["certified"]   # two draws of one sampler: level
    assert vs["ahead"] == [] and vs["behind"] == []


def test_base2_with_pooled_seeds(evals):  # noqa: F811
    def seed(tag, value):
        path = evals / "evals" / tag / "counts.json"
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"sampling": meta["sampling"] | {"seed": value}}))

    seed("base", [0, 1, 2, 3])
    seed("base-s1", [3, 4, 5, 6])
    with pytest.raises(SystemExit, match="same seed"):
        report(evals, "--base", "base", "--base2", "base-s1")
    seed("base-s1", [4, 5, 6, 7])
    assert "noise_floor" in report(evals, "--base", "base", "--base2", "base-s1")


def test_all_weights_argument(evals):  # noqa: F811
    with pytest.raises(SystemExit, match="no share to the \\[4\\]-number"):
        report(evals, "--base", "base", "--all-weights", "3:1")
    with pytest.raises(SystemExit):
        report(evals, "--base", "base", "--all-weights", "3-245")      # argparse: not count:share pairs
    r = report(evals, "--base", "base", "--all-weights", "3:1,4:1")    # equal shares
    m = r["models"]["base"]
    assert m["pass_at_k"]["all"]["1"] == pytest.approx((m["pass_at_k"]["3_numbers"]["1"]
                                                        + m["pass_at_k"]["4_numbers"]["1"]) / 2)
