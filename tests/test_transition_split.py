"""scripts/transition_split.py: split-sample bins of the base solve rate, dropped shares per mode, their difference."""
import json

import numpy as np
import pytest

from grpo_passk import evalset, passk
from test_passk_stats import script
from test_seed_report import write_counts

N_NUMS = np.array([3] * 40 + [4] * 120)


@pytest.fixture
def modes(tmp_path):
    rng = np.random.default_rng(13)
    theta = rng.beta(0.4, 2.5, size=len(N_NUMS))
    ev = tmp_path / "evals"
    for s in range(4):
        write_counts(ev, f"rb-s{s}", rng.binomial(32, theta), 32, N_NUMS, seed=s, model="rbase")
        write_counts(ev, f"db-s{s}", rng.binomial(32, theta), 32, N_NUMS, seed=s, model="dbase")
    keep = np.clip(theta * 3, 0, 1)
    write_counts(ev, "reason", rng.binomial(32, keep), 32, N_NUMS, model="reason")      # rarely drops a problem
    write_counts(ev, "direct", np.where(theta > 0.3, 32, 0), 32, N_NUMS, model="direct")  # drops everything weak
    write_counts(ev, "reason-copy", rng.binomial(32, keep), 32, N_NUMS, seed=1, model="reason")
    return ev, theta


def run(ev, tmp_path, *argv):
    out = tmp_path / "t.json"
    r = script("transition_split").main(["--evals", str(ev), "--bootstrap", "300", "--out", str(out), *argv])
    assert json.loads(out.read_text())["bins"] == r["bins"]
    return r


def test_bins_from_one_half_rates_from_the_other(modes, tmp_path):
    ev, theta = modes
    r = run(ev, tmp_path, "--mode", "reason", "rb-s0,rb-s1,rb-s2,rb-s3", "reason",
            "--mode", "direct", "db-s0,db-s1,db-s2,db-s3", "direct")
    assert r["modes"][0]["half_a"] == "rb-s0+rb-s1" and r["modes"][0]["half_b"] == "rb-s2+rb-s3"
    assert list(r["strata"]) == ["4_numbers", "3_numbers"]
    st = r["strata"]["4_numbers"]
    m = N_NUMS == 4
    ca, cb = (evalset.load(ev, spec)["counts"][m] for spec in ("rb-s0+rb-s1", "rb-s2+rb-s3"))
    cm = evalset.load(ev, "reason")["counts"][m]
    bins = passk.bin_by_rate(ca / 64, [0, 1 / 64, 1 / 8, 1 / 2, 1]) + 1
    for j, row in enumerate(st["modes"]["reason"]):
        inside = bins == j
        assert row["problems"] == int(inside.sum())
        if inside.any():
            assert row["base_rate_half_b"] == pytest.approx((cb[inside] / 64).mean())
            assert row["dropped"] == pytest.approx((cm[inside] == 0).mean())
    # the zero bin: half A never solved them, half B sometimes does (no regression to the mean in the bin's rate)
    zero = st["modes"]["reason"][0]
    assert zero["problems"] > 0 and zero["base_rate_half_b"] >= 0
    # direct drops every weak problem: its dropped share in the low bins is 1 and the difference is negative there
    low = st["difference"][1]
    assert st["modes"]["direct"][1]["dropped"] == 1 and low["difference"] < 0 and low["ci95"][1] < 0


def test_same_model_both_sides_gives_zero(modes, tmp_path):
    ev, _ = modes
    r = run(ev, tmp_path, "--mode", "a", "rb-s0,rb-s1,rb-s2,rb-s3", "reason",
            "--mode", "b", "rb-s0,rb-s1,rb-s2,rb-s3", "reason")
    for st in r["strata"].values():
        for d in st["difference"]:
            if d["difference"] is not None:
                assert d["difference"] == 0 and d["ci95"] == [0, 0]


def test_refusals(modes, tmp_path):
    ev, _ = modes
    with pytest.raises(SystemExit, match="exactly two"):
        run(ev, tmp_path, "--mode", "a", "rb-s0,rb-s1", "reason")
    with pytest.raises(SystemExit, match="at least two"):
        run(ev, tmp_path, "--mode", "a", "rb-s0", "reason", "--mode", "b", "db-s0,db-s1", "direct")
    with pytest.raises(SystemExit, match="rise from 0 to 1"):
        run(ev, tmp_path, "--mode", "a", "rb-s0,rb-s1", "reason", "--mode", "b", "db-s0,db-s1", "direct",
            "--edges", "0", "1/2", "1/4", "1")
