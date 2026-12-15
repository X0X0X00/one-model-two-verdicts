import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import passk

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
spec = importlib.util.spec_from_file_location("decompose", SCRIPTS / "decompose.py")
dec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dec)


def write(path, rows, lenient=None):
    """An npz as analyze_attempts.py saves it. rows: (index, n_nums, [(m, h, valid, correct), ...]) per problem;
    lenient: (valid, correct) per completion, else the strict score."""
    index, n_nums, m, h, valid, correct = (np.array(x) for x in zip(*[(i, k, *c) for i, k, cs in rows for c in cs]))
    valid_l, correct_l = (valid, correct) if lenient is None else (np.array(x) for x in zip(*lenient))
    np.savez_compressed(path, index=index, n_nums=n_nums, g=np.full(len(m), 0.01), n_attempts=m, n_hits=h,
                        any_hit=h > 0, correct=correct.astype(bool), correct_lenient=correct_l.astype(bool),
                        valid=valid.astype(bool), valid_lenient=valid_l.astype(bool),
                        final_in_attempts=valid.astype(bool))


def random_rows(rng, problems, skill, breadth, validity, select, e=0.0):
    """Problems 100, 101, ... (every third has 4 numbers) with 2 to 11 completions each and per-problem skill."""
    rows = []
    for i in range(problems):
        k = 4 if i % 3 == 0 else 3
        p = min(1.0, skill * rng.uniform(0.3, 1.7) / (4 if k == 4 else 1))
        comps = []
        for _ in range(rng.integers(2, 12)):
            m = rng.poisson(breadth)
            h = rng.binomial(m, p)
            valid = rng.random() < validity
            correct = valid and rng.random() < (select if h else e)
            comps.append((m, h, valid, correct))
        rows.append((100 + i, k, comps))
    return rows


def run(tmp_path, *args):
    return dec.main(["--attempts-dir", str(tmp_path), "--bootstrap", "300", *args])


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(0)
    write(tmp_path / "base.npz", random_rows(rng, 30, 0.2, 1.0, 0.6, 0.7, e=0.05))
    write(tmp_path / "rl.npz", random_rows(rng, 30, 0.3, 3.0, 0.9, 0.8))
    return tmp_path


def test_terms_sum_to_the_total(pair):
    report = run(pair, "--base", "base", "--models", "rl", "--out", str(pair / "r.json"))
    assert json.loads((pair / "r.json").read_text()) == report
    assert report["strata"]["all"]["tags"]["base"]["e"] > 0
    for st in report["strata"].values():
        for r in st["tags"].values():
            log = r["log"]
            assert log["v"] + log["Q"] + log["rho"] + log["s"] == pytest.approx(log["vqs"], abs=1e-12)
            assert r["pass_at_1"] == pytest.approx(r["v"] * r["q"] * r["s"] + r["e"], abs=1e-12)
        c, tags = st["vs_base"]["rl"], st["tags"]
        assert c["total"]["value"] == pytest.approx(tags["rl"]["log"]["vqs"] - tags["base"]["log"]["vqs"], abs=1e-12)
        assert sum(t["value"] for t in c["terms"].values()) == pytest.approx(c["total"]["value"], abs=1e-12)
        assert sum(t["share"] for t in c["terms"].values()) == pytest.approx(1)
        assert c["share_v_plus_M"]["value"] == pytest.approx(c["terms"]["v"]["share"] + c["terms"]["M"]["share"])
        lo, hi = c["share_v_plus_M"]["ci95"]
        assert lo <= hi and c["bootstrap_dropped"] < 0.5  # 4-number base resamples without a hit are dropped
    assert report["strata"]["all"]["vs_base"]["rl"]["bootstrap_dropped"] == 0

    # the identity also holds in every resample
    data = {t: dec.load(pair, t, "strict") for t in ("base", "rl")}
    common = dec.common_problems(data, False)
    idx = passk.bootstrap_indices(len(common), 50, 1, groups=dec.problem_n_nums(data, common))
    width = 1 + max(d["m"].max() for d in data.values())
    f0, f1 = (dec.factors(dec.means(dec.problem_means(data[t], common, width)[0], idx)) for t in ("base", "rl"))
    total, parts = dec.terms(f0, f1)
    assert f0["ok"].all() and f1["ok"].all()
    np.testing.assert_allclose(sum(parts.values()), total, atol=1e-12)
    np.testing.assert_allclose(np.log(f1["Q"]) - np.log(f0["Q"]), parts["a"] + parts["M"], atol=1e-12)


def test_shapley_symmetry_efficiency_and_dummy():
    log_q = np.log(np.random.default_rng(1).uniform(0.1, 1, size=(2, 2)))
    phi_a, phi_m = dec.shapley(log_q)
    assert phi_a + phi_m == pytest.approx(log_q[1][1] - log_q[0][0])        # efficiency
    assert dec.shapley(log_q.T)[::-1] == pytest.approx((phi_a, phi_m))       # swapping the players swaps the values
    assert dec.shapley(np.log([[0.2, 0.5], [0.2, 0.5]])) == pytest.approx((0, np.log(2.5)))  # a changes nothing


def test_symmetric_players_split_evenly(tmp_path):
    # base: one attempt at a = 1/2; model: two attempts at a = 3/4. Q(a1, M0) = 3/4 = 1 - (1 - 1/2)^2 = Q(a0, M1)
    write(tmp_path / "base.npz", [(1, 3, [(1, 1, True, True)] * 2 + [(1, 0, True, False)] * 2)])
    write(tmp_path / "rl.npz", [(1, 3, [(2, 2, True, True), (2, 1, True, True)] * 2)])
    report = run(tmp_path, "--base", "base", "--models", "rl")
    assert list(report["strata"]) == ["all", "3_numbers"]
    c = report["strata"]["all"]["vs_base"]["rl"]
    assert c["terms"]["a"]["value"] == pytest.approx(c["terms"]["M"]["value"])
    assert c["terms"]["a"]["value"] == pytest.approx(np.log(0.9375 / 0.5) / 2)
    assert c["terms"]["rho"]["value"] == pytest.approx(np.log(1 / 0.9375))
    assert c["total"]["value"] == pytest.approx(np.log(2))
    assert report["strata"]["all"]["tags"]["rl"]["m_dist"] == {"2": 1.0}


def test_problems_weigh_equally(tmp_path):
    rows = [(1, 3, [(1, 1, True, True)] * 2),
            (2, 3, [(1, 1, True, True)] * 2 + [(1, 0, True, False)] * 6),
            (3, 4, [(2, 0, False, False)] * 3 + [(2, 1, True, True)])]
    write(tmp_path / "base.npz", rows)
    write(tmp_path / "more.npz", [(i, k, cs * j) for (i, k, cs), j in zip(rows, (5, 1, 3))])  # other n per problem
    report = run(tmp_path, "--base", "base", "--models", "more")
    three = report["strata"]["3_numbers"]["tags"]["base"]
    assert three["q"] == pytest.approx((1 + 0.25) / 2)  # pooled over completions it would be 4 / 10
    assert (three["a"], three["s"], three["pass_at_1"]) == pytest.approx((0.625, 1, 0.625))
    every = report["strata"]["all"]["tags"]
    assert (every["base"]["v"], every["base"]["pass_at_1"]) == pytest.approx((0.75, 0.5))
    assert every["base"]["completions"] == 14 and every["more"]["completions"] == 30
    keys = ("v", "a", "q", "s", "Q", "rho")
    for st in report["strata"].values():
        assert [st["tags"]["more"][k] for k in keys] == pytest.approx([st["tags"]["base"][k] for k in keys])
        c = st["vs_base"]["more"]
        assert c["total"]["value"] == pytest.approx(0, abs=1e-12)
        assert all(t["value"] == pytest.approx(0, abs=1e-12) for t in c["terms"].values())


def test_mismatched_problems_need_intersect(tmp_path, capsys):
    rng = np.random.default_rng(2)
    rows_a, rows_b = random_rows(rng, 12, 0.3, 2.0, 0.8, 0.8), random_rows(rng, 12, 0.4, 3.0, 0.9, 0.8)
    write(tmp_path / "a.npz", rows_a[:9])
    write(tmp_path / "b.npz", rows_b[3:])
    with pytest.raises(SystemExit, match="--intersect"):
        run(tmp_path, "--base", "a", "--models", "b")
    report = run(tmp_path, "--base", "a", "--models", "b", "--intersect")
    assert "kept 6 common problems (a 9, b 9)" in capsys.readouterr().out
    assert report["problems"] == {"used": 6, "per_tag": {"a": 9, "b": 9}}
    write(tmp_path / "a6.npz", rows_a[3:9])
    write(tmp_path / "b6.npz", rows_b[3:9])
    same = run(tmp_path, "--base", "a6", "--models", "b6")
    rename = {"a6": "a", "b6": "b"}
    for name, st in same["strata"].items():
        assert {rename[t]: r for t, r in st["tags"].items()} == report["strata"][name]["tags"]
        assert st["vs_base"]["b6"] == report["strata"][name]["vs_base"]["b"]

    write(tmp_path / "probe.npz", [(-1, 3, [(1, 1, True, True)])])
    with pytest.raises(SystemExit, match="eval index"):
        run(tmp_path, "--base", "probe")


def test_degenerate_strata(tmp_path):
    three = [(1, 3, [(1, 1, True, True), (1, 0, True, False)]), (2, 3, [(1, 0, True, False)] * 2),
             (3, 3, [(1, 0, True, False)] * 2)]
    four = [(4, 4, [(1, 0, True, False)] * 2), (5, 4, [(2, 0, False, False)] * 2)]  # no hit: q = 0
    write(tmp_path / "base.npz", three + four)
    write(tmp_path / "rl.npz", [(i, k, [(2, 1, True, True)] * 2) for i, k, _ in three + four])
    report = run(tmp_path, "--base", "base", "--models", "rl", "--bootstrap", "1000")
    st = report["strata"]["4_numbers"]
    assert st["vs_base"]["rl"] == {"total": None, "terms": None, "share_v_plus_M": None}
    assert st["tags"]["base"]["log"] is None and st["tags"]["base"]["degenerate"] == {"q": 0.0, "s": None, "Q": 0.0}
    assert st["tags"]["rl"]["log"] is not None and st["tags"]["rl"]["degenerate"] == {}
    for name in ("all", "3_numbers"):  # a resample without problem 1 has no hit: (2/3)^3 of them are dropped
        c = report["strata"][name]["vs_base"]["rl"]
        assert c["bootstrap_dropped"] == pytest.approx(8 / 27, abs=0.05)
        assert c["total"]["value"] > 0 and all(np.isfinite(c["total"]["ci95"]))
        assert all(np.isfinite(t["share_ci95"]).all() for t in c["terms"].values())


def test_lenient_score(tmp_path):
    rows = [(1, 3, [(1, 1, True, True), (1, 1, False, False)])]  # the second is malformed but leniently correct
    write(tmp_path / "base.npz", rows, lenient=[(True, True), (True, True)])
    strict, lenient = (run(tmp_path, "--base", "base", "--score", s)["strata"]["all"]["tags"]["base"]
                       for s in ("strict", "lenient"))
    assert (strict["v"], strict["pass_at_1"]) == (0.5, 0.5) and (lenient["v"], lenient["pass_at_1"]) == (1, 1)


def test_bootstrap_reproducible_from_the_seed(pair):
    first, again, other = (run(pair, "--base", "base", "--models", "rl", "--seed", s) for s in ("0", "0", "1"))
    assert first == again

    def term(r, key):
        return r["strata"]["all"]["vs_base"]["rl"]["terms"]["M"][key]

    assert term(first, "value") == term(other, "value") and term(first, "ci95") != term(other, "ci95")


def test_truncation_term(pair):
    """--truncation-term splits the v term into finishing within the cap and the rest; without it nothing changes."""
    rng = np.random.default_rng(3)
    tmp_path = pair / "trunc"
    tmp_path.mkdir()
    for tag, p_trunc in (("base", 0.1), ("rl", 0.5)):
        z = dict(np.load(pair / f"{tag}.npz"))
        # truncated completions are invalid, as at the token cap; the others keep their verdicts
        truncated = (rng.random(len(z["index"])) < p_trunc) & ~z["valid"]
        np.savez_compressed(tmp_path / f"{tag}.npz", truncated=truncated, **z)
    plain = run(tmp_path, "--base", "base", "--models", "rl")
    assert plain["strata"] == run(pair, "--base", "base", "--models", "rl")["strata"]
    assert "v_split" not in plain["strata"]["all"]["vs_base"]["rl"]
    report = run(tmp_path, "--base", "base", "--models", "rl", "--truncation-term")
    for name, st in report["strata"].items():
        c = st["vs_base"]["rl"]
        split = c["v_split"]
        assert split["finish"]["value"] + split["v_per_finished"]["value"] == pytest.approx(c["terms"]["v"]["value"])
        assert {k: v for k, v in c.items() if k != "v_split"} == plain["strata"][name]["vs_base"]["rl"]
        assert 0 < st["tags"]["rl"]["p_finished"] < st["tags"]["base"]["p_finished"] <= 1
    with pytest.raises(SystemExit, match="no truncated flag"):
        run(pair, "--base", "base", "--models", "rl", "--truncation-term")
