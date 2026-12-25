import importlib.util
import json
import sys
from fractions import Fraction
from math import comb
from pathlib import Path
from unittest import mock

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


def sample(theta, n, rng):
    return rng.binomial(n, theta)


def write_eval(evals, tag, counts, n, n_nums, lenient=True, valid=None):
    """counts.json as sample_eval.py writes it; valid = correct + wrong_value (default: c + half of the rest)."""
    problems = []
    for i, (c, k) in enumerate(zip(counts, n_nums)):
        c = int(c)
        wv = (n - c) // 2 if valid is None else int(valid[i]) - c
        mix = dict.fromkeys(OUTCOMES, 0) | {"correct": c, "wrong_value": wv, "malformed": n - c - wv}
        row = {"index": 1000 + i, "n_nums": int(k), "c": c, "outcomes": mix, "mean_tokens": 5.0, "truncated": 0}
        if lenient:  # the lenient score turns one malformed sample into a correct one
            cl = c + (mix["malformed"] > 0)
            row |= {"c_lenient": cl,
                    "outcomes_lenient": mix | {"correct": cl, "malformed": mix["malformed"] - (cl - c)}}
        problems.append(row)
    meta = {"n": n, "prompt": {"style": "reason"}, "sampling": {"temperature": 0.6},
            "eval_split": {"sha256": split_sha256()}, "problems": problems}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))


def write_floor(path, n_nums):
    problems = [{"index": 1000 + i, "n_nums": int(k), "hits": 4 if k == 3 else 8, "total": 192 if k == 3 else 7680}
                for i, k in enumerate(n_nums)]
    path.write_text(json.dumps({"ks": passk.default_ks(256), "summary": {}, "problems": problems}))


@pytest.fixture
def evals(tmp_path):
    """Base, a second base sample, the base at T = 1, and checkpoints of a run that sharpens (main-50, main-400)."""
    rng = np.random.default_rng(1)
    n_nums = np.array([3] * 40 + [4] * 80)
    theta = rng.beta(0.4, 3.0, size=len(n_nums))
    sharp = np.where(theta > np.quantile(theta, 0.6), theta ** 0.25, 0.0)
    ev = tmp_path / "evals"
    for tag, t in [("base", theta), ("base-s1", theta), ("base-t1", theta * 0.8), ("main-50", (theta + sharp) / 2),
                   ("main-400", sharp)]:
        write_eval(ev, tag, sample(t, 64, rng), 64, n_nums)
    write_floor(tmp_path / "floor.json", n_nums)
    return tmp_path


def report(tmp_path, *extra):
    out = tmp_path / "report.json"
    script("passk_report").main(["--evals", str(tmp_path / "evals"), "--floor", str(tmp_path / "floor.json"),
                                 "--bootstrap", "200", "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_per_problem_matches_estimator():
    n = 16
    every = passk.per_problem(np.arange(n + 1), n, range(1, n + 1))
    exact = [[passk.pass_at_k(c, n, k) for k in range(1, n + 1)] for c in range(n + 1)]
    assert every == pytest.approx(np.array(exact), abs=1e-14)
    assert every[0].max() == 0.0 and every[1:, -1].min() == 1.0
    with pytest.raises(ValueError):
        passk.per_problem([n + 1], n, [1])


def test_crossover_outcomes():
    ks = [1, 2, 3, 4, 5]
    ref = [0.2, 0.3, 0.5, 0.6, 0.7]
    assert passk.crossover(ref, [0.2, 0.9, 0.9, 0.9, 0.9], ks) == passk.NEVER_AHEAD     # a tie at k = 1 is not a lead
    assert passk.crossover(ref, [0.1, 0.9, 0.9, 0.9, 0.9], ks) == passk.NEVER_AHEAD
    assert passk.crossover(ref, [0.3, 0.4, 0.45, 0.9, 0.9], ks) == 3                    # not a power of two
    assert passk.crossover(ref, [0.3, 0.4, 0.6, 0.6, 0.7], ks) == 4                     # a tie counts as caught up
    assert passk.crossover(ref, [0.3, 0.4, 0.6, 0.7, 0.8], ks) == passk.AHEAD_THROUGHOUT
    rows = np.random.default_rng(0).normal(0.02, 0.05, size=(200, 5))
    assert passk.crossovers(rows, ks) == [passk.crossover(np.zeros(5), r, ks) for r in rows]
    # from counts, at every k: a sharpened model against a broad one
    n, every = 32, range(1, 33)
    ref_c, model_c = [2, 2, 2, 2, 3, 1], [12, 12, 0, 0, 0, 0]
    d = passk.curve(model_c, n, every) - passk.curve(ref_c, n, every)
    assert d[0] > 0
    assert passk.crossover(passk.curve(ref_c, n, every), passk.curve(model_c, n, every), list(every)) == \
        1 + int(np.flatnonzero(d <= 0)[0])


def test_stratified_bootstrap():
    groups = np.array([3, 4, 3, 4, 4, 3, 4])
    idx = passk.bootstrap_indices(7, 50, seed=0, groups=groups)
    for g in (3, 4):
        assert (groups[idx[:, groups == g]] == g).all()
    values = np.arange(7.0) ** 2
    assert passk.resample_means(values, idx) == pytest.approx(values[idx].mean(axis=1))
    m = groups == 4
    sub = passk.subset(idx, m)
    assert sub.max() < m.sum() and (values[m][sub] == values[idx[:, m]]).all()
    assert passk.subset(idx, np.ones(7, bool)).tolist() == idx.tolist()
    with pytest.raises(ValueError):
        passk.subset(passk.bootstrap_indices(7, 50, seed=0), m)


def band(ref_c, model_c, n, groups, seed, reps=300):
    every = np.arange(1, n + 1)
    d = passk.per_problem(model_c, n, every) - passk.per_problem(ref_c, n, every)
    idx = passk.bootstrap_indices(len(d), reps, seed, groups=groups)
    return passk.simultaneous_band(d.mean(axis=0), passk.resample_means(d, idx))


def test_band_identical_models():
    rng = np.random.default_rng(0)
    n, groups = 32, np.array([3] * 50 + [4] * 100)
    theta = rng.beta(0.4, 2.0, size=len(groups))
    c = sample(theta, n, rng)
    lo, hi, crit = band(c, c, n, groups, seed=0)
    assert crit == 0.0 and not lo.any() and not hi.any() and not passk.certified_crossover(lo, hi)
    covered = certified = 0
    for seed in range(30):  # same model, two independent samples: the band should hold 0 at every k ~95% of the time
        lo, hi, _ = band(sample(theta, n, rng), sample(theta, n, rng), n, groups, seed)
        covered += bool((lo <= 0).all() and (hi >= 0).all())
        certified += passk.certified_crossover(lo, hi)
    assert covered >= 24 and certified <= 1, (covered, certified)
    sharp = np.where(theta > np.quantile(theta, 0.5), theta ** 0.2, 0.0)
    lo, hi, _ = band(sample(theta, n, rng), sample(sharp, n, rng), n, groups, seed=0)
    assert passk.certified_crossover(lo, hi)
    assert passk.runs(range(1, n + 1), lo > 0)[0][0] == 1 and passk.runs(range(1, n + 1), hi < 0)[-1][1] == n


def test_runs():
    assert passk.runs([1, 2, 3, 4, 5, 6], [True, True, False, True, False, True]) == [[1, 2], [4, 4], [6, 6]]
    assert passk.runs([1, 2], [False, False]) == []
    assert passk.certified_crossover([0.1, -0.1, -0.2], [0.3, 0.1, -0.01])
    assert not passk.certified_crossover([-0.1, -0.1, 0.1], [-0.01, 0.1, 0.3])   # reference ahead first: no


def binom_sf_exact(c, n, p):
    p = Fraction(p)
    return float(sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(max(c, 0), n + 1)))


def test_binom_sf_and_above_luck():
    for n in (20, 256):
        for p in (0.0, 1e-4, 1 / 192, 0.3, 0.97, 1.0):
            for c in (0, 1, 3, 10, n, n + 1):
                assert passk.binom_sf(c, n, p) == pytest.approx(binom_sf_exact(c, n, p), rel=1e-9, abs=1e-300)
    try:
        from scipy.stats import binom
    except ImportError:
        pass
    else:
        c, p = np.arange(0, 40), np.linspace(0.001, 0.2, 40)
        assert passk.binom_sf(c, 256, p) == pytest.approx(binom.sf(c - 1, 256, p), rel=1e-9, abs=1e-300)
    # per-problem n: the same as one call per problem
    cs, ns, ps = np.array([0, 2, 5, 3]), np.array([0, 10, 256, 3]), np.array([0.1, 0.05, 0.004, 1 / 192])
    assert passk.binom_sf(cs, ns, ps) == pytest.approx([binom_sf_exact(int(c), int(n), float(p)) for c, n, p in zip(cs, ns, ps)])
    # conditional on the valid samples: one hit in 256 valid guesses at 1/192 is luck (P = 0.74), ten are not;
    # nothing valid is no evidence; 3 hits in 3 valid samples is far above luck even though n is 256
    hit, pval = passk.above_luck([1, 10, 0, 3], [256, 256, 0, 3], [1 / 192] * 4)
    assert hit.tolist() == [False, True, False, True]
    assert pval[0] == pytest.approx(1 - (191 / 192) ** 256) and pval[2] == 1.0
    assert pval[3] == pytest.approx((1 / 192) ** 3)
    assert passk.above_luck([3], [256], [1 / 192])[0].tolist() == [False]  # p = 0.034, not below 1e-4


def test_cover_at():
    assert passk.cover_at([0, 1, 4, 26, 128, 256], 256, 1 / 64) == pytest.approx(4 / 6)
    assert passk.cover_at([0, 1, 4, 26, 128, 256], 256, 0.1) == pytest.approx(3 / 6)
    assert passk.cover_at([0, 1, 4, 26, 128, 256], 256, 0.5) == pytest.approx(2 / 6)


def test_transition_table():
    p, q = [0, 0, 1 / 64, 0.1, 0.1, 0.9], [0, 0.5, 0, 0.2, 0.05, 0.9]
    rows = passk.transition_table(p, q, [0, 1 / 64, 1 / 8, 1 / 2, 1])
    assert [r["bin"] for r in rows] == ["0", "(0, 1/64]", "(1/64, 1/8]", "(1/8, 1/2]", "(1/2, 1]"]
    assert [r["problems"] for r in rows] == [2, 1, 2, 0, 1]
    assert rows[0]["improved"] == 0.5 and rows[1]["lost"] == 1.0
    assert rows[2]["mean_q"] == pytest.approx(0.125) and rows[2]["improved"] == 0.5 and rows[2]["lost"] == 0.0
    assert rows[3]["mean_q"] is None


def test_report_strata_base2_kernel(evals):
    r = report(evals, "--base", "base", "--base2", "base-s1", "--kernel-base", "base-t1", "--models", "main-50",
               "main-400")
    assert r["score"] == "strict" and r["ref"] == "base"
    assert r["strata"] == {"all": 120, "3_numbers": 40, "4_numbers": 80}
    counts = {t: json.loads((evals / "evals" / t / "counts.json").read_text())["problems"] for t in r["models"]}
    c = {t: np.array([p["c"] for p in rows]) for t, rows in counts.items()}
    three = np.array([p["n_nums"] == 3 for p in counts["base"]])
    m400 = r["models"]["main-400"]
    assert m400["pass_at_k"]["3_numbers"]["1"] == pytest.approx(c["main-400"][three].mean() / 64)
    assert m400["curve"]["4_numbers"][-1] == pytest.approx((c["main-400"][~three] > 0).mean())
    # base vs base2 gained/lost is the noise floor; every model's own gained/lost is against the reference
    nf = r["noise_floor"]["4_numbers"]
    assert nf == {"gained": int(((c["base-s1"] > 0) & (c["base"] == 0))[~three].sum()),
                  "lost": int(((c["base"] > 0) & (c["base-s1"] == 0))[~three].sum())}
    vs = m400["vs_ref"]
    assert vs["ref"] == "base" and vs["ks"] == passk.default_ks(64) and len(vs["strata"]["all"]["d_k"]["mean"]) == 64
    assert vs["strata"]["all"]["lost"] == int(((c["base"] > 0) & (c["main-400"] == 0)).sum())
    assert vs["strata"]["all"]["crossover"] not in (passk.NEVER_AHEAD, passk.AHEAD_THROUGHOUT)
    assert vs["strata"]["all"]["certified_crossover"]
    shares = vs["strata"]["all"]["crossover_bootstrap"]
    assert sum(shares["k_star"].values()) + shares["never_ahead"] + shares["rl_ahead_throughout"] == pytest.approx(1)
    assert "vs_ref" not in r["models"]["base"] and "se_gap" not in r["models"]["base"]
    # kernel: bins by base-t1's rate
    kern = m400["kernel"]
    assert kern["kernel_base"] == "base-t1" and "kernel" not in r["models"]["base-t1"]
    p, q = c["base-t1"] / 64, c["main-400"] / 64
    zero = kern["strata"]["all"][0]
    assert zero["problems"] == int((p == 0).sum()) and zero["mean_q"] == pytest.approx(q[p == 0].mean())
    # coverage: above luck against the floor, Cover@tau
    cov = m400["coverage"]["3_numbers"]
    valid = np.array([p["outcomes"]["correct"] + p["outcomes"]["wrong_value"] for p in counts["main-400"]])
    hit, _ = passk.above_luck(c["main-400"][three], valid[three], 4 / 192)
    assert cov["above_luck"] == hit.sum() and cov["cover_at"]["0.1"] == pytest.approx((q[three] >= 0.1).mean())
    assert cov["mean_validity"] == pytest.approx((valid[three] / 64).mean())


def test_report_lenient(evals, tmp_path):
    r = report(evals, "--base", "base", "--models", "main-400", "--score", "lenient")
    rows = json.loads((evals / "evals" / "main-400" / "counts.json").read_text())["problems"]
    assert r["score"] == "lenient"
    lenient = {k: np.mean([p["c_lenient"] for p in rows if p["n_nums"] == k]) / 64 for k in (3, 4)}
    assert r["models"]["main-400"]["pass_at_k"]["4_numbers"]["1"] == pytest.approx(lenient[4])
    # "all" gives the 3- and 4-number strata the shares 245 : 255 of the proportional draw
    assert r["models"]["main-400"]["pass_at_k"]["all"]["1"] == pytest.approx((245 * lenient[3] + 255 * lenient[4]) / 500)
    write_eval(evals / "evals", "old", [p["c"] for p in rows], 64, [p["n_nums"] for p in rows], lenient=False)
    with pytest.raises(SystemExit, match="c_lenient"):
        report(evals, "--base", "base", "--models", "old", "--score", "lenient")
    assert report(evals, "--base", "base", "--models", "old")["models"]["old"]["n"] == 64


def test_report_ref(evals):
    r = report(evals, "--base", "base", "--ref", "main-400", "--models", "main-50")
    assert r["ref"] == "main-400" and "vs_ref" not in r["models"]["main-400"]
    vs = r["models"]["main-50"]["vs_ref"]
    assert vs["ref"] == "main-400"
    d = np.array(r["models"]["main-50"]["curve"]["all"]) - np.array(r["models"]["main-400"]["curve"]["all"])
    assert vs["strata"]["all"]["d_k"]["mean"] == pytest.approx(d)
    assert r["models"]["base"]["vs_ref"]["ref"] == "main-400"
    assert r["models"]["main-50"]["se_gap"]["all"] == pytest.approx(
        r["models"]["base"]["curve"]["all"][-1] - r["models"]["main-50"]["curve"]["all"][0])


def test_report_settings_and_base2_seed(evals, capsys):
    def edit(tag, **sampling):
        path = evals / "evals" / tag / "counts.json"
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"sampling": meta["sampling"] | sampling}))

    edit("base", seed=0)
    edit("base-s1", seed=0)
    edit("base-t1", temperature=1.0)
    with pytest.raises(SystemExit, match="same seed"):   # vLLM would repeat the base's samples: no noise at all
        report(evals, "--base", "base", "--base2", "base-s1")
    edit("base-s1", seed=1)
    capsys.readouterr()
    report(evals, "--base", "base", "--base2", "base-s1", "--kernel-base", "base-t1", "--models", "main-400")
    notes = [line for line in capsys.readouterr().out.splitlines() if line.startswith("sampled unlike")]
    assert len(notes) == 1 and "base-t1 (reason T=1.0" in notes[0] and "main-400" not in notes[0], notes


def fake_pyplot():
    """A stand-in for matplotlib.pyplot when it is not installed: runs the plotting code, writes empty files, and
    checks that the x and y of every plotting call have the same length."""
    plt = mock.MagicMock()

    def same_length(*args, **_):
        shapes = {np.shape(a) for a in args if not isinstance(a, (str, int, float))}
        assert len(shapes) == 1, shapes

    def subplots(nrows=1, ncols=1, **_):
        fig = mock.MagicMock()
        fig.savefig.side_effect = lambda path, **__: Path(path).write_bytes(b"")
        axes = np.empty((nrows, ncols), dtype=object)  # np.array() would read a MagicMock as an empty sequence
        for i in np.ndindex(axes.shape):
            axes[i] = mock.MagicMock()
            for call in ("plot", "fill_between", "bar", "scatter"):
                getattr(axes[i], call).side_effect = same_length
        return fig, axes

    plt.subplots.side_effect = subplots
    return {"matplotlib": mock.MagicMock(pyplot=plt), "matplotlib.pyplot": plt}


def test_plot_script(evals, tmp_path, monkeypatch):
    report(evals, "--base", "base", "--base2", "base-s1", "--kernel-base", "base-t1", "--models", "main-50",
           "main-400")
    out = tmp_path / "plots"
    plot = script("plot_passk")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        # Leave real modules loaded by pyplot available to subsequent figure tests.
        for name, module in fake_pyplot().items():
            monkeypatch.setitem(sys.modules, name, module)
    written = plot.main([str(tmp_path / "report.json"), "--out-dir", str(out)])
    names = {p.name for p in written}
    assert {"passk_curves.png", "d_k.png", "steps.png", "kernel.png"} <= names, names
    assert all(p.exists() for p in written)
    assert plot.families(json.loads((tmp_path / "report.json").read_text())) == {"main": [(50, "main-50"),
                                                                                        (400, "main-400")]}


def test_plot_band_stops_at_the_claim_limit(evals, tmp_path):
    """Decision rule 3 in the figures: a new report's d_k panel is drawn to k = n/2 and titled with what the band
    certifies there, never with the point crossover k* (review 11/21, plan issue 5)."""
    report(evals, "--base", "base", "--models", "main-400")
    rep = json.loads((tmp_path / "report.json").read_text())
    plot = script("plot_passk")
    vs = rep["models"]["main-400"]["vs_ref"]
    assert vs["claim_k_max"] == vs["n"] // 2
    for name, s in vs["strata"].items():
        title = plot.band_title(s)
        assert "k*" not in title and title.startswith("ahead ")
    old = {"crossover": 37, "certified_crossover": False}
    assert plot.band_title(old) == "k* = 37"
    # a stand-in pyplot that records what is drawn
    axes = np.empty((1, len(rep["strata"])), dtype=object)
    for j in range(axes.shape[1]):
        axes[0, j] = mock.MagicMock()
    plt = mock.MagicMock()
    plt.subplots.return_value = (mock.MagicMock(), axes)
    with mock.patch.object(plot, "save", lambda plt_, fig, path: path):
        plot.plot_band(plt, rep, ["main-400"], tmp_path)
    for ax in axes[0]:
        x = ax.plot.call_args[0][0]
        assert x[-1] == vs["claim_k_max"] and len(ax.plot.call_args[0][1]) == vs["claim_k_max"]
        assert "k*" not in ax.set_title.call_args[0][0]


def test_weighted_mean_of_equal_columns_is_equal():
    """passk.wmean sums each column on its own: the same column inside two arrays of other widths gives the same
    float, so a model compared with itself has k_eq = k exactly (exchange_rate.py's equal-curve ties)."""
    rng = np.random.default_rng(4)
    n_nums = np.array([3] * 245 + [4] * 500)
    counts = rng.integers(0, 257, len(n_nums))
    w = passk.mask_weights(n_nums)
    wide = passk.per_problem(counts, 256, range(1, 257))
    narrow = passk.per_problem(counts, 256, [1, 2, 4, 8, 16, 32, 64, 128, 256])
    assert passk.wmean(wide, w)[[0, 1, 3, 7, 15, 31, 63, 127, 255]].tolist() == passk.wmean(narrow, w).tolist()
    three, four = n_nums == 3, n_nums == 4
    assert passk.wmean(narrow, w) == pytest.approx(0.49 * narrow[three].mean(axis=0) + 0.51 * narrow[four].mean(axis=0))
    assert passk.mask_weights(n_nums, four) is None and passk.mask_weights(n_nums, None, None) is None
    assert passk.describe_shares(n_nums) == {"3_numbers": 0.49, "4_numbers": 0.51}
    assert passk.parse_shares("problems") is None and passk.parse_shares("3:1,4:3") == {3: 1.0, 4: 3.0}
    with pytest.raises(ValueError):
        passk.parse_shares("3:0,4:1")
