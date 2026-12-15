"""grpo_passk/evalset.py (pooling eval seeds) and scripts/seed_report.py (seeds as replicates, rule 7, Holm)."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import evalset, inference, passk
from grpo_passk.countdown import OUTCOMES, split_sha256

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


seed_report = script("seed_report")


def write_counts(evals, tag, counts, n, n_nums, seed=0, temperature=0.6, model="m", lenient=None, index=None,
                 truncated=None):
    """counts.json as sample_eval.py writes it (only the fields the reports read)."""
    lenient = counts if lenient is None else lenient
    index = range(1000, 1000 + len(counts)) if index is None else index
    truncated = [0] * len(counts) if truncated is None else truncated
    problems = []
    for i, c, cl, k, t in zip(index, counts, lenient, n_nums, truncated):
        mix = dict.fromkeys(OUTCOMES, 0) | {"correct": int(c), "wrong_value": n - int(c)}
        problems.append({"index": int(i), "n_nums": int(k), "c": int(c), "c_lenient": int(cl), "outcomes": mix,
                         "outcomes_lenient": mix, "mean_tokens": 10.0 + int(c), "truncated": int(t)})
    meta = {"model": model, "checkpoint_step": None, "n": n, "prompt": {"style": "reason"},
            "sampling": {"temperature": temperature, "top_p": 0.95, "max_tokens": 1024, "seed": seed},
            "eval_split": {"sha256": split_sha256()}, "subset": None, "problems": problems}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))


N_NUMS = np.array([3] * 30 + [4] * 60)


@pytest.fixture
def evals(tmp_path):
    rng = np.random.default_rng(7)
    theta = rng.beta(0.5, 3.0, size=len(N_NUMS))
    ev = tmp_path / "evals"
    for s in range(4):
        write_counts(ev, f"base-s{s}", rng.binomial(32, theta), 32, N_NUMS, seed=s, model="base")
    for name, shift in (("a", 0.30), ("b", 0.25), ("c", 0.20)):
        better = np.clip(theta + shift, 0, 1)
        write_counts(ev, f"{name}-400", rng.binomial(32, better), 32, N_NUMS, model=name)
        write_counts(ev, f"{name}-200", rng.binomial(32, np.clip(theta + shift / 2, 0, 1)), 32, N_NUMS, model=name)
    return ev


def run(evals, tmp_path, *argv):
    out = tmp_path / "seeds.json"
    report = seed_report.main(["--evals", str(evals), "--bootstrap", "300", "--out", str(out), *argv])
    assert json.loads(out.read_text())  # the JSON is written and readable
    return report


# ---- evalset -------------------------------------------------------------------------------------------------------

def test_pooled_counts_are_the_sum(evals):
    parts = [evalset.load(evals, f"base-s{s}") for s in range(4)]
    pooled = evalset.load(evals, "base-s0+base-s1+base-s2+base-s3")
    assert pooled["n"] == 128
    assert (pooled["c"] == sum(p["c"] for p in parts)).all()
    assert (pooled["c_lenient"] == sum(p["c_lenient"] for p in parts)).all()
    assert pooled["sampling"]["seed"] == [0, 1, 2, 3]
    # pass@k of the pooled counts equals pass@k of the concatenated samples, e.g. pass@1 = mean of c / n over seeds
    assert passk.curve(pooled["counts"], 128, [1])[0] == pytest.approx(np.mean([p["c"] / 32 for p in parts]))
    assert pooled["mean_tokens"] == pytest.approx(np.mean([p["mean_tokens"] for p in parts], axis=0))


def test_pooling_refuses_mixed_settings(evals):
    write_counts(evals, "base-t1", np.zeros(len(N_NUMS), int), 32, N_NUMS, seed=9, temperature=1.0, model="base")
    with pytest.raises(SystemExit, match="sampling settings"):
        evalset.load(evals, "base-s0+base-t1")
    write_counts(evals, "base-again", np.zeros(len(N_NUMS), int), 32, N_NUMS, seed=0, model="base")
    with pytest.raises(SystemExit, match="repeated eval seed"):
        evalset.load(evals, "base-s0+base-again")
    with pytest.raises(SystemExit, match="model"):
        evalset.load(evals, "base-s0+a-400")
    with pytest.raises(FileNotFoundError):
        evalset.load(evals, "base-s0+nothing")
    assert evalset.exists(evals, "base-s0+base-s1") and not evalset.exists(evals, "base-s0+nothing")


def test_align_reorders_and_refuses(evals):
    counts = np.arange(len(N_NUMS)) % 32
    write_counts(evals, "rev", counts[::-1], 32, N_NUMS[::-1], index=list(range(1000, 1000 + len(N_NUMS)))[::-1])
    write_counts(evals, "fwd", counts, 32, N_NUMS)
    fwd, rev = evalset.align([evalset.load(evals, "fwd"), evalset.load(evals, "rev")])
    assert (fwd["counts"] == rev["counts"]).all() and (fwd["n_nums"] == rev["n_nums"]).all()
    write_counts(evals, "fewer", counts[:10], 32, N_NUMS[:10])
    with pytest.raises(SystemExit, match="same problems"):
        evalset.align([evalset.load(evals, "fwd"), evalset.load(evals, "fewer")])
    sub = evalset.restrict(evalset.load(evals, "fwd"), [1005, 1001])
    assert sub["counts"].tolist() == [5, 1]


# ---- seed_report -----------------------------------------------------------------------------------------------------

def test_seeds_equal_to_the_reference_give_zero(evals, tmp_path):
    report = run(evals, tmp_path, "--base", "base-s0", "--seeds", "base-s0", "base-s0")
    r = report["vs_base"]["strata"]["4_numbers"]
    for k in report["vs_base"]["ks"]:
        x = r["seed_mean"][k]
        assert x["mean"] == 0 and x["boot_ci95"] == [0, 0] and x["sd_seeds"] == 0
        assert x["p_t"] == 1.0 and x["p_combined"] == 1.0 and x["p_boot"] == 1.0
    assert r["verdicts"]["ahead_through_max"] == 0 and r["verdicts"]["certified_crossover"] == 0


def test_seed_mean_t_interval_and_combined(evals, tmp_path):
    base = "base-s0+base-s1+base-s2+base-s3"
    report = run(evals, tmp_path, "--base", base, "--seeds", "a-400", "b-400", "c-400")
    vb = report["vs_base"]
    assert vb["ref_n"] == 128 and vb["k_max"] == 32
    ref = evalset.load(evals, base)
    m = ref["n_nums"] == 4
    d = [passk.curve(evalset.load(evals, t)["counts"][m], 32, [1])[0] - passk.curve(ref["counts"][m], 128, [1])[0]
         for t in ("a-400", "b-400", "c-400")]
    x = vb["strata"]["4_numbers"]["seed_mean"][1]
    assert x["S"] == 3 and x["mean"] == pytest.approx(np.mean(d))
    assert x["sd_seeds"] == pytest.approx(np.std(d, ddof=1))
    half = inference.t_ppf(0.975, 2) * np.std(d, ddof=1) / math.sqrt(3)
    assert x["t_ci95"] == pytest.approx([np.mean(d) - half, np.mean(d) + half])
    a_, b_ = np.std(d, ddof=1) ** 2 / 3, x["se_problems"] ** 2
    comb = math.sqrt(a_ + b_)
    df = (a_ + b_) ** 2 / (a_ ** 2 / 2 + b_ ** 2 / (int(m.sum()) - 1))  # Welch-Satterthwaite, 3 seeds, 60 problems
    assert x["combined_se"] == pytest.approx(comb) and x["combined_df"] == pytest.approx(df)
    assert 2 <= x["combined_df"] <= int(m.sum()) - 1
    crit = inference.t_ppf(0.975, df)
    assert x["combined_ci95"] == pytest.approx([np.mean(d) - crit * comb, np.mean(d) + crit * comb])
    assert x["p_combined"] == pytest.approx(inference.t_two_sided_p(np.mean(d) / comb, df))
    assert x["p_t"] == pytest.approx(inference.t_two_sided_p(np.mean(d) / (np.std(d, ddof=1) / math.sqrt(3)), 2))
    # every seed is far ahead of the base: the band has each ahead at k = 1, counted as s of S
    v = vb["strata"]["4_numbers"]["verdicts"]
    assert v["S"] == 3 and v["ahead_through_k"][1] == 3 and v["seed_ahead_at_k"][1] == 3
    per = vb["strata"]["4_numbers"]["seeds"]["a-400"]
    assert per["d"][1]["mean"] == pytest.approx(d[0])
    assert per["d"][1]["ci95"][0] < d[0] < per["d"][1]["ci95"][1]


def test_band_verdict_counts_reference_ahead(evals, tmp_path):
    # a seed that never solves anything is behind the reference wherever the reference is above zero
    write_counts(evals, "dead-400", np.zeros(len(N_NUMS), int), 32, N_NUMS, model="dead")
    report = run(evals, tmp_path, "--base", "base-s0", "--seeds", "a-400", "dead-400")
    r = report["vs_base"]["strata"]["all"]
    dead = r["seeds"]["dead-400"]
    assert dead["ahead_through"] == 0 and dead["ref_ahead"] == [[1, 32]]
    # claims stop at k = n/2 = 16 (decision rule 3): the certified ranges and the verdicts end there
    assert dead["claim_k_max"] == 16 and dead["certified"]["behind"] == [[1, 16]]
    assert dead["certified"]["ahead_up_to"] == 0 and dead["certified"]["k_max"] == 16
    v = r["verdicts"]
    assert v["claim_k_max"] == 16 and max(v["ref_ahead_at_k"]) == 16 and 32 not in v["ahead_through_k"]
    assert v["ref_ahead_somewhere"] == 1 and v["ref_ahead_at_k"][16] == 1
    ahead = r["seeds"]["a-400"]
    assert v["ahead_through_max"] == ahead["certified"]["ahead_up_to"] <= 16


def test_late_change_rule7(evals, tmp_path):
    # from == to: no change, so no narrowing and the text gives the interval
    report = run(evals, tmp_path, "--base", "base-s0", "--seeds", "a-400", "b-400", "--late-from", "a-400", "b-400",
                 "--late-k", "16")
    q = report["late"]["strata"]["4_numbers"]["rule7"]
    assert q["mean"] == 0 and not q["narrowing"] and q["text"].startswith("change of +0.000")
    # a late checkpoint that sharpens: more hits where it was good, none where it was weak -> lower pass@16, narrowing
    def sharpen(c):
        return np.where(c < 12, 0, np.minimum(c + 4, 32))

    c0 = evalset.load(evals, "a-400")["c"]
    narrow = sharpen(c0)
    write_counts(evals, "a-800", narrow, 32, N_NUMS, model="a")
    write_counts(evals, "b-800", sharpen(evalset.load(evals, "b-400")["c"]), 32, N_NUMS, model="b")
    report = run(evals, tmp_path, "--base", "base-s0", "--seeds", "a-800", "b-800", "--late-from", "a-400", "b-400",
                 "--late-k", "16")
    q = report["late"]["strata"]["4_numbers"]["rule7"]
    lt = report["late"]["strata"]["4_numbers"]["seed_mean"][16]
    # registered rule 7 (problem bootstrap) says narrowing; the text claims "with training" only if the seed-level
    # interval (t on 1 df and combined) is below zero too, which two seeds this far apart do not give
    assert q["narrowing"] and q["mean"] < 0 and lt["boot_ci95"][1] < 0
    assert q["seed_level_ci95"] == lt["seed_level_ci95"] and q["seed_level_ci95"][1] > 0
    assert not q["narrowing_over_seeds"] and q["text"].startswith("narrowing in these 2 runs (problem bootstrap")
    assert "not resolved" in q["text"]
    d = [passk.curve(narrow[N_NUMS == 4], 32, [16])[0] - passk.curve(c0[N_NUMS == 4], 32, [16])[0]]
    assert report["late"]["strata"]["4_numbers"]["per_seed"]["a-400 -> a-800"][16]["mean"] == pytest.approx(d[0])
    assert lt["S"] == 2
    assert q["seeds_below_zero"] == 2
    with pytest.raises(SystemExit):
        run(evals, tmp_path, "--base", "base-s0", "--seeds", "a-800", "b-800", "--late-from", "a-400")


def test_endpoints_holm(evals, tmp_path):
    spec = [
        {"name": "pass@1", "kind": "vs_base", "base": "base-s0+base-s1", "seeds": ["a-400", "b-400", "c-400"], "k": 1},
        {"name": "one seed", "kind": "vs_base", "base": "base-s0", "seeds": ["a-400", "missing-400"], "k": 16,
         "score": "lenient", "stratum": "all"},
        {"name": "late", "kind": "late", "from": ["a-200", "b-200"], "to": ["a-400", "b-400"], "k": 16},
        {"name": "not yet", "kind": "vs_base", "base": "base-t1", "seeds": ["a-t1-400"], "k": 1},
        {"name": "k too large", "kind": "vs_base", "base": "base-s0", "seeds": ["a-400"], "k": 64},
    ]
    path = tmp_path / "endpoints.json"
    path.write_text(json.dumps(spec))
    report = run(evals, tmp_path, "--endpoints", str(path))
    rows = {r["name"]: r for r in report["endpoints"]}
    assert report["family_size"] == 5
    assert rows["pass@1"]["status"] == "complete" and rows["pass@1"]["p_source"].startswith("seed level")
    for r in (rows["pass@1"], rows["late"]):  # two or more seeds: both the combined and the seeds-only t must reject
        assert r["p"] == max(r["p_combined"], r["p_t_seeds"]) == r["stats"]["p_seed_level"]
        assert r["p_combined"] == r["stats"]["p_combined"]
    assert rows["one seed"]["status"] == "partial (1 of 2 seeds)" and rows["one seed"]["p_source"] == \
        "problem bootstrap (one seed)" and rows["one seed"]["missing"] == ["missing-400 vs base-s0"]
    assert rows["late"]["S"] == 2 and rows["late"]["stats"]["mean"] > 0
    assert rows["not yet"]["status"] == "missing" and rows["not yet"]["p"] is None and rows["not yet"]["p_holm"] == 1
    assert rows["k too large"]["p"] is None
    p = [r["p"] if r["p"] is not None else np.nan for r in report["endpoints"]]
    assert [r["p_holm"] for r in report["endpoints"]] == pytest.approx(inference.holm(p).tolist())
    pt = [r["p_t_seeds"] if r["p"] is not None else np.nan for r in report["endpoints"]]
    assert [r["p_holm_t"] for r in report["endpoints"]] == pytest.approx(inference.holm(pt).tolist())
    pc = [r["p_combined"] if r["p"] is not None else np.nan for r in report["endpoints"]]
    assert [r["p_holm_combined"] for r in report["endpoints"]] == pytest.approx(inference.holm(pc).tolist())
    assert rows["one seed"]["p_t_seeds"] == rows["one seed"]["p"] == rows["one seed"]["stats"]["p_boot"]
    assert rows["pass@1"]["p_t_seeds"] == rows["pass@1"]["stats"]["p_t"]
    assert all(r["reject"] == (r["p"] is not None and r["p_holm"] <= 0.05) for r in report["endpoints"])
    # the wrapped form keeps its notes; the family is the same
    path.write_text(json.dumps({"why": "test", "endpoints": spec}))
    wrapped = run(evals, tmp_path, "--endpoints", str(path))
    assert wrapped["notes"] == {"why": "test"} and [r["p_holm"] for r in wrapped["endpoints"]] == \
        [r["p_holm"] for r in report["endpoints"]]


def test_shipped_endpoint_file_is_rule_8():
    spec = json.loads((SCRIPTS.parent / "docs" / "confirmatory_endpoints.json").read_text())
    rows = spec["endpoints"]
    assert len(rows) == 9 and [r["kind"] for r in rows].count("late") == 2
    assert all(r.get("stratum", "4_numbers") == "4_numbers" for r in rows)
    assert sorted((r["name"].split(":")[0], r["k"]) for r in rows) == sorted(
        [("reason", 1), ("reason", 128), ("reason", 128), ("reason", 512), ("reason", 128),
         ("direct", 1), ("direct", 128), ("direct", 128), ("direct", 128)])
    for r in rows:
        if r["kind"] == "late":
            assert len(r["from"]) == len(r["to"])
    # reason-mode seeds are the replicates of the main recipe (rule 5, A09), not the G = 4 / 16 ablation arms
    allowed = ("main-", "main-s1-", "long-s2-", "long-s3-", "long-s4-")
    for r in rows:
        if r["name"].startswith("reason") and r["kind"] == "vs_base":
            runs = [seed.split("+")[0] for seed in r["seeds"]]
            assert all(x.startswith(allowed) and not x.startswith(("g4", "g16")) for x in runs), runs
            assert len(runs) == 5


def test_rule7_text_claims_no_more_than_the_seed_level_interval():
    """Rule 7 as registered reads the problem-bootstrap interval (these seeds); "narrowing with training" needs the
    seed-level interval (t over seeds and combined) below zero too (review 11/21, stats issue 1)."""
    per = {f"s{i}": {128: {"ci95": [-0.1, hi]}} for i, hi in enumerate((-0.01, 0.02, 0.03))}
    base = {"mean": -0.02, "S": 3, "t_ci95": [-0.05, 0.01], "combined_ci95": [-0.06, 0.02]}
    both = seed_report.rule7(base | {"boot_ci95": [-0.03, -0.01], "seed_level_ci95": [-0.06, -0.001]}, per, 128)
    assert both["narrowing"] and both["narrowing_over_seeds"] and both["text"] == "narrowing with training"
    boot = seed_report.rule7(base | {"boot_ci95": [-0.03, -0.01], "seed_level_ci95": [-0.06, 0.02]}, per, 128)
    assert boot["narrowing"] and not boot["narrowing_over_seeds"]
    assert boot["text"].startswith("narrowing in these 3 runs") and "not resolved" in boot["text"]
    none = seed_report.rule7(base | {"boot_ci95": [-0.03, 0.01], "seed_level_ci95": [-0.06, 0.02]}, per, 128)
    assert not none["narrowing"] and none["text"].startswith("change of -0.020 [-0.030, +0.010]")
    assert none["seeds_below_zero"] == 1
    one = seed_report.rule7({"mean": -0.02, "S": 1, "boot_ci95": [-0.03, -0.01]}, {"s0": per["s0"]}, 128)
    assert one["narrowing"] and not one["narrowing_over_seeds"] and one["text"].startswith("narrowing in this run")


def _size(S, tau, reps, P=200, B=200, seed=11):
    """Share of datasets with mu = 0 where each test rejects at 0.05: d_si = a_i + u_s + e_si (problem effect shared
    by the seeds, seed effect u_s ~ N(0, tau^2)), through the report's own seed_mean_stats and stats_at."""
    rng = np.random.default_rng(seed)
    rej = {"p_combined": 0, "p_t": 0, "p_boot": 0, "p_seed_level": 0}
    for _ in range(reps):
        d = rng.normal(0, 0.25, P)[None, :] + rng.normal(0, tau, S)[:, None] + rng.normal(0, 0.1, (S, P))
        idx = passk.bootstrap_indices(P, B, int(rng.integers(1 << 31)))
        boots = np.stack([passk.resample_means(x[:, None], idx) for x in d])
        st = seed_report.stats_at(seed_report.seed_mean_stats(d.mean(axis=1, keepdims=True), boots, P), 0)
        for k in rej:
            rej[k] += st[k] <= 0.05
    return {k: v / reps for k, v in rej.items()}


def test_seed_level_test_holds_its_size_with_two_seeds():
    """With S = 2 and a seed spread about 2.5 times the problem SE, the combined Welch-Satterthwaite test alone
    rejects a true zero far more often than 5% and the problem bootstrap much more; the seed-level test (both must
    reject) stays near 5% (review 11/21, stats issue 2: simulated 0.12 / 0.45 / 0.04 with 1000 datasets)."""
    se = 0.25 / math.sqrt(200)
    size = _size(2, 2.5 * se * math.sqrt(2), 500)
    assert size["p_combined"] > 0.08 and size["p_boot"] > 0.25
    assert size["p_seed_level"] <= 0.07
    # no seed spread: the seeds-only t test alone is far too liberal (it ignores the shared problems), the max is not
    size0 = _size(2, 0.0, 300, seed=12)
    assert size0["p_t"] > 0.1 and size0["p_seed_level"] <= 0.08


def test_all_is_reweighted(evals, tmp_path):
    """Decision rule 1: "all" = shares of the strata (default 245 : 255), not a mean over the problems."""
    report = run(evals, tmp_path, "--base", "base-s0+base-s1", "--seeds", "a-400", "b-400", "--late-from", "a-200",
                 "b-200")
    st = report["vs_base"]["strata"]
    w3, w4 = 245 / 500, 255 / 500
    assert report["all_weights"] == {"3_numbers": w3, "4_numbers": w4}
    for k in (1, 16):
        for tag in ("a-400", "b-400"):
            three, four = st["3_numbers"]["seeds"][tag]["d"][k]["mean"], st["4_numbers"]["seeds"][tag]["d"][k]["mean"]
            assert st["all"]["seeds"][tag]["d"][k]["mean"] == pytest.approx(w3 * three + w4 * four)
        assert st["all"]["ref_pass_at_k"][k] == pytest.approx(w3 * st["3_numbers"]["ref_pass_at_k"][k]
                                                              + w4 * st["4_numbers"]["ref_pass_at_k"][k])
        x = st["all"]["seed_mean"][k]
        assert x["mean"] == pytest.approx(w3 * st["3_numbers"]["seed_mean"][k]["mean"]
                                          + w4 * st["4_numbers"]["seed_mean"][k]["mean"])
    late = report["late"]["strata"]
    assert late["all"]["seed_mean"][16]["mean"] == pytest.approx(
        w3 * late["3_numbers"]["seed_mean"][16]["mean"] + w4 * late["4_numbers"]["seed_mean"][16]["mean"])
    # --all-weights problems gives back the plain mean over the 90 problems; the strata do not change
    old = run(evals, tmp_path, "--base", "base-s0+base-s1", "--seeds", "a-400", "b-400", "--all-weights", "problems")
    o = old["vs_base"]["strata"]
    assert old["all_weights"] == "problems"
    assert o["all"]["seeds"]["a-400"]["d"][1]["mean"] == pytest.approx(
        (30 * o["3_numbers"]["seeds"]["a-400"]["d"][1]["mean"] + 60 * o["4_numbers"]["seeds"]["a-400"]["d"][1]["mean"])
        / 90)
    assert o["4_numbers"] == st["4_numbers"]
    # the endpoint on "all" is weighted the same way
    path = tmp_path / "ep.json"
    path.write_text(json.dumps([{"name": "all", "kind": "vs_base", "base": "base-s0+base-s1", "seeds": ["a-400",
                                                                                                    "b-400"],
                                 "k": 16, "stratum": "all"}]))
    ep = run(evals, tmp_path, "--endpoints", str(path))["endpoints"][0]
    assert ep["stats"]["mean"] == pytest.approx(st["all"]["seed_mean"][16]["mean"])


def _run_dir(root, run, **args):
    cfg = {"run_name": run, "model": "/models/base", "prompt_style": "reason", "beta": 0.0, "num_generations": 8,
           "temperature": 1.0, "learning_rate": 1e-6, "max_completion_length": 1024, "seed": 0, "max_steps": 400,
           "save_steps": 50} | args
    d = root / run
    (d / "checkpoint-400").mkdir(parents=True)
    (d / "run_config.json").write_text(json.dumps({"args": cfg, "prompt": "p"}))
    return str(d / "checkpoint-400")


def test_seeds_must_share_one_recipe(tmp_path):
    """Training seeds are replicates (plan A09): a G 4 run among G 8 runs is an ablation arm and is refused (review
    11/21, stats issue 3); the seed, the run length and the save interval may differ."""
    runs = tmp_path / "runs"
    rng = np.random.default_rng(3)
    theta = rng.beta(0.5, 3.0, size=len(N_NUMS))
    ev = tmp_path / "evals"
    write_counts(ev, "base", rng.binomial(32, theta), 32, N_NUMS, model="/models/base")
    models = {"main-400": _run_dir(runs, "main"), "main-s1-400": _run_dir(runs, "main-s1", seed=1),
              "long-s2-400": _run_dir(runs, "long-s2", seed=2, max_steps=3200, save_steps=200, loss_type="grpo",
                                      no_vllm_is=False),
              "g4-400": _run_dir(runs, "g4", num_generations=4), "beta-400": _run_dir(runs, "beta", beta=0.04)}
    for tag, model in models.items():
        write_counts(ev, tag, rng.binomial(32, np.clip(theta + 0.2, 0, 1)), 32, N_NUMS, model=model)
    assert evalset.recipe_differences([models[t] for t in ("main-400", "main-s1-400", "long-s2-400")]) == {}
    assert evalset.recipe(None) is None and evalset.recipe("/models/base") is None
    ok = run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "main-s1-400", "long-s2-400")
    assert ok["recipes_differ"] == {}
    with pytest.raises(SystemExit, match="num_generations"):
        run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "main-s1-400", "g4-400")
    with pytest.raises(SystemExit, match="beta"):
        run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "beta-400")
    mixed = run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "g4-400", "--allow-mixed-recipes")
    assert set(mixed["recipes_differ"]) == {"num_generations"}
    path = tmp_path / "ep.json"
    ep = {"name": "x", "kind": "vs_base", "base": "base", "seeds": ["main-400", "g4-400"], "k": 1}
    path.write_text(json.dumps([ep]))
    with pytest.raises(SystemExit, match="num_generations"):
        run(ev, tmp_path, "--endpoints", str(path))
    path.write_text(json.dumps([ep | {"mixed_recipes_ok": True}]))
    assert run(ev, tmp_path, "--endpoints", str(path))["endpoints"][0]["recipes_differ"]


def test_ablation_contrast_on_the_pooled_seed_sd(tmp_path):
    """Plan A09: an ablation arm against the replicate seeds, t-interval on the pooled between-seed SD; a clearly
    better arm is resolved, an arm drawn like the seeds is not."""
    runs = tmp_path / "runs"
    rng = np.random.default_rng(21)
    theta = rng.beta(0.5, 3.0, size=len(N_NUMS))
    ev = tmp_path / "evals"
    write_counts(ev, "base", rng.binomial(32, theta), 32, N_NUMS, model="/models/base")
    for name, seed, shift, g in (("main", 0, 0.10, 8), ("main-s1", 1, 0.12, 8), ("long-s2", 2, 0.11, 8),
                                 ("g16", 0, 0.30, 16), ("g16-s1", 1, 0.31, 16), ("g4", 0, 0.11, 4)):
        model = _run_dir(runs, name, seed=seed, num_generations=g)
        write_counts(ev, f"{name}-400", rng.binomial(32, np.clip(theta + shift, 0, 1)), 32, N_NUMS, model=model)
    r = run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "main-s1-400", "long-s2-400",
            "--ablation", "g16=g16-400,g16-s1-400", "g4=g4-400")
    ab = r["ablation"]
    assert ab["arms"]["g16"]["differs_in"] == ["num_generations"]
    g16, g4 = ab["arms"]["g16"]["strata"]["4_numbers"][1], ab["arms"]["g4"]["strata"]["4_numbers"][1]
    seeds = [r["vs_base"]["strata"]["4_numbers"]["seeds"][t]["d"][1]["mean"]
             for t in ("main-400", "main-s1-400", "long-s2-400")]
    assert g16["seeds"] == pytest.approx(np.mean(seeds)) and g16["df"] == 2 + 1     # seeds 3 - 1, g16 2 - 1
    pooled = (2 * np.var(seeds, ddof=1) + 1 * np.var(g16["arm_runs"], ddof=1)) / 3
    assert g16["pooled_sd"] == pytest.approx(np.sqrt(pooled))
    assert g16["se"] == pytest.approx(np.sqrt(pooled) * np.sqrt(1 / 2 + 1 / 3))
    half = inference.t_ppf(0.975, 3) * g16["se"]
    assert g16["t_ci95"] == pytest.approx([g16["contrast"] - half, g16["contrast"] + half])
    assert g16["verdict"] == "arm higher" and g4["verdict"] == "not resolved"
    assert g4["t_ci95"][0] < 0 < g4["t_ci95"][1]
    # an arm's runs must be one recipe
    with pytest.raises(SystemExit, match="num_generations"):
        run(ev, tmp_path, "--base", "base", "--seeds", "main-400", "main-s1-400", "--ablation", "mix=g16-400,g4-400")


def test_trend_rank_correlation_and_permutation_p(tmp_path):
    """Plan R06: Spearman's rho of the per-seed difference with log cap; the permutation p is exact for up to 8 pairs
    (a perfect monotone trend over 6 pairs with distinct caps has p = 2 / 720)."""
    rng = np.random.default_rng(5)
    theta = rng.beta(0.5, 3.0, size=len(N_NUMS))
    ev = tmp_path / "evals"
    items = []
    for i, cap in enumerate((64, 128, 256, 512, 1024, 2048)):
        write_counts(ev, f"base-L{cap}", np.round(theta * 32).astype(int), 32, N_NUMS, model="/models/base", seed=i)
        better = np.clip(theta + 0.05 * i, 0, 1)            # the effect grows with the cap
        write_counts(ev, f"m-L{cap}", np.round(better * 32).astype(int), 32, N_NUMS, model="m")
        items.append(f"{cap}=m-L{cap}:base-L{cap}")
    r = run(ev, tmp_path, "--trend", *items, "--trend-k", "4")["trend"]
    d = [x["d"] for x in r["pairs"]]
    assert r["exact"] and r["stratum"] == "4_numbers" and len(d) == 6
    rho = seed_report.spearman(np.log([64, 128, 256, 512, 1024, 2048]), d)
    assert r["spearman_log_cap"] == pytest.approx(rho)
    assert sorted(d) == d and rho == pytest.approx(1) and r["permutation_p"] == pytest.approx(2 / 720)
    # ties in the cap (two seeds per arm) get average ranks
    assert seed_report.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(np.corrcoef([1.5, 1.5, 3.5, 3.5],
                                                                                         [1, 2, 3, 4])[0, 1])
    assert seed_report.spearman([1, 1], [1, 2]) is None
    # with more than 8 pairs random permutations are used; a blind series is not significant
    x, y = np.arange(12), np.random.default_rng(1).permutation(12)
    rho, p = seed_report.permutation_p(np.log(x + 1), y, 2000, 0)
    assert p > 0.05 or abs(rho) > 0.5
