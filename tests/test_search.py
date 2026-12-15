"""grpo_passk/search.py, scripts/search_decompose.py and scripts/search_diversity.py on synthetic data with known
answers: the sequential identity, the Shapley split's exact parts, a sampler that proposes like the base, the
recall thinning, the growth and shared-prefix formulas against brute force, and the scripts end to end."""
import gzip
import importlib.util
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import search
from grpo_passk.countdown import load_eval

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def means_from(h, c):
    """Problem-weighted at-risk and hit means that a search with hazard h and persistence c produces exactly."""
    h, c = np.asarray(h, float), np.asarray(c, float)
    at, hit, alive = np.zeros(len(h)), np.zeros(len(h)), 1.0
    for j in range(len(h)):
        at[j] = alive * c[j]
        hit[j] = at[j] * h[j]
        alive = at[j] - hit[j]
    return at, hit


# ---------------------------------------------------------------- grpo_passk/search.py


def test_rank_counts_and_the_identity():
    rng = np.random.default_rng(0)
    m = rng.integers(0, 9, 400)
    fh = np.where(rng.random(400) < 0.4, (rng.random(400) * np.maximum(m, 1)).astype(int), -1)
    fh[m == 0] = -1
    pos = np.repeat(np.arange(8), 50)
    at, hit, n = search.rank_counts(m, fh, pos, 8, 12)
    assert n.tolist() == [50] * 8
    for p in range(8):  # by hand for every problem
        mm, ff = m[pos == p], fh[pos == p]
        last = np.where(ff < 0, mm, ff + 1)
        assert at[p].tolist() == [int((last >= j).sum()) for j in range(1, 13)]
        assert hit[p].tolist() == [int((ff == j - 1).sum()) for j in range(1, 13)]
    h, c = search.curves(at.mean(0) / 50, hit.mean(0) / 50)
    assert search.p_hit(h, c) == pytest.approx((fh >= 0).mean())   # P(hit) from the curves is the observed share
    with pytest.raises(ValueError, match="width"):
        search.rank_counts(m, fh, pos, 8, 3)


def test_curves_recover_the_generator_and_carry():
    h, c = [0.3, 0.2, 0.1, 0.1], [0.9, 0.8, 0.5, 0.0]
    est_h, est_c = search.curves(*means_from(h, c))
    assert est_c == pytest.approx(c) and est_h[:3] == pytest.approx(h[:3])
    assert est_h[3] == pytest.approx(0.1)   # nobody at risk at rank 4: the hazard of rank 3 is carried
    assert search.carry([np.nan, 0.5, np.nan]).tolist() == [0.0, 0.5, 0.5]


@pytest.mark.parametrize("extrapolation", ["model", "last"])
def test_shapley_parts_add_up(extrapolation):
    rng = np.random.default_rng(1)
    early = np.arange(1, 11) <= 4
    for _ in range(20):
        h0, c0, h1, c1 = (rng.uniform(0.02, 0.4, 10), rng.uniform(0.3, 1, 10), rng.uniform(0.02, 0.4, 10),
                          rng.uniform(0.3, 1, 10))
        prop, pers = search.shapley(h0, c0, h1, c1, early, extrapolation)
        assert prop + pers == pytest.approx(np.log(search.p_hit(h1, c1)) - np.log(search.p_hit(h0, c0)))


@pytest.mark.parametrize("extrapolation", ["model", "last"])
def test_same_proposals_give_no_proposal_part(extrapolation):
    """A model that only searches longer (the same constant hazard, more persistence) gains through persistence only;
    one with better early hazards and the same persistence gains through proposals only."""
    early = np.arange(1, 9) <= 4
    h = np.full(8, 0.1)
    prop, pers = search.shapley(h, np.full(8, 0.6), h, np.full(8, 0.95), early, extrapolation)
    assert prop == pytest.approx(0, abs=1e-12) and pers > 0
    better = np.where(early, 0.2, 0.1)
    prop, pers = search.shapley(h, np.full(8, 0.6), better, np.full(8, 0.6), early, extrapolation)
    assert pers == pytest.approx(0, abs=1e-12) and prop > 0


def test_extrapolations_differ_only_beyond_the_early_ranks():
    early = np.arange(1, 9) <= 4
    h0, h1 = np.full(8, 0.1), np.full(8, 0.05)
    c0, c1 = np.r_[np.full(4, 0.8), np.zeros(4)], np.full(8, 1.0)   # the base never writes more than 4
    model, last = (search.shapley(h0, c0, h1, c1, early, e) for e in ("model", "last"))
    assert model[0] > last[0]       # carrying the base's 0.1 makes the late trained hazards look worse
    assert sum(model) == pytest.approx(sum(last))


def test_km_per_problem():
    at = np.array([[4, 2, 1, 0], [2, 0, 0, 0], [3, 3, 0, 0]])
    hit = np.array([[2, 1, 1, 0], [2, 0, 0, 0], [0, 0, 0, 0]])
    F, D = search.km_per_problem(at, hit)
    assert F[0, :3] == pytest.approx([0.5, 0.75, 1.0]) and D[0].tolist() == [True] * 4   # all hit by rank 3
    assert F[1].tolist() == [1, 1, 1, 1] and D[1].all()
    assert F[2, :2].tolist() == [0, 0] and D[2].tolist() == [True, True, False, False]  # stopped without a hit
    assert search.first_hit_curve([0.5, 0.5]) == pytest.approx([0.5, 0.75])


def test_thin():
    d = {"cand_offsets": np.array([0, 3, 3, 5]), "cand_hit": np.array([False, True, True, False, True]),
         "n_attempts": np.array([3, 0, 2]), "first_hit": np.array([1, -1, 1]), "any_hit": np.array([1, 0, 1], bool)}
    same = search.thin(d, 1.0, np.random.default_rng(0))
    assert same["n_attempts"].tolist() == [3, 0, 2] and same["first_hit"].tolist() == [1, -1, 1]
    none = search.thin(d, 0.0, np.random.default_rng(0))
    assert none["n_attempts"].tolist() == [0, 0, 0] and none["first_hit"].tolist() == [-1, -1, -1]
    rng = np.random.default_rng(3)
    off = np.r_[0, np.cumsum(rng.integers(0, 6, 300))]
    hits = rng.random(off[-1]) < 0.2
    d = {"cand_offsets": off, "cand_hit": hits}
    t = search.thin(d, 0.5, np.random.default_rng(4))
    kept = np.random.default_rng(4).random(len(hits)) < 0.5   # the same draws
    for i in range(300):
        k, h = kept[off[i]: off[i + 1]], hits[off[i]: off[i + 1]]
        hk = h[k]
        assert t["n_attempts"][i] == k.sum()
        assert t["first_hit"][i] == (int(np.argmax(hk)) if hk.any() else -1)


def test_expected_distinct_is_the_subset_average():
    n, rng = 6, np.random.default_rng(5)
    sets = [set(rng.choice(5, rng.integers(0, 4), replace=False).tolist()) for _ in range(n)]
    counts = [sum(x in s for s in sets) for x in set().union(*sets)]
    for k in range(1, n + 1):
        brute = np.mean([len(set().union(*sub)) for sub in itertools.combinations(sets, k)])
        assert search.expected_distinct(counts, n, [k])[0] == pytest.approx(brute)
    assert search.expected_distinct([], 4, [1, 2]).tolist() == [0, 0]


def test_t_quantile():
    assert search.t_quantile(0.975, 4) == pytest.approx(2.776445, abs=1e-5)
    assert search.t_quantile(0.975, 1) == pytest.approx(12.706205, abs=1e-4)
    assert search.t_quantile(0.025, 9) == pytest.approx(-2.262157, abs=1e-5)
    lo, hi = search.t_interval([1.0, 2.0, 3.0])
    assert (lo + hi) / 2 == pytest.approx(2.0) and hi - 2.0 == pytest.approx(4.302653 / 3 ** 0.5, abs=1e-5)
    assert search.t_interval([1.0]) is None


# ---------------------------------------------------------------- scripts/search_decompose.py


def simulate(rng, problems, n, hazard, persist, strict_ok, lenient_ok, max_m=12):
    """Per-completion arrays as analyze_attempts.py saves them, from a sequential search: candidate j is written
    with probability persist(j) after j - 1 misses and hits with probability hazard(p, j); a completion with a hit
    answers correctly under the lenient score with probability lenient_ok and under the strict score with strict_ok
    (strict implies lenient)."""
    rows = {k: [] for k in ("index", "n_nums", "n_attempts", "first_hit", "any_hit", "correct", "correct_lenient",
                            "truncated", "length")}
    offsets, chit = [0], []
    for p in range(problems):
        skill = rng.uniform(0.3, 1.7)
        for _ in range(n):
            m, first, hits = 0, -1, []
            for j in range(1, max_m + 1):
                if rng.random() >= persist(j):
                    break
                m += 1
                hit = rng.random() < min(1.0, hazard(j) * skill)
                hits.append(hit)
                if hit:
                    first = j - 1
                    break
            lenient = first >= 0 and rng.random() < lenient_ok
            strict = lenient and rng.random() < strict_ok / lenient_ok
            for k, v in (("index", 1000 + p), ("n_nums", 4 if p % 3 else 3), ("n_attempts", m), ("first_hit", first),
                         ("any_hit", first >= 0), ("correct", strict), ("correct_lenient", lenient),
                         ("truncated", m == max_m), ("length", 50 * m + 10)):
                rows[k].append(v)
            chit += hits
            offsets.append(len(chit))
    out = {k: np.array(v) for k, v in rows.items()}
    out |= {"cand_offsets": np.array(offsets), "cand_hit": np.array(chit, dtype=bool),
            "cand_ids": np.arange(len(chit)), "extractor": np.array("v1")}
    return out


def write_npz(path, arrays):
    np.savez_compressed(path, g=np.full(len(arrays["index"]), 0.01), n_hits=arrays["any_hit"].astype(int),
                        valid=arrays["correct"], valid_lenient=arrays["correct_lenient"],
                        final_in_attempts=arrays["any_hit"], n_distinct=arrays["n_attempts"],
                        cand_chain=np.zeros(len(arrays["cand_hit"]), bool), cand_keys=np.array(["k"]), **arrays)


@pytest.fixture(scope="module")
def tags(tmp_path_factory):
    """base; twin (base's generator, other draws: proposes like the base); deep (same hazard, persists longer);
    sharp (twice the hazard, base persistence); fmt (base search, always the right answer form); deep2 (deep again)."""
    root = tmp_path_factory.mktemp("attempts")
    rng = np.random.default_rng(7)
    flat = lambda j: 0.08  # noqa: E731
    base_c = lambda j: 0.75  # noqa: E731
    specs = {"base": (flat, base_c, 0.5, 0.95), "twin": (flat, base_c, 0.5, 0.95),
             "deep": (flat, lambda j: 0.97, 0.5, 0.95), "deep2": (flat, lambda j: 0.97, 0.5, 0.95),
             "sharp": (lambda j: 0.16, base_c, 0.5, 0.95), "fmt": (flat, base_c, 0.95, 0.95)}
    for tag, (hz, ps, s, l) in specs.items():
        write_npz(root / f"{tag}.npz", simulate(rng, 60, 200, hz, ps, s, l))
    return root


def run_decompose(root, *args):
    # --evals points nowhere by default, so no test reads the real evals/ (the recipe check of --seeds reads it)
    return script("search_decompose").main(["--attempts-dir", str(root), "--bootstrap", "300", "--template-prior",
                                            str(root / "none.json"), "--no-registered", "--evals",
                                            str(root / "no-evals"), *args])


def test_decompose_parts_and_known_answers(tags, tmp_path):
    out = tmp_path / "r.json"
    # the known answers hold for any weighting; "all" over the 60 problems keeps the tolerances of the 11/21 test
    rep = run_decompose(tags, "--base", "base", "--models", "twin", "deep", "sharp", "fmt", "--out", str(out),
                        "--all-weights", "problems")
    assert json.loads(out.read_text()) == rep
    st = rep["strata"]["all"]
    for tag, v in st["vs_base"].items():
        for score, s in v["decomposition"].items():
            for ext, x in s["by_extrapolation"].items():
                parts = sum(x["terms"][k]["value"] for k in ("format", "persistence", "proposal", "residual"))
                assert parts == pytest.approx(x["total"]["value"], abs=1e-9)
                assert x["terms"]["residual"]["value"] == pytest.approx(0, abs=1e-12)  # no correct without a hit
    for tag in st["tags"]:
        assert st["tags"][tag]["p_hit_identity_error"] < 1e-9
    twin, deep, sharp, fmt = (st["vs_base"][t]["decomposition"] for t in ("twin", "deep", "sharp", "fmt"))
    for s in twin.values():   # the base's own generator: every part is near 0, well inside the others' sizes
        for ext in ("model", "last"):
            for k in ("format", "persistence", "proposal"):
                x = s["by_extrapolation"][ext]["terms"][k]
                assert abs(x["value"]) < 0.06 and x["ci95"][0] < 0.03 and x["ci95"][1] > -0.03, (k, ext)
    p = deep["lenient"]["by_extrapolation"]["model"]["terms"]
    assert p["persistence"]["ci95"][0] > 0.3 and p["proposal"]["ci95"][0] <= 0 <= p["proposal"]["ci95"][1]
    q = sharp["lenient"]["by_extrapolation"]["model"]["terms"]
    assert q["proposal"]["value"] > 0.3 and abs(q["persistence"]["value"]) < q["proposal"]["value"] / 3
    f = fmt["strict"]["by_extrapolation"]["model"]["terms"]["format"]
    assert f["value"] == pytest.approx(np.log(0.95 / 0.5), abs=0.06)
    assert abs(fmt["lenient"]["by_extrapolation"]["model"]["terms"]["format"]["value"]) < 0.03
    fh = st["vs_base"]["sharp"]["first_hit"]["stratified"]
    assert fh[0]["rel_diff"] == pytest.approx(1.0, abs=0.2) and fh[3]["rel_diff_ci95"][0] > 0.2
    assert st["vs_base"]["twin"]["first_hit"]["stratified"][3]["rel_diff_ci95"][0] < 0 < \
        st["vs_base"]["twin"]["first_hit"]["stratified"][3]["rel_diff_ci95"][1]


def test_decision_rule_and_seed_mean(tags):
    rep = run_decompose(tags, "--base", "base", "--models", "deep", "deep2", "--seeds", "deep", "deep2")
    st = rep["strata"]["all"]
    sd = st["seed_mean"]
    d = sd["decision_rule_9"]
    # two seeds: the problem bootstrap is inside the margin, the t-interval on 1 df is not, so the verdict holds for
    # these runs only (review 11/21: rule 4 reads seed means with the t-interval)
    assert d["about_as_good_problems_only"] and not d["about_as_good"]
    assert d["verdict"].startswith("about as good as the base in these 2 runs") and "not resolved" in d["verdict"]
    s, one, two = (x["lenient"]["by_extrapolation"]["model"]["terms"]["persistence"]
                   for x in (sd["decomposition"], st["vs_base"]["deep"]["decomposition"],
                             st["vs_base"]["deep2"]["decomposition"]))
    assert s["value"] == pytest.approx((one["value"] + two["value"]) / 2)
    assert s["per_seed"] == {"deep": one["value"], "deep2": two["value"]} and len(s["t95"]) == 2
    pooled = rep["pooled"]
    assert pooled == "pooled(deep+deep2)" and st["tags"][pooled]["completions"] == 2 * st["tags"]["deep"]["completions"]
    curve = st["tags"][pooled]["curve"]["at_risk_completions"]
    assert curve == [a + b for a, b in zip(st["tags"]["deep"]["curve"]["at_risk_completions"],
                                           st["tags"]["deep2"]["curve"]["at_risk_completions"])]
    rise = run_decompose(tags, "--base", "base", "--models", "sharp", "deep", "--seeds", "sharp", "deep")
    d = rise["strata"]["all"]["seed_mean"]["decision_rule_9"]
    assert not d["about_as_good"] and d["verdict"].startswith("rise of")


def test_recall_thinning_and_refusals(tags, tmp_path):
    same = run_decompose(tags, "--base", "base", "--models", "twin", "--recall", "0.9", "0.9")
    plain = run_decompose(tags, "--base", "base", "--models", "twin")
    assert same["strata"] == plain["strata"]
    thinned = run_decompose(tags, "--base", "base", "--models", "deep", "--recall", "0.5", "1.0")["strata"]["all"]
    full = run_decompose(tags, "--base", "base", "--models", "deep")["strata"]["all"]
    assert thinned["tags"]["base"] == full["tags"]["base"]   # the lower recall is the base's: only deep is thinned
    m_thin, m_full = (x["tags"]["deep"]["candidates_per_sample"] for x in (thinned, full))
    assert m_thin == pytest.approx(m_full / 2, rel=0.1)
    old = tmp_path / "old.npz"
    np.savez_compressed(old, index=np.array([1]), n_attempts=np.array([1]))
    with pytest.raises(SystemExit, match="written before"):
        script("search_decompose").main(["--attempts-dir", str(tmp_path), "--base", "old", "--no-registered"])


def test_registered_table_runs(tags):
    rep = script("search_decompose").main(["--attempts-dir", str(tags), "--bootstrap", "50", "--base", "base",
                                           "--models", "deep", "--template-prior", str(tags / "none.json")])
    r = rep["registered"]["lenient"]["all"]["deep"]
    assert r["H2"] in ("refuted", "supported") and r["share_v_plus_M"] is not None
    assert "independent draws" in rep["registered_why_they_differ"]


# ---------------------------------------------------------------- scripts/search_diversity.py


def test_prefix_mean_against_pairs():
    rng = np.random.default_rng(9)
    for _ in range(30):
        seqs = [list(rng.integers(0, 3, rng.integers(0, 6))) for _ in range(rng.integers(2, 9))]
        brute = []
        for a, b in itertools.combinations(seqs, 2):
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]:
                k += 1
            brute.append(k)
        assert script("search_diversity").prefix_mean(seqs) == pytest.approx(np.mean(brute))


def write_tag(root, tag, rows, attempts_dir, extractor="v1", model=None):
    """A tag on the fixed split (counts.json with c, c_lenient and the model), then analyze_attempts.py on it."""
    d = root / tag
    d.mkdir(parents=True)
    problems = []
    with gzip.open(d / "samples.jsonl.gz", "wt") as f:
        for p, comps in rows:
            f.write(json.dumps({"index": p["index"], "completions": comps, "lengths": [len(c) for c in comps],
                                "truncated": [False] * len(comps)}) + "\n")
            problems.append({"index": p["index"], "n_nums": len(p["nums"]), "c": 0, "c_lenient": 0})
    (d / "counts.json").write_text(json.dumps({"n": len(rows[0][1]), "model": model or f"model-{tag}",
                                               "checkpoint_step": None, "problems": problems}))
    none = str(root / "none.json")
    script("analyze_attempts").main(["--tags", tag, "--evals", str(root), "--floor", none, "--template-prior", none,
                                     "--out-dir", str(attempts_dir), "--extractor", extractor])


def test_diversity_known_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    probs = [p for p in load_eval() if len(p["nums"]) == 3][:3] + [p for p in load_eval() if len(p["nums"]) == 4][:3]
    n = 8

    def exprs(p, k):
        """k different full expressions over p's numbers (sums with the order of the numbers rotated and signs)."""
        a = p["nums"]
        out = []
        for signs in itertools.product("+-", repeat=len(a) - 1):
            out.append(str(a[0]) + "".join(f" {s} {x}" for s, x in zip(signs, a[1:])))
        return out[:k]

    same = [(p, [f"Try {exprs(p, 1)[0]} = 0.\n<answer>{exprs(p, 1)[0]}</answer>"] * n) for p in probs]
    spread = [(p, [f"Try {e} = 0.\n<answer>{e}</answer>" for e in (exprs(p, 4) * 2)][:n]) for p in probs]
    att = tmp_path / "attempts"
    write_tag(tmp_path / "evals", "same", same, att)
    write_tag(tmp_path / "evals", "spread", spread, att)
    write_tag(tmp_path / "evals", "again", same, att, model="model-same")   # the base's model sampled again
    rep = script("search_diversity").main(["--evals", str(tmp_path / "evals"), "--attempts-dir", str(att), "--tags",
                                           "same", "spread", "again", "--base", "same", "--pairs", "spread:same",
                                           "--bootstrap", "50", "--relate-k", "4"])
    st = rep["strata"]["all"]
    s, w = st["tags"]["same"], st["tags"]["spread"]
    assert s["union"]["value"] == 1 and s["first_modal_share"]["value"] == 1 and s["first_entropy"]["value"] == 0
    assert s["final_answers_distinct"]["value"] == 1 and s["final_modal_share"]["value"] == 1
    words = [len(comps[0].split()) for _, comps in same]
    words = 0.49 * np.mean(words[:3]) + 0.51 * np.mean(words[3:])  # "all" = 245 : 255 of the strata (rule 1)
    assert s["prefix_words"]["value"] == pytest.approx(words) == s["words_per_sample"]["value"]  # identical samples
    assert s["candidates_per_sample"]["value"] == 1 and s["new_per_candidate"]["value"] == 1 / n
    assert w["union"]["value"] == 4 and w["first_modal_share"]["value"] == 0.25
    assert w["first_entropy"]["value"] == pytest.approx(np.log(4))
    assert w["union_growth"]["value"] == pytest.approx([search.expected_distinct([2] * 4, n, [k])[0]
                                                         for k in rep["ks"]])
    assert w["union_growth"]["value"][-1] == 4 and s["union_growth"]["value"] == [1.0] * len(rep["ks"])
    d = st["vs_base"]["spread"]
    assert d["union"]["diff"] == 3 and d["union"]["ci95"] == [3, 3]
    assert st["vs_ref"]["spread:same"]["union"] == d["union"]
    assert rep["relate_k"] == 4 and list(st["relate"]["tags"]) == ["spread"]   # "again" is the base resampled
    assert st["vs_base"]["again"]["union"]["diff"] == 0
    assert rep["strata"]["all"]["relate"]["tags"]["spread"]["delta_union_at_k"] == pytest.approx(
        w["union_growth"]["value"][rep["ks"].index(4)] - 1)
    self_diff = script("search_diversity").main(["--evals", str(tmp_path / "evals"), "--attempts-dir", str(att),
                                                 "--tags", "spread", "--base", "spread", "--pairs", "spread:spread",
                                                 "--bootstrap", "20"])
    for k, v in self_diff["strata"]["all"]["vs_ref"]["spread:spread"].items():
        if "diff" in v and not isinstance(v["diff"], list):
            assert v["diff"] in (0, None), k


def test_rule9_needs_the_t_interval_inside_too(tags, tmp_path):
    """Seeds that agree exactly (a copy of deep) have a zero-width t-interval: about as good on both readings; and
    verdict() itself on the three cases."""
    import shutil
    root = tmp_path / "att"
    shutil.copytree(tags, root)
    shutil.copy(root / "deep.npz", root / "deep-copy.npz")
    rep = run_decompose(root, "--base", "base", "--models", "deep", "deep-copy", "--seeds", "deep", "deep-copy")
    d = rep["strata"]["4_numbers"]["seed_mean"]["decision_rule_9"]
    assert d["about_as_good"] and d["about_as_good_problems_only"]
    assert d["verdict"].startswith("about as good as the base (seed mean") and "t-interval over 2 seeds" in d["verdict"]
    v = script("search_decompose").verdict
    boot = np.random.default_rng(0).normal(0.15, 0.015, 1000)       # bootstrap CI about [0.12, 0.18]: inside 20%
    assert v([0.1, 0.2], boot, 0.2, [0.05, 0.25])["about_as_good"] is False
    assert v([0.1, 0.2], boot, 0.2, [0.05, 0.25])["text"].startswith("about as good as the base in these 2 runs")
    assert v([0.14, 0.16], boot, 0.2, [0.12, 0.18])["about_as_good"] is True
    x = v([0.25, 0.3], boot + 0.2, 0.2, [0.2, 0.35])
    assert not x["about_as_good"] and x["text"].startswith("rise of 27.5%") and "t-interval over 2 seeds" in x["text"]


def test_all_is_reweighted_search(tags):
    """Decision rule 1: in "all" the 3- and 4-number problems get 245 : 255; linear means are the shares' mix of the
    strata and the split is the one of the reweighted means."""
    rep = run_decompose(tags, "--base", "base", "--models", "deep")
    st = rep["strata"]
    w3, w4 = 245 / 500, 255 / 500
    assert rep["all_weights"] == {"3_numbers": w3, "4_numbers": w4}
    for t in ("base", "deep"):
        for key in ("p_hit", "candidates_per_sample", "p_truncated"):
            assert st["all"]["tags"][t][key] == pytest.approx(w3 * st["3_numbers"]["tags"][t][key]
                                                             + w4 * st["4_numbers"]["tags"][t][key])
        assert st["all"]["tags"][t]["pass_at_1"]["lenient"] == pytest.approx(
            w3 * st["3_numbers"]["tags"][t]["pass_at_1"]["lenient"] + w4 * st["4_numbers"]["tags"][t]["pass_at_1"]["lenient"])
    total = st["all"]["vs_base"]["deep"]["decomposition"]["lenient"]["total"]["value"]
    pa = {t: st["all"]["tags"][t]["pass_at_1"]["lenient"] for t in ("base", "deep")}
    assert total == pytest.approx(np.log(pa["deep"] / pa["base"]))
    old = run_decompose(tags, "--base", "base", "--models", "deep", "--all-weights", "problems")
    assert old["all_weights"] == "problems" and old["strata"]["4_numbers"] == st["4_numbers"]
    assert old["strata"]["all"]["tags"]["deep"]["p_hit"] == pytest.approx(
        (20 * st["3_numbers"]["tags"]["deep"]["p_hit"] + 40 * st["4_numbers"]["tags"]["deep"]["p_hit"]) / 60)


def test_seeds_must_share_one_recipe_search(tags, tmp_path):
    """search_decompose.py --seeds are replicates too (review 11/21, stats issue 3): runs of another G are refused
    unless --allow-mixed-recipes; tags without a counts.json are not checked."""
    runs, ev = tmp_path / "runs", tmp_path / "evals"
    for tag, run, g in (("deep", "r-a", 8), ("deep2", "r-b", 16)):
        (runs / run / "checkpoint-400").mkdir(parents=True)
        (runs / run / "run_config.json").write_text(json.dumps({"args": {"run_name": run, "num_generations": g,
                                                                         "beta": 0.0}}))
        (ev / tag).mkdir(parents=True)
        (ev / tag / "counts.json").write_text(json.dumps({"model": str(runs / run / "checkpoint-400")}))
    with pytest.raises(SystemExit, match="num_generations"):
        run_decompose(tags, "--base", "base", "--models", "deep", "deep2", "--seeds", "deep", "deep2",
                      "--evals", str(ev))
    rep = run_decompose(tags, "--base", "base", "--models", "deep", "deep2", "--seeds", "deep", "deep2",
                        "--evals", str(ev), "--allow-mixed-recipes")
    assert set(rep["recipes_differ"]) == {"num_generations"}
    assert run_decompose(tags, "--base", "base", "--models", "deep", "deep2", "--seeds", "deep", "deep2",
                         "--evals", str(tmp_path / "none"))["recipes_differ"] == {}
