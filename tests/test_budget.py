"""Budget analyses (A07): pooled seeds, token-cap curves, the sample exchange rate, and the token-matched comparison."""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from grpo_passk import passk, pooling
from grpo_passk.countdown import OUTCOMES, split_sha256, verify

ROOT = Path(__file__).resolve().parent.parent
QWEN = Path(os.environ.get("GRPO_PASSK_DATA", "/nonexistent")) / "models" / "Qwen3-0.6B"
needs_qwen = pytest.mark.skipif(not (QWEN / "tokenizer.json").exists(), reason="no local Qwen3-0.6B")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cap_curve, exchange_rate, compute_matched, sample_eval = (script(n) for n in
                                                         ("cap_curve", "exchange_rate", "compute_matched",
                                                          "sample_eval"))


class CharTokenizer:
    """One token per character, with the offsets a fast tokenizer returns."""

    def __call__(self, texts, add_special_tokens=False, return_offsets_mapping=True):
        return {"offset_mapping": [[(i, i + 1) for i in range(len(t))] for t in texts]}


def write_counts(evals, tag, n, n_nums, counts, seed=0, temperature=0.6, tokens=None, lenient=None, model="m"):
    """counts.json with a fixed outcome mix: c correct, the rest wrong_value."""
    rows = []
    for i, (k, c) in enumerate(zip(n_nums, counts)):
        c, cl = int(c), int(c if lenient is None else lenient[i])
        rows.append({"index": 1000 + i, "n_nums": int(k), "c": c, "c_lenient": cl,
                     "outcomes": dict.fromkeys(OUTCOMES, 0) | {"correct": c, "wrong_value": n - c},
                     "outcomes_lenient": dict.fromkeys(OUTCOMES, 0) | {"correct": cl, "wrong_value": n - cl},
                     "mean_tokens": float(10.0 if tokens is None else tokens[i]), "truncated": 0})
    meta = {"model": model, "n": n, "prompt": {"style": "reason"},
            "sampling": {"temperature": temperature, "top_p": 0.95, "max_tokens": 1024, "seed": seed},
            "eval_split": {"sha256": split_sha256()}, "problems": rows}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))
    return meta


# ---- pooling


def test_pool_sums_seeds(tmp_path):
    rng = np.random.default_rng(0)
    n_nums = [3] * 5 + [4] * 7
    a = write_counts(tmp_path, "a", 16, n_nums, rng.integers(0, 17, 12), seed=0, tokens=rng.uniform(5, 50, 12))
    b = write_counts(tmp_path, "b", 32, n_nums, rng.integers(0, 33, 12), seed=1, tokens=rng.uniform(5, 50, 12))
    pooled = pooling.load(tmp_path, ["a", "b"])
    assert pooled["n"] == 48 and pooled["tag"] == "a+1" and pooled["pooled_from"] == ["a", "b"]
    assert pooled["sampling"]["seed"] == [0, 1]
    for p, pa, pb in zip(pooled["problems"], a["problems"], b["problems"]):
        assert p["c"] == pa["c"] + pb["c"] and p["c_lenient"] == pa["c_lenient"] + pb["c_lenient"]
        assert p["outcomes"]["wrong_value"] == pa["outcomes"]["wrong_value"] + pb["outcomes"]["wrong_value"]
        assert p["mean_tokens"] == pytest.approx((16 * pa["mean_tokens"] + 32 * pb["mean_tokens"]) / 48)
    c, n_nums_arr, _ = pooling.arrays(pooled)
    assert c.tolist() == [pa["c"] + pb["c"] for pa, pb in zip(a["problems"], b["problems"])]
    assert list(pooling.strata(n_nums_arr)) == ["all", "3_numbers", "4_numbers"]
    assert pooling.load(tmp_path, ["a"]) == a | {"tag": "a", "tags": ["a"]}  # one tag is read as it is


def test_pool_refuses_other_settings_and_repeated_seeds(tmp_path):
    write_counts(tmp_path, "a", 8, [3, 4], [1, 2], seed=0)
    write_counts(tmp_path, "hot", 8, [3, 4], [1, 2], seed=1, temperature=1.0)
    write_counts(tmp_path, "again", 8, [3, 4], [3, 2], seed=0)
    write_counts(tmp_path, "other", 8, [3, 4], [3, 2], seed=2, model="other")
    with pytest.raises(SystemExit, match="differ in sampling"):
        pooling.load(tmp_path, ["a", "hot"])
    with pytest.raises(SystemExit, match="repeated sampling seed"):
        pooling.load(tmp_path, ["a", "again"])
    with pytest.raises(SystemExit, match="differ in model"):
        pooling.load(tmp_path, ["a", "other"])


# ---- cap_curve

PROBLEMS = [{"index": 7, "nums": [1, 2, 3], "target": 6}, {"index": 9, "nums": [2, 3, 4, 5], "target": 120}]
GOOD = {7: "1 + 2 + 3", 9: "2 * 3 * 4 * 5"}
CAP = 64


def texts_for(index):
    good = GOOD[index]
    return [f"<answer>{good}</answer>",                                    # short and right
            f"<answer>1 + 2</answer> no, again: <answer>{good}</answer>",  # a wrong answer first
            f"\\boxed{{{good}}}",                                         # lenient only
            "x" * CAP,                                                    # cut off at the sampled cap
            "y" * (CAP - 1),                                              # stop token exactly at the cap
            f"try {good} first. " + "z" * 30]                             # finished without an answer


@pytest.fixture
def char_evals(tmp_path):
    """One tag sampled with cap 64 on two problems of its own file, one token per character."""
    split = tmp_path / "problems.jsonl"
    split.write_text("".join(json.dumps(p) + "\n" for p in PROBLEMS))
    evals = tmp_path / "evals"
    (evals / "t").mkdir(parents=True)
    rows = []
    with gzip.open(evals / "t" / "samples.jsonl.gz", "wt") as f:
        for p in PROBLEMS:
            texts = texts_for(p["index"])
            completions = [(t, len(t) if len(t) >= CAP else len(t) + 1, len(t) >= CAP) for t in texts]
            row, record = sample_eval.score(p, completions)
            rows.append(row)
            f.write(json.dumps(record) + "\n")
    meta = {"model": "m", "n": 6, "prompt": {"style": "reason"},
            "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": CAP, "seed": 0},
            "eval_split": {"path": str(split), "sha256": hashlib.sha256(split.read_bytes()).hexdigest()},
            "problems": rows}
    (evals / "t" / "counts.json").write_text(json.dumps(meta))
    return evals


def cut_by_hand(p, cap):
    """The definition: a sample longer than the cap keeps its first cap characters and is truncated."""
    samples = []
    for t in texts_for(p["index"]):
        length, truncated = (len(t), True) if len(t) >= CAP else (len(t) + 1, False)
        if length > cap:
            t, length, truncated = t[:cap], cap, True
        samples.append((verify(t, p["nums"], p["target"]), verify(t, p["nums"], p["target"], lenient=True), length,
                        truncated))
    return cap_curve.score_row(p["index"], len(p["nums"]), samples)


def test_cut_at_the_sampled_cap_reproduces_counts(char_evals):
    made = cap_curve.cut_tag(char_evals, "t", [CAP], CharTokenizer(), "chars")
    source = json.loads((char_evals / "t" / "counts.json").read_text())
    assert made[CAP]["problems"] == source["problems"]
    assert made[CAP]["derived"]["cut_samples"] == 0 and made[CAP]["sampling"] == source["sampling"]
    assert made[CAP]["derived"]["stored_outcome_mismatch"] == {"strict": 0, "lenient": 0}
    assert made[CAP]["derived"]["retokenized"] == {"equal": 12, "shorter": 0, "longer": 0}


@pytest.mark.parametrize("cap", [8, 20, 26, 40, 63])
def test_cut_matches_the_definition(char_evals, cap):
    made = cap_curve.cut_tag(char_evals, "t", [cap], CharTokenizer(), "chars")[cap]
    assert made["problems"] == [cut_by_hand(p, cap) for p in PROBLEMS]
    assert made["sampling"]["max_tokens"] == cap and made["derived"]["source_max_tokens"] == CAP
    assert made["derived"]["source_tag"] == "t" and made["derived"]["cap"] == cap


def test_cut_known_outcomes(char_evals):
    """Problem 7: the second text holds a wrong answer block (22 characters) before the right one."""
    rows = {cap: cap_curve.cut_tag(char_evals, "t", [cap], CharTokenizer(), "chars")[cap]["problems"][0]
            for cap in (8, 26, 63)}
    assert rows[8]["c"] == 0 and rows[8]["outcomes"]["no_answer"] == 6 and rows[8]["truncated"] == 6
    # at 26: the short right answer (26 characters + stop token) is cut before its stop token but whole;
    # the second text ends after "<answer>1 + 2</answer> no" -> wrong numbers
    assert rows[26]["c"] == 1 and rows[26]["outcomes"]["wrong_numbers"] == 1
    # at 63 everything but the two cap-long texts is whole; the "y" text stops at token 64, so it is truncated
    assert rows[63]["c"] == 2 and rows[63]["c_lenient"] == 3 and rows[63]["truncated"] == 2
    assert rows[63]["mean_tokens"] == pytest.approx(sum(min(len(t) + (len(t) < CAP), 63)
                                                        for t in texts_for(7)) / 6)


def test_ambiguous_cut_is_counted(tmp_path):
    """Stored 2 tokens longer than its re-tokenization: the true cut lies 0-2 tokens before the end of the text."""
    split = tmp_path / "problems.jsonl"
    split.write_text(json.dumps(PROBLEMS[0]) + "\n")
    evals = tmp_path / "evals"
    (evals / "t").mkdir(parents=True)
    text = "<answer>1 + 2 + 3</answer>"  # 26 characters
    row, record = sample_eval.score(PROBLEMS[0], [(text, len(text) + 3, False)])
    with gzip.open(evals / "t" / "samples.jsonl.gz", "wt") as f:
        f.write(json.dumps(record) + "\n")
    meta = {"model": "m", "n": 1, "prompt": {}, "sampling": {"max_tokens": 64, "seed": 0}, "problems": [row],
            "eval_split": {"path": str(split), "sha256": hashlib.sha256(split.read_bytes()).hexdigest()}}
    (evals / "t" / "counts.json").write_text(json.dumps(meta))
    made = cap_curve.cut_tag(evals, "t", [26, 27, 40], CharTokenizer(), "chars")
    assert made[40]["derived"]["retokenized"] == {"equal": 0, "shorter": 1, "longer": 0}
    assert made[26]["derived"]["ambiguous"] == {"strict": 1, "lenient": 1}  # text[:26] right, text[:24] no answer
    assert made[26]["problems"][0]["c"] == 1 and made[26]["problems"][0]["truncated"] == 1
    assert made[27]["derived"]["ambiguous"] == {"strict": 1, "lenient": 1}  # [:25] has no closing ">"
    assert made[40]["derived"]["cut_samples"] == 0 and made[40]["derived"]["ambiguous"] == {"strict": 0,
                                                                                            "lenient": 0}


def run_cap_curve(char_evals, *extra, tokenizer=None, monkeypatch=None):
    if monkeypatch is not None:
        import transformers
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: tokenizer or CharTokenizer())
    out = char_evals.parent / "cap.json"
    report = cap_curve.main(["--evals", str(char_evals), "--bootstrap", "50", "--out", str(out), *extra])
    assert json.loads(out.read_text())["caps"] == report["caps"]
    return report


def test_main_writes_derived_tags_and_reads_them_back(char_evals, monkeypatch, capsys):
    root = char_evals.parent / "capped"
    r = run_cap_curve(char_evals, "--tags", "t", "--caps", "16", "32", "64", "128", "--output-root", str(root),
                      "--samples", "--check", "t:t", monkeypatch=monkeypatch)
    assert "caps [128] skipped" in capsys.readouterr().out
    assert sorted(p.name for p in root.iterdir()) == ["t-cut16", "t-cut32", "t-cut64"]
    d = json.loads((root / "t-cut32" / "counts.json").read_text())
    assert d["derived"]["source_sha256"] == hashlib.sha256((char_evals / "t" / "counts.json").read_bytes()).hexdigest()
    assert d["problems"] == [cut_by_hand(p, 32) for p in PROBLEMS]
    with gzip.open(root / "t-cut32" / "samples.jsonl.gz", "rt") as f:
        first = json.loads(f.readline())
    assert first["completions"][3] == "x" * 32 and first["lengths"][3] == 32 and first["truncated"][3]
    g = r["groups"]["t"]["caps"]
    assert g[32]["all"]["strict"][1] == pytest.approx(np.mean([p["c"] / 6 for p in d["problems"]]))
    assert r["check"][0]["identical"] and r["check"][0]["paired"]["strict"]["all"]["max_abs_diff"] == 0
    # a second run reads the derived tags back and cuts nothing
    monkeypatch.setattr(cap_curve, "cut_tag", lambda *a, **k: pytest.fail("cut again"))
    again = run_cap_curve(char_evals, "--tags", "t", "--caps", "16", "32", "64", "--output-root", str(root),
                          "--samples")
    assert again["groups"]["t"]["caps"] == r["groups"]["t"]["caps"]
    # a derived tag cut from another source is refused
    meta = json.loads((char_evals / "t" / "counts.json").read_text())
    meta["note"] = "changed"
    (char_evals / "t" / "counts.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="was cut from another source"):
        run_cap_curve(char_evals, "--tags", "t", "--caps", "16", "--output-root", str(root))


def test_main_refuses_the_evals_directory(char_evals):
    with pytest.raises(SystemExit, match="--output-root is the evals directory"):
        cap_curve.main(["--evals", str(char_evals), "--tags", "t", "--output-root", str(char_evals)])


def test_pooled_groups_and_compare(tmp_path, monkeypatch):
    """Two seeds of one sampler pool at each cap; a model against itself differs by 0 at every k and cap."""
    split = tmp_path / "problems.jsonl"
    split.write_text("".join(json.dumps(p) + "\n" for p in PROBLEMS))
    evals = tmp_path / "evals"
    rng = np.random.default_rng(5)
    for tag, seed in (("a", 0), ("a-s1", 1), ("b", 0)):
        (evals / tag).mkdir(parents=True)
        rows = []
        with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
            for p in PROBLEMS:
                texts = [texts_for(p["index"])[i] for i in rng.integers(0, 6, 8)]
                row, record = sample_eval.score(p, [(t, len(t) if len(t) >= CAP else len(t) + 1, len(t) >= CAP)
                                                    for t in texts])
                rows.append(row)
                f.write(json.dumps(record) + "\n")
        meta = {"model": tag[0], "n": 8, "prompt": {"style": "reason"},
                "sampling": {"temperature": 0.6, "max_tokens": CAP, "seed": seed}, "problems": rows,
                "eval_split": {"path": str(split), "sha256": hashlib.sha256(split.read_bytes()).hexdigest()}}
        (evals / tag / "counts.json").write_text(json.dumps(meta))
    r = run_cap_curve(evals, "--pool", "a", "a-s1", "--tags", "b", "--caps", "20", "64",
                      "--compare", "a+1:a+1", "b:a+1", monkeypatch=monkeypatch)
    assert r["groups"]["a+1"]["n"] == {20: 16, 64: 16}
    each = {t: cap_curve.cut_tag(evals, t, [20], CharTokenizer(), "chars")[20] for t in ("a", "a-s1")}
    c = sum(np.array([p["c"] for p in each[t]["problems"]]) for t in each)
    assert r["groups"]["a+1"]["caps"][20]["all"]["strict"][4] == pytest.approx(passk.curve(c, 16, [4])[0])
    same = r["compare"][0]["caps"][20]["strict"]["all"]
    assert same["band_holds_zero"] and same["max_abs_diff"] == 0 and r["compare"][1]["caps"][64]["n"] == 8
    # what the band certifies is read at k <= n/2 (decision rule 3): 8 for the pool of n 16, 4 for b (n 8)
    assert r["compare"][0]["caps"][20]["claim_k_max"] == 8 and same["certified"]["k_max"] == 8
    assert same["certified"]["ahead"] == [] and same["certified"]["behind"] == []
    other = r["compare"][1]["caps"][64]
    assert other["claim_k_max"] == 4 and all(s["certified"]["k_max"] == 4
                                             for score in ("strict", "lenient") for s in other[score].values())


@needs_qwen
def test_qwen_cut_is_a_prefix_of_the_decoded_tokens():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN)
    text = "Let me try (44 - 30) * 2 + 9 = 37. Yes.\n<answer>(44 - 30) * 2 + 9</answer>"
    ids = tok(text, add_special_tokens=False)["input_ids"]
    ends = cap_curve.token_ends(tok, [text])[0]
    assert len(ends) == len(ids)
    for cap in (1, 5, len(ids) - 3, len(ids), len(ids) + 4):
        assert cap_curve.cut_text(text, ends, cap) == tok.decode(ids[:cap])


# ---- exchange_rate


def test_k_equivalent_known_answers():
    p, n = 0.1, 64
    b = 1 - (1 - p) ** np.arange(1, n + 1)
    for k in (1, 3, 16, 32):
        k_int, k_eq = exchange_rate.k_equivalent(b, b[2 * k - 1])     # one model sample = two base samples
        assert k_int == 2 * k and k_eq == pytest.approx(2 * k)
    mid = (b[4] + b[5]) / 2                                           # half way between pass@5 and pass@6
    assert exchange_rate.k_equivalent(b, mid)[0] == 6 and exchange_rate.k_equivalent(b, mid)[1] == pytest.approx(5.5)
    assert exchange_rate.k_equivalent(b, b[0] / 4)[1] == pytest.approx(0.25)  # joined to b(0) = 0
    assert exchange_rate.k_equivalent(b, 0.0)[1] == 0
    assert exchange_rate.k_equivalent(b, 0.9999) == (np.inf, np.inf)  # not reached within n
    rows = exchange_rate.k_equivalent(np.stack([b, b ** 2]), np.array([b[9], b[9]]))[1]
    assert rows[0] == pytest.approx(10) and rows[1] > 10


def exchange(tmp_path, *argv):
    out = tmp_path / "x.json"
    r = exchange_rate.main(["--evals", str(tmp_path), "--bootstrap", "300", "--out", str(out), *argv])
    assert json.loads(out.read_text())["score"] == r["score"]
    return r


def test_exchange_rate_of_a_model_with_itself(tmp_path):
    rng = np.random.default_rng(2)
    n_nums = [3] * 20 + [4] * 30
    counts = rng.integers(1, 64, 50)
    counts[[0, 20]] = 1  # one problem per stratum solved once in 64: the base curve rises at every k
    write_counts(tmp_path, "base", 64, n_nums, counts, tokens=[40.0] * 50)
    write_counts(tmp_path, "same", 64, n_nums, counts, tokens=[10.0] * 50, model="trained")
    r = exchange(tmp_path, "--base", "base", "--model", "same")
    for name, s in r["strata"].items():
        assert s["token_ratio"] == 4 and s["token_ratio_ci95"] == [4, 4]
        for k, row in s["at_k"].items():
            # the weighted "all" means of equal curves are equal (passk.wmean sums each column on its own)
            assert row["rate"] == pytest.approx(1) and row["k_eq_int"] == k and row["model"] == row["base"]
            assert row["token_rate"] == pytest.approx(4) and row["censored"] == 0
            assert row["rate_ci95"][0] <= 1 <= row["rate_ci95"][1]


def test_exchange_rate_resamples_the_token_ratio(tmp_path):
    """Every problem solved once in n: pass@k = k / n in every resample, so the token rate is the token ratio."""
    rng = np.random.default_rng(4)
    n_nums = [3] * 10 + [4] * 30
    tb, tm = rng.uniform(100, 900, 40), rng.uniform(100, 900, 40)
    write_counts(tmp_path, "base", 32, n_nums, [1] * 40, tokens=tb)
    write_counts(tmp_path, "model", 32, n_nums, [1] * 40, tokens=tm, model="trained")
    r = exchange(tmp_path, "--base", "base", "--model", "model", "--seed", "3")
    idx = passk.bootstrap_indices(40, 300, 3, groups=np.array(n_nums))
    for name, m in pooling.strata(np.array(n_nums)).items():
        sub = passk.subset(idx, m)
        w = passk.mask_weights(np.array(n_nums), m)  # "all": 245 : 255 (decision rule 1)
        ratio = passk.resample_means(tb[m], sub, w) / passk.resample_means(tm[m], sub, w)
        row = r["strata"][name]["at_k"][8]
        assert row["rate"] == pytest.approx(1) and row["rate_ci95"] == pytest.approx([1, 1])
        assert row["token_rate"] == pytest.approx(passk.wmean(tb[m], w) / passk.wmean(tm[m], w))
        assert row["token_rate_ci95"] == pytest.approx(list(np.quantile(ratio, [0.025, 0.975])))


def test_exchange_rate_censored_and_pooled(tmp_path):
    n_nums = [4] * 30
    write_counts(tmp_path, "base", 16, n_nums, [0] * 25 + [2] * 5, seed=0)
    write_counts(tmp_path, "base-s1", 16, n_nums, [0] * 25 + [1] * 5, seed=1)
    write_counts(tmp_path, "model", 16, n_nums, [8] * 30, model="trained")
    r = exchange(tmp_path, "--base", "base", "base-s1", "--model", "model")
    assert r["base"]["n"] == 32 and r["base"]["tags"] == ["base", "base-s1"]
    row = r["strata"]["4_numbers"]["at_k"][4]
    assert row["k_eq"] is None and row["rate"] is None and row["censored"] == 1 and row["rate_ci95"] == [None, None]
    base_curve = passk.curve(np.array([0] * 25 + [3] * 5), 32, range(1, 33))
    k1 = r["strata"]["4_numbers"]["at_k"][1]
    assert k1["model"] == 0.5 and k1["k_eq"] is None  # the base tops out at 5/30 solved
    assert base_curve[-1] == pytest.approx(5 / 30)


def test_exchange_rate_needs_the_same_problems(tmp_path):
    write_counts(tmp_path, "base", 8, [3, 4], [1, 2])
    write_counts(tmp_path, "model", 8, [3, 4, 4], [1, 2, 3], model="trained")
    with pytest.raises(SystemExit, match="not sampled on the same problems"):
        exchange(tmp_path, "--base", "base", "--model", "model")


# ---- compute_matched: neutral labels, pooled sides, the token ratio inside the bootstrap


def test_compute_matched_resamples_the_token_ratio(tmp_path, capsys):
    rng = np.random.default_rng(6)
    n_nums = np.array([3] * 20 + [4] * 40)
    ta, tb = rng.uniform(200, 600, 60), rng.uniform(10, 30, 60)
    ca = write_counts(tmp_path, "a", 32, n_nums, rng.integers(0, 33, 60), tokens=ta)
    cb = write_counts(tmp_path, "b", 64, n_nums, rng.integers(0, 20, 60), tokens=tb, model="b")
    out = tmp_path / "m.json"
    r = compute_matched.main(["--evals", str(tmp_path), "--a", "a", "--b", "b", "--bootstrap", "200", "--seed", "1",
                              "--out", str(out)])
    assert json.loads(out.read_text())["a"] == "a" and r["b"] == "b" and "A = a: n 32" in capsys.readouterr().out
    pa = passk.per_problem([p["c"] for p in ca["problems"]], 32, range(1, 33))
    pb = passk.per_problem([p["c"] for p in cb["problems"]], 64, range(1, 65))
    idx = passk.bootstrap_indices(60, 200, 1, groups=n_nums)
    m = n_nums == 4
    sub = passk.subset(idx, m)
    boot_a, boot_b = passk.resample_means(pa[m], sub), passk.resample_means(pb[m], sub)
    ratio = passk.resample_means(ta[m], sub) / passk.resample_means(tb[m], sub)
    s = r["strata"]["4_numbers"]
    assert s["a_tokens"] == pytest.approx(ta[m].mean()) and s["b_tokens"] == pytest.approx(tb[m].mean())
    for k, row in s["at_a_k"].items():
        kb = k * ratio
        b_r = np.array([compute_matched.interpolate(curve[None], min(max(x, 1.0), 64))[0]
                        for curve, x in zip(boot_b, kb)])
        lo, hi = np.quantile(boot_a[:, k - 1] - b_r, [0.025, 0.975])
        assert row["ci95"][1] == pytest.approx(hi)
        assert row["beyond_n"] == pytest.approx(np.mean(kb > 64))
        assert row["ci95"][0] == (None if row["beyond_n"] > 0.025 else pytest.approx(lo))
        assert row["b_k"] == pytest.approx(k * ta[m].mean() / tb[m].mean())


def test_compute_matched_old_flags_and_pooled_sides(tmp_path):
    n_nums = [3] * 10 + [4] * 10
    rng = np.random.default_rng(8)
    c1, c2 = rng.integers(0, 17, 20), rng.integers(0, 17, 20)
    write_counts(tmp_path, "r", 16, n_nums, rng.integers(0, 17, 20), tokens=[100.0] * 20)
    write_counts(tmp_path, "d", 16, n_nums, c1, seed=0, tokens=[10.0] * 20, model="d")
    write_counts(tmp_path, "d-s1", 16, n_nums, c2, seed=1, tokens=[10.0] * 20, model="d")
    old = compute_matched.main(["--evals", str(tmp_path), "--reason", "r", "--direct", "d", "--bootstrap", "50"])
    assert old["a"] == "r" and list(old["strata"]["all"]["at_a_k"]) == [1]          # 10 x 1 = 10 of 16 samples
    pooled = compute_matched.main(["--evals", str(tmp_path), "--a", "r", "--b", "d", "d-s1", "--bootstrap", "50"])
    assert pooled["b"] == "d+1" and list(pooled["strata"]["all"]["at_a_k"]) == [1, 2]  # 20 of 32
    row = pooled["strata"]["all"]["at_a_k"][2]
    w = passk.mask_weights(np.array(n_nums))  # "all": 245 : 255 (decision rule 1)
    assert row["b"] == pytest.approx(passk.wmean(passk.per_problem(c1 + c2, 32, [20]), w)[0])
    old = compute_matched.main(["--evals", str(tmp_path), "--a", "r", "--b", "d", "d-s1", "--bootstrap", "50",
                                "--all-weights", "problems"])
    assert old["strata"]["all"]["at_a_k"][2]["b"] == pytest.approx(passk.curve(c1 + c2, 32, [20])[0])
    assert row["ci95"][0] <= row["diff"] <= row["ci95"][1] and row["beyond_n"] == 0


def test_all_is_reweighted_in_the_budget_scripts(tmp_path):
    """Decision rule 1: cap_curve.py, exchange_rate.py and compute_matched.py give "all" the strata's 245 : 255 (review
    11/21, stats issue 4); --all-weights problems gives back the plain mean over the problems."""
    rng = np.random.default_rng(12)
    n_nums = np.array([3] * 12 + [4] * 30)
    tb, tm = rng.uniform(100, 900, 42), rng.uniform(100, 900, 42)
    base = write_counts(tmp_path, "base", 32, n_nums, rng.integers(0, 33, 42), tokens=tb)
    model = write_counts(tmp_path, "model", 32, n_nums, rng.integers(0, 33, 42), tokens=tm, model="trained")

    def mix(get):
        return 0.49 * get("3_numbers") + 0.51 * get("4_numbers")

    for meta, tag in ((base, "base"), (model, "model")):
        meta["tag"] = tag
    curve = cap_curve.curve(base)
    for k in (1, 8, 32):
        for score in ("strict", "lenient"):
            assert curve["all"][score][k] == pytest.approx(mix(lambda s: curve[s][score][k]))
    assert curve["all"]["mean_tokens"] == pytest.approx(mix(lambda s: curve[s]["mean_tokens"]))
    assert cap_curve.curve(base, None)["all"]["mean_tokens"] == pytest.approx(tb.mean())
    d = cap_curve.paired(model, base, 200, 0)
    for k in (1, 16):
        assert d["strict"]["all"]["at"][k]["mean"] == pytest.approx(mix(lambda s: d["strict"][s]["at"][k]["mean"]))
    x = exchange(tmp_path, "--base", "base", "--model", "model")
    assert x["all_weights"] == {"3_numbers": 0.49, "4_numbers": 0.51}
    st = x["strata"]
    assert st["all"]["base_tokens"] == pytest.approx(mix(lambda s: st[s]["base_tokens"]))
    for k in (1, 4):
        assert st["all"]["at_k"][k]["model"] == pytest.approx(mix(lambda s: st[s]["at_k"][k]["model"]))
    m = compute_matched.main(["--evals", str(tmp_path), "--a", "model", "--b", "base", "--bootstrap", "50"])
    assert m["strata"]["all"]["a_tokens"] == pytest.approx(mix(lambda s: m["strata"][s]["a_tokens"]))
    assert m["strata"]["all"]["a_pass_at_1"] == pytest.approx(mix(lambda s: m["strata"][s]["a_pass_at_1"]))
    plain = exchange(tmp_path, "--base", "base", "--model", "model", "--all-weights", "problems")
    assert plain["all_weights"] == "problems" and plain["strata"]["all"]["base_tokens"] == pytest.approx(tb.mean())
