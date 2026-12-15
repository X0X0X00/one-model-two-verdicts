"""scripts/pool_counts.py, the iid test behind it, and --max-k of guessing_floor.py, template_prior.py, passk_report.py."""
import gzip
import json
import math
from math import comb

import numpy as np
import pytest

from grpo_passk import floor, passk
from grpo_passk.countdown import OUTCOMES, split_sha256
from test_passk_stats import report, script, write_eval, write_floor  # noqa: F401

N_NUMS = [3] * 8 + [4] * 12
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "max_tokens": 64, "max_model_len": 320,
            "stop_token_ids": [1, 2], "backend": "vllm"}


def write_seed(evals, tag, seed, n, theta, rng, **overrides):
    """counts.json and samples.jsonl.gz of one eval seed, consistent with each other (as sample_eval.py writes)."""
    rows, records = [], []
    for i, (k, t) in enumerate(zip(N_NUMS, theta)):
        strict = rng.choice(["correct", "wrong_value", "malformed", "no_answer"], size=n, p=[t, (1 - t) / 2,
                                                                                            (1 - t) / 4, (1 - t) / 4])
        lenient = np.where(strict == "malformed", "correct", strict)   # the lenient verifier repairs the format
        lengths = rng.integers(5, 64, size=n)
        truncated = lengths > 60
        rows.append({"index": 100 + i, "n_nums": k, "c": int((strict == "correct").sum()),
                     "c_lenient": int((lenient == "correct").sum()),
                     "outcomes": {o: int((strict == o).sum()) for o in OUTCOMES},
                     "outcomes_lenient": {o: int((lenient == o).sum()) for o in OUTCOMES},
                     "mean_tokens": float(lengths.mean()), "truncated": int(truncated.sum())})
        records.append({"index": 100 + i, "completions": [f"{tag} {i} {j}" for j in range(n)],
                        "lengths": lengths.tolist(), "truncated": truncated.tolist(), "outcomes": strict.tolist(),
                        "outcomes_lenient": lenient.tolist()})
    meta = {"model": "/models/m", "checkpoint_step": 400, "tokenizer": "/models/tok", "n": n,
            "prompt": {"style": "direct", "template": "t", "enable_thinking": False},
            "sampling": SAMPLING | {"seed": seed}, "environment": {"vllm": "0.24.0"},
            "eval_split": {"path": "split.jsonl", "sha256": split_sha256()}, "subset": None, "problems": rows}
    for key, value in overrides.items():
        meta[key] = value(meta) if callable(value) else value
    (evals / tag).mkdir(parents=True, exist_ok=True)
    with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (evals / tag / "counts.json").write_text(json.dumps(meta))
    return meta, records


@pytest.fixture
def seeds(tmp_path):
    """Three eval seeds of one model, n 16 / 16 / 32."""
    rng = np.random.default_rng(5)
    theta = rng.beta(0.6, 2.0, size=len(N_NUMS))
    evals = tmp_path / "evals"
    out = {tag: write_seed(evals, tag, seed, n, theta, rng)
           for tag, seed, n in (("m", 0, 16), ("m-s1", 1, 16), ("m-s2", 2, 32))}
    return evals, out


def pool(evals, *extra, tags=("m", "m-s1", "m-s2"), out_tag="m-pool"):
    return script("pool_counts").main(["--evals", str(evals), "--output-root", str(evals.parent / "pooled"),
                                       "--tags", *tags, *(["--out-tag", out_tag] if out_tag else []), *extra])


def read_samples(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def test_pooled_counts_are_the_sums(seeds):
    evals, src = seeds
    pool(evals)
    out = evals.parent / "pooled" / "m-pool"
    meta = json.loads((out / "counts.json").read_text())
    metas = [src[t][0] for t in ("m", "m-s1", "m-s2")]
    assert meta["n"] == 64 and meta["sampling"]["seed"] == [0, 1, 2]
    assert {k: v for k, v in meta["sampling"].items() if k != "seed"} == SAMPLING
    assert meta["model"] == "/models/m" and meta["checkpoint_step"] == 400
    pf = meta["pooled_from"]
    assert pf["tags"] == ["m", "m-s1", "m-s2"] and pf["n"] == [16, 16, 32] and len(pf["counts_sha256"]) == 3
    for i, row in enumerate(meta["problems"]):
        parts = [m["problems"][i] for m in metas]
        for key in ("c", "c_lenient", "truncated"):
            assert row[key] == sum(p[key] for p in parts)
        for key in ("outcomes", "outcomes_lenient"):
            assert row[key] == {o: sum(p[key][o] for p in parts) for o in OUTCOMES}
        assert row["mean_tokens"] == pytest.approx(sum(p["mean_tokens"] * m["n"] for p, m in zip(parts, metas)) / 64)
    # the samples are the seeds' lists, concatenated in --tags order
    pooled = read_samples(out / "samples.jsonl.gz")
    records = [src[t][1] for t in ("m", "m-s1", "m-s2")]
    assert [r["index"] for r in pooled] == [p["index"] for p in meta["problems"]]
    for i, r in enumerate(pooled):
        for key in ("completions", "lengths", "truncated", "outcomes", "outcomes_lenient"):
            assert r[key] == sum((rec[i][key] for rec in records), [])
        assert r["outcomes"].count("correct") == meta["problems"][i]["c"] and len(r["completions"]) == 64
    # passk_report reads the pooled tag like any other: pass@1 is the pooled rate, pass@64 the union
    r = script("passk_report").main(["--evals", str(evals.parent / "pooled"), "--base", "m-pool", "--bootstrap", "50",
                                     "--floor", str(evals / "none.json"), "--template-prior", str(evals / "none.json")])
    c = np.array([p["c"] for p in meta["problems"]])
    four = np.array(N_NUMS) == 4
    assert r["models"]["m-pool"]["pass_at_k"]["4_numbers"][1] == pytest.approx(c[four].mean() / 64)
    assert r["models"]["m-pool"]["pass_at_k"]["4_numbers"][64] == pytest.approx((c[four] > 0).mean())
    assert r["models"]["m-pool"]["headline"]["4_numbers"]["k"] == 32


def test_pool_refuses_what_is_not_one_model(seeds):
    evals, _ = seeds
    rng = np.random.default_rng(0)
    theta = np.full(len(N_NUMS), 0.3)
    cases = {
        "temp": ({"sampling": lambda m: m["sampling"] | {"temperature": 1.0}}, "sampling settings"),
        "cap": ({"sampling": lambda m: m["sampling"] | {"max_tokens": 1024}}, "sampling settings"),
        "model": ({"model": "/models/other"}, "model"),
        "prompt": ({"prompt": {"style": "reason", "template": "r", "enable_thinking": False}}, "prompt"),
        "split": ({"eval_split": {"path": "x", "sha256": "0" * 64}}, "another problem file"),
        "fewer": ({"problems": lambda m: m["problems"][:-1]}, "same problems"),
        "seed0": ({"sampling": lambda m: m["sampling"] | {"seed": 0}}, "repeated eval seed"),
        "pooled": ({"pooled_from": {"tags": ["a", "b"]}}, "itself a pooled tag"),
    }
    for tag, (overrides, message) in cases.items():
        write_seed(evals, tag, 9, 16, theta, rng, **overrides)
        with pytest.raises(SystemExit, match=message):
            pool(evals, tags=("m", "m-s1", tag), out_tag=f"bad-{tag}")
        assert not (evals.parent / "pooled" / f"bad-{tag}" / "counts.json").exists()
    with pytest.raises(SystemExit, match="no .*counts.json"):
        pool(evals, tags=("m", "m-s1", "m-s9"))
    with pytest.raises(SystemExit, match="listed twice"):
        pool(evals, tags=("m", "m-s1", "m"))
    with pytest.raises(SystemExit, match="one of the sources"):
        pool(evals, tags=("m", "m-s1"), out_tag="m-s1")
    pool(evals, tags=("m", "m-s1"))
    with pytest.raises(SystemExit, match="already has counts.json"):
        pool(evals, tags=("m", "m-s1"))
    # a samples file that does not match its counts.json stops the pooling before counts.json is written
    path = evals / "m-s2" / "samples.jsonl.gz"
    records = read_samples(path)
    records[3]["outcomes"][0] = "correct" if records[3]["outcomes"][0] != "correct" else "malformed"
    with gzip.open(path, "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(SystemExit, match="correct outcomes in samples.jsonl.gz"):
        pool(evals, out_tag="m-broken")
    assert not (evals.parent / "pooled" / "m-broken" / "counts.json").exists()
    pool(evals, "--no-samples", out_tag="m-counts")   # counts only: the samples are not read
    meta = json.loads((evals.parent / "pooled" / "m-counts" / "counts.json").read_text())
    assert meta["n"] == 64 and "not written" in meta["pooled_from"]["samples"]
    assert not (evals.parent / "pooled" / "m-counts" / "samples.jsonl.gz").exists()


def test_pool_index_filter_and_check_only(seeds, tmp_path):
    evals, src = seeds
    keep = [101, 107, 115, 119]
    (tmp_path / "idx.json").write_text(json.dumps(keep))
    meta = pool(evals, "--check-only", "--indices-file", str(tmp_path / "idx.json"), out_tag=None)
    assert [p["index"] for p in meta["problems"]] == keep and not (evals.parent / "pooled").exists()
    pool(evals, "--indices-file", str(tmp_path / "idx.json"), out_tag="m-sub")
    out = evals.parent / "pooled" / "m-sub"
    meta = json.loads((out / "counts.json").read_text())
    assert [p["index"] for p in meta["problems"]] == keep and meta["subset"]["indices"] == keep
    assert meta["pooled_from"]["indices_file"] == str((tmp_path / "idx.json").resolve())
    by_index = {r["index"]: i for i, r in enumerate(src["m"][1])}
    pooled = read_samples(out / "samples.jsonl.gz")
    assert [r["index"] for r in pooled] == keep
    assert pooled[1]["completions"] == sum((src[t][1][by_index[107]]["completions"] for t in ("m", "m-s1", "m-s2")), [])
    # a pooled subset joins a tag sampled on that subset only: both are cut to the same problems
    (tmp_path / "missing.json").write_text(json.dumps(keep + [999]))
    with pytest.raises(SystemExit, match="no problem with index"):
        pool(evals, "--indices-file", str(tmp_path / "missing.json"), out_tag="m-sub2")


def test_chi2_sf_against_closed_forms():
    for x in (0.1, 1.0, 3.0, 10.0, 40.0):
        assert passk.chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-10)
        assert passk.chi2_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-9)
        assert passk.chi2_sf(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2), rel=1e-10)
    assert passk.chi2_sf(0.0, 3) == 1.0
    for df in (500, 5000):   # large df: the sum is close to normal, mean df and variance 2 df
        for z in (-2.0, 0.0, 1.0, 3.0):
            x = df + z * math.sqrt(2 * df)
            assert passk.chi2_sf(x, df) == pytest.approx(0.5 * math.erfc(z / math.sqrt(2)), abs=0.02)


def test_dispersion_iid_and_overdispersed():
    rng = np.random.default_rng(11)
    theta = rng.beta(0.5, 2.0, size=3000)
    n = np.array([256] * 6 + [512])
    iid = rng.binomial(n[:, None], theta)
    d = passk.binomial_dispersion(iid, n)
    assert d["seeds"] == 7 and d["df"] == 6 * d["problems"]
    assert abs(d["ratio"] - 1) < 0.05 and d["p_value"] > 1e-3, d
    # with equal n the statistic is seedvar.py's: sum_s (c_s - cbar)^2 / (cbar (1 - cbar / n))
    c = iid[:6]
    cbar = c.mean(axis=0)
    live = (cbar > 0) & (cbar < 256)
    ref = ((c[:, live] - cbar[live]) ** 2).sum(axis=0) / (cbar[live] * (1 - cbar[live] / 256))
    assert passk.binomial_dispersion(c, 256)["statistic"] == pytest.approx(ref.sum())
    # seeds that differ beyond binomial noise (each seed its own rate) are caught
    shifted = rng.binomial(n[:, None], np.clip(theta * rng.uniform(0.5, 1.5, size=(7, 1)), 0, 1))
    d = passk.binomial_dispersion(shifted, n)
    assert d["ratio"] > 1.5 and d["p_value"] < 1e-6
    assert passk.binomial_dispersion(iid[:1], n[:1])["ratio"] is None    # one seed: nothing to test


def test_pooled_dispersion_is_recorded(seeds):
    evals, src = seeds
    meta = pool(evals, "--check-only", out_tag=None)
    d = meta["pooled_from"]["dispersion"]
    assert set(d) == {"strict", "lenient"} and set(d["strict"]) == {"all", "3_numbers", "4_numbers"}
    counts = np.array([[p["c"] for p in src[t][0]["problems"]] for t in ("m", "m-s1", "m-s2")])
    assert d["strict"]["all"] == passk.binomial_dispersion(counts, [16, 16, 32])


def test_guessing_floor_max_k(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    module = script("guessing_floor")
    problems = [{"index": 1, "nums": [1, 2, 3], "target": 6}, {"index": 2, "nums": [2, 5, 9, 4], "target": 30}]
    monkeypatch.setattr(module, "load_eval", lambda: problems)
    module.main([])
    old = json.loads((tmp_path / "analysis" / "guessing_floor.json").read_text())
    assert old["ks"] == passk.default_ks(256)
    module.main(["--max-k", "1024"])   # its own file: the default one stays as it was
    new = json.loads((tmp_path / "analysis" / "guessing_floor_k1024.json").read_text())
    assert new["ks"] == passk.default_ks(1024) and new["problems"] == old["problems"]
    assert json.loads((tmp_path / "analysis" / "guessing_floor.json").read_text()) == old
    hits, total = new["problems"][1]["hits"], new["problems"][1]["total"]
    assert new["summary"]["4_numbers"]["pass_at_k"]["1024"] == pytest.approx(1 - (1 - hits / total) ** 1024)
    assert new["summary"]["4_numbers"]["pass_at_k"]["1024"] == floor.pass_at_k(hits, total, 1024)
    assert {k: v for k, v in new["summary"]["all"]["pass_at_k"].items() if int(k) <= 256} == \
        old["summary"]["all"]["pass_at_k"]


def test_template_prior_max_k(tmp_path, monkeypatch):
    module = script("template_prior")
    train = [{"nums": [1, 2, 3], "target": 4}, {"nums": [2, 5, 9], "target": 6}, {"nums": [1, 4, 6], "target": 9},
             {"nums": [3, 4, 8], "target": 96}, {"nums": [2, 3, 7], "target": 1}]
    problems = [{"index": 7, "nums": [3, 4, 8], "target": 7}, {"index": 8, "nums": [2, 6, 9], "target": 21}]
    short = module.stratum(3, train, problems, "rank", np.random.default_rng(0), 10)
    long = module.stratum(3, train, problems, "rank", np.random.default_rng(0), 10, 512)
    assert short[1].shape == (2, 256) and long[1].shape == (2, 512) and long[2].shape == (2, 512)
    assert (long[0] == short[0]).all() and (long[1][:, :256] == short[1]).all() and (long[2][:, :256] == short[2]).all()
    assert long[3]["greedy"] == short[3]["greedy"]           # the longer list starts with the shorter one
    # main(): another --max-k goes to its own file name
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    monkeypatch.setattr(module, "distinct_train", lambda data: {3: train, 4: []})
    monkeypatch.setattr(module, "load_eval", lambda: problems)
    monkeypatch.setattr(module, "NAMES", {3: "3_numbers"})
    module.main(["--max-k", "512", "--train-per-width", "10"])
    out = json.loads((tmp_path / "analysis" / "template_prior_k512.json").read_text())
    assert out["ks"] == passk.default_ks(512) and len(out["strata"]["3_numbers"]["prior_sampler_curve"]) == 512
    assert not (tmp_path / "analysis" / "template_prior.json").exists()


def test_report_max_k_for_pooled_n(tmp_path, capsys):
    """Tags with n 512: the floor and the prior sampler go to --max-k, the greedy list as far as its file."""
    rng = np.random.default_rng(2)
    n_nums = np.array([3] * 30 + [4] * 60)
    theta = rng.beta(0.4, 3.0, size=len(n_nums))
    ev = tmp_path / "evals"
    for tag in ("b", "m"):
        write_eval(ev, tag, rng.binomial(512, theta), 512, n_nums)
    write_floor(tmp_path / "floor.json", n_nums)
    prior = [{"index": 1000 + i, "n_nums": int(k), "rate": 0.002 if k == 4 else 0.02, "greedy_k": 3 if i % 2 else None}
             for i, k in enumerate(n_nums)]
    (tmp_path / "prior.json").write_text(json.dumps({"ks": passk.default_ks(256), "problems": prior}))
    args = ["--base", "b", "--models", "m", "--template-prior", str(tmp_path / "prior.json"), "--valid-k", "0"]
    r = report(tmp_path, *args, "--max-k", "1024")
    assert "greedy template list up to k = 256 only" in capsys.readouterr().out
    fl, tp = r["guessing_floor"]["4_numbers"]["pass_at_k"], r["template_prior"]["4_numbers"]
    assert max(map(int, fl)) == 1024 and max(map(int, tp["prior_sampler"])) == 1024
    assert max(map(int, tp["greedy_list"])) == 256
    assert fl["1024"] == pytest.approx(floor.pass_at_k(8, 7680, 1024))
    assert tp["prior_sampler"]["512"] == pytest.approx(1 - 0.998 ** 512)
    vn = r["models"]["m"]["vs_nulls"]
    assert vn["floor"]["k_max"] == 512 and vn["greedy_list"]["k_max"] == 256
    assert vn["floor"]["claim_k_max"] == 256 and vn["greedy_list"]["claim_k_max"] == 256
    assert len(vn["prior_sampler"]["strata"]["all"]["d_k"]["mean"]) == 512
    # the default stays at 256, as before
    r = report(tmp_path, *args)
    assert max(map(int, r["guessing_floor"]["all"]["pass_at_k"])) == 256 and r["max_k"] == 256


def test_split_half_noise_is_exact():
    rng = np.random.default_rng(4)
    n = 16
    counts = np.array([0, 1, 2, 3, 8, 15, 16])
    exact = passk.split_half_noise(counts, n)
    assert exact[0] == 0 and exact[-1] == 0 and exact[1] == pytest.approx(0.5)  # one hit: always in one half
    # c = 2: P(both in the same half) = 2 C(14, 6) / C(16, 8) -> one half has none, the other some, half the time each
    assert exact[2] == pytest.approx(comb(14, 6) / comb(16, 8))
    hits = np.zeros(len(counts))
    reps = 20000
    for c_i, c in enumerate(counts):
        samples = np.zeros((reps, n), bool)
        samples[:, :c] = True
        perm = rng.permuted(samples, axis=1)
        a, b = perm[:, : n // 2].any(axis=1), perm[:, n // 2:].any(axis=1)
        hits[c_i] = (~a & b).mean()
    assert hits == pytest.approx(exact, abs=0.015)
    pmf = passk.poisson_binomial([0.2, 0.5, 0.9])
    brute = np.zeros(4)
    for bits in np.ndindex(2, 2, 2):
        brute[sum(bits)] += np.prod([p if b else 1 - p for p, b in zip([0.2, 0.5, 0.9], bits)])
    assert pmf == pytest.approx(brute) and passk.pmf_interval(pmf, 0.5) == [1, 2]
    with pytest.raises(ValueError):
        passk.split_half_noise(counts, n, half=9)


def test_pool_warns_when_the_seeds_are_not_iid(tmp_path, capsys):
    """Seeds of one tag that differ beyond binomial noise still pool, with a WARNING naming the score and stratum
    (review 11/21, stats issue 5); iid seeds give none."""
    rng = np.random.default_rng(9)
    theta = rng.beta(0.6, 2.0, size=len(N_NUMS))
    evals = tmp_path / "evals"
    write_seed(evals, "a", 0, 64, theta, rng)
    write_seed(evals, "a-s1", 1, 64, theta, rng)
    pool(evals, "--check-only", tags=("a", "a-s1"), out_tag=None)
    assert "WARNING" not in capsys.readouterr().out
    write_seed(evals, "b", 0, 64, theta, rng)
    write_seed(evals, "b-s1", 1, 64, np.clip(theta * 2.5, 0, 0.95), rng)   # another rate in the second seed
    meta = pool(evals, "--check-only", tags=("b", "b-s1"), out_tag=None)
    out = capsys.readouterr()
    assert "WARNING: the seeds are not iid binomial draws" in out.out and "strict all" in out.out
    assert "WARNING" in out.err
    assert meta["pooled_from"]["dispersion"]["strict"]["all"]["p_value"] < 0.05
