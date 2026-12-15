"""scripts/target_swap.py on synthetic samplers that ignore the target, follow it, or do both half the time."""
import gzip
import hashlib
import json
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest

from grpo_passk import floor
from grpo_passk.attempts import canonical
from grpo_passk.countdown import load_eval, parse_expression, split_sha256, verify
from test_passk_stats import script

target_swap = script("target_swap")
SHARED = [0.35, 0.25, 0.15, 0.1, 0.1, 0.05]  # the target-blind part: six answers that solve neither target


@lru_cache(maxsize=None)
def _keyed(nums):
    out = {}
    for text, value in floor.expressions(list(nums)):
        out.setdefault(canonical(parse_expression(text)), (text, value))
    return out


def keyed(nums):
    """{canonical key: (one expression text, its value)} of every expression over nums."""
    return _keyed(tuple(nums))


def pick_twins(count3=25, count4=25):
    eval_problems = {p["index"]: p for p in load_eval()}
    twins = load_eval(target_swap.SWAP_SPLIT)
    out = []
    for width, count in ((3, count3), (4, count4)):
        for t in twins:
            if len(t["nums"]) == width and len([x for x in out if len(x["nums"]) == width]) < count:
                exprs = keyed(t["nums"])
                if any(v == eval_problems[t["index"]]["target"] for _, v in exprs.values()):
                    out.append(t)
    return out


class Sampler:
    """With probability follow, an answer that solves the asked target (one of up to three, weights 3:2:1); else one
    of six answers that solve neither the target nor the twin's (weights SHARED). Both draws are fixed per problem."""

    def __init__(self, twins, follow, seed=0):
        self.follow, self.rng = follow, np.random.default_rng(seed)
        self.dist = {}
        for t in twins:
            exprs = keyed(t["nums"])
            rng = np.random.default_rng(t["index"])
            targets = (t["orig_target"], t["target"])
            others = sorted(k for k, (_, v) in exprs.items() if v not in targets)
            shared = [others[j] for j in rng.choice(len(others), size=len(SHARED), replace=False)]
            own = {}
            for target in targets:
                solving = sorted(k for k, (_, v) in exprs.items() if v == target)[:3]
                w = np.array([3, 2, 1][:len(solving)], float)
                own[target] = (solving, w / w.sum())
            self.dist[t["index"]] = (exprs, shared, own)

    def probs(self, index, target):
        """{key: probability} of one answer to the problem asked with this target."""
        _, shared, own = self.dist[index]
        p = Counter({k: (1 - self.follow) * w for k, w in zip(shared, SHARED)})
        for k, w in zip(*own[target]):
            p[k] += self.follow * w
        return p

    def draw(self, index, target):
        exprs, shared, own = self.dist[index]
        if self.rng.random() < self.follow:
            keys, w = own[target]
        else:
            keys, w = shared, SHARED
        return exprs[keys[self.rng.choice(len(keys), p=w)]]


def completion(sampler, index, target, style):
    text, value = sampler.draw(index, target)
    if style == "direct":
        return f"<answer>{text}</answer>"
    final, _ = sampler.draw(index, target)
    shown = int(value) if value is not None and value.denominator == 1 else f"{float(value or 0):.2f}"
    return f"Let me try {text}, which is {shown}.\nCheck: {text} = {shown}\nSo\n<answer>{final}</answer>"


def write_tag(evals, tag, problems, sampler, n, style, split_sha):
    """counts.json and samples.jsonl.gz for problems [(index, nums, target)]."""
    (evals / tag).mkdir(parents=True, exist_ok=True)
    meta = {"n": n, "prompt": {"style": style}, "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 64},
            "eval_split": {"sha256": split_sha}, "problems": []}
    with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
        for index, nums, target in problems:
            texts = [completion(sampler, index, target, style) for _ in range(n)]
            outcomes = [verify(t, nums, target) for t in texts]
            f.write(json.dumps({"index": index, "completions": texts, "outcomes": outcomes,
                                "outcomes_lenient": outcomes}) + "\n")
            meta["problems"].append({"index": index, "n_nums": len(nums), "c": outcomes.count("correct")})
    (evals / tag / "counts.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def swap(tmp_path_factory):
    """A twin file of 50 real twins, five of them left out of the headline, and its meta file."""
    root = tmp_path_factory.mktemp("swap")
    twins = pick_twins()
    path = root / "swap.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in twins))
    left_out = [twins[i]["index"] for i in (0, 7, 30, 31, 44)]
    meta = {"swap_split": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, "no_twin": [],
            "headline": {"rule": "0.5 <= hits / orig_hits <= 2", "left_out": left_out}}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    return root, twins, left_out, meta["swap_split"]["sha256"]


def build(root, twins, sha, style, n_orig, n_twin, follows, label):
    ev = root / f"evals-{label}"
    samplers = {}
    for name, follow in follows.items():
        samplers[name] = s = Sampler(twins, follow, seed=len(name))
        write_tag(ev, name, [(t["index"], t["nums"], t["orig_target"]) for t in twins], s, n_orig, style,
                  split_sha256())
        write_tag(ev, f"{name}-swap", [(t["index"], t["nums"], t["target"]) for t in twins], s, n_twin, style, sha)
    return ev, samplers


def run(root, ev, base, models, *extra):
    out = root / "ts.json"
    target_swap.main(["--evals", str(ev), "--swap-file", str(root / "swap.jsonl"), "--base", base,
                      "--models", *models, "--bootstrap", "300", "--out", str(out), *extra])
    return json.loads(out.read_text())


def expected_s(sampler, twins, keep):
    cross = within = 0.0
    for t in twins:
        if t["index"] not in keep:
            continue
        p, q = sampler.probs(t["index"], t["orig_target"]), sampler.probs(t["index"], t["target"])
        cross += sum(v * q[k] for k, v in p.items())
        within += (sum(v * v for v in p.values()) + sum(v * v for v in q.values())) / 2
    return 1 - cross / within


def test_collisions_are_unbiased_pair_counts():
    p, q = Counter({"a": 2, "b": 1}), Counter({"a": 1, "c": 1})
    cross, within = target_swap.collisions(p, q)
    assert cross == pytest.approx(2 / 6) and within == pytest.approx((2 / 6 + 0) / 2)
    assert target_swap.collisions(Counter({"a": 1}), q) is None
    assert target_swap.first_eq_line("no\n  x  =  3 \ny = 4") == "x = 3" and target_swap.first_eq_line("none") is None


def test_direct_blind_zero_following_one(swap):
    root, twins, left_out, sha = swap
    ev, samplers = build(root, twins, sha, "direct", 160, 160, {"blind": 0.0, "follow": 1.0, "half": 0.5}, "d1")
    r = run(root, ev, "blind:blind-swap", ["follow:follow-swap", "half:half-swap"])
    assert r["extractors"] == ["final"]
    assert r["strata"] == {"all": 45, "3_numbers": 23, "4_numbers": 22, "all_twins": 50}
    assert r["left_out"] == sorted(left_out)
    blind = r["models"]["blind:blind-swap"]["strata"]
    follow = r["models"]["follow:follow-swap"]["strata"]
    half = r["models"]["half:half-swap"]["strata"]
    for name in ("all", "3_numbers", "4_numbers", "all_twins"):
        s = blind[name]["extractors"]["final"]["S"]
        assert s["ci95"][0] <= 0 <= s["ci95"][1] and abs(s["value"]) < 0.05
        f = follow[name]["extractors"]["final"]
        assert f["S"]["value"] == 1 and f["S"]["ci95"] == [1, 1] and f["cross"] == 0 and f["same_modal"] == 0
        assert f["S_minus_base"]["value"] == pytest.approx(1 - s["value"])
        assert f["S_minus_base"]["ci95"][0] > 0.9
    keep = {t["index"] for t in twins if t["index"] not in left_out}
    want = expected_s(samplers["half"], twins, keep)
    assert 0.2 < want < 0.9  # neither end, so the estimate is tested in between
    assert half["all"]["extractors"]["final"]["S"]["value"] == pytest.approx(want, abs=0.04)
    # the blind sampler gives the same modal answer on most twins; pass@1 is target-specific
    assert blind["all"]["extractors"]["final"]["same_modal"] > 0.6
    assert blind["all"]["pass_at_1"]["orig"] == 0 and follow["all"]["pass_at_1"]["orig"] == pytest.approx(1)
    assert follow["all"]["pass_at_1"]["twin_minus_orig"]["value"] == 0


def test_pass_at_1_difference_and_pooled_originals(swap):
    root, twins, left_out, sha = swap
    ev, samplers = build(root, twins, sha, "direct", 64, 32, {"blind": 0.0, "half": 0.5}, "d2")
    write_tag(ev, "half-s1", [(t["index"], t["nums"], t["orig_target"]) for t in twins], samplers["half"], 64,
              "direct", split_sha256())
    r = run(root, ev, "blind:blind-swap", ["half,half-s1:half-swap"])
    m = r["models"]["half,half-s1:half-swap"]
    assert m["n"] == {"orig": 128, "twin": 32} and m["orig"] == ["half", "half-s1"]
    counts = {tag: {p["index"]: p["c"] for p in json.loads((ev / tag / "counts.json").read_text())["problems"]}
              for tag in ("half", "half-s1", "half-swap")}
    def mix(values):  # decision rule 1: the 3- and 4-number twins of the headline set at 245 : 255
        by = {k: [v for t, v in zip(twins, values) if t["index"] not in left_out and len(t["nums"]) == k]
              for k in (3, 4)}
        return 0.49 * np.mean(by[3]) + 0.51 * np.mean(by[4])

    orig = mix([(counts["half"][t["index"]] + counts["half-s1"][t["index"]]) / 128 for t in twins])
    twin = mix([counts["half-swap"][t["index"]] / 32 for t in twins])
    p = m["strata"]["all"]["pass_at_1"]
    assert p["orig"] == pytest.approx(orig) and p["twin"] == pytest.approx(twin)
    assert p["twin_minus_orig"]["value"] == pytest.approx(twin - orig)
    assert p["twin_minus_orig"]["ci95"][0] <= twin - orig <= p["twin_minus_orig"]["ci95"][1]


def test_reason_extractors(swap):
    root, twins, left_out, sha = swap
    ev, samplers = build(root, twins, sha, "reason", 48, 48, {"blind": 0.0, "follow": 1.0}, "r1")
    r = run(root, ev, "blind:blind-swap", ["follow:follow-swap"])
    assert r["extractors"] == ["final", "v1", "v2", "eq_line"]
    for e in ("final", "v1", "v2", "eq_line"):
        b = r["models"]["blind:blind-swap"]["strata"]["all"]["extractors"][e]
        f = r["models"]["follow:follow-swap"]["strata"]["all"]["extractors"][e]
        assert b["S"]["ci95"][0] <= 0 <= b["S"]["ci95"][1] and abs(b["S"]["value"]) < 0.08
        assert f["S"]["value"] == 1 and f["answered"] == {"orig": 1.0, "twin": 1.0}
    held = r["models"]["follow:follow-swap"]["strata"]["all"]["extractors"]["eq_line"]["holds_target"]
    assert held == {"orig": 1.0, "twin": 1.0}
    assert "holds_target" not in r["models"]["follow:follow-swap"]["strata"]["all"]["extractors"]["v1"]
    assert "holds_target" not in r["models"]["follow:follow-swap"]["strata"]["all"]["extractors"]["v2"]


def test_v2_folds_a_chain_into_the_first_candidate():
    # v1 does not see a chain of partial steps, so its first candidate is the final answer; v2 folds the chain first
    text = "First 34 - 31 = 3, then 3 * 16 = 48.\n<answer>34 + 31 - 16</answer>"
    got = target_swap.answers(text, "wrong_value", [34, 31, 16], 48, ("final", "v1", "v2"))
    assert got["v1"] == got["final"] == canonical(parse_expression("34 + 31 - 16"))
    assert got["v2"] == canonical(parse_expression("(34 - 31) * 16"))


def test_refuses_a_twin_tag_from_another_file(swap):
    root, twins, _, sha = swap
    ev, _ = build(root, twins, sha, "direct", 8, 8, {"blind": 0.0}, "d3")
    meta = json.loads((ev / "blind-swap" / "counts.json").read_text())
    meta["eval_split"]["sha256"] = split_sha256()
    (ev / "blind-swap" / "counts.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="was not sampled on"):
        run(root, ev, "blind:blind-swap", [])
    with pytest.raises(SystemExit, match="ORIGINAL"):
        run(root, ev, "blind", [])


def test_all_is_share_weighted_and_four_numbers_lead(swap):
    """Decision rule 1: "all" (the headline twins) gives the 3- and 4-number twins 245 : 255 in every mean; 4_numbers
    comes first; --all-weights problems gives back the plain mean over the twins (review 11/21, plan issue 7)."""
    root, twins, left_out, sha = swap
    ev, _ = build(root, twins, sha, "direct", 64, 32, {"blind": 0.0, "half": 0.5}, "d3")
    r = run(root, ev, "blind:blind-swap", ["half:half-swap"])
    assert list(r["strata"])[0] == "4_numbers" and r["all_weights"] == {"3_numbers": 0.49, "4_numbers": 0.51}
    st = r["models"]["half:half-swap"]["strata"]
    for side in ("orig", "twin"):
        assert st["all"]["pass_at_1"][side] == pytest.approx(0.49 * st["3_numbers"]["pass_at_1"][side]
                                                             + 0.51 * st["4_numbers"]["pass_at_1"][side])
    f = {k: st[k]["extractors"]["final"] for k in ("all", "3_numbers", "4_numbers")}
    assert f["all"]["cross"] == pytest.approx(0.49 * f["3_numbers"]["cross"] + 0.51 * f["4_numbers"]["cross"])
    assert f["all"]["within"] == pytest.approx(0.49 * f["3_numbers"]["within"] + 0.51 * f["4_numbers"]["within"])
    assert f["all"]["S"]["value"] == pytest.approx(1 - f["all"]["cross"] / f["all"]["within"])
    plain = run(root, ev, "blind:blind-swap", ["half:half-swap"], "--all-weights", "problems")
    p = plain["models"]["half:half-swap"]["strata"]
    n3, n4 = plain["strata"]["3_numbers"], plain["strata"]["4_numbers"]
    assert p["all"]["pass_at_1"]["orig"] == pytest.approx((n3 * p["3_numbers"]["pass_at_1"]["orig"]
                                                           + n4 * p["4_numbers"]["pass_at_1"]["orig"]) / (n3 + n4))
