"""scripts/direct_shapes.py on synthetic direct-mode samplers: one blind to the target, one that reads it."""
import gzip
import json

import numpy as np
import pytest

from grpo_passk.countdown import CORRECT, DIV_BY_ZERO, OUTCOMES, WRONG_VALUE, split_sha256, verify
from test_passk_stats import script

VALID = (DIV_BY_ZERO, WRONG_VALUE, CORRECT)
# answer shapes over the numbers sorted ascending (a < b < c < d): rank templates
SHAPES = {3: ["{c} - {b} + {a}", "{c} + {b} - {a}", "{a} + {b} + {c}", "{c} - {a} - {b}", "{a} * {b} - {c}"],
          4: ["{d} - {c} + {b} - {a}", "{d} + {c} - {a} - {b}", "{a} + {b} + {c} + {d}", "{d} * {a} - {b} - {c}"]}
BLIND = {3: [0.4, 0.25, 0.15, 0.1, 0.1], 4: [0.4, 0.3, 0.2, 0.1]}  # the blind sampler's shape distribution


def fill(shape, nums):
    return shape.format(**dict(zip("abcd", sorted(nums))))


def make_problems(rng, count3=60, count4=60):
    """Problems whose target is the value of one shape (drawn independently of any sampler)."""
    problems = []
    for i in range(count3 + count4):
        width = 3 if i < count3 else 4
        nums = [int(x) for x in rng.choice(np.arange(2, 40), size=width, replace=False)]
        target = eval(fill(SHAPES[width][int(rng.integers(len(SHAPES[width])))], nums))  # noqa: S307 (own text)
        problems.append({"index": 5000 + i, "nums": nums, "target": int(target)})
    return problems


def write_tag(evals, tag, problems, completions_of):
    """counts.json and samples.jsonl.gz as sample_eval.py writes them, scored with the verifier."""
    rows, counts = [], []
    for p in problems:
        texts = completions_of(p)
        outcomes = [verify(t, p["nums"], p["target"]) for t in texts]
        rows.append({"index": p["index"], "completions": texts, "lengths": [10] * len(texts),
                     "truncated": [False] * len(texts), "outcomes": outcomes, "outcomes_lenient": outcomes})
        mix = dict.fromkeys(OUTCOMES, 0) | {o: outcomes.count(o) for o in set(outcomes)}
        counts.append({"index": p["index"], "n_nums": len(p["nums"]), "c": mix[CORRECT], "c_lenient": mix[CORRECT],
                       "outcomes": mix, "outcomes_lenient": mix, "mean_tokens": 10.0, "truncated": 0})
    n = len(rows[0]["completions"])
    meta = {"n": n, "prompt": {"style": "direct"}, "sampling": {"temperature": 0.6, "seed": len(tag)},
            "eval_split": {"sha256": split_sha256()}, "problems": counts}
    (evals / tag).mkdir(parents=True, exist_ok=True)
    (evals / tag / "counts.json").write_text(json.dumps(meta))
    with gzip.open(evals / tag / "samples.jsonl.gz", "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def sampler(rng, n, read=0.0, invalid=0.1, constant=None):
    """Answers: with probability read the problem's own solving shape (reads the target), else a shape drawn from
    BLIND (or always shape `constant`); a share `invalid` of the samples has no answer."""
    def completions(p):
        width, out = len(p["nums"]), []
        solving = [s for s in SHAPES[width] if eval(fill(s, p["nums"])) == p["target"]]  # noqa: S307
        for _ in range(n):
            if rng.random() < invalid:
                out.append("I am not sure.")
                continue
            if constant is not None:
                shape = SHAPES[width][constant]
            elif solving and rng.random() < read:
                shape = solving[0]
            else:
                shape = SHAPES[width][rng.choice(len(SHAPES[width]), p=BLIND[width])]
            out.append(f"<answer>{fill(shape, p['nums'])}</answer>")
        return out
    return completions


@pytest.fixture
def setup(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    problems = make_problems(rng)
    ev = tmp_path / "evals"
    write_tag(ev, "blind", problems, sampler(rng, 128))
    write_tag(ev, "blind-s1", problems, sampler(rng, 128))
    write_tag(ev, "reader", problems, sampler(rng, 128, read=0.5))
    write_tag(ev, "constant", problems, sampler(rng, 64, constant=0, invalid=0.0))
    # a tiny floor and prior, so that the own-shape null decides
    (tmp_path / "floor.json").write_text(json.dumps({"ks": [1], "summary": {}, "problems": [
        {"index": p["index"], "n_nums": len(p["nums"]), "hits": 1, "total": 100000} for p in problems]}))
    (tmp_path / "prior.json").write_text(json.dumps({"problems": [
        {"index": p["index"], "n_nums": len(p["nums"]), "rate": 2e-5, "greedy_k": 300} for p in problems]}))
    null = script("template_null")
    monkeypatch.setattr(null, "load_eval", lambda: problems)
    null.main(["--tags", "blind", "blind-s1", "reader", "constant", "--evals", str(ev),
               "--out-dir", str(tmp_path / "nulls")])
    return tmp_path, problems


def run(tmp_path, *extra):
    out = tmp_path / "shapes.json"
    script("direct_shapes").main(["--evals", str(tmp_path / "evals"), "--null-dir", str(tmp_path / "nulls"),
                                  "--floor", str(tmp_path / "floor.json"), "--template-prior",
                                  str(tmp_path / "prior.json"), "--bootstrap", "300", "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_blind_sampler_has_lift_one_and_reader_more(setup):
    tmp_path, _ = setup
    r = run(tmp_path, "--tags", "blind", "reader", "--ref", "blind")
    for name in ("all", "3_numbers", "4_numbers"):
        own = r["models"]["blind"]["strata"][name]["pooled_lift"]["own"]
        assert own["ci95"][0] <= 1 <= own["ci95"][1] and own["value"] == pytest.approx(1, abs=0.15)
        reader = r["models"]["reader"]["strata"][name]["pooled_lift"]["own"]
        assert reader["ci95"][0] > 1.3
        change = r["models"]["reader"]["vs_ref"]["strata"][name]["lift_change"]["own"]
        assert change["value"] == pytest.approx(reader["value"] - own["value"])
        assert change["ci95"][0] > 0
    # the prior null is tiny here, so the lift over it is large for both
    assert r["models"]["blind"]["strata"]["all"]["pooled_lift"]["prior"]["value"] > 100


def test_lift_matches_passk_report(setup):
    # both scripts give "all" the shares 245 : 255 by default (decision rule 1) and weigh every problem the same under
    # --all-weights problems; the strata agree either way
    tmp_path, _ = setup
    for weights in ([], ["--all-weights", "problems"]):
        r = run(tmp_path, "--tags", "blind", "reader", *weights)
        assert r["all_weights"] == ("problems" if weights else {"3_numbers": 0.49, "4_numbers": 0.51})
        names = ("all", "3_numbers", "4_numbers")
        out = tmp_path / "report.json"
        script("passk_report").main(["--evals", str(tmp_path / "evals"), "--floor", str(tmp_path / "floor.json"),
                                     "--template-prior", str(tmp_path / "prior.json"), "--template-null",
                                     str(tmp_path / "nulls"), "--base", "blind", "--models", "reader", "--bootstrap",
                                     "20", "--valid-k", "0", *weights, "--out", str(out)])
        rep = json.loads(out.read_text())
        for tag in ("blind", "reader"):
            for name in names:
                mine = r["models"][tag]["strata"][name]["pooled_lift"]
                theirs = rep["models"][tag]["coverage"][name]["pooled_lift"]
                assert mine["prior"]["value"] == pytest.approx(theirs["prior"])
                assert mine["own"]["value"] == pytest.approx(theirs["own"])


def test_group_pools_counts_and_answers(setup):
    tmp_path, problems = setup
    r = run(tmp_path, "--tags", "blind", "blind-s1", "--groups", "both=blind,blind-s1", "--per-problem")
    g, a, b = (r["models"][t] for t in ("both", "blind", "blind-s1"))
    assert g["n"] == a["n"] + b["n"] == 256 and g["tags"] == ["blind", "blind-s1"]
    counts = {t: json.loads((tmp_path / "evals" / t / "counts.json").read_text())["problems"]
              for t in ("blind", "blind-s1")}
    nulls = {t: {p["index"]: p["rate"] for p in json.loads((tmp_path / "nulls" / f"{t}.json").read_text())["problems"]}
             for t in ("blind", "blind-s1")}
    c = sum(p["c"] for t in counts for p in counts[t])
    expected = sum(max(2e-5, 1e-5, nulls[t][p["index"]] or 0) * sum(p["outcomes"][o] for o in VALID)
                   for t in counts for p in counts[t])
    plain = run(tmp_path, "--groups", "both=blind,blind-s1", "--all-weights", "problems")["models"]["both"]
    assert plain["strata"]["all"]["pooled_lift"]["own"]["value"] == pytest.approx(c / expected)
    assert g["strata"]["all"]["pass_at_1"] == pytest.approx(
        (a["strata"]["all"]["pass_at_1"] + b["strata"]["all"]["pass_at_1"]) / 2)
    assert g["strata"]["all"]["pass_at_1"] == pytest.approx(
        0.49 * g["strata"]["3_numbers"]["pass_at_1"] + 0.51 * g["strata"]["4_numbers"]["pass_at_1"])
    # per problem, the pooled modal share is the pooled count of the answer over 256 samples
    rows = {t: {p["index"]: p for p in r["models"][t]["problems"]} for t in ("both", "blind", "blind-s1")}
    i = problems[0]["index"]
    texts = []
    for t in ("blind", "blind-s1"):
        with gzip.open(tmp_path / "evals" / t / "samples.jsonl.gz", "rt") as f:
            texts += next(row for row in map(json.loads, f) if row["index"] == i)["completions"]
    answers = [x for x in texts if x.startswith("<answer>")]
    modal = max(set(answers), key=answers.count)
    assert rows["both"][i]["modal"] == modal[len("<answer>"):-len("</answer>")]
    assert rows["both"][i]["modal_share"] == pytest.approx(answers.count(modal) / 256)
    assert rows["both"][i]["distinct"] == len(set(answers))
    # effective numbers of shapes: the template_null summary (mean over a group's tags)
    shapes = [json.loads((tmp_path / "nulls" / f"{t}.json").read_text())["summary"]["3_numbers"]["effective_templates"]
              for t in ("blind", "blind-s1")]
    assert a["strata"]["3_numbers"]["effective_shapes"] == pytest.approx(shapes[0])
    assert g["strata"]["3_numbers"]["effective_shapes"] == pytest.approx(np.mean(shapes))


def test_collapsed_model_modal_answers_and_lost(setup):
    tmp_path, problems = setup
    r = run(tmp_path, "--tags", "constant", "--ref", "blind", "--per-problem")
    s = r["models"]["constant"]["strata"]["all"]
    assert s["modal_share"] == pytest.approx(1) and s["distinct_valid"]["median"] == 1
    assert s["effective_answers"] == pytest.approx(1) and s["validity"] == pytest.approx(1)
    assert s["answer_strings"] == {"mean": pytest.approx(1), "median": 1}
    rows = {p["index"]: p for p in r["models"]["constant"]["problems"]}
    for p in problems:
        shape = fill(SHAPES[len(p["nums"])][0], p["nums"])
        assert rows[p["index"]]["modal"] == shape
        assert rows[p["index"]]["modal_correct"] == (eval(shape) == p["target"])  # noqa: S307
    blind = {p["index"]: p for p in run(tmp_path, "--tags", "blind", "--per-problem")["models"]["blind"]["problems"]}
    v = r["models"]["constant"]["vs_ref"]["strata"]["all"]
    same = np.array([rows[i]["modal"] == blind[i]["modal"] for i in rows], float)
    three = np.array([rows[i]["n_nums"] == 3 for i in rows])
    def mix(x):  # "all" = 245 : 255 of the strata (decision rule 1)
        return 0.49 * x[three].mean() + 0.51 * x[~three].mean()
    assert v["same_modal"] == pytest.approx(mix(same))
    right = np.array([rows[i]["modal_correct"] for i in rows], float) - [blind[i]["modal_correct"] for i in rows]
    assert v["modal_correct_change"]["value"] == pytest.approx(mix(right))
    # n differs (64 against 128): no lost problems
    assert v["lost"] is None


def test_lost_problems_repeat_one_answer(setup):
    root, problems = setup
    rng = np.random.default_rng(3)
    write_tag(root / "evals", "constant-128", problems, sampler(rng, 128, constant=0, invalid=0.0))
    null = script("template_null")
    null.load_eval = lambda: problems
    null.main(["--tags", "constant-128", "--evals", str(root / "evals"), "--out-dir", str(root / "nulls")])
    r = run(root, "--tags", "constant-128", "--ref", "blind")
    lost = r["models"]["constant-128"]["vs_ref"]["strata"]["all"]["lost"]
    ref = {p["index"]: p["c"] for p in json.loads((root / "evals" / "blind" / "counts.json").read_text())["problems"]}
    mine = {p["index"]: p["c"] for p in
            json.loads((root / "evals" / "constant-128" / "counts.json").read_text())["problems"]}
    assert lost["problems"] == sum(ref[i] > 0 and mine[i] == 0 for i in ref) > 0
    assert lost["repeats_one_answer"] == 1 and lost["modal_share_median"] == 1 and lost["distinct_median"] == 1


def test_missing_null_file_and_clashing_names(setup):
    tmp_path, _ = setup
    with pytest.raises(SystemExit, match="template_null.py"):
        run(tmp_path, "--tags", "blind", "--null-dir", str(tmp_path / "none"))
    with pytest.raises(SystemExit):
        run(tmp_path, "--tags", "blind", "--groups", "blind=blind,reader")


def test_group_refuses_what_is_not_one_sampler(setup):
    # a group is eval seeds of one model: another temperature or model, or a repeated seed, is refused
    tmp_path, _ = setup
    evals = tmp_path / "evals"
    for tag, change in (("blind-hot", {"sampling": {"temperature": 1.0, "seed": 99}}),
                        ("blind-other", {"model": "another"}), ("blind-again", {})):
        (evals / tag).mkdir()
        (evals / tag / "samples.jsonl.gz").write_bytes((evals / "blind-s1" / "samples.jsonl.gz").read_bytes())
        meta = json.loads((evals / "blind-s1" / "counts.json").read_text()) | change
        (evals / tag / "counts.json").write_text(json.dumps(meta))
        (tmp_path / "nulls" / f"{tag}.json").write_text((tmp_path / "nulls" / "blind-s1.json").read_text())
    with pytest.raises(SystemExit, match="sampling setting other than the seed"):
        run(tmp_path, "--groups", "g=blind,blind-hot")
    with pytest.raises(SystemExit, match="sampling setting other than the seed"):
        run(tmp_path, "--groups", "g=blind,blind-other")
    with pytest.raises(SystemExit, match="repeated sampling seed"):
        run(tmp_path, "--groups", "g=blind-s1,blind-again")


def test_answer_strings_are_rule_6_distinct_answers(setup):
    """Decision rule 6 counts distinct final answers per problem over all samples (attempts.final_answer_strings,
    as dynamics.py --answers): a model that writes its one correct answer when it can and varying malformed answers
    otherwise has 1 distinct valid answer but several answer strings (review 11/21, plan issue 2)."""
    tmp_path, problems = setup

    def verifier(p):
        width = len(p["nums"])
        solving = [s for s in SHAPES[width] if eval(fill(s, p["nums"])) == p["target"]]  # noqa: S307
        good = [f"<answer>{fill(solving[0], p['nums'])}</answer>"] * 30 if solving else []
        bad = [f"<answer>{a} + {b}</answer>" for a, b in zip(p["nums"], p["nums"][1:])]  # too few numbers
        return good + bad * 10 + ["no answer"] * (64 - len(good) - 10 * len(bad))

    write_tag(tmp_path / "evals", "verify", problems, verifier)
    null = script("template_null")
    null.load_eval = lambda: problems
    null.main(["--tags", "verify", "--evals", str(tmp_path / "evals"), "--out-dir", str(tmp_path / "nulls")])
    r = run(tmp_path, "--tags", "verify", "constant", "--per-problem")
    for name in ("3_numbers", "4_numbers"):
        s = r["models"]["verify"]["strata"][name]
        assert s["distinct_valid"]["median"] == 1          # one valid answer where it answers validly
        # width - 1 malformed strings and the correct one (every target here is some shape's value)
        assert s["answer_strings"]["median"] == int(name[0])
    rows = r["models"]["verify"]["problems"]
    for row, p in zip(rows, problems):
        width = len(p["nums"])
        solvable = any(eval(fill(s, p["nums"])) == p["target"] for s in SHAPES[width])  # noqa: S307
        assert row["answer_strings"] == width - 1 + solvable
    assert r["models"]["constant"]["strata"]["4_numbers"]["answer_strings"]["median"] == 1
