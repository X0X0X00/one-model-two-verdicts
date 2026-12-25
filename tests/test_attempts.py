import ast
import gzip
import importlib.util
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from grpo_passk.attempts import canonical, extract_attempts, final_key, summarize_completion
from grpo_passk.countdown import CORRECT, MALFORMED, NO_ANSWER, WRONG_VALUE

NUMS, TARGET = [15, 8, 41, 77], 70
PROBES = Path(os.environ.get("GRPO_PASSK_DATA", Path(__file__).resolve().parents[1] / "data")) / "analysis"


def texts(completion, nums=NUMS, target=TARGET):
    return [a["text"] for a in extract_attempts(completion, nums, target)]


def key(expr):
    return canonical(ast.parse(expr, mode="eval").body)


def test_latex_times_and_chained_claims():
    c = "Try $(77 - 8) + (15 \\times 41) = 69 + 615 = 684$.\n<answer>(77 - 8) + (15 \\times 41) = 70</answer>"
    [a] = extract_attempts(c, NUMS, TARGET)
    assert a["text"] == "(77 - 8) + (15 * 41)" and a["value"] == 684 and not a["hit"] and a["before_final"]
    assert a["claims"] == [{"claimed": 684, "correct": True, "false_target": False},
                           {"claimed": 70, "correct": False, "false_target": True}]
    s = summarize_completion(c, NUMS, TARGET)
    assert (s["outcome"], s["outcome_lenient"]) == (MALFORMED, WRONG_VALUE)
    assert (s["n_claims"], s["n_claims_correct"], s["n_false_success"], s["false_success_claim"]) == (2, 1, 1, True)
    assert s["final_in_attempts"] and s["final_tried_before"]


def test_partial_steps_are_not_attempts():
    nums, target = [71, 34, 57], 48
    assert texts("71 - 34 = 37\n37 - 57 = -20\nSo 71 - 34 fails, and 34 + 57 = 91.", nums, target) == []
    assert texts("Numbers 71, 34, 57 and 71 34 57.", nums, target) == []
    [a] = extract_attempts("- 71 - 34 = 37\n- 71 - 57 + 34 = 48", nums, target)  # "- " is a bullet, not a sign
    assert a["text"] == "71 - 57 + 34" and a["hit"] and a["claims"][0]["correct"]


def test_repeated_numbers():
    nums, target = [87, 29, 29], 88
    assert texts("(29 + 29) + (87 - 87) = 88 and 87 + 29 = 116", nums, target) == []
    [a, b] = extract_attempts("87 + 29 / 29 = 87 + 1 = 88. Also 29 + 87 - 29 = 87.", nums, target)
    assert a["hit"] and a["claims"][0]["correct"]
    assert b["value"] == 87 and not b["hit"]


def test_commutative_and_regrouped_duplicates():
    c = "(71 - 57) + 34. Or 34 + (71 - 57). Or 71 + 34 - 57. Or 71 - (57 - 34). But (71 - 34) - 57 = -20."
    assert texts(c, [71, 34, 57], 48) == ["(71 - 57) + 34", "(71 - 34) - 57"]
    assert key("62 + (-33)") == key("62 - 33")
    assert key("8 / (15 * 41)") == key("8 / 15 / 41") != key("8 / 15 * 41")
    assert key("77 - (41 - 8)") != key("77 - 41 - 8")


def test_decimals_and_approximate_claims():
    nums, target = [92, 53, 29], 10
    c = "10. 92 / (53 - 29) = 92 / 24 ≈ 3.83 → Not 10.\n(92 - 29) / 53 = 63 / 53 ≈ 1.25\n(92 + 53) / 29 = 5"
    attempts = extract_attempts(c, nums, target)
    assert [a["text"] for a in attempts] == ["92 / (53 - 29)", "(92 - 29) / 53", "(92 + 53) / 29"]
    assert [a["claims"][0]["correct"] for a in attempts] == [True, False, True]
    assert texts("2 + 15 * 4.5 = 69.5", [2, 15, 4], 62) == []  # 4.5 is not the literal 4
    assert texts("2 + 15 * 4 = 62", [2, 15, 4], 62) == ["2 + 15 * 4"]


@pytest.mark.parametrize("completion, expected", [
    ("**(8 * 15) - 41 - 77 = 2**", "(8 * 15) - 41 - 77"),
    ("15 x 8 - 41 - 77", "15 * 8 - 41 - 77"),
    ("(try 77 - 41 + 15 - 8)", "77 - 41 + 15 - 8"),
    ("(77 − 41) ÷ (15 − 8)", "(77 - 41) / (15 - 8)"),
    ("\\[ (77 - 41) \\cdot (15 - 8) = 252 \\quad \\text{(not 70)} \\]", "(77 - 41) * (15 - 8)"),
    ("$$\\frac{77 - 41}{15 - 8}$$", "((77 - 41)/(15 - 8))"),
])
def test_formats(completion, expected):
    assert texts(completion) == [expected]


def test_claim_forms():
    [a] = extract_attempts("(41 - 15) * (8 + 77) = 26 * 85 = 2,210, too big", NUMS, TARGET)
    assert a["claims"] == [{"claimed": 2210, "correct": True, "false_target": False}]
    [a] = extract_attempts("(77 - 41) + (15 - 8) = 36 + 7", NUMS, TARGET)  # no number at the end of the chain
    assert a["claims"] == []
    [a] = extract_attempts("87 / (29 - 29) = 0", [87, 29, 29], 88)
    assert a["value"] is None and not a["hit"] and a["claims"] == [{"claimed": 0, "correct": False, "false_target": False}]


def claimed(completion, nums, target):
    return [c["claimed"] for a in extract_attempts(completion, nums, target) for c in a["claims"]]


def test_claim_with_comment_and_across_lines():
    nums = [77, 61, 75, 70]
    assert claimed("(77 - 61) + (75 - 70) = 16 + 5 = 21  (too low)", nums, 52) == [21]   # cot_t06
    assert claimed("(77 - 61) + (75 - 70) = 2 (3 + 4)", nums, 52) == []
    assert claimed("(69 - 70) + 91   \n  = (-1) + 91  \n  =  90 \n", [69, 70, 91], 90) == [90]  # train_prompt_v1
    assert claimed("71 - 57 + 34 = 48\n= 71 - 9", [71, 34, 57], 48) == [48]  # a bare number ends the chain


def test_summary_search_then_answer():
    nums, target = [71, 34, 57], 48
    c = "Try (71 - 34) - 57 = -20. Not 48.\nTry 71 - 57 + 34 = 48. Works!\n<answer>(71 - 57) + 34</answer>"
    s = summarize_completion(c, nums, target)
    assert (s["n_attempts"], s["n_hits"], s["first_hit"], s["outcome"]) == (2, 1, 1, CORRECT)
    assert s["final_in_attempts"] and s["final_tried_before"] and (s["n_claims"], s["n_claims_correct"]) == (2, 2)

    s = summarize_completion("<answer>(71 - 57) + 34</answer>", nums, target)  # a one-shot answer
    assert (s["n_attempts"], s["any_hit"], s["final_tried_before"]) == (1, True, False)
    s = summarize_completion("<answer>(57 + 34 - 71) / 48</answer>", nums, target)
    assert (s["n_attempts"], s["final_in_attempts"]) == (0, False)
    s = summarize_completion("I'll write 71 + 34 - 57 later.", nums, target)
    assert (s["outcome"], s["n_attempts"], s["final_in_attempts"]) == (NO_ANSWER, 1, False)

    c = "<answer> 71 + 34 + 57\nNo.\n<answer>(71 - 57) + 34</answer>"  # an unclosed tag does not swallow the last block
    assert final_key(c, nums) == key("71 - 57 + 34")
    assert [a["before_final"] for a in extract_attempts(c, nums, target)] == [True, False]
    assert final_key("\\boxed{(87 + \\frac{29}{29})}", [87, 29, 29]) == key("87 + 29 / 29")


def load_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_attempts.py"
    spec = importlib.util.spec_from_file_location("analyze_attempts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stats_by_hand():
    three = ["71 + 34 + 57 = 162\n71 - 57 + 34 = 48\n<answer>71 - 57 + 34</answer>",   # m 2, hit, correct
             "71 - 34 - 57 = 48\n<answer>71 - 34 - 57</answer>",                       # m 1, false claim of 48
             "71 - 57 + 34 = 48\n<answer>71 + 34 + 57</answer>"]                       # m 2, hit, wrong final
    four = ["<answer>(77 - 41) + (15 - 8)</answer>", "no expression"]                  # m 1 and m 0
    report = load_script().analyze([(1, [71, 34, 57], 48, three), (2, NUMS, TARGET, four)], {1: 0.1, 2: 0.01})
    s = report["strata"]["all"]
    assert (s["completions"], s["attempts_per_completion"], s["p_any_hit"], s["p_correct"]) == (5, 1.2, 0.4, 0.2)
    assert (s["selection"], s["p_final_in_attempts"], s["p_final_tried_before"]) == (0.5, 0.8, 0.4)
    assert s["per_attempt_hit_rate"] == pytest.approx(1 / 3) and s["guess_rate"] == pytest.approx(0.51 / 6)
    assert s["lift"] == pytest.approx((1 / 3) / (0.51 / 6))
    assert (s["self_check_accuracy"], s["false_success_share_of_claims"], s["p_false_success_claim"]) == (0.75, 0.25, 0.2)
    assert s["internal_pass_at_m"] == pytest.approx({"observed": 0.4, "predicted_pooled_a": 16 / 45,
                                                     "predicted_per_problem_a": 42 / 125, "guesser_same_m": 0.098})
    assert report["strata"]["3_numbers"]["lift"] == pytest.approx(4.0)
    assert report["strata"]["4_numbers"]["selection"] is None and report["strata"]["4_numbers"]["lift"] == 0


def test_probe_without_index(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    probe = tmp_path / "p.jsonl"
    probe.write_text(json.dumps({"nums": [71, 34, 57], "target": 48, "completions": ["71 - 57 + 34 = 48"]}) + "\n")
    load_script().main(["--probe", str(probe), "--floor", str(tmp_path / "missing.json"), "--out-dir", str(tmp_path)])
    [row] = json.loads((tmp_path / "p.json").read_text())["problems"]
    assert (row["index"], row["g"], row["hits"]) == (None, 8 / 192, 1)  # g counted, as there is no floor entry


@pytest.mark.skipif(not (PROBES / "cpu_probe" / "cot_t06.jsonl").exists(), reason="needs the unreleased CPU probe files under $GRPO_PASSK_DATA/analysis/cpu_probe")
def test_analyze_probe_files(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    probes = [PROBES / "cpu_probe" / "cot_t06.jsonl", PROBES / "cpu_probe" / "eval_t06.jsonl"]
    load_script().main(["--probe", *map(str, probes), "--floor", str(PROBES / "guessing_floor.json"),
                        "--out-dir", str(tmp_path)])
    cot, direct = (json.loads((tmp_path / f"{p.stem}.json").read_text()) for p in probes)
    with open(probes[1]) as f:
        assert len(direct["problems"]) == sum(1 for _ in f)
    d, c = direct["strata"]["all"], cot["strata"]["all"]
    assert 0 < d["attempts_per_completion"] <= 1                       # one bare guess, or none with the right numbers
    assert all(v == 0 for k, v in d["attempts_hist"].items() if k not in ("0", "1"))
    assert c["attempts_per_completion"] > 2 * d["attempts_per_completion"]
    assert c["internal_pass_at_m"]["observed"] == c["p_any_hit"] >= c["p_correct"]
    assert c["lift"] > 1 and 0 < c["self_check_accuracy"] <= 1


def test_completion_arrays(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    probe = tmp_path / "p.jsonl"
    rows = [{"index": 7, "nums": [71, 34, 57], "target": 48, "completions": [
                "Try 71 + 34 + 57 = 162. Then 71 - 57 + 34 = 48.\n<answer>(71 - 57) + 34</answer>",
                "\\boxed{71 + 34 - 57}",             # leniently valid and correct
                "<answer>71 + 34 + 57</answer>"]},   # valid, wrong value
            {"nums": [15, 8, 41, 77], "target": 70, "completions": ["no idea"]}]
    probe.write_text("".join(json.dumps(r) + "\n" for r in rows))
    load_script().main(["--probe", str(probe), "--floor", str(tmp_path / "missing.json"), "--out-dir", str(tmp_path)])
    z = np.load(tmp_path / "p.npz")
    assert sorted(z.files) == sorted(["index", "n_nums", "g", "n_attempts", "n_hits", "any_hit", "correct",
                                      "correct_lenient", "valid", "valid_lenient", "final_in_attempts",
                                      "first_hit", "n_distinct", "n_mentions", "length", "truncated", "cand_offsets",
                                      "cand_ids", "cand_hit", "cand_chain", "cand_keys", "extractor"])
    assert z["first_hit"].tolist() == [1, 0, -1, -1] and z["n_distinct"].tolist() == z["n_attempts"].tolist()
    assert z["n_mentions"].tolist() == [3, 1, 1, 0]   # the final answer repeats the hit of the first completion
    assert z["length"].tolist() == [-1] * 4 and z["truncated"].tolist() == [False] * 4  # a probe has neither
    assert z["cand_offsets"].tolist() == [0, 2, 3, 4, 4] and z["cand_ids"].tolist() == [0, 1, 1, 0]  # ids per key
    assert z["cand_keys"].tolist() == [key("71 + 34 + 57"), key("71 - 57 + 34")]
    assert z["cand_hit"].tolist() == [False, True, True, False] and not z["cand_chain"].any()
    assert str(z["extractor"]) == "v1"
    assert z["index"].tolist() == [7, 7, 7, -1] and z["n_nums"].tolist() == [3, 3, 3, 4]
    assert z["g"][0] == 8 / 192 and z["n_attempts"].dtype == np.int64 and z["valid"].dtype == bool
    assert z["n_attempts"].tolist() == [2, 1, 1, 0] and z["n_hits"].tolist() == [1, 1, 0, 0]
    assert z["any_hit"].tolist() == [True, True, False, False]
    assert z["valid"].tolist() == [True, False, True, False]
    assert z["valid_lenient"].tolist() == [True, True, True, False]
    assert z["correct"].tolist() == [True, False, False, False]
    assert z["correct_lenient"].tolist() == [True, True, False, False]
    assert z["final_in_attempts"].tolist() == [True, True, True, False]
    report = json.loads((tmp_path / "p.json").read_text())
    assert [p["attempts"] for p in report["problems"]] == [4, 0]


def test_question_is_not_a_claim_and_dot_operator():
    from grpo_passk.attempts import extract_attempts
    asked = extract_attempts("Does (71 - 34) - 57 = 48? No.", [71, 34, 57], 48)
    assert len(asked) == 1 and asked[0]["claims"] == []
    stated = extract_attempts("(71 - 34) - 57 = 48.", [71, 34, 57], 48)
    assert stated[0]["claims"][0]["false_target"]
    dot = extract_attempts("71 ⋅ 34 - 57 = 2357", [71, 34, 57], 2357)
    assert len(dot) == 1 and dot[0]["hit"] and dot[0]["claims"][0]["correct"]


GUIDE_2 = ("77 - 41 = 36, then 36 + 15 = 51, and 51 + 8 = 59. Too low.\n77 - 15 = 62, 62 + 8 = 70. But 41 is left "
           "over.\nSo (77 - 41) * (15 - 8) = 36 * 7 = 252? Too big.\n<answer>(77 - 41) * (15 - 8)</answer>")


def chain_texts(completion, nums, target):
    return [(a["text"], a["chain"]) for a in extract_attempts(completion, nums, target, "v2")]


def test_v2_folds_the_guide_examples():
    """docs/annotation_guide.md, examples 2 and 4: the stepwise column is what v2 adds; v1 is unchanged."""
    assert chain_texts(GUIDE_2, NUMS, TARGET) == [("77 - 41 + 15 + 8", True), ("(77 - 41) * (15 - 8)", False)]
    assert texts(GUIDE_2) == ["(77 - 41) * (15 - 8)"] == [a["text"] for a in extract_attempts(GUIDE_2, NUMS, TARGET)]
    assert "chain" not in extract_attempts(GUIDE_2, NUMS, TARGET)[0]
    [a] = extract_attempts("71 - 34 = 37, and 37 + 57 = 94.\n(71 + 57) - (34 * 1) = 94. Not 48.\n"
                           "<answer>(57 + 34 - 71) / 48</answer>", [71, 34, 57], 48, "v2")
    assert (a["text"], a["key"], a["value"], a["hit"], a["chain"]) == ("71 - 34 + 57", key("(71 - 34) + 57"), 94, False,
                                                                         True)
    assert a["claims"] == [{"claimed": 94, "correct": True, "false_target": False}] and a["before_final"]
    [a] = extract_attempts("71 - 57 = 14, then 14 + 34 = 48", [71, 34, 57], 48, "v2")
    assert a["hit"] and a["claims"][0]["correct"] and a["key"] == key("71 - 57 + 34")


def test_v2_what_does_not_chain():
    nums, target = [71, 34, 57], 48
    assert chain_texts("71 - 57 = 14 and, separately, 34 + 57 = 91", nums, target) == []   # no shared result
    assert chain_texts("71 - 57 = 14, then 14 + 57 = 71", nums, target) == []             # 57 twice
    assert chain_texts("71 - 57 = 14, then 14 + 48 = 62", nums, target) == []             # 48 is not given
    assert chain_texts("71 - 57 = 14", nums, target) == []                                 # stops early
    # the check of a candidate already written is that candidate, not a new one; its claims are kept
    [a] = extract_attempts("Try (71 - 34) - 57: 71 - 34 = 37, 37 - 57 = -20", nums, target, "v2")
    assert (a["text"], a["chain"], [c["claimed"] for c in a["claims"]]) == ("(71 - 34) - 57", False, [-20])
    # the right-hand side of an equation is not a new step
    assert chain_texts("71 - 57 = 14 so (71 - 34) * 57 = 37 * 57 = 2109", nums, target) == [("(71 - 34) * 57", False)]


def test_v2_steps_across_sentences_signs_and_brackets():
    nums, target = [71, 29, 3, 52], 69
    # a full stop ends the claim of a step: 19 is claimed, not 51
    assert chain_texts("71 - 52 = 19. 19 + 29 + 3 = 51. No.", nums, target) == [("71 - 52 + 29 + 3", True)]
    assert chain_texts("Let's compute 71 - 52 = 19. So 19 * (29 - 3) = 19 * 26 = 494.", nums, target) == \
        [("(71 - 52) * (29 - 3)", True)]
    [a] = extract_attempts("79 - 85 = -6. Then -6 + 18 = 12", [79, 85, 18], 12, "v2")   # a negative result
    assert a["key"] == key("79 - 85 + 18") and a["hit"]
    # three steps, the middle one built on the first
    [a] = extract_attempts("- 15 + 8 = 23\n- 23 * 41 = 943\n- 943 - 77 = 866", NUMS, TARGET, "v2")
    assert a["key"] == key("(15 + 8) * 41 - 77") and a["value"] == 866


def test_v2_a_result_that_is_also_a_given_number():
    """The reading that uses the most given numbers wins: 7 is both a given number and the result of 12 - 5."""
    [a] = extract_attempts("12 - 5 = 7, then 7 * 30 = 210, and 210 + 7 = 217", [12, 5, 7, 30], 217, "v2")
    assert a["key"] == key("(12 - 5) * 30 + 7") and a["hit"]
    assert extract_attempts("7 * 30 = 210, and 210 + 7 = 217", [12, 5, 7, 30], 217, "v2") == []  # 7 twice


def test_v2_summary_and_unknown_extractor():
    s = summarize_completion("71 - 34 = 37, and 37 + 57 = 94. Also 71 - 34 + 57 = 94.", [71, 34, 57], 48, "v2")
    assert (s["n_attempts"], s["n_distinct"], s["n_mentions"], s["chains"], s["hits"]) == (1, 1, 2, [True], [False])
    s1 = summarize_completion("71 - 34 = 37, and 37 + 57 = 94. Also 71 - 34 + 57 = 94.", [71, 34, 57], 48)
    assert (s1["n_attempts"], s1["n_mentions"], s1["chains"]) == (1, 1, [False])
    with pytest.raises(ValueError, match="extractor"):
        extract_attempts("1 + 2", [1, 2], 3, "v3")


def make_tag(root, tag, rows):
    """An eval tag on the fixed split: rows are (problem, completions, lengths, truncated); counts.json is minimal."""
    (root / tag).mkdir(parents=True)
    (root / tag / "counts.json").write_text("{}")
    with gzip.open(root / tag / "samples.jsonl.gz", "wt") as f:
        for p, comps, lengths, truncated in rows:
            f.write(json.dumps({"index": p["index"], "completions": comps, "lengths": lengths,
                                "truncated": truncated}) + "\n")


def test_tag_lengths_truncation_and_v2_outputs(tmp_path, monkeypatch):
    from grpo_passk.countdown import load_eval
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    p = next(q for q in load_eval() if len(q["nums"]) == 3)
    a, b, c = p["nums"]
    comps = [f"{a} + {b} = {a + b}, then {a + b} - {c} = {a + b - c}", f"<answer>{a} * {b} * {c}</answer>", "Let"]
    make_tag(tmp_path / "evals", "t", [(p, comps, [30, 12, 1024], [False, False, True])])
    none = str(tmp_path / "none.json")
    module = load_script()
    for extractor in ("v1", "v2"):
        module.main(["--tags", "t", "--evals", str(tmp_path / "evals"), "--floor", none, "--template-prior", none,
                     "--extractor", extractor])
    v1_dir, v2_dir = tmp_path / "analysis" / "attempts", tmp_path / "analysis" / "attempts_v2"
    r1, r2 = (json.loads((d / "t.json").read_text()) for d in (v1_dir, v2_dir))
    assert "extractor" not in r1 and r2["extractor"] == "v2"
    assert r1["strata"]["all"]["attempts_per_completion"] == 1 / 3 and r2["strata"]["all"]["attempts_per_completion"] == 2 / 3
    z1, z2 = np.load(v1_dir / "t.npz"), np.load(v2_dir / "t.npz")
    for z in (z1, z2):
        assert z["length"].tolist() == [30, 12, 1024] and z["truncated"].tolist() == [False, False, True]
    assert z1["cand_offsets"].tolist() == [0, 0, 1, 1] and z2["cand_offsets"].tolist() == [0, 1, 2, 2]
    assert z2["cand_chain"].tolist() == [True, False] and str(z2["extractor"]) == "v2"
    assert z2["cand_keys"][0] == key(f"{a} + {b} - {c}") and z2["cand_hit"][0] == (a + b - c == p["target"])
