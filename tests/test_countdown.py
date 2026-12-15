import hashlib
import os
import random
import re
from pathlib import Path

import pytest

from grpo_passk import floor
from grpo_passk.countdown import (CORRECT, COUNTDOWN_PARQUET, DEFAULT_PROMPT, DIV_BY_ZERO, MALFORMED, NO_ANSWER,
                                  OUTCOMES, PROMPTS, WRONG_NUMBERS, WRONG_VALUE, build_messages, countdown_reward,
                                  load_eval, load_rows, problem_key, train_rows, verify)

DATA = Path(os.environ.get("GRPO_PASSK_DATA", Path(__file__).resolve().parents[1] / "data"))
NUMS, TARGET = [44, 19, 35], 98
SHOT_NUMS, SHOT_TARGET = [2, 9, 30, 44], 37  # the worked example inside the "shot" prompt
# sha256 of each prompt for NUMS and TARGET. Evals and runs are compared by style, so a style's text never changes.
PROMPT_SHA256 = {"reason": "a4303c9949c198c26b4ff6dc19e382887eaaa9940877c69613be1d57f86958d8",
                 "direct": "764553b4a8dd48ae7797deca7711aeefa177cc63318dcaa7bcf91c8de8727f37",
                 "persist": "83e6457651924164746e1aafeb41d257364232818b8b3712c7db4bb790477ebd",
                 "shot": "b86d91de93782182ff2d320f81d985b1982c63fbb1d2c5ccfb99e8038734db36"}


def ans(expr):
    return f"Let me try. <answer>{expr}</answer>"


@pytest.mark.parametrize("completion, outcome", [
    (ans("44 + 19 + 35"), CORRECT),
    (ans("(35 + 19) + 44"), CORRECT),
    (ans(" 44+\n19 +35 "), CORRECT),
    (ans("-(-44) + 19 + 35"), CORRECT),          # unary signs are plain arithmetic
    (ans("44 + 19 - 35"), WRONG_VALUE),
    (ans("44 + 19"), WRONG_NUMBERS),              # a number left out
    (ans("44 + 19 + 35 + 0"), WRONG_NUMBERS),     # an extra number
    (ans("44 + 44 + 10"), WRONG_NUMBERS),
    (ans("44 / (19 - 19) + 35"), WRONG_NUMBERS),
    (ans("44 + 19 + 35 = 98"), MALFORMED),        # an equation, not an expression
    (ans("44 + 19 + 35.0"), MALFORMED),
    (ans("44 * 19 ** 35"), MALFORMED),
    (ans("44 // 19 + 35"), MALFORMED),
    (ans("44 × 19 + 35"), MALFORMED),
    (ans("(44 + 19, 35)"), MALFORMED),
    (ans("44 + 19 +"), MALFORMED),
    (ans(""), MALFORMED),
    (ans("0x2c + 19 + 35"), MALFORMED),
    (ans("44_0 + 19 + 35"), MALFORMED),
    (ans("(" * 300 + "44" + ")" * 300 + " + 19 + 35"), MALFORMED),
    (ans("-" * 5000 + "44 + 19 + 35"), MALFORMED),
    ("44 + 19 + 35", NO_ANSWER),
    ("<answer>44 + 19 + 35", NO_ANSWER),          # cut off before the closing tag
])
def test_outcomes(completion, outcome):
    assert verify(completion, NUMS, TARGET) == outcome


def test_last_answer_counts():
    assert verify(ans("44 + 19 + 35") + ans("1 + 2"), NUMS, TARGET) == WRONG_NUMBERS
    assert verify(ans("1 + 2") + ans("44 + 19 + 35"), NUMS, TARGET) == CORRECT
    # an unclosed tag earlier in the reasoning does not swallow the last complete block
    assert verify("Try <answer>44 - 19 and then " + ans("44 + 19 + 35"), NUMS, TARGET) == CORRECT
    assert verify(ans("1 + 2") + " <answer>44 + 19 + 35", NUMS, TARGET) == WRONG_NUMBERS


def test_exact_arithmetic():
    assert verify(ans("7 / 2 * 2"), [7, 2, 2], 7) == CORRECT
    assert verify(ans("(1 / 3) * 3 * 5"), [1, 3, 3, 5], 5) == CORRECT
    assert verify(ans("10 / 4 + 3"), [10, 4, 3], 5) == WRONG_VALUE   # 5.5, not 5
    assert verify(ans("6 / (3 - 3)"), [6, 3, 3], 2) == DIV_BY_ZERO


def test_repeated_numbers():
    assert verify(ans("5 * 5 - 3"), [5, 3, 5], 22) == CORRECT
    assert verify(ans("5 * 3 - 3"), [5, 3, 5], 12) == WRONG_NUMBERS


def test_verifier_agrees_with_enumeration():
    """Every expression the guessing floor counts is judged the same way by the verifier."""
    rng = random.Random(0)
    problems = [([44, 19, 35], 98), ([6, 3, 3], 2), ([2, 7, 10, 10], 50), ([1, 3, 3, 5], 5)]
    for nums, target in problems:
        exprs = list(floor.expressions(nums))
        for text, value in rng.sample(exprs, min(len(exprs), 600)):
            want = DIV_BY_ZERO if value is None else CORRECT if value == target else WRONG_VALUE
            assert verify(ans(text), nums, target) == want, text


def test_reward_and_metrics():
    logged = {}
    completions = [[{"role": "assistant", "content": ans("44 + 19 + 35")}],
                   [{"role": "assistant", "content": "no idea"}]]
    rewards = countdown_reward(completions, nums=[NUMS, NUMS], target=[TARGET, TARGET],
                               log_metric=lambda k, v: logged.__setitem__(k, v), trainer_state=None)
    assert rewards == [1.0, 0.0]
    assert logged["countdown/correct"] == 0.5 and logged["countdown/no_answer"] == 0.5
    assert sum(logged[f"countdown/{o}"] for o in OUTCOMES) == 1.0


@pytest.mark.parametrize("style", sorted(PROMPTS))
def test_prompt_mentions_numbers_and_tags(style):
    text = build_messages(NUMS, TARGET, style)[0]["content"]
    assert "[44, 19, 35]" in text and "98" in text and "<answer>" in text


def test_default_prompt_asks_for_reasoning():
    assert DEFAULT_PROMPT == "reason" and build_messages(NUMS, TARGET) == build_messages(NUMS, TARGET, "reason")
    assert "step by step" in PROMPTS["reason"] and "step by step" not in PROMPTS["direct"]


@pytest.mark.parametrize("style", sorted(PROMPTS))
def test_prompt_text_is_pinned(style):
    text = build_messages(NUMS, TARGET, style)[0]["content"]
    assert hashlib.sha256(text.encode()).hexdigest() == PROMPT_SHA256[style]


def test_prompt_controls_are_reason_plus_one_addition():
    reason = PROMPTS["reason"]
    sentence = ("Keep trying new candidates until one of them evaluates exactly to {target}; "
                "do not give an answer you have not checked. ")
    assert reason.count("check their values. ") == 1
    assert PROMPTS["persist"] == reason.replace("check their values. ", "check their values. " + sentence)
    assert build_messages(NUMS, TARGET, "persist")[0]["content"].count("98") == 2
    header = f"\n\nExample of the format, for the numbers {SHOT_NUMS} and target {SHOT_TARGET}:\n"
    assert PROMPTS["shot"].startswith(reason + header)
    assert build_messages(NUMS, TARGET, "shot")[0]["content"].endswith(PROMPTS["shot"][len(reason):])


def test_shot_example_is_a_checked_solution():
    """Every line of the worked example is right arithmetic on all four numbers, and only the line marked Yes hits."""
    header, *tries, answer = PROMPTS["shot"][len(PROMPTS["reason"]):].strip().splitlines()
    assert header.endswith(f"for the numbers {SHOT_NUMS} and target {SHOT_TARGET}:")
    verdicts = []
    for line in tries:
        chain, verdict = line.rsplit(". ", 1)
        *steps, value = chain.split(" = ")             # "(44 + 30) - (9 * 2)", "74 - 18" and "56"
        for step in steps:
            assert verify(ans(step), [int(x) for x in re.findall(r"\d+", step)], int(value)) == CORRECT, line
        assert verify(ans(steps[0]), SHOT_NUMS, SHOT_TARGET) == {"No.": WRONG_VALUE, "Yes.": CORRECT}[verdict], line
        verdicts.append(verdict)
    assert verdicts == ["No.", "No.", "Yes."]
    assert answer == f"<answer>{tries[-1].split(' = ')[0]}</answer>"
    assert verify(answer, SHOT_NUMS, SHOT_TARGET) == CORRECT


def test_shot_example_is_not_an_eval_problem():
    numbers = sorted(SHOT_NUMS)
    assert not [p for p in load_eval() if sorted(p["nums"]) == numbers]   # with any target


@pytest.mark.skipif(not (DATA / COUNTDOWN_PARQUET).exists(), reason="Countdown data not on this machine")
def test_shot_example_is_not_a_training_problem():
    rows = train_rows(load_rows(DATA), load_eval())                       # what train_grpo.py trains on
    numbers = sorted(SHOT_NUMS)
    assert len(rows) == 489578 and not [r for r in rows if sorted(r["nums"]) == numbers]


# Near-misses seen in base-model samples (CPU probe, 11/07): strict says no, lenient reads the expression.
@pytest.mark.parametrize("completion, strict, lenient", [
    (ans("44 + 19 + 35 = 98"), MALFORMED, CORRECT),
    (ans("98 = 44 + 19 + 35"), MALFORMED, CORRECT),
    (ans("44 + 19 - 35 = 98"), MALFORMED, WRONG_VALUE),
    (ans("(44 + 19) \\times 35"), MALFORMED, WRONG_VALUE),
    (ans("44 × 19 ÷ 35"), MALFORMED, WRONG_VALUE),
    (ans("44 x 19 + 35"), MALFORMED, WRONG_VALUE),
    (ans("$44 + 19 + 35$"), MALFORMED, CORRECT),
    (ans("**44 + 19 + 35**"), MALFORMED, CORRECT),
    (ans("(44 + 19 + 35)\\"), MALFORMED, CORRECT),
    ("Final:\n$$\n\\boxed{(44 + 19) + 35}\n$$", NO_ANSWER, CORRECT),
    ("\\boxed{44 + 19} then \\boxed{\\left(44 + 19\\right) + 35} = 98", NO_ANSWER, CORRECT),
    ("\\boxed{(44 + 19) + 35", NO_ANSWER, NO_ANSWER),           # unclosed brace
    (ans("44 + 19 + 35") + "\\boxed{1 + 2}", CORRECT, CORRECT),  # an <answer> block wins over \\boxed
    (ans("44 + 19 + 35 = 23 + 75 = 98"), MALFORMED, MALFORMED),    # a chain is ambiguous
    (ans("44 + 19 + 35.0"), MALFORMED, MALFORMED),
    ("no expression at all", NO_ANSWER, NO_ANSWER),
])
def test_lenient_scoring(completion, strict, lenient):
    assert verify(completion, NUMS, TARGET) == strict
    assert verify(completion, NUMS, TARGET, lenient=True) == lenient


def test_lenient_never_rejects_what_strict_accepts():
    rng = random.Random(1)
    for nums, target in [([44, 19, 35], 98), ([2, 7, 10, 10], 50)]:
        exprs = list(floor.expressions(nums))
        for text, _ in rng.sample(exprs, min(len(exprs), 300)):
            assert verify(ans(text), nums, target, lenient=True) == verify(ans(text), nums, target)


def test_train_rows_drop_reordered_duplicates():
    rows = [{"index": 0, "nums": [1, 2, 3], "target": 6}, {"index": 1, "nums": [3, 1, 2], "target": 6},
            {"index": 2, "nums": [1, 2, 3], "target": 7}]
    assert problem_key([3, 1, 2], 6) == problem_key([1, 2, 3], 6)
    assert [r["index"] for r in train_rows(rows, [rows[0]])] == [2]
