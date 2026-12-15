"""Countdown: the prompts, the verifier, the TRL reward, and the fixed train/eval split.

Two main prompt styles. "reason" (the default) asks for step-by-step work before the answer; Qwen3-0.6B then writes
~300 tokens and tries several candidate expressions. "direct" was the first prompt: in non-thinking mode the model
ignores "Think briefly" and writes a bare ~20-token answer, so it is a one-shot guess (a cheap contrast condition).
The wording is fragile: a variant of "reason" that ended with "end your reply with the final expression ... (no "=",
no LaTeX)" made the model skip the reasoning (~18 tokens, CPU probe 11/07). Do not reword a prompt without a probe.

Two more styles are prompt controls for the base model: can an instruction or one worked example, without any weight
update, make it search longer and answer only after a checked candidate? "persist" is "reason" plus one sentence (keep
trying until a candidate hits the target). "shot" is "reason" followed by one worked example (two candidates that
miss, one that hits, its <answer> line) on a problem that is in neither the eval split nor the training data. Both
texts were fixed in advance and are evaluated as written: no probe and no tuning, and a control that breaks the base
model is reported as failed, not reworded. With the chat template the eval prompts are 84-103 tokens ("direct",
"reason"), 121-129 ("persist") and 231-238 ("shot"); sample_eval.py and train_grpo.py reserve 256 for the prompt.

Verifier rules (stricter than TinyZero's, which float-evals the answer with a character whitelist):
- only the last <answer>...</answer> block counts, so listing several candidates does not help;
- the block must hold a bare expression: integer literals, + - * /, parentheses, unary signs. "a + b = t", "**",
  "//", decimals, "x" and "÷" are all malformed;
- the integer literals must be exactly the problem's numbers as a multiset;
- arithmetic is exact (Fraction), so 7 / 2 * 2 is 7 and division by zero is its own outcome.
The training reward uses these strict rules. verify(..., lenient=True) is a second score for evaluation only: it also
takes the last \\boxed{...} when there is no <answer> block and reads "expr = 70", LaTeX operators (\\times, \\div),
x, ×, ÷ and stray $, \\, ** markup. It separates "found the expression but formatted it wrong" from "did not find it".
"""
import ast
import hashlib
import json
import re
from collections import Counter
from fractions import Fraction
import os
from pathlib import Path

import pyarrow.parquet as pq

COUNTDOWN_PARQUET = "data/countdown/data/train-00000-of-00001.parquet"  # relative to $GRPO_PASSK_DATA
# GRPO_PASSK_EVAL_SPLIT points every script at another problem file (the fresh confirmation split, 11/24); unset, the
# fixed split. The guard in fixed_split_only() then compares against that file, so indices never cross splits.
EVAL_SPLIT = Path(os.environ.get("GRPO_PASSK_EVAL_SPLIT")
                  or Path(__file__).resolve().parent.parent / "splits" / "countdown_eval.jsonl")

PROMPTS = {
    "reason": (
        "Using the numbers {nums}, write an arithmetic expression that equals {target}. "
        "Use each number exactly once, with only +, -, *, / and parentheses. "
        "First reason step by step: try candidate expressions and check their values. "
        "Then give only the final expression inside <answer> </answer> tags, for example <answer>(1 + 2) / 3</answer>."
    ),
    "direct": (
        "Using the numbers {nums}, write an arithmetic expression that equals {target}. "
        "Use each number exactly once, with only +, -, *, / and parentheses. "
        "Think briefly, then give only the expression inside <answer> </answer> tags, "
        "for example <answer>(1 + 2) / 3</answer>."
    ),
    "persist": (
        "Using the numbers {nums}, write an arithmetic expression that equals {target}. "
        "Use each number exactly once, with only +, -, *, / and parentheses. "
        "First reason step by step: try candidate expressions and check their values. "
        "Keep trying new candidates until one of them evaluates exactly to {target}; "
        "do not give an answer you have not checked. "
        "Then give only the final expression inside <answer> </answer> tags, for example <answer>(1 + 2) / 3</answer>."
    ),
    "shot": (
        "Using the numbers {nums}, write an arithmetic expression that equals {target}. "
        "Use each number exactly once, with only +, -, *, / and parentheses. "
        "First reason step by step: try candidate expressions and check their values. "
        "Then give only the final expression inside <answer> </answer> tags, for example <answer>(1 + 2) / 3</answer>."
        "\n\nExample of the format, for the numbers [2, 9, 30, 44] and target 37:\n"
        "(44 + 30) - (9 * 2) = 74 - 18 = 56. No.\n"
        "(44 - 30) + (9 * 2) = 14 + 18 = 32. No.\n"
        "(44 - 30) * 2 + 9 = 28 + 9 = 37. Yes.\n"
        "<answer>(44 - 30) * 2 + 9</answer>"
    ),
}
DEFAULT_PROMPT = "reason"

# Outcomes of verify(), from worst to best. Everything from WRONG_NUMBERS on is a well-formed expression.
NO_ANSWER, MALFORMED, WRONG_NUMBERS, DIV_BY_ZERO, WRONG_VALUE, CORRECT = OUTCOMES = (
    "no_answer", "malformed", "wrong_numbers", "div_by_zero", "wrong_value", "correct")
WELL_FORMED = frozenset(OUTCOMES[2:])

_ANSWER = re.compile(r"<answer>((?:(?!<answer>).)*?)</answer>", re.DOTALL)  # an unclosed earlier tag does not swallow
_CHARS = re.compile(r"[0-9+\-*/()\s]+")
_BINOPS = {ast.Add: Fraction.__add__, ast.Sub: Fraction.__sub__, ast.Mult: Fraction.__mul__,
           ast.Div: Fraction.__truediv__}


def build_messages(nums, target, style=DEFAULT_PROMPT):
    return [{"role": "user", "content": PROMPTS[style].format(nums=list(nums), target=target)}]


def problem_key(nums, target):
    """Rows that differ only in the order of nums are the same problem."""
    return tuple(sorted(nums)), target


def _literals(node):
    """Integer literals of a whitelisted expression tree, or None if any other node appears."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return [node.value]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _literals(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _literals(node.left), _literals(node.right)
        return None if left is None or right is None else left + right
    return None


def _value(node):
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _value(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    return _BINOPS[type(node.op)](_value(node.left), _value(node.right))


def extract_answer(completion):
    found = _ANSWER.findall(completion)
    return found[-1].strip() if found else None


def _last_boxed(completion):
    """Content of the last \\boxed{...}, braces matched, or None."""
    start = completion.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 0, start + len("\\boxed")
    for j in range(i, len(completion)):
        depth += {"{": 1, "}": -1}.get(completion[j], 0)
        if depth == 0:
            return completion[i + 1: j]
    return None


_LATEX_OPS = [("\\times", "*"), ("\\cdot", "*"), ("×", "*"), ("·", "*"), ("⋅", "*"), ("\\div", "/"), ("÷", "/"),
              ("\\left", ""), ("\\right", ""), ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", "")]
_X_TIMES = re.compile(r"(?<=[\d)\s])[xX](?=[\s\d(])")
_NUMBER = re.compile(r"\s*-?\d+(?:\.\d+)?\s*")


def normalize_lenient(expr):
    """Map the common near-misses of the base model onto a bare expression (evaluation only)."""
    for a, b in _LATEX_OPS:
        expr = expr.replace(a, b)
    expr = _X_TIMES.sub("*", expr.replace("$", "").replace("{", "(").replace("}", ")"))
    expr = expr.strip().strip("*").strip().rstrip("\\.").strip()
    sides = [part for part in expr.split("=") if not _NUMBER.fullmatch(part)]  # "expr = 70" or "70 = expr"
    return sides[0].strip() if len(sides) == 1 and "=" in expr else expr


def final_expression(completion, lenient=False):
    """The answer text verify() scores: the last <answer> block, or for lenient also the last \\boxed{}, normalized."""
    expr = extract_answer(completion)
    if lenient:
        expr = expr if expr is not None else _last_boxed(completion)
        expr = None if expr is None else normalize_lenient(expr)
    return expr


def parse_expression(expr):
    """The expression tree verify() evaluates (the text must already pass its character check)."""
    return ast.parse(" ".join(expr.split()), mode="eval").body


def verify(completion, nums, target, lenient=False):
    """Classify one completion; returns one of OUTCOMES. The reward is the strict outcome == CORRECT."""
    expr = final_expression(completion, lenient)
    if expr is None:
        return NO_ANSWER
    if not _CHARS.fullmatch(expr):
        return MALFORMED
    try:
        tree = parse_expression(expr)
        literals = _literals(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return MALFORMED
    if literals is None:
        return MALFORMED
    if Counter(literals) != Counter(nums):
        return WRONG_NUMBERS
    try:
        value = _value(tree)
    except ZeroDivisionError:
        return DIV_BY_ZERO
    except RecursionError:
        return MALFORMED
    return CORRECT if value == target else WRONG_VALUE


def completion_text(completion):
    """TRL passes conversational completions as [{"role": "assistant", "content": ...}]."""
    return completion if isinstance(completion, str) else completion[-1]["content"]


def countdown_reward(completions, nums, target, log_metric=None, **_):
    """TRL reward function: 1.0 for a correct expression, else 0.0. Logs the outcome mix of each batch."""
    outcomes = [verify(completion_text(c), n, t) for c, n, t in zip(completions, nums, target, strict=True)]
    if log_metric is not None:
        counts = Counter(outcomes)
        for o in OUTCOMES:
            log_metric(f"countdown/{o}", counts[o] / len(outcomes))
    return [float(o == CORRECT) for o in outcomes]


def load_rows(data_root):
    table = pq.read_table(Path(data_root) / COUNTDOWN_PARQUET, columns=["nums", "target"])
    return [{"index": i, "nums": n, "target": t}
            for i, (n, t) in enumerate(zip(table.column("nums").to_pylist(), table.column("target").to_pylist()))]


def load_eval(path=EVAL_SPLIT):
    with open(path) as f:
        return [json.loads(line) for line in f]


def split_sha256(meta=None):
    """sha256 of the problem file behind a counts.json of sample_eval.py; None, or a counts.json from before the
    field existed, stands for the fixed eval split."""
    recorded = ((meta or {}).get("eval_split") or {}).get("sha256")
    return recorded or hashlib.sha256(EVAL_SPLIT.read_bytes()).hexdigest()


def fixed_split_only(meta, tag):
    """Stop unless the eval behind this counts.json was sampled on the fixed eval split. sample_eval.py --eval-file
    samples other problems under the same indices (a target-swap twin keeps the index of its original), so whatever
    is looked up by eval index (nums and target in load_eval(), the guessing floor, the template nulls) would be
    another problem's."""
    if split_sha256(meta) != split_sha256():
        raise SystemExit(f"{tag} was sampled on {meta['eval_split'].get('path')}, not on the fixed eval split "
                         f"{EVAL_SPLIT.name}: its eval indices stand for other problems")


def train_rows(rows, eval_problems):
    """All rows except those that are the same problem as an eval problem (in any number order)."""
    held_out = {problem_key(p["nums"], p["target"]) for p in eval_problems}
    return [r for r in rows if problem_key(r["nums"], r["target"]) not in held_out]
