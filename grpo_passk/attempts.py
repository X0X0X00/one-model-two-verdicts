"""The internal search of a reasoning completion: which full candidate expressions it writes down, and what it claims.

With the "reason" prompt the model writes several candidates and checks them before it commits to one answer. An
attempt is a maximal arithmetic substring of the completion whose integer literals are exactly the problem's numbers
(as a multiset), after the LaTeX and markdown of the base model are mapped to plain operators. Partial steps such as
"71 - 34 = 37" use only some of the numbers and are not attempts. The final <answer> (or \\boxed) block is scanned
too, so a bare one-shot answer is one attempt.

Attempts are deduplicated by a canonical form that reorders and regroups + / - chains and * / / chains, so
"(71 - 57) + 34", "34 + 71 - 57" and "71 - (57 - 34)" are one attempt. They keep the order of first appearance.

A claim is "expr = v" or a chain "expr = a + b = v" (also with ≈) right after an attempt, where v is a number and
not a question ("= 48?"). It is
correct when v is the attempt's exact value; a decimal or ≈ claim may be off by one unit in its last digit, so
63 / 53 ≈ 1.19 counts. A false success claim says v = target when the attempt's value is not the target.

Two extractors, chosen by the extractor argument ("v1" is the default, and its output is the one above, unchanged):
- v1: full expressions only, as described above.
- v2: v1 plus chains of partial steps folded into one candidate, the "stepwise" attempts of docs/annotation_guide.md.
  A partial step is an arithmetic expression with two or more integer literals that is not a full expression and not
  the right-hand side of an equation ("= 36 * 7" continues the equation before it). Each literal is read as a given
  number or, when it equals the claimed value of an earlier step ("71 - 34 = 37, then 37 + 57 = 94"), as that step's
  expression; a reading may use each given number at most as often as the problem gives it. Of the readings, the one
  that uses the most given numbers wins, then the one with the most recent earlier steps. A step that ends up using
  every number exactly once, through at least one earlier step, is a candidate: (71 - 34) + 57, spelled by
  ast.unparse, with the step's own claim ("= 94") as its claim. A step that uses only some numbers and claims a value
  becomes an earlier step for the ones after it. The check of a full expression already written ("Try (71 - 34) - 57:
  71 - 34 = 37, 37 - 57 = -20") folds to the same canonical form, so it is not a new candidate. In v2 every attempt
  also has chain: True when its first appearance is such a folded chain.
  Limits: a step written as a running total on the right of "=" ("71 - 52 = 19 + 29 = 48") is not read, decimals do
  not chain, and an earlier result that equals a later number by coincidence is read as the chain.
"""
import ast
import itertools
import re
from collections import Counter
from fractions import Fraction

from grpo_passk.countdown import _last_boxed, _literals, _value, final_expression, verify

EXTRACTORS = ("v1", "v2")
_RECENT = 2      # v2: of the earlier steps that claim a literal's value, the most recent _RECENT are tried
_MAX_LEAVES = 6  # v2: a longer expression is not a partial step of a chain

_REPLACE = [("\\\\", "\n"), ("\\left", ""), ("\\right", ""), ("\\(", " "), ("\\)", " "), ("\\[", " "), ("\\]", " "),
            ("\\times", "*"), ("\\cdot", "*"), ("\\ast", "*"), ("×", "*"), ("·", "*"), ("⋅", "*"), ("∗", "*"),
            ("\\div", "/"), ("÷", "/"), ("−", "-"), ("\\approx", "≈"), ("$", " "), ("&", " ")]
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SPACING = re.compile(r"\\[,;:! ]")
_COMMAND = re.compile(r"\\[a-zA-Z]+")
_BOLD = re.compile(r"\*{2,}")
_X_TIMES = re.compile(r"(?<=[\d)])(\s*)[xX](\s*)(?=[\d(])")
_EMPTY_PARENS = re.compile(r"\(\s*\)")

_RUN = re.compile(r"[0-9+\-*/() \t]+")      # no newline: an attempt sits on one line
_INT = re.compile(r"\d+")
_LEAD = re.compile(r"(?:\s|[*/+]|-(?=\s))*")  # "- 71 - 57 + 34" is a bullet, "-71" a sign
_EQ = re.compile(r"\s*([=≈])")
_ELEMENT = re.compile(r"[^=≈\n]*")
_ARITH = re.compile(r"[0-9+\-*/(). \t]+")
_NUMBER = re.compile(r"[ \t]*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?)(?:\.{2,}|…)?[ \t]*"
                     r"(?:$|(?=[^-+*/(\d\s])|(?=\(\s*[^\W\d_]))")  # "= 21 (too low)" is a claim, "= 2 (3 + 4)" is not
_FINAL = "\x01"
_STOP = re.compile(r"\.(?!\d)")  # a full stop, not a decimal point


def normalize(text):
    """Plain operators for LaTeX (\\times, \\div, \\frac{a}{b}), unicode and markdown bold; other commands break runs."""
    for a, b in _REPLACE:
        text = text.replace(a, b)
    while (new := _FRAC.sub(r"((\1)/(\2))", text)) != text:
        text = new
    text = _COMMAND.sub(" ; ", _SPACING.sub(" ", text)).replace("{", "(").replace("}", ")")
    return _EMPTY_PARENS.sub(" ", _X_TIMES.sub(r"\1*\2", _BOLD.sub(" ", text)))


def canonical(node):
    """Key of an expression tree that is the same under reordering and regrouping of + - chains and * / chains."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return canonical(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        parts = sorted(_chain(node, 1, ast.Mult, ast.Div))
        return "(" + " ".join(("*" if s > 0 else "/") + k for k, s in parts) + ")"
    parts = sorted(_chain(node, 1, ast.Add, ast.Sub))
    return "[" + " ".join(("+" if s > 0 else "-") + k for k, s in parts) + "]"


def _chain(node, sign, same, inverse):
    if isinstance(node, ast.BinOp) and isinstance(node.op, (same, inverse)):
        right = sign if isinstance(node.op, same) else -sign
        return _chain(node.left, sign, same, inverse) + _chain(node.right, right, same, inverse)
    if same is ast.Add and isinstance(node, ast.UnaryOp):
        return _chain(node.operand, sign if isinstance(node.op, ast.UAdd) else -sign, same, inverse)
    return [(canonical(node), sign)]


def _pieces(run):
    """(offset, piece) of a run cut at its unmatched parentheses."""
    cuts, stack = [], []
    for i, ch in enumerate(run):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                cuts.append(i)
    start = 0
    for cut in sorted(cuts + stack) + [len(run)]:
        yield start, run[start:cut]
        start = cut + 1


def _in_decimal(text, start, end):
    """Whether the run text[start:end] begins or ends inside a decimal such as 4.5."""
    return (text[start].isdigit() and text[start - 1: start] == "." and text[start - 2: start - 1].isdigit()) or \
        (text[end - 1].isdigit() and text[end: end + 1] == "." and text[end + 1: end + 2].isdigit())


def _occurrences(text, nums):
    """(start, end, expression text, tree, canonical key) of every full expression over nums in normalized text."""
    need = Counter(nums)
    for m in _RUN.finditer(text):
        run = m.group()
        if len(_INT.findall(run)) < len(nums) or _in_decimal(text, m.start(), m.end()):
            continue
        for offset, piece in _pieces(run):
            lead = _LEAD.match(piece).end()
            expr = piece[lead:].rstrip(" \t+-*/")
            if Counter(map(int, _INT.findall(expr))) != need:
                continue
            try:
                tree = ast.parse(expr, mode="eval").body
                literals = _literals(tree)
                key = literals is not None and Counter(literals) == need and canonical(tree)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            if key:
                start = m.start() + offset + lead
                yield start, start + len(expr), " ".join(expr.split()), tree, key


def _after_equals(text, start):
    """Whether the last non-blank character before position start is "=" or "≈"."""
    i = start - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    return i >= 0 and text[i] in "=≈"


def _steps(text, nums):
    """(start, end, tree) of every partial step in normalized text (v2): an expression with two or more integer
    literals that is not a full expression over nums and not the right-hand side of an equation."""
    need = Counter(nums)
    for m in _RUN.finditer(text):
        run = m.group()
        if len(_INT.findall(run)) < 2 or _in_decimal(text, m.start(), m.end()):
            continue
        for offset, piece in _pieces(run):
            lead = _LEAD.match(piece).end()
            expr = piece[lead:].rstrip(" \t+-*/")
            ints = _INT.findall(expr)
            if not 2 <= len(ints) <= _MAX_LEAVES or Counter(map(int, ints)) == need:
                continue
            start = m.start() + offset + lead
            if _after_equals(text, start):
                continue
            try:
                tree = ast.parse(expr, mode="eval").body
                if _literals(tree) is None:
                    continue
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            yield start, start + len(expr), tree


def _leaves(node):
    """(literal, negated) of each integer literal in the order _rebuild visits them; negated: right under a minus."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return [(node.operand.value, True)]
    if isinstance(node, ast.Constant):
        return [(node.value, False)]
    if isinstance(node, ast.UnaryOp):
        return _leaves(node.operand)
    return _leaves(node.left) + _leaves(node.right)


def _rebuild(node, choices):
    """A copy of node with each literal replaced as choices says: (kind, tree) per literal, in _leaves order, kind
    "keep" (the given number), "inner" (the literal becomes tree) or "whole" (-literal becomes tree)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        kind, tree = next(choices)
        return tree if kind == "whole" else ast.UnaryOp(op=ast.USub(), operand=tree) if kind == "inner" else node
    if isinstance(node, ast.Constant):
        kind, tree = next(choices)
        return tree if kind == "inner" else node
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_rebuild(node.operand, choices))
    return ast.BinOp(left=_rebuild(node.left, choices), op=node.op, right=_rebuild(node.right, choices))


def _fold(tree, need, earlier):
    """(folded tree, Counter of the given numbers it uses, used an earlier step) of the best reading of a partial step,
    or None when no reading stays within the given numbers. earlier: the earlier steps, oldest first."""
    options = []
    for literal, negated in _leaves(tree):
        opts = [("keep", None, Counter([literal]), 0)] if literal in need else []
        for kind, value in (("inner", literal), ("whole", -literal)) if negated else (("inner", literal),):
            found = [(i, e) for i, e in enumerate(earlier) if e["claimed"] == value][-_RECENT:]
            opts += [(kind, e["tree"], e["used"], i + 1) for i, e in found]
        if not opts:
            return None
        options.append(opts)
    best = None
    for combo in itertools.product(*options):
        used = sum((o[2] for o in combo), Counter())
        if any(used[x] > need[x] for x in used):
            continue
        score = (sum(used.values()), sum(o[3] for o in combo))
        if best is None or score > best[0]:
            best = score, combo, used
    if best is None:
        return None
    _, combo, used = best
    folded = _rebuild(tree, iter([(o[0], o[1]) for o in combo]))
    return folded, used, any(o[0] != "keep" for o in combo)


def _chains(text, nums):
    """(start, end, expression text, tree, canonical key) of every chain of partial steps that folds into a full
    expression over nums (v2); start and end are those of the step that completes it."""
    need, earlier = Counter(nums), []
    for start, end, tree in _steps(text, nums):
        found = _fold(tree, need, earlier)
        if found is None:
            continue
        folded, used, chained = found
        if used == need:
            if chained:
                yield start, end, ast.unparse(folded), folded, canonical(folded)
            continue
        claim = _claim(text, end, sentences=True)
        if claim is not None:
            earlier.append({"claimed": claim[0], "tree": folded, "used": used})


def _claim(text, pos, sentences=False):
    """(claimed value, decimals, approximate) of "= ... = v" right after position pos, or None.

    The chain may go on at the next line ("= (-1) + 91\\n= 90", display math), but not after a bare number. With
    sentences (v2's partial steps), not past a full stop either: "71 - 52 = 19. 19 + 29 + 3 = 51" claims 19."""
    approx = False
    while m := _EQ.match(text, pos):
        approx |= m.group(1) == "≈"
        element = _ELEMENT.match(text, m.end()).group()
        pos = m.end() + len(element)
        number = _NUMBER.match(element)
        if _ARITH.fullmatch(element) and (text[pos: pos + 1] in ("=", "≈") or number is None and _EQ.match(text, pos)) \
                and not (sentences and _STOP.search(element)):
            continue
        if number is None or element[number.end():].lstrip().startswith("?"):  # "= 48?" asks, it does not claim
            return None
        return Fraction(number.group(1).replace(",", "")), len(number.group(2) or ""), approx
    return None


def _final_block(completion):
    """(start, content) of the final answer: the last <answer>...</answer>, else the last \\boxed{}; or None.

    Unlike countdown.extract_answer, an unclosed <answer> earlier in the text does not swallow the last block.
    """
    end = completion.rfind("</answer>")
    start = completion.rfind("<answer>", 0, end) if end >= 0 else -1
    if start >= 0:
        return start, completion[start + len("<answer>"): end]
    boxed = _last_boxed(completion)
    return None if boxed is None else (completion.rfind("\\boxed{"), boxed)


def extract_attempts(completion, nums, target, extractor="v1"):
    """Distinct full expressions over nums in the completion, in order of first appearance.

    Each is a dict: text (first spelling), key (canonical form), value (Fraction, None after a division by zero),
    hit (value == target), before_final (first written before the final answer block, or there is no such block),
    claims (distinct claimed values: claimed, correct, false_target); with extractor "v2" also chain (first appears as
    a folded chain of partial steps).
    """
    return _extract(completion, nums, target, extractor)[0]


def _extract(completion, nums, target, extractor="v1"):
    """(attempts as extract_attempts returns them, the number of times candidates are written, repeats included)."""
    if extractor not in EXTRACTORS:
        raise ValueError(f"extractor must be one of {EXTRACTORS}, got {extractor!r}")
    final = _final_block(completion)
    if final is not None:
        completion = completion[:final[0]] + _FINAL + completion[final[0]:]
    text = normalize(completion)
    final_pos = text.find(_FINAL) if final is not None else len(text)
    found = [(o, False) for o in _occurrences(text, nums)]
    if extractor == "v2":  # merged in text order; a stable sort keeps a full expression before a chain at one place
        found = sorted(found + [(o, True) for o in _chains(text, nums)], key=lambda x: x[0][0])
    attempts = {}
    for (start, end, expr, tree, key), chain in found:
        if key not in attempts:
            try:
                value = _value(tree)
            except (ZeroDivisionError, RecursionError):
                value = None
            attempts[key] = {"text": expr, "key": key, "value": value, "hit": value == target,
                             "before_final": start < final_pos, "claims": []}
            if extractor == "v2":
                attempts[key]["chain"] = chain
        a = attempts[key]
        claim = _claim(text, end, sentences=chain)
        if claim is None or any(c["claimed"] == claim[0] for c in a["claims"]):
            continue
        claimed, decimals, approx = claim
        exact = not decimals and not approx
        correct = a["value"] is not None and (
            a["value"] == claimed if exact else abs(a["value"] - claimed) < Fraction(1, 10 ** decimals))
        a["claims"].append({"claimed": claimed, "correct": correct,
                            "false_target": claimed == target and a["value"] != target})
    return list(attempts.values()), len(found)


def final_key(completion, nums):
    """Canonical form of the final answer block's expression, or None if it holds no full expression over nums."""
    final = _final_block(completion)
    found = [] if final is None else list(_occurrences(normalize(final[1]), nums))
    return found[-1][4] if found else None


def summarize_completion(completion, nums, target, extractor="v1"):
    """Per-completion counts for the attempts analysis, and the candidates in order (keys, hit and chain flags)."""
    attempts, mentions = _extract(completion, nums, target, extractor)
    claims = [c for a in attempts for c in a["claims"]]
    final = final_key(completion, nums)
    hits = [i for i, a in enumerate(attempts) if a["hit"]]
    return {
        "n_attempts": len(attempts),
        "n_hits": len(hits),
        "any_hit": bool(hits),
        "first_hit": hits[0] if hits else None,
        "outcome": verify(completion, nums, target),
        "outcome_lenient": verify(completion, nums, target, lenient=True),
        "final_in_attempts": final is not None,
        "final_tried_before": any(a["key"] == final and a["before_final"] for a in attempts),
        "n_claims": len(claims),
        "n_claims_correct": sum(c["correct"] for c in claims),
        "n_false_success": sum(c["false_target"] for c in claims),
        "false_success_claim": any(c["false_target"] for c in claims),
        "n_distinct": len(attempts),
        "n_mentions": mentions,
        "keys": [a["key"] for a in attempts],
        "hits": [a["hit"] for a in attempts],
        "chains": [a.get("chain", False) for a in attempts],
    }


def final_answer_strings(completions, lenient=False):
    """The final answer of each completion as verify() reads it (countdown.final_expression: the last <answer> block,
    lenient also the last boxed), with all whitespace removed, or None without one. The one definition of "distinct
    final answers per problem" (decision rule 6): the distinct strings among the n samples of a problem, valid or not,
    with the median taken over all problems (a problem without an answer counts 0). dynamics.py --answers,
    direct_shapes.py (answer_strings) and search_diversity.py (final_answers_distinct) all count it this way."""
    out = []
    for text in completions:
        expr = final_expression(text, lenient=lenient)
        out.append(None if expr is None else "".join(expr.split()))
    return out
