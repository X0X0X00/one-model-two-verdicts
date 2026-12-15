"""Exact pass@k of a uniform random-expression guesser on Countdown.

The guesser draws, with replacement, uniformly from every distinct fully parenthesized expression that uses each
number once with binary + - * /: every distinct order of the numbers x every tree shape x every operator choice.
That is 192 expressions for 3 distinct numbers and 7680 for 4 (fewer when a number repeats). Expressions that divide
by zero stay in the pool and count as misses. Unary minus is left out: it never makes an unsolvable problem solvable,
because a negation can always be moved into a subtraction.

For one problem with h hits out of T expressions, pass@k = 1 - (1 - h/T)^k.
"""
from fractions import Fraction
from itertools import permutations

_OPS = (("+", Fraction.__add__), ("-", Fraction.__sub__), ("*", Fraction.__mul__), ("/", None))


def _trees(leaves):
    """(text, value) for every tree over the leaves in this order; value is None after a division by zero."""
    if len(leaves) == 1:
        yield str(leaves[0]), Fraction(leaves[0])
        return
    for i in range(1, len(leaves)):
        rights = list(_trees(leaves[i:]))
        for lt, lv in _trees(leaves[:i]):
            lt = lt if len(leaves[:i]) == 1 else f"({lt})"
            for rt, rv in rights:
                rt = rt if len(leaves[i:]) == 1 else f"({rt})"
                for sym, fn in _OPS:
                    if lv is None or rv is None:
                        v = None
                    elif fn is None:
                        v = lv / rv if rv else None
                    else:
                        v = fn(lv, rv)
                    yield f"{lt} {sym} {rt}", v


def expressions(nums):
    """Every distinct expression over nums as (text, value)."""
    for order in sorted(set(permutations(nums))):
        yield from _trees(order)


def count_hits(nums, target):
    """(expressions equal to target, all expressions)."""
    hits = total = 0
    for _, v in expressions(nums):
        total += 1
        hits += v == target
    return hits, total


def pass_at_k(hits, total, k):
    """Exact probability that k uniform guesses with replacement include a hit."""
    return float(1 - (1 - Fraction(hits, total)) ** k)
