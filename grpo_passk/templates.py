"""Target-blind guessers that know which expression shapes solve Countdown problems.

The guessing floor (floor.py) draws uniformly over all expressions. Countdown's targets are far from uniform over
shapes: "smallest - middle + largest" alone solves 30% of the 3-number eval problems. A model can learn such shapes
without reading the target, so above-luck coverage is also tested against two stronger nulls that never see the
target.

A template is an expression with each number replaced by its slot: the number's rank among the problem's numbers
sorted ascending ("rank", the default) or its position in the prompt ("position"). Templates are canonical up to
reordering and regrouping of + - chains and * / chains (attempts.canonical): "s2 - s0 + s1" and "s1 + (s2 - s0)"
are one template. When a number repeats, the slot of each copy is ambiguous, and an answer splits its weight evenly
over the possible assignments.

- Prior null (template_prior.py, the same for every model): draw a template with probability proportional to the
  share of training problems it solves, then fill in the problem's numbers. Its hit rate on problem x is the prior
  mass of the templates that solve x. Also reported is the greedy list: the k templates that together solve the
  most training problems, i.e. the coverage of k distinct target-blind guesses.
- Own-template null (template_null.py, per model): draw a template from the model's own valid final answers on the
  other problems with the same number count (each problem weighted equally, x left out), then fill in x's numbers.
"""
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
from math import exp, log

import numpy as np

from grpo_passk.attempts import canonical
from grpo_passk.countdown import _literals, parse_expression

SLOTS = ("rank", "position")
_TOL = 1e-9  # targets are integers and numbers are at most 100, so a miss is at least 1e-6 away from the target


def slot_values(nums, slots="rank"):
    """The value in each slot: nums sorted ascending (rank) or as given (position)."""
    if slots not in SLOTS:
        raise ValueError(f"slots must be one of {SLOTS}, got {slots!r}")
    return sorted(nums) if slots == "rank" else list(nums)


def show(tree):
    """Readable text of a template tree: s0 - s1 + s2."""
    return ast.unparse(tree).replace("'", "")


class _Fill(ast.NodeTransformer):
    """Replace the integer literals, left to right, by Constant("s<slot>")."""

    def __init__(self, slots):
        self.slots = iter(slots)

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(f"s{next(self.slots)}"), node)


def templates(tree, nums, slots="rank"):
    """[(weight, key, template tree)] of one valid answer tree over nums; the weights sum to 1."""
    literals, values = _literals(tree), slot_values(nums, slots)
    if literals is None or Counter(literals) != Counter(values):
        raise ValueError("the answer must use exactly the problem's numbers")
    groups = defaultdict(list)  # value -> its slots
    for s, v in enumerate(values):
        groups[v].append(s)
    order = sorted(groups)
    filled = []
    for choice in product(*(permutations(groups[v]) for v in order)):
        queue = {v: list(c) for v, c in zip(order, choice)}
        filled.append(_Fill([queue[v].pop(0) for v in literals]).visit(ast.parse(ast.unparse(tree), mode="eval").body))
    keys, first = Counter(), {}
    for t in filled:
        keys[k := canonical(t)] += 1
        first.setdefault(k, t)
    return [(c / len(filled), k, first[k]) for k, c in keys.items()]


def _shapes(leaves):
    """Every fully parenthesized text over the leaf strings in this order with binary + - * /."""
    if len(leaves) == 1:
        yield leaves[0]
        return
    for i in range(1, len(leaves)):
        for left in _shapes(leaves[:i]):
            for right in _shapes(leaves[i:]):
                for op in "+-*/":
                    yield f"({left} {op} {right})"


def all_templates(width):
    """[(key, tree)] of every distinct template over s0..s{width-1} (the floor's expressions in slot form)."""
    out = {}
    for order in permutations(range(width)):
        for text in _shapes([f"'s{i}'" for i in order]):
            tree = ast.parse(text, mode="eval").body
            out.setdefault(canonical(tree), tree)
    return sorted(out.items())


def _code(node):
    """Python source of a template tree over the names s0, s1, ..."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        return f"({'-' if isinstance(node.op, ast.USub) else '+'}{_code(node.operand)})"
    op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
    return f"({_code(node.left)} {op} {_code(node.right)})"


def _lambda(tree, width):
    return eval(f"lambda {', '.join(f's{i}' for i in range(width))}: {_code(tree)}")  # noqa: S307 (own trees only)


def compile_template(tree, width):
    """f(values) -> exact Fraction, or None after a division by zero."""
    fn = _lambda(tree, width)

    def evaluate(values):
        try:
            return fn(*map(Fraction, values))
        except ZeroDivisionError:
            return None
    return evaluate


def hit_matrix(trees, values, targets):
    """bool [templates, problems]: does template t, filled with a problem's slot values, equal its target?

    values: [problems, width] slot values; vectorized in float64 (exact enough, see _TOL).
    """
    values, targets = np.asarray(values, dtype=float), np.asarray(targets, dtype=float)
    cols = [values[:, i] for i in range(values.shape[1])]
    out = np.zeros((len(trees), len(targets)), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for j, tree in enumerate(trees):
            out[j] = np.abs(_lambda(tree, values.shape[1])(*cols) - targets) < _TOL
    return out


def prior_weights(train_hits):
    """Template probabilities proportional to the share of training problems each solves."""
    solves = train_hits.mean(axis=1)
    return solves / solves.sum()


def greedy_list(train_hits, k):
    """Row indices of up to k templates chosen one at a time to solve the most training problems not yet solved."""
    covered, order = np.zeros(train_hits.shape[1], dtype=bool), []
    for _ in range(k):
        gain = (train_hits & ~covered).sum(axis=1)
        j = int(gain.argmax())
        if gain[j] == 0:
            break
        order.append(j)
        covered |= train_hits[j]
    return order


def null_rates(problems, slots="rank"):
    """Own-template null per problem.

    problems: dicts with index, nums, target and answers (the texts of the valid final answers, as
    countdown.final_expression returns them). Problems are pooled by number count. Returns ({index: rate or None},
    {n_nums: summary}); the rate is None when no other problem with the same number count has a valid answer.
    """
    rates, summary = {}, {}
    by_count = defaultdict(list)
    for p in problems:
        by_count[len(p["nums"])].append(p)
    for width, group in sorted(by_count.items()):
        dist, trees = {}, {}
        for p in group:
            mass = Counter()
            for text, count in Counter(p["answers"]).items():
                for w, key, t in templates(parse_expression(text), p["nums"], slots):
                    mass[key] += w * count / len(p["answers"])
                    trees.setdefault(key, t)
            dist[p["index"]] = mass
        total = Counter()
        for mass in dist.values():
            total.update(mass)
        keys = sorted(total)
        fns = [compile_template(trees[k], width) for k in keys]
        answered = sum(bool(m) for m in dist.values())
        solves = Counter()
        for p in group:
            values, own = slot_values(p["nums"], slots), dist[p["index"]]
            hit = [k for k, f in zip(keys, fns) if f(values) == p["target"]]
            solves.update(hit)
            others = answered - bool(own)
            rates[p["index"]] = sum(total[k] - own[k] for k in hit) / others if others else None
        top = sorted(keys, key=lambda k: -total[k])[:10]
        summary[width] = {
            "problems": len(group), "problems_with_valid": answered, "templates": len(keys),
            "effective_templates": effective_number(list(total.values())),
            "top": [{"template": show(trees[k]), "key": k, "share": total[k] / answered,
                     "solves": solves[k] / len(group)} for k in top],
        }
    return rates, summary


def effective_number(weights):
    """exp(entropy) of nonnegative weights: how many equally used templates would have the same spread."""
    w = np.asarray(weights, dtype=float)
    w = w[w > 0] / w.sum() if w.sum() > 0 else w[:0]
    return float(exp(-sum(x * log(x) for x in w))) if w.size else 0.0
