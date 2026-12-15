from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from grpo_passk import floor, passk


def test_expression_counts():
    assert floor.count_hits([44, 19, 35], 98)[1] == 192
    assert floor.count_hits([2, 7, 10, 13], 50)[1] == 7680
    assert floor.count_hits([5, 5, 3], 22)[1] == 96              # 3 distinct orders instead of 6
    texts = [t for t, _ in floor.expressions([2, 7, 10, 13])]
    assert len(set(texts)) == len(texts)


def test_floor_hits_by_hand():
    # 2 and 3: 2+3 2-3 2*3 2/3 3+2 3-2 3*2 3/2
    assert sorted(t for t, _ in floor.expressions([2, 3])) == sorted(
        ["2 + 3", "2 - 3", "2 * 3", "2 / 3", "3 + 2", "3 - 2", "3 * 2", "3 / 2"])
    assert floor.count_hits([2, 3], 6) == (2, 8)
    assert floor.count_hits([2, 3], 1) == (1, 8)
    assert floor.count_hits([2, 2], 1) == (1, 4)                  # 2 / 2 once: both orders are the same text
    assert floor.count_hits([3, 3, 1], 100)[0] == 0               # at most (3 + 1) * 3 = 12
    assert floor.pass_at_k(2, 8, 1) == 0.25
    assert floor.pass_at_k(2, 8, 2) == 1 - 0.75 ** 2
    assert floor.pass_at_k(0, 192, 256) == 0.0


def test_pass_at_k_matches_brute_force():
    n = 8
    for c in range(n + 1):
        draws = list(combinations([1] * c + [0] * (n - c), 3))
        assert passk.pass_at_k(c, n, 3) == pytest.approx(sum(any(d) for d in draws) / len(draws))


def test_pass_at_k_edges():
    assert passk.pass_at_k(0, 256, 256) == 0.0
    assert passk.pass_at_k(1, 256, 256) == 1.0
    assert passk.pass_at_k(5, 256, 1) == pytest.approx(5 / 256)
    assert passk.pass_at_k(128, 256, 128) == pytest.approx(1 - comb(128, 128) / comb(256, 128))
    with pytest.raises(ValueError):
        passk.pass_at_k(1, 64, 128)
    assert passk.default_ks(256) == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert passk.default_ks(100) == [1, 2, 4, 8, 16, 32, 64, 100]


def test_crossover_and_gap():
    ks = [1, 2, 4]
    assert passk.crossover([0.1, 0.3, 0.6], [0.2, 0.3, 0.4], ks) == 2
    assert passk.crossover([0.1, 0.2, 0.3], [0.2, 0.3, 0.4], ks) == passk.AHEAD_THROUGHOUT
    base, rl = [0, 1, 4], [2, 0, 4]
    assert passk.se_gap(base, 4, rl, 4) == pytest.approx(2 / 3 - (2 / 4 + 0 + 1) / 3)


def test_solved_sets_and_bins():
    lost, gained = passk.solved_sets([0, 3, 0, 5], [2, 0, 0, 5], 8, 8)
    assert lost.tolist() == [False, True, False, False] and gained.tolist() == [True, False, False, False]
    with pytest.raises(ValueError):
        passk.solved_sets([1], [1], 256, 64)
    bins = passk.bin_by_rate([0, 1 / 256, 1 / 64, 0.1, 1.0], [0, 1 / 64, 1 / 8, 1 / 2, 1])
    assert bins.tolist() == [-1, 0, 0, 1, 3]


def test_bootstrap_is_paired():
    idx = passk.bootstrap_indices(5, 200, seed=0)
    a = np.array([0.1, 0.5, 0.9, 0.2, 0.7])
    lo, hi = passk.bootstrap_ci(a - a, idx)
    assert lo == hi == 0.0                                # identical models: no spread in a paired difference
    lo, hi = passk.bootstrap_ci(a, idx)
    assert lo < a.mean() < hi
    ks = [1, 2]
    stars = passk.bootstrap_crossover(np.array([[0.0, 1.0]] * 5), np.array([[0.5, 0.5]] * 5), ks, idx)
    assert set(stars) == {2}


def test_floor_is_exact_fraction():
    hits, total = 3, 192
    assert floor.pass_at_k(hits, total, 2) == float(1 - (1 - Fraction(3, 192)) ** 2)
