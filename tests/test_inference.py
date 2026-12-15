"""grpo_passk/inference.py: t, beta and binomial bounds, hypergeometric tails, Holm, BH, the split-half expectation."""
import itertools
from math import comb

import numpy as np
import pytest

from grpo_passk import inference, passk

# two-sided 95% critical values of Student's t (any printed table)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262, 30: 2.042, 120: 1.980}


@pytest.mark.parametrize("df,crit", sorted(T975.items()))
def test_t_ppf_matches_table(df, crit):
    assert inference.t_ppf(0.975, df) == pytest.approx(crit, abs=1e-3)
    assert inference.t_ppf(0.025, df) == pytest.approx(-crit, abs=1e-3)
    assert inference.t_two_sided_p(inference.t_ppf(0.975, df), df) == pytest.approx(0.05, abs=1e-9)


def test_t_cdf_symmetry_and_cauchy():
    for t in (0.3, 1.0, 2.5):
        assert inference.t_cdf(t, 7) + inference.t_cdf(-t, 7) == pytest.approx(1.0, abs=1e-12)
        # df = 1 is the Cauchy distribution: F(t) = 1/2 + atan(t) / pi
        assert inference.t_cdf(t, 1) == pytest.approx(0.5 + np.arctan(t) / np.pi, abs=1e-12)
    assert inference.t_cdf(0.0, 3) == pytest.approx(0.5)
    # large df tends to the normal: P(|Z| > 1.959964) = 0.05
    assert inference.t_two_sided_p(1.959964, 10 ** 6) == pytest.approx(0.05, abs=1e-5)


def test_betainc_closed_forms():
    for x in (0.01, 0.3, 0.7, 0.99):
        assert inference.betainc(1, 1, x) == pytest.approx(x, abs=1e-12)
        assert inference.betainc(3, 1, x) == pytest.approx(x ** 3, abs=1e-12)
        assert inference.betainc(1, 4, x) == pytest.approx(1 - (1 - x) ** 4, abs=1e-12)
    assert inference.betainc(2, 2, 0.0) == 0.0 and inference.betainc(2, 2, 1.0) == 1.0


def test_betainc_is_the_binomial_tail():
    # P(Binomial(n, p) >= k) = I_p(k, n - k + 1)
    for n, p in ((10, 0.3), (40, 0.05), (200, 0.5)):
        for k in range(1, n + 1, max(1, n // 7)):
            assert inference.betainc(k, n - k + 1, p) == pytest.approx(float(passk.binom_sf(k, n, p)), abs=1e-10)


def test_beta_ppf_inverts_betainc():
    for a, b, q in ((0.5, 0.5, 0.2), (3, 7, 0.95), (50, 2, 0.01)):
        assert inference.betainc(a, b, inference.beta_ppf(q, a, b)) == pytest.approx(q, abs=1e-10)


def test_clopper_pearson_bounds():
    n = 2048
    assert inference.binom_upper(0, n) == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-9)
    assert inference.binom_lower(7, 7) == pytest.approx(0.05 ** (1 / 7), rel=1e-9)
    assert inference.binom_lower(0, 9) == 0.0 and inference.binom_upper(9, 9) == 1.0
    # the lower bound is where the upper tail of the binomial equals alpha
    lo = inference.binom_lower(12, 40)
    assert float(passk.binom_sf(12, 40, lo)) == pytest.approx(0.05, abs=1e-9)
    hi = inference.binom_upper(12, 40)
    assert 1 - float(passk.binom_sf(13, 40, hi)) == pytest.approx(0.05, abs=1e-9)
    rule3, exact = inference.zero_bound(1000)
    assert rule3 == 0.003 and exact == pytest.approx(0.002991, abs=1e-6)


def brute_hypergeom(x, total, good, draws):
    pmf = {j: comb(good, j) * comb(total - good, draws - j) / comb(total, draws) for j in range(draws + 1)}
    return sum(v for j, v in pmf.items() if j <= x), sum(v for j, v in pmf.items() if j >= x)


def test_hypergeom_tails_match_brute_force():
    for total, good, draws in ((20, 7, 12), (12, 0, 5), (12, 12, 5), (30, 4, 15)):
        xs = np.arange(0, draws + 1)
        low, high = inference.hypergeom_tails(xs, total, good, draws)
        for x, lo_, hi_ in zip(xs, low, high):
            blo, bhi = brute_hypergeom(int(x), total, good, draws)
            assert lo_ == pytest.approx(blo, abs=1e-12) and hi_ == pytest.approx(bhi, abs=1e-12)


def test_exact_two_counts_is_fisher():
    # 5 of 10 against 0 of 10: P = C(10, 5) / C(20, 5) that all 5 hits fall in group 1
    up, down = inference.exact_two_counts(5, 10, 0, 10)
    assert float(up) == pytest.approx(comb(10, 5) / comb(20, 5)) and float(down) == pytest.approx(1.0)
    # equal counts: neither one-sided p is small, and they are mirror images when the groups swap
    up, down = inference.exact_two_counts([3, 40], [256, 2048], [3, 40], [256, 2048])
    assert (up > 0.5).all() and (down > 0.5).all()
    a, b = inference.exact_two_counts(9, 256, 2, 256)
    c, d = inference.exact_two_counts(2, 256, 9, 256)
    assert float(a) == pytest.approx(float(d)) and float(b) == pytest.approx(float(c))


def test_rate_ratio_lower():
    # c2 = 0: pi_L = alpha ** (1 / c1); equal n so the ratio bound is pi_L / (1 - pi_L)
    pi = 0.05 ** (1 / 5)
    assert inference.rate_ratio_lower(5, 2048, 0, 2048) == pytest.approx(pi / (1 - pi), rel=1e-8)
    assert inference.rate_ratio_lower(5, 1024, 0, 2048) == pytest.approx(2 * pi / (1 - pi), rel=1e-8)
    assert inference.rate_ratio_lower(0, 100, 4, 100) == 0.0
    assert np.isnan(inference.rate_ratio_lower(0, 100, 0, 100))
    # the bound exceeds 1 exactly when the one-sided Fisher p is below alpha (c2 = 0, equal n: p = 2 ** -c1 roughly)
    assert inference.rate_ratio_lower(4, 2048, 0, 2048) < 1 < inference.rate_ratio_lower(5, 2048, 0, 2048)


def test_satterthwaite_df():
    v, d = [0.04, 0.01], [2, 499]
    assert inference.satterthwaite_df(v, d) == pytest.approx(0.05 ** 2 / (0.04 ** 2 / 2 + 0.01 ** 2 / 499))
    # one part only: its own df; both parts equal with equal df: twice that df
    assert inference.satterthwaite_df([0.3, 0.0], [4, 499]) == pytest.approx(4)
    assert inference.satterthwaite_df([0.0, 0.3], [4, 499]) == pytest.approx(499)
    assert inference.satterthwaite_df([1.0, 1.0], [3, 3]) == pytest.approx(6)
    assert np.isnan(inference.satterthwaite_df([0.0, 0.0], [1, 9]))


def test_holm():
    adj = inference.holm([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4 * 0.005, 3 * 0.01, 2 * 0.03, 1 * 0.04, made monotone
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    # a missing p counts as 1 and keeps the family size
    assert inference.holm([0.01, np.nan]) == pytest.approx([0.02, 1.0])
    assert (inference.holm(np.random.default_rng(0).uniform(size=20)) <= 1).all()


def test_benjamini_hochberg():
    p = [0.01, 0.04, 0.03, 0.005]
    rej, adj = inference.benjamini_hochberg(p, 0.05)
    # p_(i) m / i: 0.02, 0.02, 0.04, 0.04 -> all four rejected at 0.05
    assert adj == pytest.approx([0.02, 0.04, 0.04, 0.02]) and rej.all()
    rej, _ = inference.benjamini_hochberg([0.2, 0.5, 0.04, 0.9], 0.05)
    assert not rej.any()
    rej, adj = inference.benjamini_hochberg([])
    assert rej.size == 0


def test_split_half_expected_matches_enumeration():
    # every split of n = 6 samples into two halves of 3: the share where one given half holds every hit
    n = 6
    for c in range(n + 1):
        samples = [1] * c + [0] * (n - c)
        splits = list(itertools.combinations(range(n), n // 2))
        only_first = np.mean([sum(samples[i] for i in half) == c and c > 0 for half in splits])
        assert inference.split_half_expected([c], n) == pytest.approx(only_first, abs=1e-12)
    assert inference.split_half_expected([1, 2, 0, 4], 8) == pytest.approx(4 / 8 + 6 / 28 + 1 / 70)
    with pytest.raises(ValueError):
        inference.split_half_expected([1], 7)


def test_split_half_expected_monte_carlo():
    rng = np.random.default_rng(3)
    n, counts = 64, rng.integers(0, 8, size=200)
    sims = []
    for _ in range(400):
        first = np.array([rng.hypergeometric(c, n - c, n // 2) for c in counts])  # hits in the first half
        sims.append(((first > 0) & (first == counts)).sum())
    assert np.mean(sims) == pytest.approx(inference.split_half_expected(counts, n), rel=0.05)


def test_bootstrap_p():
    assert inference.bootstrap_p(np.full(999, 0.3)) == pytest.approx(2 / 1000)
    assert inference.bootstrap_p(np.linspace(-1, 1, 1001)) == pytest.approx(1.0)
    both = inference.bootstrap_p(np.stack([np.full(99, 1.0), np.full(99, -1.0)], axis=1))
    assert both == pytest.approx([0.02, 0.02])
