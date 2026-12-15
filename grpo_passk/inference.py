"""Small exact distributions and multiplicity corrections for the seed and reach reports (no scipy in the venv).

Student t: t_cdf, t_ppf and the two-sided p-value, from the regularized incomplete beta function (continued fraction,
lgamma); beta_ppf inverts it by bisection. Exact binomial bounds (Clopper-Pearson) come from beta_ppf.
Hypergeometric tails give the conditional exact test of two counts (Fisher's test): c1 of n1 against c2 of n2, given
c1 + c2 correct samples in all. rate_ratio_lower bounds p1 / p2 from below with the same conditioning.
holm and benjamini_hochberg adjust a list of p-values; a missing p-value (NaN) counts as 1, so the family keeps its
size.
satterthwaite_df gives the degrees of freedom of a sum of variance estimates (a seed part and a problem part).
split_half_expected is the expected number of problems solved only in one half when the n samples of one model are
split at random into two halves: the noise floor of gained / lost at n / 2 from a single pooled sample.
"""
from math import exp, lgamma, log, log1p

import numpy as np

_TINY = 1e-300


def _betacf(a, b, x):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + aa / c
            c = c if abs(c) > _TINY else _TINY
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b) for a, b > 0."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q, a, b):
    """The x with I_x(a, b) = q, by bisection (I is increasing in x)."""
    if not 0 <= q <= 1:
        raise ValueError(f"need 0 <= q <= 1, got {q}")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return (lo + hi) / 2


def t_cdf(t, df):
    """P(T <= t) for Student's t with df > 0 degrees of freedom."""
    tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_two_sided_p(t, df):
    """P(|T| >= |t|)."""
    return betainc(df / 2, 0.5, df / (df + t * t))


def t_ppf(q, df):
    """The q quantile of Student's t, by bisection on t_cdf (e.g. t_ppf(0.975, 4) = 2.776)."""
    if not 0 < q < 1:
        raise ValueError(f"need 0 < q < 1, got {q}")
    if q < 0.5:
        return -t_ppf(1 - q, df)
    hi = 1.0
    while t_cdf(hi, df) < q:
        hi *= 2
    lo = 0.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return (lo + hi) / 2


def binom_lower(x, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) 1 - alpha lower bound of a binomial rate from x of n."""
    return 0.0 if x <= 0 else beta_ppf(alpha, x, n - x + 1)


def binom_upper(x, n, alpha=0.05):
    """One-sided exact (Clopper-Pearson) 1 - alpha upper bound; for x = 0 it is 1 - alpha ** (1 / n), about 3 / n."""
    return 1.0 if x >= n else beta_ppf(1 - alpha, x + 1, n - x)


def zero_bound(n, alpha=0.05):
    """(rule-of-three bound 3 / n, exact one-sided bound 1 - alpha ** (1 / n)) of a rate with 0 hits in n samples."""
    return 3.0 / n, 1.0 - alpha ** (1.0 / n)


def _log_comb_table(size):
    return np.array([lgamma(i + 1) for i in range(size + 1)])


def hypergeom_tails(x, total, good, draws):
    """(P(X <= x), P(X >= x)) for X ~ Hypergeometric: draws samples without replacement out of total, good of them good.

    Every argument may be an array (broadcast); the pmf is summed over the support in log space with lgamma.
    """
    x, total, good, draws = np.broadcast_arrays(*(np.asarray(v, dtype=int) for v in (x, total, good, draws)))
    if ((good < 0) | (good > total) | (draws < 0) | (draws > total)).any():
        raise ValueError("need 0 <= good <= total and 0 <= draws <= total")
    lg = _log_comb_table(int(total.max(initial=0)))

    def lc(nn, kk):
        return lg[nn] - lg[kk] - lg[nn - kk]

    low, high = np.empty(x.shape), np.empty(x.shape)
    for pos in np.ndindex(x.shape):
        nt, ng, nd, xx = int(total[pos]), int(good[pos]), int(draws[pos]), int(x[pos])
        j = np.arange(max(0, nd - (nt - ng)), min(nd, ng) + 1)
        logp = lc(ng, j) + lc(nt - ng, nd - j) - lc(nt, nd)
        peak = logp.max()
        w = np.exp(logp - peak)
        norm = w.sum()
        low[pos] = min(1.0, w[j <= xx].sum() / norm)
        high[pos] = min(1.0, w[j >= xx].sum() / norm)
    return low, high


def exact_two_counts(c1, n1, c2, n2):
    """One-sided conditional exact p-values (Fisher) per problem: (p that group 1's rate is higher, p that it is lower).

    Given the c1 + c2 correct samples among n1 + n2, the number in group 1 is hypergeometric under equal rates.
    """
    c1, n1, c2, n2 = np.broadcast_arrays(*(np.asarray(v, dtype=int) for v in (c1, n1, c2, n2)))
    low, high = hypergeom_tails(c1, n1 + n2, c1 + c2, n1)
    return high, low


def rate_ratio_lower(c1, n1, c2, n2, alpha=0.05):
    """One-sided 1 - alpha lower bound of p1 / p2, conditional on c1 + c2: c1 ~ Binomial(c1 + c2, pi) with
    pi / (1 - pi) = (p1 / p2) (n1 / n2), so the bound is pi_L / (1 - pi_L) * n2 / n1 with pi_L the exact lower bound.
    0 when c1 = 0; when c2 = 0, pi_L = alpha ** (1 / c1)."""
    if c1 + c2 == 0:
        return float("nan")
    pi = binom_lower(c1, c1 + c2, alpha)
    return float("inf") if pi >= 1 else pi / (1 - pi) * n2 / n1


def satterthwaite_df(variances, dfs):
    """Welch-Satterthwaite degrees of freedom of a sum of independent variance estimates: (sum v)^2 / sum(v^2 / df).
    NaN when every variance is 0."""
    v, d = np.asarray(variances, dtype=float), np.asarray(dfs, dtype=float)
    den = (v ** 2 / d).sum()
    return float(v.sum() ** 2 / den) if den > 0 else float("nan")


def holm(pvalues):
    """Holm-adjusted p-values (step-down, family = all entries); NaN counts as p = 1."""
    p = np.nan_to_num(np.asarray(pvalues, dtype=float), nan=1.0)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj
    return out


def benjamini_hochberg(pvalues, q=0.05):
    """(reject mask, BH-adjusted p-values) at false discovery rate q; NaN counts as p = 1."""
    p = np.nan_to_num(np.asarray(pvalues, dtype=float), nan=1.0)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool), np.zeros(0)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    adj_sorted = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    adj = np.empty(m)
    adj[order] = adj_sorted
    return adj <= q, adj


def split_half_expected(counts, n):
    """Expected number of problems solved in one given half and not in the other, when the n samples of each problem
    (counts[i] correct) are split at random into two halves of n // 2: sum over c >= 1 of C(n/2, c) / C(n, c)."""
    if n % 2:
        raise ValueError(f"split in halves needs an even n, got {n}")
    c = np.asarray(counts, dtype=int)
    lg = _log_comb_table(n)
    half = n // 2
    ok = (c >= 1) & (c <= half)
    cc = c[ok]
    log_ratio = (lg[half] - lg[cc] - lg[half - cc]) - (lg[n] - lg[cc] - lg[n - cc])
    return float(np.exp(log_ratio).sum())


def bootstrap_p(boot):
    """Two-sided bootstrap p-value of 'the mean is 0' from resampled means [resamples, ...]:
    2 min(P(boot <= 0), P(boot >= 0)), each share counted as (1 + count) / (1 + B) so that it is never 0."""
    boot = np.asarray(boot, dtype=float)
    b = boot.shape[0]
    low, high = (boot <= 0).sum(axis=0), (boot >= 0).sum(axis=0)
    return np.minimum(1.0, 2 * (np.minimum(low, high) + 1) / (b + 1))
