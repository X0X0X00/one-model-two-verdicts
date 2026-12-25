"""pass@k from per-problem correct counts, and the paired statistics that compare two models.

counts[i] is c_x, the number of correct samples out of n for problem i. Every comparison between two models is paired:
both arrays list the same problems in the same order, and every model is resampled with the same bootstrap indices.
The bootstrap can be stratified by number count (the eval set fixes 245 three-number and 500 four-number problems), so
each stratum is resampled within itself and subset() gives a stratum its own resamples.

The crossover is checked at every k from 1 to n, not only at powers of two: a model is NEVER_AHEAD of the reference
when its pass@1 is not higher, otherwise k* is the smallest k at which the reference is at least level again, or
AHEAD_THROUGHOUT. This point label is descriptive only: a tie counts as a crossover, NEVER_AHEAD only says "not ahead
at k = 1", and sampling noise alone moves it. Over 256 values of k, pointwise CIs would find "significant" k by chance,
so every claim that one model is ahead uses a simultaneous band (max-|t| over k, each k scaled by its bootstrap SD),
and band_ranges() says what the band certifies: the k ranges where it has the model ahead or behind.

The eval set doubled the 4-number stratum (500 problems where the proportional draw gives 255), so a plain mean over
all problems is not the average problem. stratum_weights() gives each number count its share; with stratified
bootstrap indices every resample keeps the stratum sizes, so resample_means() and bootstrap_ci() take these weights.
By default (and in the paper) an "all" number is reweighted to 245 : 255 (ALL_SHARES); --all-weights problems gives
the plain mean. mask_weights() gives the weights of a stratum mask (None within one number count) and wmean() the
weighted mean, for every report script.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
from math import comb, exp, lgamma, log, sqrt

import numpy as np

NEVER_AHEAD, AHEAD_THROUGHOUT = "never_ahead", "rl_ahead_throughout"


def default_ks(n):
    """1, 2, 4, ... up to n (n itself included even if it is not a power of two)."""
    ks = [1 << i for i in range(n.bit_length()) if 1 << i <= n]
    return ks if ks[-1] == n else ks + [n]


def pass_at_k(c, n, k):
    """Unbiased estimator of Chen et al. (2021): 1 - C(n-c, k) / C(n, k)."""
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    return 1.0 - comb(n - c, k) / comb(n, k)


@lru_cache(maxsize=8)
def _miss_table(n):
    """t[c, k-1] = C(n-c, k) / C(n, k) = prod_{i<k} (n-c-i) / (n-i), for c = 0..n and k = 1..n."""
    c, i = np.arange(n + 1)[:, None], np.arange(n)[None, :]
    return np.cumprod(np.clip(n - c - i, 0, None) / (n - i), axis=1)


def per_problem(counts, n, ks):
    """[problems, len(ks)] matrix of per-problem pass@k."""
    counts, ks = np.asarray(counts, dtype=int), np.asarray(ks, dtype=int)
    if counts.size and not (0 <= counts.min() and counts.max() <= n):
        raise ValueError(f"need 0 <= c <= n = {n}")
    if not (1 <= ks.min() and ks.max() <= n):
        raise ValueError(f"need 1 <= k <= n = {n}")
    return 1.0 - _miss_table(n)[counts][:, ks - 1]


def curve(counts, n, ks):
    return per_problem(counts, n, ks).mean(axis=0)


def crossovers(d, ks):
    """The point crossover label of each row of d = model - reference pass@k (shape [rows, len(ks)], ks from 1).

    Descriptive only (a tie counts as a crossover, and noise moves it): claims come from band_ranges().
    """
    behind = np.asarray(d, dtype=float) <= 0
    first = behind.argmax(axis=1)
    return [NEVER_AHEAD if row[0] else int(ks[j]) if row[j] else AHEAD_THROUGHOUT for row, j in zip(behind, first)]


def crossover(ref_curve, model_curve, ks):
    """NEVER_AHEAD, the smallest k where the reference's pass@k is at least the model's, or AHEAD_THROUGHOUT."""
    return crossovers(np.asarray(model_curve, float)[None] - np.asarray(ref_curve, float)[None], ks)[0]


def se_gap(base_counts, n_base, rl_counts, n_rl, k_base=None):
    """Sampling-efficiency gap of Yue et al.: base pass@k_base (default n_base) minus RL pass@1."""
    _check_paired(base_counts, rl_counts)
    k_base = k_base or n_base
    return float(curve(base_counts, n_base, [k_base])[0] - curve(rl_counts, n_rl, [1])[0])


def solved_sets(ref_counts, counts, n_ref, n):
    """Boolean masks (lost, gained): solved by one model in n samples and never by the other.

    Needs the same n for both models; with different n the model with more samples finds more problems.
    """
    _check_paired(ref_counts, counts)
    if n_ref != n:
        raise ValueError(f"gained/lost needs the same n for both models, got {n_ref} and {n}")
    ref, model = np.asarray(ref_counts), np.asarray(counts)
    return (ref > 0) & (model == 0), (ref == 0) & (model > 0)


def split_half_noise(counts, n, half=None):
    """Per problem, the probability that one half of its n samples has no correct sample and the other half has one,
    when the samples are split at random into two disjoint halves of `half` each (default n // 2).

    Summed over problems this is the exact expected gained count (and, by symmetry, the lost count) of the model
    against itself at `half` samples per side: the noise floor of gained / lost from one pooled sample, with no second
    seed. P(A has none) = C(n - c, h) / C(n, h); P(A and B have none) = C(n - c, 2h) / C(n, 2h).
    """
    half = n // 2 if half is None else half
    if not 1 <= half <= n // 2:
        raise ValueError(f"need 1 <= half <= n // 2, got half={half}, n={n}")
    counts = np.asarray(counts, dtype=int)
    none_a, none_ab = 1.0 - per_problem(counts, n, [half, 2 * half]).T
    return np.clip(none_a - none_ab, 0.0, 1.0)


def poisson_binomial(probs):
    """pmf of the number of successes among independent Bernoulli(probs), as an array over 0..len(probs)."""
    pmf = np.zeros(len(probs) + 1)
    pmf[0] = 1.0
    for i, p in enumerate(np.asarray(probs, dtype=float)):
        pmf[1:i + 2] = pmf[1:i + 2] * (1 - p) + pmf[:i + 1] * p
        pmf[0] *= 1 - p
    return pmf


def pmf_interval(pmf, alpha=0.05):
    """[lo, hi]: the alpha/2 and 1 - alpha/2 quantiles of a count with this pmf."""
    cdf = np.cumsum(pmf)
    return [int(np.searchsorted(cdf, alpha / 2 - 1e-12)), int(np.searchsorted(cdf, 1 - alpha / 2 - 1e-12))]


def chi2_sf(x, df):
    """P(chi-square with df degrees of freedom >= x): the regularized upper incomplete gamma Q(df/2, x/2), by its
    series below a + 1 and its continued fraction above (Numerical Recipes 6.2; no scipy here)."""
    if df <= 0:
        raise ValueError(f"need df > 0, got {df}")
    if x <= 0:
        return 1.0
    a, z = df / 2, x / 2
    front = exp(-z + a * log(z) - lgamma(a))
    if z < a + 1:
        term = total = 1 / a
        for i in range(1, 100000):
            term *= z / (a + i)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1 - front * total)
    tiny = 1e-300
    b, c, d = z + 1 - a, 1 / tiny, 1 / (z + 1 - a)
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return min(1.0, front * h)


def binomial_dispersion(counts, n):
    """Are the rows of counts ([seeds, problems], seed s with n[s] samples) iid binomial draws of each problem?

    Per problem with a pooled rate p = sum c / sum n strictly between 0 and 1, Pearson's homogeneity statistic
    sum_s (c_s - n_s p)^2 / (n_s p (1 - p)) is about chi-square on seeds - 1 df. Summed over problems: the statistic,
    its df, their ratio (about 1 for iid draws, above 1 if seeds differ beyond binomial noise), the normal z of the
    sum and its chi-square tail p-value.
    """
    counts = np.asarray(counts, dtype=float)
    n = np.broadcast_to(np.asarray(n, dtype=float).reshape(-1, 1), counts.shape)
    seeds = counts.shape[0]
    p = counts.sum(axis=0) / n.sum(axis=0)
    live = (p > 0) & (p < 1)
    out = {"seeds": seeds, "problems": int(live.sum()), "statistic": 0.0, "df": 0, "ratio": None, "z": None,
           "p_value": None}
    if seeds < 2 or not live.any():
        return out
    expected = n[:, live] * p[live]
    stat = float((((counts[:, live] - expected) ** 2) / (expected * (1 - p[live]))).sum())
    df = (seeds - 1) * int(live.sum())
    return out | {"statistic": stat, "df": df, "ratio": stat / df, "z": (stat - df) / sqrt(2 * df),
                  "p_value": chi2_sf(stat, df)}


def stratum_weights(groups, shares=None):
    """Per-problem weights summing to 1 that give each group (number count) its share of the total.

    shares maps a group to its weight, e.g. {3: 245, 4: 255}; groups missing from the problems drop out and the rest
    are renormalized. None weighs every problem the same.
    """
    groups = np.asarray(groups)
    if shares is None:
        return np.full(len(groups), 1.0 / len(groups))
    present = np.unique(groups)
    missing = [g for g in present.tolist() if g not in shares]
    if missing:
        raise ValueError(f"no stratum share for groups {missing}")
    total = sum(shares[g] for g in present.tolist())
    w = np.empty(len(groups))
    for g in present.tolist():
        m = groups == g
        w[m] = shares[g] / total / m.sum()
    return w


ALL_SHARES = {3: 245, 4: 255}  # "all" gives the number counts the shares of the proportional draw


def parse_shares(text):
    """--all-weights of the report scripts: "problems" (None: every problem the same) or number count:share pairs
    such as "3:245,4:255". Raises ValueError on anything else."""
    if text == "problems":
        return None
    try:
        shares = {int(a): float(b) for a, b in (part.split(":") for part in text.split(","))}
    except ValueError:
        raise ValueError(f"need 'problems' or pairs like 3:245,4:255, got {text!r}") from None
    if not shares or min(shares.values()) <= 0:
        raise ValueError(f"shares must be positive, got {text!r}")
    return shares


def shares_arg(text):
    """parse_shares for argparse (type=passk.shares_arg)."""
    try:
        return parse_shares(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


ALL_WEIGHTS_HELP = ("number count:share of every 'all' number (default 3:245,4:255, the proportional draw); "
                    "'problems' weighs every problem the same, as earlier versions of this script did")


def mask_weights(n_nums, mask=None, shares=ALL_SHARES):
    """Weights (summing to 1) of the problems in mask, or None when they all weigh the same: a mask that holds several
    number counts (the "all" stratum) gives each count its share; within one count, and with shares None, every
    problem weighs the same."""
    groups = np.asarray(n_nums) if mask is None else np.asarray(n_nums)[np.asarray(mask, dtype=bool)]
    if shares is None or len(np.unique(groups)) < 2:
        return None
    return stratum_weights(groups, shares)


def wmean(values, weights=None):
    """Mean over the first axis of per-problem values (any trailing shape), weighted when weights is not None. The
    weighted sum runs down each column on its own, so equal columns give equal means whatever else the array holds
    (a matrix product would not: two curves of the same counts could differ in the last bit)."""
    values = np.asarray(values, dtype=float)
    if weights is None:
        return values.mean(axis=0)
    w = np.asarray(weights, dtype=float).reshape((len(values),) + (1,) * (values.ndim - 1))
    return (values * w).sum(axis=0)


def describe_shares(n_nums, shares=ALL_SHARES):
    """What "all" means in a report: "problems", or each present number count's share."""
    if shares is None:
        return "problems"
    present = sorted(set(np.asarray(n_nums).tolist()))
    if missing := [g for g in present if g not in shares]:
        raise ValueError(f"no stratum share for groups {missing}")
    total = sum(shares[g] for g in present)
    return {f"{g}_numbers": shares[g] / total for g in present}


def weighted_median(values, weights):
    """The lower weighted median: the smallest value whose cumulative weight reaches half the total."""
    values, weights = np.asarray(values, dtype=float), np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2 - 1e-15 * cum[-1])])


def bin_by_rate(rates, edges):
    """Bin index for each rate: bin j holds edges[j] < rate <= edges[j+1]; rate 0 gets bin -1 (its own bin)."""
    rates = np.asarray(rates, dtype=float)
    out = np.searchsorted(np.asarray(edges, dtype=float), rates, side="left") - 1
    out[rates == 0] = -1
    return out


def transition_table(p, q, edges, weights=None):
    """Problems binned by p (bin_by_rate): count, mean p, mean q, fraction with q = 0 (lost), fraction with q > p.

    With per-problem weights (stratum_weights) the means and fractions in each bin are weighted; counts stay counts.
    """
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    bins = bin_by_rate(p, edges)
    rows = []
    for j in range(-1, len(edges) - 1):
        m = bins == j
        row = {"bin": "0" if j < 0 else f"({_frac(edges[j])}, {_frac(edges[j + 1])}]", "problems": int(m.sum()),
               "mean_p": None, "mean_q": None, "lost": None, "improved": None}
        if m.any() and weights is None:
            row |= {"mean_p": float(p[m].mean()), "mean_q": float(q[m].mean()), "lost": float((q[m] == 0).mean()),
                    "improved": float((q[m] > p[m]).mean())}
        elif m.any():
            w = np.asarray(weights, dtype=float)[m]
            row |= {name: float(np.average(x, weights=w)) for name, x in
                    (("mean_p", p[m]), ("mean_q", q[m]), ("lost", q[m] == 0), ("improved", q[m] > p[m]))}
        rows.append(row)
    return rows


def _frac(x):
    return str(Fraction(x).limit_denominator(1024))


def cover_at(counts, n, tau):
    """Cover@tau: fraction of problems solved in at least a fraction tau of the n samples."""
    return float(np.mean(np.asarray(counts) / n >= tau))


def binom_sf(c, n, p):
    """P(Binomial(n, p) >= c), elementwise over c, n and p."""
    c, n, p = np.broadcast_arrays(np.asarray(c, dtype=int), np.asarray(n, dtype=int), np.asarray(p, dtype=float))
    j = np.arange(int(n.max(initial=0)) + 1)
    lg = np.array([lgamma(i + 1) for i in j])
    nn = n[..., None]
    inside = j <= nn
    log_comb = lg[n][..., None] - lg[j] - lg[np.clip(nn - j, 0, None)]
    inner = np.where((p > 0) & (p < 1), p, 0.5)[..., None]
    pmf = np.where(inside, np.exp(log_comb + j * np.log(inner) + (nn - j) * np.log1p(-inner)), 0.0)
    tail = np.minimum((pmf * (j >= c[..., None])).sum(axis=-1), 1.0)
    tail = np.where(p <= 0, 0.0, np.where(p >= 1, (c <= n).astype(float), tail))
    return np.where(c <= 0, 1.0, tail)


def above_luck(counts, valid, hit_rate, alpha=1e-4):
    """(mask, p-value) per problem: given its valid samples (well-formed expressions over exactly the problem's
    numbers), the number correct is unlikely (p < alpha) if each valid sample were a uniform draw over all expressions
    (hit_rate, the guessing floor). Conditioning on the valid count keeps format gains out of the test. The default
    alpha is a Bonferroni bound for ~500 problems, so a model passes about 0.05 problems by chance."""
    pval = binom_sf(counts, valid, hit_rate)
    return pval < alpha, pval


def _log_comb(n, k):
    """log C(n, k) elementwise; -inf where k < 0 or k > n."""
    n, k = np.broadcast_arrays(np.asarray(n, dtype=int), np.asarray(k, dtype=int))
    lg = np.array([lgamma(i + 1) for i in range(int(n.max(initial=0)) + 1)])
    ok = (k >= 0) & (k <= n)
    out = np.full(n.shape, -np.inf)
    out[ok] = lg[n[ok]] - lg[k[ok]] - lg[n[ok] - k[ok]]
    return out


def pass_at_k_valid(counts, valid, k):
    """Per-problem pass@k over the valid samples only, 1 - C(V - c, k) / C(V, k); NaN where V < k."""
    c, v = np.asarray(counts, dtype=int), np.asarray(valid, dtype=int)
    with np.errstate(invalid="ignore", over="ignore"):
        miss = np.exp(_log_comb(v - c, np.full_like(v, k)) - _log_comb(v, np.full_like(v, k)))
    return np.where(v >= k, 1.0 - miss, np.nan)


def above_luck_at(counts, valid, hit_rate, k, alpha=1e-4):
    """Per problem, the probability that k of its valid samples, drawn without replacement, pass above_luck.

    This puts every model on the same k valid samples per problem, so a model that is valid more often gets no more
    power from it. The hits among the k follow a hypergeometric law; NaN where valid < k.
    """
    c, v, g = np.asarray(counts, dtype=int), np.asarray(valid, dtype=int), np.asarray(hit_rate, dtype=float)
    j = np.arange(k + 1)
    passes = binom_sf(j[None, :], k, g[:, None]) < alpha                                  # [problems, k + 1]
    with np.errstate(invalid="ignore", over="ignore"):
        log_pmf = (_log_comb(c[:, None], j[None, :]) + _log_comb((v - c)[:, None], k - j[None, :])
                   - _log_comb(v, np.full_like(v, k))[:, None])
        prob = (np.exp(log_pmf) * passes).sum(axis=1)
    return np.where(v >= k, prob, np.nan)


def bootstrap_indices(num_problems, num_resamples, seed, groups=None):
    """Resampled problem indices [resamples, problems], shared by every model so that comparisons stay paired.

    With groups (a label per problem), each group is resampled within itself, so its columns only hold its problems.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        return rng.integers(0, num_problems, size=(num_resamples, num_problems))
    groups = np.asarray(groups)
    idx = np.empty((num_resamples, num_problems), dtype=int)
    for g in np.unique(groups):
        pos = np.flatnonzero(groups == g)
        idx[:, pos] = pos[rng.integers(0, len(pos), size=(num_resamples, len(pos)))]
    return idx


def subset(idx, mask):
    """The resamples of the problems in mask, renumbered to index values[mask]; idx must be stratified by mask."""
    mask = np.asarray(mask, dtype=bool)
    sub = idx[:, mask]
    if not mask[sub].all():
        raise ValueError("these bootstrap indices were not drawn within the stratum")
    return (np.cumsum(mask) - 1)[sub]


def resample_means(values, idx, weights=None):
    """[resamples, ...]: the mean of per-problem values (any trailing shape) in each resample.

    weights (per problem, summing to 1, constant within each stratum: stratum_weights) give the weighted mean; this
    is exact only for indices drawn within those strata (bootstrap_indices with groups), which keep each stratum's
    size in every resample.
    """
    values = np.asarray(values, dtype=float)
    reps, size = idx.shape
    p = len(values)
    if weights is not None:
        values = values * (np.asarray(weights, dtype=float) * size).reshape((p,) + (1,) * (values.ndim - 1))
    counts = np.bincount((idx + p * np.arange(reps)[:, None]).ravel(), minlength=reps * p).reshape(reps, p)
    return (counts @ values.reshape(p, -1) / size).reshape((reps,) + values.shape[1:])


def bootstrap_ci(values, idx, alpha=0.05, weights=None):
    """Pointwise percentile CI of the (weighted, see resample_means) mean of per-problem values over resamples idx."""
    means = resample_means(values, idx, weights)
    return np.quantile(means, alpha / 2, axis=0), np.quantile(means, 1 - alpha / 2, axis=0)


def bootstrap_crossover(ref_matrix, model_matrix, ks, idx):
    """crossover() in each resample."""
    return crossovers(resample_means(np.asarray(model_matrix) - np.asarray(ref_matrix), idx), ks)


def simultaneous_band(mean, boot, alpha=0.05):
    """(lo, hi, crit): a band around mean (shape [ks]) that holds at every k at once with probability 1 - alpha.

    boot holds the resampled means [resamples, ks]; crit is the 1 - alpha quantile of max_k |boot_k - mean_k| / sd_k.
    Values of k whose bootstrap SD is 0 (e.g. identical models) get a zero-width band.
    """
    mean, boot = np.asarray(mean, dtype=float), np.asarray(boot, dtype=float)
    sd = boot.std(axis=0)
    live = sd > 0
    crit = 0.0
    if live.any():
        crit = float(np.quantile((np.abs(boot[:, live] - mean[live]) / sd[live]).max(axis=1), 1 - alpha))
    return mean - crit * sd, mean + crit * sd, crit


def certified_crossover(lo, hi):
    """True if the band has the model ahead at some k1 (lo > 0) and the reference ahead at some k2 > k1 (hi < 0)."""
    ahead, behind = np.flatnonzero(np.asarray(lo) > 0), np.flatnonzero(np.asarray(hi) < 0)
    return bool(ahead.size and behind.size and ahead[0] < behind[-1])


def band_ranges(ks, lo, hi):
    """What a simultaneous band around d = model - reference certifies over ks (ascending; usually 1..K).

    ahead / behind: [[first k, last k], ...] where the band is above / below zero. ahead_up_to: the largest K with
    the model ahead at every k <= K (0 if it is not ahead at the first k), the "ahead up to K" of a claim;
    behind_from: the smallest k from which the model is behind at every k up to the last (None if not behind there);
    behind_up_to and ahead_from: the same for a model that starts behind or ends ahead. certified_crossover: ahead at
    some k1 and behind at some k2 > k1; certified_reverse: behind at some k1 and ahead at some k2 > k1.
    """
    ks, lo, hi = np.asarray(ks, dtype=int), np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    a, b = runs(ks, lo > 0), runs(ks, hi < 0)

    def up_to(r):
        return r[0][1] if r and r[0][0] == ks[0] else 0

    def start(r):
        return r[-1][0] if r and r[-1][1] == ks[-1] else None

    return {"k_max": int(ks[-1]) if len(ks) else 0, "ahead": a, "behind": b,
            "ahead_up_to": up_to(a), "behind_from": start(b), "behind_up_to": up_to(b), "ahead_from": start(a),
            "certified_crossover": certified_crossover(lo, hi), "certified_reverse": certified_crossover(-hi, -lo)}


def runs(ks, mask):
    """[[first k, last k], ...] for each run of consecutive True in mask."""
    out, prev = [], False
    for k, m in zip(ks, mask):
        if m and prev:
            out[-1][1] = int(k)
        elif m:
            out.append([int(k), int(k)])
        prev = bool(m)
    return out


def _check_paired(a, b):
    if len(a) != len(b):
        raise ValueError(f"paired comparison needs the same problems, got {len(a)} and {len(b)}")
