"""The search inside a sample as a sequence of candidates, for scripts/search_decompose.py and search_diversity.py.

A completion writes m distinct candidates in order (scripts/analyze_attempts.py's .npz); first_hit is the position
of the first one whose value is the target (-1 when none). Read as a search that may stop at every rank j = 1, 2, ...:
- at risk at rank j: the completion wrote candidate j and none of the first j - 1 hit, i.e. j <= L with L = m when
  there is no hit and L = first_hit + 1 otherwise;
- persistence c_j = AT_j / (AT_{j-1} - HIT_{j-1}) (AT_0 = all completions): the chance to write candidate j after j - 1
  misses; hazard h_j = HIT_j / AT_j: the chance that candidate j hits, given it is written after j - 1 misses;
- P(some candidate hits) = sum_j c_j S_{j-1} h_j with S_j = prod_{i <= j} c_i (1 - h_i), S_0 = 1. With the counts
  of one sample of completions this equals the observed share with a hit exactly (the products telescope).
Counts are problem-weighted means (each problem's counts divided by its number of completions), so every problem
weighs the same and a problem-level bootstrap resamples them (passk.resample_means).

The first-hit probability within j candidates, F(j) = 1 - prod_{i <= j} (1 - h_i), is the Kaplan-Meier estimate of
the chance that a search which kept writing would hit by rank j; stopping early (persistence) does not lower it. Per
problem it is defined while the problem has completions at risk, or once every completion has hit (F = 1).
"""
import math

import numpy as np

RICH = ("first_hit", "n_attempts", "any_hit", "correct", "correct_lenient", "truncated", "length", "cand_offsets",
        "cand_hit")


def load_attempts(path):
    """The per-completion arrays of one tag's .npz (analyze_attempts.py), refusing files without the rich fields."""
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/analyze_attempts.py on this tag first")
    z = np.load(path)
    missing = [f for f in RICH if f not in z.files]
    if missing:
        raise SystemExit(f"{path} has no {', '.join(missing)}: it was written before analyze_attempts.py stored them; "
                         f"run it again")
    if (z["index"] < 0).any():
        raise SystemExit(f"{path} has completions without an eval index, so its problems cannot be paired")
    out = {f: z[f] for f in z.files if f != "cand_keys"}
    out["extractor"] = str(z["extractor"]) if "extractor" in z.files else "v1"
    return out


def thin(d, keep, rng):
    """A copy of the arrays of d in which each candidate is kept with probability keep (a lower extractor recall):
    n_attempts, first_hit and any_hit are recomputed from the kept candidates; the verdicts stay."""
    off, hit = d["cand_offsets"], d["cand_hit"]
    kept = rng.random(len(hit)) < keep
    owner = np.repeat(np.arange(len(off) - 1), np.diff(off))
    m = np.bincount(owner[kept], minlength=len(off) - 1)
    rank = np.cumsum(kept) - 1 - np.concatenate([[0], np.cumsum(kept)])[off[:-1]][owner]  # rank among kept ones
    first = np.full(len(off) - 1, np.iinfo(np.int64).max)
    hits = np.flatnonzero(kept & hit)
    np.minimum.at(first, owner[hits], rank[hits])
    first[first == np.iinfo(np.int64).max] = -1
    out = dict(d)
    out |= {"n_attempts": m, "first_hit": first, "any_hit": first >= 0}
    return out


def rank_counts(m, first_hit, pos, problems, width):
    """Raw per-problem counts [problems, width]: at[p, j - 1] completions at risk at rank j, hit[p, j - 1] completions
    whose first hit is candidate j, for j = 1..width; and n[p], the completions of each problem."""
    m, first_hit = np.asarray(m), np.asarray(first_hit)
    last = np.where(first_hit < 0, m, first_hit + 1)
    if last.max(initial=0) > width:
        raise ValueError(f"width {width} is below the longest search ({last.max()} candidates)")
    hist = np.bincount(pos * (width + 1) + last, minlength=problems * (width + 1)).reshape(problems, width + 1)
    at = np.cumsum(hist[:, ::-1], axis=1)[:, ::-1][:, 1:]          # at[p, j - 1] = #{L >= j}
    hits = first_hit >= 0
    hit = np.bincount(pos[hits] * width + first_hit[hits], minlength=problems * width).reshape(problems, width)
    return at, hit, np.bincount(pos, minlength=problems)


def carry(h):
    """NaN entries along the last axis replaced by the last defined value before them (0 if there is none)."""
    h = np.array(h, dtype=float)
    for j in range(h.shape[-1]):
        prev = h[..., j - 1] if j else 0.0
        h[..., j] = np.where(np.isnan(h[..., j]), prev, h[..., j])
    return h


def curves(at, hit, total=1.0):
    """(hazard, persistence) along the last axis from at-risk and hit means; total is the mean count of all
    completions (1 for problem-weighted means). Hazards where nobody is at risk are carried forward."""
    at, hit = np.asarray(at, dtype=float), np.asarray(hit, dtype=float)
    prev = np.concatenate([np.broadcast_to(np.asarray(total, dtype=float)[..., None], at.shape[:-1] + (1,)),
                           (at - hit)[..., :-1]], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(prev > 0, at / prev, 0.0)
        h = np.where(at > 0, hit / at, np.nan)
    return carry(h), c


def p_hit(h, c):
    """sum_j c_j S_{j-1} h_j, S_j = prod_{i <= j} c_i (1 - h_i), along the last axis."""
    s = np.cumprod(c * (1 - h), axis=-1)
    before = np.concatenate([np.ones(s.shape[:-1] + (1,)), s[..., :-1]], axis=-1)
    return (c * before * h).sum(axis=-1)


def first_hit_curve(h):
    """F(j) = 1 - prod_{i <= j} (1 - h_i) along the last axis."""
    return 1 - np.cumprod(1 - np.asarray(h, dtype=float), axis=-1)


def shapley(h0, c0, h1, c1, early, extrapolation):
    """(proposal, persistence) Shapley split of log P1(hit) - log P0(hit) between the hazards and the persistence.

    Hazards are compared at the ranks where early is True only. A corner that combines one model's persistence with
    the other's hazards takes the late hazards (early False) of the persistence's owner: the base's own where the base
    persistence is used; where the trained persistence is used, the base's late hazards are not comparable and are
    extrapolated: "model" uses the trained model's (no proposal difference beyond the early ranks) and "last" carries
    the base's hazard at the last early rank. Which of the two gives the larger proposal part depends on whether the
    trained model's late hazards lie below or above that carried value. The corners with a model's own hazards and
    persistence are its observed P(hit), so the two parts add up to the total exactly."""
    last = np.flatnonzero(early)[-1]
    h1_on_c0 = np.where(early, h1, h0)
    h0_on_c1 = np.where(early, h0, h1 if extrapolation == "model" else h0[..., last: last + 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = np.log(p_hit(h0, c0)), np.log(p_hit(h1_on_c0, c0))
        c, d = np.log(p_hit(h0_on_c1, c1)), np.log(p_hit(h1, c1))
    return ((b - a) + (d - c)) / 2, ((c - a) + (d - b)) / 2


def km_per_problem(at, hit):
    """(F, defined) [problems, width]: each problem's first-hit curve from its own counts; defined while it has
    completions at risk or after all of them have hit."""
    at, hit = np.asarray(at, dtype=float), np.asarray(hit, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(at > 0, 1 - hit / at, 1.0)
    survive = np.cumprod(step, axis=1)
    before = np.concatenate([np.ones((len(at), 1)), survive[:, :-1]], axis=1)
    defined = np.cumprod((at > 0) | (before == 0), axis=1).astype(bool)
    return np.where(defined, 1 - survive, 0.0), defined


def expected_distinct(counts, n, ks):
    """Expected number of distinct items among k of n samples drawn without replacement, for each k in ks, where
    counts[i] is the number of the n samples that contain item i: sum_i 1 - C(n - counts_i, k) / C(n, k)."""
    counts, ks = np.asarray(counts, dtype=int), np.asarray(ks, dtype=int)
    if not counts.size:
        return np.zeros(len(ks))
    c, i = np.arange(n + 1)[:, None], np.arange(n)[None, :]
    miss = np.cumprod(np.clip(n - c - i, 0, None) / (n - i), axis=1)  # miss[c, k - 1] = C(n - c, k) / C(n, k)
    return (1 - miss[counts][:, ks - 1]).sum(axis=0)


def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta function (Numerical Recipes, betacf)."""
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0 or x >= 1:
        return float(x >= 1)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
    return 1 - tail if t >= 0 else tail


def t_quantile(q, df):
    """Quantile of Student's t with df degrees of freedom, by bisection on t_cdf."""
    if not 0 < q < 1:
        raise ValueError(f"need 0 < q < 1, got {q}")
    lo, hi = -1e6, 1e6
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def t_interval(values, level=0.95):
    """[lo, hi] of the mean of values with a t-interval on len(values) - 1 df; None for fewer than two values."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(x) < 2:
        return None
    half = t_quantile(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return [float(x.mean() - half), float(x.mean() + half)]
