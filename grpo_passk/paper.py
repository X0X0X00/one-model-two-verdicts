"""Shared input layer of the paper pipeline (scripts/paper_numbers.py, paper_figs.py, paper_tables.py).

The pipeline reads the analysis reports that the commands of tmp/paper_wf/analysis_wf/fix/paper_inputs.sh write into
$GRPO_PASSK_DATA/analysis/paper (called "P" there), under the names that script gives them, plus a few per-tag
evals/<tag>/counts.json files. A report that does not exist yet is not an error: every number, figure panel and table
row that needs it is marked pending, so a later rerun fills it.

Layouts. "paper" (the default for analysis/paper) reads the canonical names; a report that analysis/paper/rerun_all.sh
could run only on the inputs that exist so far sits under the same name in analysis/paper/partial/ and is read from
there, marked "partial run" in its provenance (its per-model and per-seed rows are final; its aggregates over seeds or
models -- seed means, ranges, "s of S", Holm -- will change, so numbers of that kind read from it are status partial). "fix" reads the 11/21 fix run
(tmp/paper_wf/analysis_wf/fix, subdirectories a1..a5 and new): FIX_ALIASES maps a canonical name to the fix run's file
made by the same script with the same base, temperature, cap and score, only with fewer models or seeds. Files of the
fix run whose setting differs from the canonical one (transition_split with T 0.6 bins, the mixed-G support_all
reports) have no alias, so a draft built from the fix run can never show a number under another setting's label.
"auto" picks "fix" when the input directory has the fix run's a1/ directory and no canonical report.
"""
import json
import math
import os
import re
from pathlib import Path

DATA = Path(os.environ.get("GRPO_PASSK_DATA", Path(__file__).resolve().parents[1] / "data"))
DEFAULT_INPUT = DATA / "analysis" / "paper"
DEFAULT_EVALS = DATA / "evals"
REPO = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO / "docs" / "paper"
STRATA = ("4_numbers", "3_numbers")  # decision rule 1: 4-number problems first; no unweighted "all"
SCORES = ("lenient", "strict")       # the thesis quotes lenient first, strict in parentheses

# canonical name in analysis/paper -> (file of the 11/21 fix run, what it lacks against the canonical file)
FIX_ALIASES = {}
for _sc in SCORES:
    FIX_ALIASES.update({
        f"passk_reason_t06_{_sc}.json": (f"a1/pooled_reason_{_sc}.json", "models base-n2048, main-400-n2048 only"),
        f"passk_direct_t06_{_sc}.json": (f"a1/pooled_direct_{_sc}.json", "models direct-base-n2048, direct-400-n2048 only"),
        f"seeds_reason_t06_{_sc}.json": (f"a4/seeds_reason_g8_{_sc}.json",
                                         "seeds main-400, main-s1-400 only; ablations g4, g16, beta0.01, beta0.04"),
        f"seeds_direct_t06_{_sc}.json": (f"a4/seeds_direct_t06_{_sc}.json", "seeds direct-400, direct-s1-400 only"),
        f"reach_{_sc}.json": (f"a4/reach_{_sc}.json", "pairs t0.6 and direct only (no T 1.0 pairs, no union)"),
        f"exchange_reason_t06_{_sc}.json": (f"a3/exchange_main400x8_base8_{_sc}.json", "same pair"),
        f"exchange_direct_t06_{_sc}.json": (f"a3/exchange_direct400x8_directbase8_{_sc}.json", "same pair"),
        f"matched_main_vs_base_t06_{_sc}.json": (f"a3/matched_main400x8_vs_base8_{_sc}.json", "same pair"),
        f"matched_base_vs_directbase_{_sc}.json": (f"a3/matched_base8_vs_directbase8_{_sc}.json", "same pair"),
        f"matched_main_vs_directbase_{_sc}.json": (f"a3/matched_main400x8_vs_directbase8_{_sc}.json", "same pair"),
    })
FIX_ALIASES.update({
    "confirmatory.json": ("a4/confirmatory.json", "same endpoint file; seeds that do not exist yet are missing"),
    "dynamics_main.json": ("a4/dynamics_main.json", "same runs"),
    "search_decompose_v1.json": ("a2/search_decompose_v1_g8.json", "models up to main-400, seeds main-400, main-s1-400"),
    "search_decompose_v2.json": ("a2/search_decompose_v2_g8.json", "models up to main-400, seeds main-400, main-s1-400"),
    "search_decompose_direct_v1.json": ("a2/search_decompose_direct_v1.json", "model direct-400 only, no seeds"),
    "search_decompose_direct_v2.json": ("a2/search_decompose_direct_v2.json", "model direct-400 only, no seeds"),
    "search_diversity_v1.json": ("a2/search_diversity_v1.json", "tags up to main-400; pair main-400:main-200 only"),
    "search_diversity_v2.json": ("a2/search_diversity_v2.json", "tags up to main-400; pair main-400:main-200 only"),
    "search_diversity_direct_v1.json": ("a2/search_diversity_direct_v1.json", "direct-base, direct-400 only"),
    "decompose_registered.json": ("a2/decompose_main400.json", "model main-400 only"),
    "decompose_truncation.json": ("a2/decompose_main400_trunc.json", "model main-400 only"),
    "cap_reason_t06.json": ("a3/cap_curve_pooled.json", "same pooled pair"),
    "cap_reason_single.json": ("a3/cap_curve_reason.json", "tags base, base-L2k, base-t1, main-400, main-L2k-400"),
    "cap_direct.json": ("a3/cap_curve_direct.json", "same pooled pair plus the single tags"),
    "direct_shapes.json": ("a5/direct_shapes.json", "the direct tags of 11/21"),
    "direct_shapes_pooled.json": ("a5/direct_shapes_pooled.json", "groups direct-base-x8, direct-400-x8 only"),
    "nll_report.json": ("a5/nll_report.json", "the seven X5 pairs; no T 1.0 scale"),
    "target_swap_direct.json": ("new/target_swap_direct.json", "same models"),
    "target_swap_reason.json": ("new/target_swap_reason.json", "same models"),
})

ONES = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
        "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def words(n):
    """A whole number as letters for a LaTeX macro name, read the way the paper says it: 128 OneTwentyEight,
    1024 TenTwentyFour, 400 FourHundred, 3200 ThirtyTwoHundred."""
    n = int(n)
    if n < 0:
        return "Minus" + words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (ONES[n % 10] if n % 10 else "")
    if n < 10000:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return words(hi) + "Hundred"
        return words(hi) + ("Oh" + ONES[lo] if lo < 10 else words(lo))
    return words(n // 1000) + "Thousand" + (words(n % 1000) if n % 1000 else "")


def camel(tag):
    """An eval tag or label as letters only: 'main-s1-400' -> 'MainSOneFourHundred', 'beta0.04' ->
    'BetaZeroPtZeroFour'. Digit runs with a leading zero are spelled digit by digit so 0.04 and 0.4 differ."""
    out = []
    for part in re.findall(r"[A-Za-z]+|\d+|\.", tag):
        if part == ".":
            out.append("Pt")
        elif part.isdigit():
            out.append("".join(ONES[int(d)] for d in part) if part.startswith("0") and len(part) > 1 else words(part))
        else:
            out.append(part[0].upper() + part[1:])
    return "".join(out)


MACRO_NAME = re.compile(r"^[A-Za-z]+$")
PARTIAL_NOTE = "partial run (analysis/paper/partial: some inputs still queued; aggregates over seeds or models will change)"
# JSON keys whose values aggregate over training seeds, models or endpoints (they change when a partial run completes)
AGGREGATE_KEYS = {"seed_mean", "verdicts", "ablation", "late", "endpoints", "seeds", "unions", "decision_rule_9"}


class Missing(Exception):
    """An input that does not exist yet (a report, a key in it, an eval tag); the reason goes into the pending marker's
    record in numbers.json."""


class Inputs:
    """Finds and caches the reports and counts files; every lookup returns its provenance with it."""

    def __init__(self, input_dir=None, layout="auto", evals=None, default_evals=True):
        self.input_dir = Path(input_dir or DEFAULT_INPUT)
        self.layout = self._layout(layout)
        roots = [Path(evals)] if evals else []
        if self.layout == "fix":
            roots.append(self.input_dir / "a1" / "evals")   # the fix run's pooled tags
        if default_evals:
            roots.append(DEFAULT_EVALS)
        self.evals_roots = roots
        self._cache = {}
        self.touched = []   # (name, note) of every report load(); paper_numbers.py uses it to tell provisional decisions

    def _layout(self, layout):
        if layout != "auto":
            return layout
        if (self.input_dir / "a1").is_dir() and not (self.input_dir / "passk_reason_t06_strict.json").exists():
            return "fix"
        return "paper"

    def resolve(self, name):
        """(path, note) of a canonical report name, or (None, reason)."""
        p = self.input_dir / name
        if p.exists():
            return p, ""
        q = self.input_dir / "partial" / name
        if q.exists():
            return q, PARTIAL_NOTE
        if self.layout == "fix" and name in FIX_ALIASES:
            alias, note = FIX_ALIASES[name]
            q = self.input_dir / alias
            if q.exists():
                return q, f"fix-run alias of {name}: {note}"
            return None, f"{name} missing (fix alias {alias} missing too)"
        return None, f"{name} missing in {self.input_dir}"

    def load(self, name):
        """(data, path, note); raises Missing."""
        if name not in self._cache:
            path, note = self.resolve(name)
            if path is None:
                self._cache[name] = Missing(note)
            else:
                with open(path) as f:
                    self._cache[name] = (json.load(f), path, note)
        hit = self._cache[name]
        if isinstance(hit, Missing):
            raise hit
        self.touched.append((name, hit[2]))
        return hit

    def exists(self, name):
        try:
            self.load(name)
            return True
        except Missing:
            return False

    def get(self, name, path):
        """(value, provenance) for a JSON path (a tuple of keys; list indices as ints) in a report."""
        data, p, note = self.load(name)
        value = dig(data, path, name)
        return value, {"source": str(p), "canonical": name, "json_path": [str(k) for k in path], "note": note}

    def counts(self, tag):
        """(counts.json data, path) of an eval tag; raises Missing."""
        key = ("counts", tag)
        if key not in self._cache:
            for root in self.evals_roots:
                f = root / tag / "counts.json"
                if f.exists():
                    with open(f) as fh:
                        self._cache[key] = (json.load(fh), f)
                    break
            else:
                self._cache[key] = Missing(f"evals/{tag}/counts.json missing")
        hit = self._cache[key]
        if isinstance(hit, Missing):
            raise hit
        return hit


def dig(data, path, name="report"):
    cur = data
    for k in path:
        if isinstance(cur, dict):
            if k in cur:
                cur = cur[k]
            elif str(k) in cur:
                cur = cur[str(k)]
            else:
                raise Missing(f"{name}: no key {k!r} at {'/'.join(map(str, path))}")
        elif isinstance(cur, list) and isinstance(k, int):
            if not -len(cur) <= k < len(cur):
                raise Missing(f"{name}: index {k} out of range at {'/'.join(map(str, path))}")
            cur = cur[k]
        else:
            raise Missing(f"{name}: cannot index {type(cur).__name__} with {k!r}")
    if cur is None:
        raise Missing(f"{name}: null at {'/'.join(map(str, path))}")
    return cur


# --- counts.json: the same estimator as every report (grpo_passk.passk.pass_at_k) ------------------------------------

def counts_stats(data, stratum, score, ks=(1,)):
    """pass@k means, truncated share, mean tokens and outcome shares of one stratum of a counts.json."""
    from grpo_passk.passk import pass_at_k
    n = data["n"]
    want = 3 if stratum == "3_numbers" else 4
    rows = [p for p in data["problems"] if p.get("n_nums") == want]
    if not rows:
        raise Missing(f"no {stratum} problems")
    key = "c_lenient" if score == "lenient" else "c"
    out = {"n": n, "problems": len(rows)}
    for k in ks:
        if k > n:
            continue
        out[f"pass@{k}"] = sum(pass_at_k(p[key], n, k) for p in rows) / len(rows)
    trunc = [p.get("truncated") for p in rows]
    if all(t is not None for t in trunc):
        out["truncated"] = sum(trunc) / (n * len(rows))
    toks = [p.get("mean_tokens") for p in rows]
    if all(t is not None for t in toks):
        out["mean_tokens"] = sum(toks) / len(rows)
    oc_key = "outcomes_lenient" if score == "lenient" else "outcomes"
    if all(oc_key in p for p in rows):
        tot = {}
        for p in rows:
            for o, c in p[oc_key].items():
                tot[o] = tot.get(o, 0) + c
        out["outcomes"] = {o: c / (n * len(rows)) for o, c in tot.items()}
    return out


# --- formatting ----------------------------------------------------------------------------------------------------

MINUS, PLUS = r"\ensuremath{-}", r"\ensuremath{+}"


def fmt(value, kind):
    """A number as LaTeX text. kinds: p3 / p2 / p1 (decimals), d3 / d2 (signed decimals), int, pct0 / pct1 (a share as
    percent), rel0 / rel1 (a relative difference as signed percent), r0 / r1 / r2 (plain rounding), x2 (a ratio)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise Missing("value is null or NaN")
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    v = float(value)
    if kind == "int":
        s = f"{int(round(v)):d}"
        if abs(int(round(v))) >= 10000:
            s = f"{int(round(v)):,d}".replace(",", "{,}")
        return s.replace("-", MINUS)
    signed = kind.startswith(("d", "rel"))
    if kind.startswith(("pct", "rel")):
        v *= 100
    digits = int(kind[-1]) if kind[-1].isdigit() else 3
    s = f"{abs(v):.{digits}f}"
    if float(s) == 0:
        sign = ""
    else:
        sign = MINUS if v < 0 else (PLUS if signed else "")
    s = sign + s
    if kind.startswith(("pct", "rel")):
        s += r"\%"
    return s


def fmt_interval(lo, hi, kind):
    return f"[{fmt(lo, kind)}, {fmt(hi, kind)}]"


def fmt_range(lo, hi, kind):
    a, b = fmt(lo, kind), fmt(hi, kind)
    if a == b:
        return a
    if kind.startswith(("d", "rel")) or float(lo) < 0:
        return f"{a} to {b}"
    return f"{a}--{b}"


def k_name(k):
    return "One" if int(k) == 1 else words(k)
