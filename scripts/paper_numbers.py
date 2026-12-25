#!/usr/bin/env python
"""Every number of the paper, read from the analysis reports, as LaTeX macros with provenance.

python scripts/paper_numbers.py [--input-dir $GRPO_PASSK_DATA/analysis/paper] [--layout auto|paper|fix]
    [--evals DIR] [--out-dir docs/paper/generated]
python scripts/paper_numbers.py --check [--paper-dir docs/paper]

Writes, in --out-dir:
- numbers.json: one record per number {name, value, display, interval, interval_display, n, seeds, expect, status
  (ok / partial / pending), reason, desc, claim, kind, provenance [{source, canonical, json_path, note}]}, plus the
  decisions of the decision rules with the inputs they were read from;
- numbers.tex: one \\newcommand per number (\\nPassOneMainFour), a companion \\<name>CI where the number has an
  interval; a number whose input does not exist yet is \\pending{<name>} (macros.tex draws it as a red box), a range
  over fewer training seeds than expected carries \\partialnote{have/expect};
- decisions.tex: \\setdecision{<rule>}{<option>} for every decision rule that can be read off the reports; a rule
  whose inputs are missing is left unset, so \\alt{<rule>}{<option>}{<text>} in the paper shows every alternative
  marked as pending.

Naming: n + quantity + model + stratum + score. Quantity spells k (PassOne, PassOneTwentyEight, PassTenTwentyFour);
model is a short name (Base, Main, MainSOne, BaseTOne, Dir, DirBase, ...) or the eval tag in letters
(grpo_passk.paper.camel: len128-400 -> LenOneTwentyEightFourHundred); stratum Four / Three (no unweighted "all"
number); score: none for lenient, Str for strict (the paper quotes lenient, strict in parentheses).

--check scans the paper's own text (main.tex and sections/*.tex; not generated/) for
literal decimal numbers and percentages outside comments and \\pending{}, i.e. numbers typed by hand instead of a
macro, and exits 1 if it finds any. A line that must keep a literal number (a definition such as a 20% margin fixed
in advance) carries the comment "% numcheck: ok".
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

from grpo_passk.paper import (AGGREGATE_KEYS, DEFAULT_INPUT, MACRO_NAME, PAPER_DIR, PARTIAL_NOTE, SCORES, Inputs,
                              Missing, camel, counts_stats,
                              dig, fmt, fmt_interval, fmt_range, k_name, words)

STRAT = {"4_numbers": "Four", "3_numbers": "Three"}
SC = {"lenient": "", "strict": "Str"}
REGISTRY = []
DECISIONS = []


def spec(name, desc, claim, kind, fn):
    if not MACRO_NAME.match(name):
        raise ValueError(f"macro name {name!r} is not letters only")
    REGISTRY.append({"name": name, "desc": desc, "claim": claim, "kind": kind, "fn": fn})


# ---------------------------------------------------------------------------------------------- value readers

def lookup(src, path, ci=None, n=None, allow_null=False, extra=None):
    """A value at a JSON path of one report; ci a path to [lo, hi]; n a path or a number."""
    def fn(inp):
        try:
            v, prov = inp.get(src, path)
        except Missing:
            if not allow_null:
                raise
            data, p, note = inp.load(src)
            parent = dig(data, path[:-1], src)
            if path[-1] not in parent and str(path[-1]) not in parent:
                raise
            v, prov = None, {"source": str(p), "canonical": src, "json_path": [str(k) for k in path], "note": note}
        out = {"value": v, "prov": [prov]}
        if ci is not None:
            lo, hi = inp.get(src, ci)[0]
            out["interval"] = [lo, hi]
        if n is not None:
            out["n"] = inp.get(src, n)[0] if isinstance(n, tuple) else n
        if extra:
            out["extra"] = {k: inp.get(src, p)[0] for k, p in extra.items()}
        return out
    return fn


def over_seeds(src, seeds_path, value_path, expect, skip_none=False):
    """min and max of value_path(seed) over the training seeds a report lists."""
    def fn(inp):
        seeds, prov = inp.get(src, seeds_path)
        if isinstance(seeds, dict):
            seeds = list(seeds)
        vals = []
        for s in seeds:
            try:
                v = inp.get(src, value_path(s))[0]
            except Missing:
                if skip_none:
                    continue
                raise
            vals.append(v)
        if not vals:
            if skip_none:
                return {"value": None, "seeds": seeds, "expect": expect, "prov": [prov], "range": True}
            raise Missing(f"{src}: no seed values")
        return {"value": [min(vals), max(vals)], "range": True, "seeds": seeds, "expect": expect,
                "per_seed": dict(zip(seeds, vals)), "prov": [prov]}
    return fn


def from_counts(tag, stratum, score, key):
    def fn(inp):
        data, path = inp.counts(tag)
        st = counts_stats(data, stratum, score, ks=(1, 16, 128))
        if key.startswith("pass@") and int(key[5:]) > max(1, data["n"] // 2):
            raise Missing(f"{tag}: k = {key[5:]} beyond n/2 = {data['n'] // 2}")
        if key not in st:
            raise Missing(f"{tag}: {key} not available")
        return {"value": st[key], "n": data["n"], "prov": [{"source": str(path), "canonical": f"evals/{tag}/counts.json",
                "json_path": ["problems", f"n_nums={stratum[0]}", key], "note": "grpo_passk.passk.pass_at_k estimator"
                if key.startswith("pass@") else "per-problem fields of counts.json"}]}
    return fn


# ---------------------------------------------------------------------------------------------- the registry

K_PASS = (1, 16, 128, 256, 512, 1024)
PASSK = {"reason_t06": "passk_reason_t06_{sc}.json", "reason_t1": "passk_reason_t1_{sc}.json",
         "direct_t06": "passk_direct_t06_{sc}.json", "direct_t1": "passk_direct_t1_{sc}.json",
         "adv": "passk_reason_adversarial_{sc}.json"}
# short name, report, tag, role, description
POOLED = [
    ("Base", "reason_t06", "base-n2048", "base", "base model, reason prompt, T 0.6, 8 eval seeds pooled (n 2048)"),
    ("Main", "reason_t06", "main-400-n2048", "model", "GRPO main (seed 0) step 400, T 0.6, pooled n 2048"),
    ("MainSOne", "reason_t06", "main-s1-400-n2048", "model", "GRPO main-s1 step 400, T 0.6, pooled n 2048"),
    ("BaseTOne", "reason_t1", "base-t1-n2048", "base", "base model, reason prompt, T 1.0, pooled n 2048"),
    ("MainTOne", "reason_t1", "main-t1-400-n2048", "model", "GRPO main step 400 at T 1.0, pooled n 2048"),
    ("MainSOneTOne", "reason_t1", "main-s1-t1-400-n2048", "model", "GRPO main-s1 step 400 at T 1.0, pooled n 2048"),
    ("DirBase", "direct_t06", "direct-base-n2048", "base", "base model, answer-only prompt, T 0.6, pooled n 2048"),
    ("Dir", "direct_t06", "direct-400-n2048", "model", "answer-only GRPO (seed 0) step 400, T 0.6, pooled n 2048"),
    ("DirSOne", "direct_t06", "direct-s1-400-n2048", "model", "answer-only GRPO seed 1 step 400, T 0.6, pooled n 2048"),
    ("DirBaseTOne", "direct_t1", "direct-base-t1-n2048", "base", "base, answer-only prompt, T 1.0, pooled n 2048"),
    ("DirTOne", "direct_t1", "direct-t1-400-n2048", "model", "answer-only GRPO step 400 at T 1.0, pooled n 2048"),
    ("DirSOneTOne", "direct_t1", "direct-s1-t1-400-n2048", "model", "answer-only GRPO seed 1 at T 1.0, pooled n 2048"),
    ("MainAdv", "adv", "main-400-n2048", "model", "GRPO main step 400 at T 0.6 against the base at T 1.0"),
    ("MainSOneAdv", "adv", "main-s1-400-n2048", "model", "GRPO main-s1 step 400 at T 0.6 against the base at T 1.0"),
]
for s in (2, 3, 4):
    POOLED += [(f"LongS{camel(str(s))}TOne", "reason_t1", f"long-s{s}-t1-400-n1024", "model",
                f"GRPO long-s{s} step 400 at T 1.0, pooled n 1024"),
               (f"LongS{camel(str(s))}TOneEnd", "reason_t1", f"long-s{s}-t1-3200-n1024", "model",
                f"GRPO long-s{s} step 3200 at T 1.0, pooled n 1024")]


def k_ok(k):
    def check(inp, src, tag):
        n = inp.get(src, ("models", tag, "n"))[0]
        if k > n // 2:
            raise Missing(f"{tag}: k = {k} beyond n/2 = {n // 2}")
    return check


def int_ci(fn):
    def g(inp):
        out = fn(inp)
        out["ci_kind"] = "int"
        return out
    return g


def same_base(src, tag):
    def check(inp):
        if inp.get(src, ("split_half_noise", "tag"))[0] != tag:
            raise Missing(f"{src}: the split-half noise floor belongs to another base")
    return check


def guarded(check, fn):
    def g(inp):
        check(inp)
        return fn(inp)
    return g


def add_pooled():
    for short, rep, tag, role, desc in POOLED:
        for sc in SCORES:
            src = PASSK[rep].format(sc=sc)
            for st, sname in STRAT.items():
                tail = f"{short}{sname}{SC[sc]}"
                d = f"{desc}; {st}; {sc} score"
                if rep != "adv":
                    for k in K_PASS:
                        spec(f"nPass{k_name(k)}{tail}", f"pass@{k}, {d}", "pass@k", "p3",
                             guarded(lambda inp, k=k, src=src, tag=tag: k_ok(k)(inp, src, tag),
                                     lookup(src, ("models", tag, "pass_at_k", st, str(k)),
                                            ci=("models", tag, "pass_at_k_ci", st, str(k)), n=("models", tag, "n"))))
                if role == "model":
                    vr = ("models", tag, "vs_ref", "strata", st)
                    spec(f"nDiffHead{tail}", f"paired difference model - reference at k = n/2 (headline), {d}", "band verdicts",
                         "d3", lookup(src, vr + ("headline", "mean"), ci=vr + ("headline", "ci95"),
                                      extra={"k": vr + ("headline", "k"), "band": vr + ("headline", "band")}))
                    for k in (1, 16, 128):
                        spec(f"nDiff{k_name(k)}{tail}", f"paired difference model - reference at k = {k}, {d}", "band verdicts",
                             "d3", lookup(src, vr + ("at", str(k), "mean"), ci=vr + ("at", str(k), "ci95")))
                    spec(f"nAheadTo{tail}", f"largest K with the model certified ahead at every k <= K (band, k <= n/2), "
                         f"{d}", "band verdicts", "int", lookup(src, vr + ("certified", "ahead_up_to")))
                    spec(f"nBehindFrom{tail}", f"smallest k from which the reference is certified ahead (k <= n/2; "
                         f"'none' if never), {d}", "band verdicts", "int",
                         lookup(src, vr + ("certified", "behind_from"), allow_null=True))
                    spec(f"nGained{tail}", f"problems solved by the model and never by the reference, {d}",
                         "reach", "int",
                         lookup(src, vr + ("gained",)))
                    spec(f"nLost{tail}", f"problems solved by the reference and never by the model, {d}",
                         "reach", "int",
                         lookup(src, vr + ("lost",)))
                    spec(f"nAboveLuckPrior{tail}", f"change in above-luck coverage against the prior null "
                         f"(registered H1 measure), {d}", "H1", "d3",
                         lookup(src, vr + ("above_luck_change", "prior", "mean"),
                                ci=vr + ("above_luck_change", "prior", "ci95")))
                else:
                    spec(f"nNoiseFloor{tail}", f"split-half noise floor (expected one-half-only problems; interval = "
                         f"95% range), {d}", "reach", "r1",
                         guarded(same_base(src, tag),
                                 int_ci(lookup(src, ("split_half_noise", "strata", st, "expected"),
                                               ci=("split_half_noise", "strata", st, "range95")))))
                    for null, nn in (("prior_sampler", "Prior"), ("floor", "Floor"), ("greedy_list", "Greedy")):
                        vn = ("models", tag, "vs_nulls", null, "strata", st)
                        for k in (128, 256, 512, 1024):
                            spec(f"nVs{nn}{k_name(k)}{tail}", f"{tag} minus the {null} null at k = {k}, {d}",
                                 "chance baselines", "d3",
                                 guarded(lambda inp, k=k, src=src, tag=tag: k_ok(k)(inp, src, tag),
                                         lookup(src, vn + ("at", str(k), "mean"), ci=vn + ("at", str(k), "ci95"))))
                        spec(f"nBehind{nn}From{tail}", f"smallest k from which the {null} null is certified ahead of "
                             f"{tag} (k <= n/2; 'none' if never), {d}", "chance baselines", "int",
                             lookup(src, vn + ("certified", "behind_from"), allow_null=True))
                        spec(f"nAhead{nn}To{tail}", f"largest K with {tag} certified ahead of the {null} null at every "
                             f"k <= K, {d}", "chance baselines", "int", lookup(src, vn + ("certified", "ahead_up_to")))
                if sc == "strict":
                    spec(f"nTrunc{short}{sname}", f"share of samples cut by the token cap, {desc}; {st}",
                         "budget", "pct0",
                         lookup(src, ("models", tag, "truncated_by_stratum", st)))
                    spec(f"nTokens{short}{sname}", f"mean generated tokens per sample, {desc}; {st}", "budget", "int",
                         lookup(src, ("models", tag, "mean_tokens_by_stratum", st)))
                if rep != "adv":
                    for oc, on in (("wrong_value", "WrongValue"), ("no_answer", "NoAnswer"), ("correct", "Correct"),
                                   ("malformed", "Malformed")):
                        spec(f"nOut{on}{tail}", f"share of samples with outcome {oc}, {d}", "inside a sample", "p2",
                             lookup(src, ("models", tag, "outcomes", st, oc)))
    # the target-blind nulls (prompt-independent), from the T 0.6 reason report
    for st, sname in STRAT.items():
        for k in (1, 16, 128, 256, 512, 1024):
            src = "passk_reason_t06_strict.json"
            spec(f"nPrior{k_name(k)}{sname}", f"target-blind prior sampler pass@{k}, {st}", "chance baselines", "p3",
                 lookup(src, ("template_prior", st, "prior_sampler", str(k))))
            spec(f"nFloor{k_name(k)}{sname}", f"uniform guessing floor pass@{k}, {st}", "chance baselines", "p3",
                 lookup(src, ("guessing_floor", st, "pass_at_k", str(k))))
            spec(f"nGreedy{k_name(k)}{sname}", f"greedy target-blind list of {k} shapes, coverage, {st}",
                 "chance baselines", "p3",
                 lookup(src, ("template_prior", st, "greedy_list", str(k))))
    for st, sname in (("4_numbers", "Four"), ("3_numbers", "Three"), ("all", "All")):
        spec(f"nProblems{sname}", f"eval problems in {st}", "setup", "int",
             lookup("passk_reason_t06_strict.json", ("strata", st)))


SEEDSETS = [("Reason", "seeds_reason_t06_{sc}.json", 5, "reason GRPO step 400 (main recipe), T 0.6, vs pooled base"),
            ("ReasonTOne", "seeds_reason_t1_{sc}.json", 5, "reason GRPO step 400 at T 1.0 (n 256), vs pooled base T 1.0"),
            ("ReasonTOnePooled", "seeds_reason_t1_pooled_{sc}.json", 5,
             "reason GRPO step 400 at T 1.0, eval seeds pooled (n 1024-2048), vs pooled base T 1.0 "
             "(input of the large-k verdict)"),
            ("Direct", "seeds_direct_t06_{sc}.json", 5, "answer-only GRPO step 400, T 0.6, vs pooled direct base"),
            ("DirectTOne", "seeds_direct_t1_{sc}.json", 5, "answer-only GRPO step 400 at T 1.0, vs pooled base T 1.0"),
            ("QReason", "seeds_q17_reason_{sc}.json", 2, "Qwen3-1.7B reason GRPO step 400 vs its base"),
            ("QDirect", "seeds_q17_direct_{sc}.json", 2, "Qwen3-1.7B answer-only GRPO step 400 vs its base")]
ARMS = {"g4": "GFour", "g16": "GSixteen", "beta0.01": "BetaOne", "beta0.04": "BetaFour", "dapo": "Dapo"}
LATE = [("Late", "seeds_reason_late_{sc}.json", 3, "step 400 -> 3200, fresh seeds long-s2..s4, T 0.6"),
        ("LateTOne", "seeds_reason_late_t1_{sc}.json", 3, "step 400 -> 3200, fresh seeds, T 1.0, n 1024"),
        ("LateSixteenHundred", "seeds_reason_late1600_{sc}.json", 5, "step 400 -> 1600, five seeds, T 0.6"),
        ("LateSixteenHundredTOne", "seeds_reason_late1600_t1_{sc}.json", 2, "step 400 -> 1600, main seeds, T 1.0"),
        ("LateFresh", "seeds_reason_200to400_{sc}.json", 3, "step 200 -> 400, fresh seeds long-s2..s4, T 0.6"),
        ("LateDirect", "seeds_direct_late_{sc}.json", 3, "answer-only step 400 -> 3200, seeds s2..s4, T 0.6"),
        ("LateMain", "seeds_reason_200to400_main_{sc}.json", 2,
         "step 200 -> 400, main and main-s1 (the runs that suggested the late decline; not the late-change test)")]


def add_seeds():
    for name, pat, expect, desc in SEEDSETS:
        spec(f"nSeeds{name}", f"training seeds in the report, {desc}", "training seeds", "int",
             lambda inp, pat=pat: {"value": len(inp.get(pat.format(sc="lenient"), ("seeds",))[0]),
                                   "prov": [inp.get(pat.format(sc="lenient"), ("seeds",))[1]]})
        for sc in SCORES:
            src = pat.format(sc=sc)
            for st, sname in STRAT.items():
                tail = f"{name}{sname}{SC[sc]}"
                d = f"{desc}; {st}; {sc}"
                b = ("vs_base", "strata", st)
                for k in (1, 128):
                    spec(f"nPass{k_name(k)}Range{tail}", f"range over training seeds of pass@{k}, {d}",
                         "training seeds", "p3",
                         over_seeds(src, ("seeds",), lambda s, k=k, b=b: b + ("seeds", s, "pass_at_k", str(k)), expect))
                    spec(f"nSeedDiff{k_name(k)}{tail}", f"seed mean of model - base at k = {k} (interval: seed-level, "
                         f"envelope of t and combined), {d}", "training seeds", "d3",
                         lookup(src, b + ("seed_mean", str(k), "mean"), ci=b + ("seed_mean", str(k), "seed_level_ci95"),
                                n=b + ("seed_mean", str(k), "S"),
                                extra={"boot_ci95": b + ("seed_mean", str(k), "boot_ci95"),
                                       "p_seed_level": b + ("seed_mean", str(k), "p_seed_level")}))
                    spec(f"nSeedsAheadAt{k_name(k)}{tail}", f"seeds certified ahead at k = {k}, {d}", "training seeds",
                         "int", lookup(src, b + ("verdicts", "seed_ahead_at_k", str(k))))
                    spec(f"nSeedsBehindAt{k_name(k)}{tail}", f"seeds with the base certified ahead at k = {k}, {d}",
                         "training seeds", "int", lookup(src, b + ("verdicts", "ref_ahead_at_k", str(k))))
                spec(f"nSeedsCrossover{tail}", f"seeds with a certified crossover (k <= n/2), {d}", "training seeds",
                     "int", lookup(src, b + ("verdicts", "certified_crossover")))
                spec(f"nAheadToRange{tail}", f"range over seeds of the largest K certified ahead at every k <= K, {d}",
                     "rule5", "int", over_seeds(src, ("seeds",), lambda s, b=b: b + ("seeds", s, "certified",
                                                                                       "ahead_up_to"), expect))
                spec(f"nBehindFromRange{tail}", f"range over seeds of the smallest k with the base certified ahead "
                     f"('none' if no seed has one), {d}", "training seeds", "int",
                     over_seeds(src, ("seeds",), lambda s, b=b: b + ("seeds", s, "certified", "behind_from"), expect,
                                skip_none=True))
                if name in ("Reason", "ReasonTOne"):
                    for arm, an in ARMS.items():
                        for k in (1, 128):
                            a = ("ablation", "arms", arm, "strata", st, str(k))
                            spec(f"nAbl{an}{k_name(k)}{tail}", f"ablation arm {arm} minus the main-recipe seeds at "
                                 f"k = {k} (interval: t on the pooled between-seed SD), {d}", "ablations", "d3",
                                 lookup(src, a + ("contrast",), ci=a + ("t_ci95",), extra={"verdict": a + ("verdict",),
                                        "boot_ci95": a + ("boot_ci95",), "arm_runs": a + ("arm_runs",)}))
                            spec(f"nAblVerdict{an}{k_name(k)}{tail}", f"verdict of the {arm} contrast at k = {k} "
                                 f"('arm higher' / 'arm lower' / 'not resolved'), {d}", "ablations", "text",
                                 lookup(src, a + ("verdict",)))
    for name, pat, expect, desc in LATE:
        for sc in SCORES:
            src = pat.format(sc=sc)
            for st, sname in STRAT.items():
                tail = f"{name}{sname}{SC[sc]}"
                r = ("late", "strata", st, "rule7")
                spec(f"nLate{tail}", f"seed-averaged late change of pass@k at the late-change test's k (interval: "
                     f"seed level), {desc}; {st}; {sc}", "late change", "d3",
                     lookup(src, r + ("mean",), ci=r + ("seed_level_ci95",), n=r + ("S",),
                            extra={"k": r + ("k",), "boot_ci95": r + ("boot_ci95",), "narrowing": r + ("narrowing",),
                                   "narrowing_over_seeds": r + ("narrowing_over_seeds",), "text": r + ("text",)}))
                spec(f"nLateBoot{tail}", f"the same late change with its problem-bootstrap interval, {desc}; {st}; "
                     f"{sc}", "late change", "d3", lookup(src, r + ("mean",), ci=r + ("boot_ci95",)))
                spec(f"nLateSeedsBelow{tail}", f"seeds whose late change is below zero, {desc}; {st}; {sc}", "late change",
                     "int", lookup(src, r + ("seeds_below_zero",)))


CONF = {"reason: pass@1 - base, T 0.6": "ReasonPassOne", "reason: pass@128 - base, T 0.6": "ReasonOneTwentyEight",
        "reason: pass@128 - base, T 1.0": "ReasonOneTwentyEightTOne",
        "reason: pass@512 - base, T 1.0, pooled": "ReasonFiveTwelveTOne",
        "reason: late change pass@128, T 0.6": "ReasonLate", "direct: pass@1 - base, T 0.6": "DirectPassOne",
        "direct: pass@128 - base, T 0.6": "DirectOneTwentyEight",
        "direct: pass@128 - base, T 1.0": "DirectOneTwentyEightTOne",
        "direct: late change pass@128, T 0.6": "DirectLate"}


def conf_lookup(label, field, ci=None):
    def fn(inp):
        data, p, note = inp.load("confirmatory.json")
        for i, e in enumerate(data["endpoints"]):
            if e["name"] == label:
                if e.get("S", 0) == 0:
                    raise Missing(f"endpoint {label!r}: no seed has its tags yet")
                path = ("endpoints", i) + field
                v, prov = inp.get("confirmatory.json", path)
                out = {"value": v, "prov": [prov], "n": e.get("S"), "extra": {"status": e.get("status")}}
                if str(e.get("status", "")).startswith("partial"):
                    out["partial"] = str(e["status"]).replace("partial (", "").replace(" seeds)", "").replace(" of ", "/")
                if ci:
                    out["interval"] = inp.get("confirmatory.json", ("endpoints", i) + ci)[0]
                return out
        raise Missing(f"confirmatory.json: no endpoint {label!r}")
    return fn


def add_confirmatory():
    for label, short in CONF.items():
        d = f"confirmatory endpoint '{label}' (Holm family; 4-number, lenient)"
        spec(f"nConf{short}", f"{d}: seed mean (interval: seed level)", "confirmatory", "d3",
             conf_lookup(label, ("stats", "mean"), ci=("stats", "seed_level_ci95")))
        spec(f"nConf{short}P", f"{d}: seed-level p", "confirmatory", "pval", conf_lookup(label, ("p",)))
        spec(f"nConf{short}Holm", f"{d}: Holm-adjusted seed-level p", "confirmatory", "pval",
             conf_lookup(label, ("p_holm",)))
        spec(f"nConf{short}S", f"{d}: training seeds", "confirmatory", "int", conf_lookup(label, ("S",)))


EXCHANGE = [("Reason", "exchange_reason_t06_{sc}.json", "main-400 x8 against base x8, T 0.6"),
            ("ReasonTOne", "exchange_reason_t1_{sc}.json", "main-t1-400 x8 against base-t1 x8, T 1.0"),
            ("ReasonSOne", "exchange_reason_s1_t06_{sc}.json", "main-s1-400 x8 against base x8, T 0.6"),
            ("ReasonSOneTOne", "exchange_reason_s1_t1_{sc}.json", "main-s1-t1-400 x8 against base-t1 x8, T 1.0"),
            ("Direct", "exchange_direct_t06_{sc}.json", "direct-400 x8 against direct-base x8, T 0.6"),
            ("VsBaseTZeroThree", "exchange_vs_base_t03_{sc}.json", "main-400 against the base at T 0.3")]


def add_exchange():
    for name, pat, desc in EXCHANGE:
        for sc in SCORES:
            src = pat.format(sc=sc)
            for st, sname in STRAT.items():
                tail = f"{name}{sname}{SC[sc]}"
                b = ("strata", st)
                for k in (1, 16, 128):
                    spec(f"nRate{k_name(k)}{tail}", f"exchange rate k_eq(k)/k at k = {k} (base samples per trained "
                         f"sample), {desc}; {st}; {sc}", "reach", "r1",
                         lookup(src, b + ("at_k", str(k), "rate"), ci=b + ("at_k", str(k), "rate_ci95"),
                                extra={"censored": b + ("at_k", str(k), "censored")}))
                spec(f"nTokenRate{tail}", f"exchange rate at k = 1 per generated token, {desc}; {st}; {sc}",
                     "reach", "r1",
                     lookup(src, b + ("at_k", "1", "token_rate"), ci=b + ("at_k", "1", "token_rate_ci95")))
                spec(f"nTokenRatio{tail}", f"mean tokens base / model, {desc}; {st}; {sc}", "budget", "x2",
                     lookup(src, b + ("token_ratio",), ci=b + ("token_ratio_ci95",)))


CAPS = [("cap_reason_t06.json", {"base+7": "Base", "main-400+7": "Main"}, "pooled 8 eval seeds, T 0.6"),
        ("cap_reason_t1.json", {"base-t1+7": "BaseTOne", "main-t1-400+7": "MainTOne"}, "pooled 8 eval seeds, T 1.0"),
        ("cap_reason_single.json", {"base-t1": "BaseTOneSingle", "main-400": "MainSingle", "base": "BaseSingle",
                                    "len2k-400": "LenTwoKSingle", "base-L2k": "BaseLTwoKSingle"}, "one eval seed, n 256")]


def add_caps():
    for src, groups, desc in CAPS:
        for g, gn in groups.items():
            for cap in (64, 128, 256, 512, 1024, 2048):
                for st, sname in STRAT.items():
                    c = ("groups", g, "caps", str(cap), st)
                    spec(f"nCapTrunc{gn}{words(cap)}{sname}", f"share of samples cut at a {cap}-token cap, {g}, "
                         f"{desc}; {st}", "budget", "pct0", lookup(src, c + ("truncated",)))
                    for sc in SCORES:
                        for k in (1, 128):
                            def fn(inp, src=src, g=g, cap=cap, c=c, sc=sc, k=k):
                                n = inp.get(src, ("groups", g, "n", str(cap)))[0]
                                if k > n // 2:
                                    raise Missing(f"{g}: k = {k} beyond n/2 at cap {cap}")
                                out = lookup(src, c + (sc, str(k)))(inp)
                                out["n"] = n
                                return out
                            spec(f"nCapPass{k_name(k)}{gn}{words(cap)}{sname}{SC[sc]}", f"pass@{k} of {g} with its "
                                 f"samples cut at {cap} tokens, {desc}; {st}; {sc}", "budget", "p3", fn)


REACH = {"t0.6": "Main", "t1.0": "MainTOne", "t0.6-s1": "MainSOne", "t1.0-s1": "MainSOneTOne", "direct": "Dir",
         "direct-t1.0": "DirTOne"}


def add_reach():
    for label, pn in REACH.items():
        for sc in SCORES:
            src = f"reach_{sc}.json"
            for st, sname in STRAT.items():
                tail = f"{pn}{sname}{SC[sc]}"
                d = f"reach pair {label} at matched n; {st}; {sc}"
                p = ("pairs", label, "strata", st)
                for key, kn in (("model_only", "ModelOnly"), ("base_only", "BaseOnly"), ("both", "Both"),
                                ("neither", "Neither")):
                    spec(f"nReach{kn}{tail}", f"problems {key.replace('_', ' ')}, {d}", "reach", "int",
                         lookup(src, p + ("counts", key), n=("pairs", label, "n_model")))
                spec(f"nReachBhModelOnly{tail}", f"model-only problems with a BH-significant exact test, {d}", "reach",
                     "int", lookup(src, p + ("exact", "model_higher", "bh_model_only")))
                spec(f"nReachBhBaseOnly{tail}", f"base-only problems with a BH-significant exact test, {d}", "reach",
                     "int", lookup(src, p + ("exact", "base_higher", "bh_base_only")))
                spec(f"nReachRatioAboveOne{tail}", f"model-only problems whose 95% lower bound of the rate ratio is "
                     f"above 1, {d}", "reach", "int",
                     lookup(src, p + ("exact", "rate_ratio_lower_95", "model_only", "above_1")))
                spec(f"nReachCertifiedLosses{tail}", f"certified losses (not-new-reach rule), {d}", "reach", "int",
                     lookup(src, p + ("c6", "certified_losses")))
        spec(f"nReachN{pn}", f"samples per problem on each side, reach pair {label}", "reach", "int",
             lookup("reach_strict.json", ("pairs", label, "n_model")))
    for setname, sn in (("E7", "ESeven"), ("X4-reason", "XFourReason"), ("X4-direct", "XFourDirect")):
        spec(f"nSet{sn}Problems", f"problems in the {setname} set", "reach", "int",
             lookup("reach_strict.json", ("sets", setname, "problems")))
    for sc in SCORES:
        src = f"reach_{sc}.json"
        for st, sname in STRAT.items():
            for setname, sn, models in (("E7", "ESeven", ["main-gained-400"]),
                                        ("X4-reason", "XFourReason", ["main-lost-400", "main-s1-lost-400",
                                                                      "g16-s1-lost-400"]),
                                        ("X4-direct", "XFourDirect", ["direct-lost-400"])):
                s = ("sets", setname)
                if st != "4_numbers":
                    continue  # the sets are index lists over all problems; reported as counts
                spec(f"nSet{sn}BaseSolved{SC[sc]}", f"problems of {setname} the base solves in the resample, {sc}",
                     "reach", "int", lookup(src, s + ("scores", sc, "base", "solved"), n=s + ("base", "n")))
                for m in models:
                    mn = camel(m)
                    spec(f"nSet{sn}{mn}Solved{SC[sc]}", f"problems of {setname} that {m} solves in the resample, {sc}",
                         "reach", "int", lookup(src, s + ("scores", sc, "models", m, "solved"),
                                             n=s + ("scores", sc, "models", m, "n")))
                    for key, kn in (("model_only", "ModelOnly"), ("base_only", "BaseOnly"), ("neither", "Neither")):
                        spec(f"nSet{sn}{mn}{kn}{SC[sc]}", f"{setname}: problems {key.replace('_', ' ')} ({m} against "
                             f"the base resample), {sc}", "reach", "int",
                             lookup(src, s + ("scores", sc, "models", m, "parts", "set", "counts", key)))


def add_fresh():
    """Fresh confirmation split (docs/fresh_split_prereg.md; reports analysis/paper/fresh_*.json).
    Strict score, as registered. Names: nFr<what><model><stratum>."""
    reports = (("fresh_reason_n1024.json", "base-n1024", [("main-400-n1024", "MainN")], "BaseN", (1, 128, 512, 1024)),
               ("fresh_direct_n1024.json", "direct-base-n1024", [("direct-s4-400-n1024", "DirN")], "DirBaseN",
                (1, 128, 512, 1024)),
               ("fresh_reason_n256.json", "base", [("main-s1-400", "MainSOne"), ("main-400", "MainSmall")], "BaseSmall",
                (1, 128, 256)),
               ("fresh_reason_t1.json", "base-t1", [("main-t1-400", "MainTOne")], "BaseTOne", (1, 128, 256)))
    for src, base, models, bshort, ks in reports:
        for tag, short in [(base, bshort)] + models:
            for st, sname in list(STRAT.items()) + [("all", "All")]:
                d = f"{tag} on the fresh split, {st}, strict"
                for k in ks:
                    spec(f"nFrPass{k_name(k)}{short}{sname}", f"pass@{k}, {d}", "fresh", "p3",
                         lookup(src, ("models", tag, "pass_at_k", st, str(k)),
                                ci=("models", tag, "pass_at_k_ci", st, str(k)), n=("models", tag, "n")))
                if tag == base:
                    continue
                vr = ("models", tag, "vs_ref", "strata", st)
                spec(f"nFrAheadTo{short}{sname}", f"largest K with {tag} certified ahead of {base} at every k <= K, {d}",
                     "fresh", "int", lookup(src, vr + ("certified", "ahead_up_to")))
                spec(f"nFrBehindFrom{short}{sname}", f"smallest k from which {base} is certified ahead of {tag} "
                     f"('none' if never), {d}", "fresh", "int", lookup(src, vr + ("certified", "behind_from"), allow_null=True))
                spec(f"nFrClaimMax{short}{sname}", f"largest k of the certified range (k <= n/2), {d}", "fresh", "int",
                     lookup(src, vr + ("certified", "k_max")))
                spec(f"nFrAboveLuck{short}{sname}", f"change in above-luck coverage against the prior null, {tag} - {base}, "
                     f"{d}", "fresh", "d3", lookup(src, vr + ("above_luck_change", "prior", "mean"),
                                                    ci=vr + ("above_luck_change", "prior", "ci95")))
                spec(f"nFrTrunc{short}{sname}", f"share of {tag} samples cut by the token cap, {d}", "fresh", "pct0",
                     lookup(src, ("models", tag, "truncated_by_stratum", st)))


def add_direct_shapes():
    # H5: does the answer-only model solve more 3-number problems above its OWN shape null than the base does?
    for m, mn in (("direct-400", "Dir"), ("direct-s1-400", "DirSOne")):
        b = ("models", m, "vs_ref", "strata", "3_numbers", "above_luck_change", "own")
        spec(f"nOwnCovChange{mn}ThreeStr", f"change in the share of 3-number problems solved above the model's own-shape "
             f"null (p < 1e-4), {m} against the answer-only base, eval seed 0 (n 256), strict",
             "answer-only collapse", "d3",
             lookup("passk_direct_n256_strict.json", b + ("mean",), ci=b + ("ci95",)))
    for g, gn in (("direct-base-x8", "DirBase"), ("direct-400-x8", "Dir"), ("direct-s1-400-x8", "DirSOne")):
        for st, sname in STRAT.items():
            m = ("models", g, "strata", st)
            src = "direct_shapes_pooled.json"
            tail = f"{gn}{sname}Str"   # direct_shapes.py's default score is strict
            spec(f"nLiftOwn{tail}", f"pooled lift of valid answers over the model's own shapes on other problems, {g}, "
                 f"8 eval seeds pooled; {st}; strict", "answer-only collapse", "x2",
                 lookup(src, m + ("pooled_lift", "own", "value"), ci=m + ("pooled_lift", "own", "ci95")))
            spec(f"nLiftPrior{tail}", f"pooled lift over the target-blind prior, {g}; {st}; strict",
                 "answer-only collapse", "x2",
                 lookup(src, m + ("pooled_lift", "prior", "value"), ci=m + ("pooled_lift", "prior", "ci95")))
            spec(f"nAnswersMedian{tail}", f"median distinct final-answer strings per problem (budget-or-format "
                 f"measure), {g}; {st}", "answer-only collapse", "num", lookup(src, m + ("answer_strings", "median")))
            spec(f"nModalCorrect{tail}", f"share of problems whose modal answer is correct, {g}; {st}",
                 "answer-only collapse", "p3",
                 lookup(src, m + ("modal_correct", "value"), ci=m + ("modal_correct", "ci95")))
            spec(f"nModalShare{tail}", f"mean share of samples on the modal answer, {g}; {st}",
                 "answer-only collapse", "p2",
                 lookup(src, m + ("modal_share",)))
    for pat, ref, tags in (("len128_answers_{sc}.json", "base-L128", ["len128-400", "len128-s1-400", "base-L128",
                                                                       "main-400", "direct-400"]),
                           ("len128_answers_t1_{sc}.json", "base-t1-L128", ["len128-t1-400", "len128-s1-t1-400",
                                                                             "base-t1-L128"])):
        for sc in SCORES:
            src = pat.format(sc=sc)
            for t in tags:
                spec(f"nAnswersMedian{camel(t)}Four{SC[sc]}", f"median distinct final-answer strings per 4-number "
                     f"problem (budget-or-format measure), {t}, from {src}", "rule6", "num",
                     lookup(src, ("models", t, "strata", "4_numbers", "answer_strings", "median")))


NLL = ["main-50_vs_base", "main-200_vs_base", "main-400_vs_base", "main-s1-400_vs_base", "g16-400_vs_base",
       "beta0.04-400_vs_base", "direct-400_vs_direct-base", "base-t1_vs_base", "long-s2-400_vs_base",
       "long-s2-3200_vs_base"]


def add_nll():
    for stem in NLL:
        tag = stem.split("_vs_")[0]
        for st, sname in STRAT.items():
            p = ("pairs", stem, "strata", st)
            spec(f"nNll{camel(tag)}{sname}", f"mean per-token NLL under the base of correct completions, {tag} minus "
                 f"the base's own; {st}", "ablations", "d3",
                 lookup("nll_report.json", p + ("nll_diff", "value"), ci=p + ("nll_diff", "ci95"),
                        n=p + ("problems",)))
            spec(f"nNllScale{camel(tag)}{sname}", f"the same difference in units of the base's T 1.0 - T 0.6 gap; "
                 f"{st}", "ablations", "x2", lookup("nll_report.json", p + ("scale", "ratio")))


SWAP = [("target_swap_reason.json", "v2", [("base:base-swap", "Base"), ("main-400:main-swap-400", "Main"),
                                            ("main-s1-400:main-s1-swap-400", "MainSOne")]),
        ("target_swap_direct.json", "final", [("direct-base:direct-base-swap", "DirBase"),
                                               ("direct-400:direct-swap-400", "Dir"),
                                               ("direct-s1-400:direct-s1-swap-400", "DirSOne")])]


def add_swap():
    for src, ext, models in SWAP:
        for key, mn in models:
            for st, sname in STRAT.items():
                e = ("models", key, "strata", st, "extractors", ext)
                spec(f"nSwapS{mn}{sname}", f"target sensitivity S (extractor {ext}) of {key}; {st}",
                     "inside a sample", "p3",
                     lookup(src, e + ("S", "value"), ci=e + ("S", "ci95"), n=e + ("pairs",)))
                if not mn.endswith("Base"):
                    spec(f"nSwapSMinusBase{mn}{sname}", f"S of {key} minus the base's S (extractor {ext}); {st}", "inside a sample",
                         "d3", lookup(src, e + ("S_minus_base", "value"), ci=e + ("S_minus_base", "ci95")))
                pp = ("models", key, "strata", st, "pass_at_1")
                spec(f"nSwapPassOneDelta{mn}{sname}", f"pass@1 twin minus original, {key}; {st}",
                     "inside a sample", "d3",
                     lookup(src, pp + ("twin_minus_orig", "value"), ci=pp + ("twin_minus_orig", "ci95")))


SD_TAGS = ["base", "base-t1", "base-s1", "main-50", "main-100", "main-150", "main-200", "main-250", "main-300",
           "main-350", "main-400", "main-s1-400", "long-s2-400", "long-s3-400", "long-s4-400", "long-s2-3200",
           "long-s3-3200", "long-s4-3200", "beta0.04-400", "g4-400", "g16-400", "dapo-400", "len128-L1k-400",
           "len2k-L1k-400", "base-persist", "base-shot"]
SD_DIRECT = ["direct-base", "direct-400", "direct-s1-400", "direct-s2-400"]
SD_Q17 = ["q17-base", "q17-main-400", "q17-main-s1-400"]
SD_Q17_DIRECT = ["q17-direct-base", "q17-direct-400", "q17-direct-s1-400"]


def add_search():
    for ver, vn in (("v2", ""), ("v1", "VOne")):
        for src, tags in ((f"search_decompose_{ver}.json", SD_TAGS), (f"search_decompose_direct_{ver}.json", SD_DIRECT),
                          (f"search_decompose_q17_{ver}.json", SD_Q17),                 # Qwen3-1.7B
                          (f"search_decompose_q17_direct_{ver}.json", SD_Q17_DIRECT)):
            for t in tags:
                b = ("strata", "4_numbers", "tags", t)
                tn = camel(t)
                d = f"{t}, extractor {ver}, 4-number problems"
                spec(f"nCands{tn}{vn}", f"candidate expressions per sample, {d}", "inside a sample", "r1",
                     lookup(src, b + ("candidates_per_sample",)))
                spec(f"nFirstHitRate{tn}{vn}", f"hit rate of the first candidate, {d}", "inside a sample", "p3",
                     lookup(src, b + ("first_candidate_hit_rate",)))
                spec(f"nNoCand{tn}{vn}", f"share of samples without a candidate, {d}", "inside a sample", "p3",
                     lookup(src, b + ("p_no_candidate",)))
                spec(f"nPHit{tn}{vn}", f"P(some candidate hits the target), {d}",
                     "inside a sample", "p3", lookup(src, b + ("p_hit",)))
                for sc in SCORES:
                    spec(f"nCorrFin{tn}{vn}{SC[sc]}", f"P(correct | finished), {d}, {sc}", "inside a sample", "p2",
                         lookup(src, b + ("p_correct_given_finished", sc)))
                    spec(f"nSelection{tn}{vn}{SC[sc]}", f"P(correct | some candidate hits), {d}, {sc}",
                         "inside a sample", "p2",
                         lookup(src, b + ("selection", sc)))
                if ver == "v2":
                    spec(f"nTruncSearch{tn}", f"share of samples cut by the cap (from the samples' flags), {t}, "
                         f"4-number problems", "budget", "pct0", lookup(src, b + ("p_truncated",)))
        src = f"search_decompose_{ver}.json"
        sm = ("strata", "4_numbers", "seed_mean")
        tg = ("strata", "4_numbers", "tags")
        for key, kn, kind in (("candidates_per_sample", "Cands", "r1"), ("first_candidate_hit_rate", "FirstHitRate", "p3"),
                              ("p_truncated", "TruncSearch", "pct0")):
            spec(f"n{kn}Range{vn}", f"range over the main-recipe seeds of {key}, extractor {ver}, 4-number",
                 "inside a sample", kind,
                 over_seeds(src, sm + ("seeds",), lambda s, key=key: tg + (s, key), 5))
        for sc in SCORES:
            spec(f"nCorrFinRange{vn}{SC[sc]}", f"range over seeds of P(correct | finished), extractor {ver}, {sc}", "inside a sample",
                 "p2", over_seeds(src, sm + ("seeds",), lambda s, sc=sc: tg + (s, "p_correct_given_finished", sc), 5))
            dec = sm + ("decomposition", sc)
            spec(f"nDecTotal{vn}{SC[sc]}", f"seed mean of the gain in log pass@1 (interval: t over seeds), extractor "
                 f"{ver}, 4-number, {sc}", "inside a sample", "r2",
                 lookup(src, dec + ("total", "value"), ci=dec + ("total", "t95"), extra={"ci95": dec + ("total", "ci95")}))
            for term, tn in (("format", "Format"), ("persistence", "Persistence"), ("proposal", "Proposal")):
                bx = dec + ("by_extrapolation", "model", "terms", term)
                spec(f"nDec{tn}{vn}{SC[sc]}", f"seed mean of the {term} term of the gain in log pass@1 (interval: t "
                     f"over seeds), extractor {ver}, 4-number, {sc}", "inside a sample", "r2",
                     lookup(src, bx + ("value",), ci=bx + ("t95",), extra={"ci95": bx + ("ci95",)}))
                spec(f"nDec{tn}Share{vn}{SC[sc]}", f"share of the gain due to the {term} term (interval: problem "
                     f"bootstrap), extractor {ver}, 4-number, {sc}", "inside a sample", "pct0",
                     lookup(src, bx + ("share",), ci=bx + ("share_ci95",)))
                for ex, en in (("model", ""), ("last", "Last")):
                    spec(f"nDec{tn}Range{en}{vn}{SC[sc]}", f"range over seeds of the {term} term (extrapolation {ex}), "
                         f"extractor {ver}, 4-number, {sc}", "inside a sample", "r2",
                         over_seeds(src, sm + ("seeds",), lambda s, dec=dec, ex=ex, term=term:
                                    dec + ("by_extrapolation", ex, "terms", term, "per_seed", s), 5))
            for t in ("main-400", "main-s1-400", "long-s2-400", "long-s3-400", "long-s4-400"):
                r = ("registered", sc, "4_numbers", t)
                spec(f"nHTwoShare{camel(t)}{vn}{SC[sc]}", f"registered H2 split: share of v + M in the gain, {t}, "
                     f"extractor {ver}, 4-number, {sc}", "H1", "p2",
                     lookup(src, r + ("share_v_plus_M",), ci=r + ("share_v_plus_M_ci95",)))
        for rank in (1, 2, 3, 4):
            def fh(inp, src=src, rank=rank):
                rows, prov = inp.get(src, sm + ("first_hit", "stratified"))
                row = next((r for r in rows if r["rank"] == rank), None)
                if row is None:
                    raise Missing(f"{src}: no rank {rank}")
                return {"value": row["seed_mean"], "interval": row["ci95"], "prov": [prov],
                        "extra": {"t95": row["t95"], "range": row["range"], "text": row["text"]}}
            spec(f"nFirstHitRel{k_name(rank)}{vn}", f"seed-mean relative difference of the first-hit probability "
                 f"within {rank} candidates, trained against base (interval: problem bootstrap; t95 in extra), "
                 f"extractor {ver}, 4-number", "inside a sample / rule9margin", "rel1", fh)

            def fht(inp, src=src, rank=rank):
                rows, prov = inp.get(src, sm + ("first_hit", "stratified"))
                row = next((r for r in rows if r["rank"] == rank), None)
                if row is None:
                    raise Missing(f"{src}: no rank {rank}")
                return {"value": row["seed_mean"], "interval": row["t95"], "prov": [prov]}
            spec(f"nFirstHitRelT{k_name(rank)}{vn}", f"the same with its t-interval over seeds", "inside a sample / rule9margin",
                 "rel1", fht)
    for t in SD_TAGS + SD_DIRECT:
        b = ("strata", "4_numbers", "tags", t)
        src = "search_diversity_direct_v2.json" if t in SD_DIRECT else "search_diversity_v2.json"
        spec(f"nUnion{camel(t)}", f"distinct candidate expressions in 256 samples, {t}, extractor v2, 4-number", "late change",
             "r1", lookup(src, b + ("union", "value"), ci=b + ("union", "ci95")))
        spec(f"nFirstEntropy{camel(t)}", f"entropy (nats) of the first candidate across samples, {t}, 4-number", "late change",
             "p2", lookup(src, b + ("first_entropy", "value"), ci=b + ("first_entropy", "ci95")))
        spec(f"nFinalAnswers{camel(t)}", f"distinct final answers per problem, {t}, 4-number", "late change", "r1",
             lookup(src, b + ("final_answers_distinct", "value"), ci=b + ("final_answers_distinct", "ci95")))


# single eval tags read from evals/<tag>/counts.json (n 256 unless stated by the tag's own n)
COUNT_TAGS = ["base-t1", "base-L128", "base-t1-L128", "len128-400", "len128-s1-400", "len128-t1-400",
              "len128-s1-t1-400", "len128-s1-L1k-400", "len2k-400", "len2k-s1-400", "main-L2k-400", "base-L2k",
              "main-asdirect-400", "main-s1-asdirect-400", "main-t1-400", "direct-t1-400", "direct-base-t1",
              "base-persist", "base-shot", "base-t0.3", "base-greedy", "main-400", "main-s1-400", "g4-400", "g16-400",
              "g16-s1-400", "beta0.01-400", "beta0.04-400", "beta0.04-s1-400", "dapo-400", "dapo-s1-400",
              "len256-400", "len512-400", "q17-base", "q17-main-400", "q17-direct-base", "q17-direct-400"]


def add_counts():
    for tag in COUNT_TAGS:
        tn = camel(tag)
        for st, sname in STRAT.items():
            for sc in SCORES:
                for k in (1, 128):
                    spec(f"nK{k_name(k)}{tn}{sname}{SC[sc]}", f"pass@{k} of the single eval {tag} (counts.json); {st}; "
                         f"{sc}", "T1-T3", "p3", from_counts(tag, st, sc, f"pass@{k}"))
            spec(f"nKTrunc{tn}{sname}", f"share of samples cut by the cap, {tag}; {st}", "budget", "pct0",
                 from_counts(tag, st, "strict", "truncated"))
            spec(f"nKTokens{tn}{sname}", f"mean generated tokens per sample, {tag}; {st}", "budget", "int",
                 from_counts(tag, st, "strict", "mean_tokens"))


POOLED_TAGS = ["base-n2048", "main-400-n2048", "direct-base-n2048", "direct-400-n2048", "base-t1-n2048",
               "main-s1-400-n2048", "direct-s1-400-n2048"]


def add_dispersion():
    for tag in POOLED_TAGS:
        for st, sname in STRAT.items():
            for sc in SCORES:
                def fn(inp, tag=tag, st=st, sc=sc, what="ratio"):
                    data, path = inp.counts(tag)
                    v = dig(data, ("pooled_from", "dispersion", sc, st, what), tag)
                    return {"value": v, "n": data["n"], "prov": [{"source": str(path), "canonical": f"evals/{tag}/counts.json",
                            "json_path": ["pooled_from", "dispersion", sc, st, what], "note": ""}]}
                spec(f"nDispRatio{camel(tag)}{sname}{SC[sc]}", f"eval-seed dispersion ratio (1 = binomial), {tag}; {st}; "
                     f"{sc}", "TA3", "x2", fn)
                spec(f"nDispP{camel(tag)}{sname}{SC[sc]}", f"p-value of the eval-seed homogeneity test, {tag}; {st}; {sc}",
                     "TA3", "pval", lambda inp, fn=fn: fn(inp, what="p_value"))


# n-256 reports of single checkpoints against a base at the same setting (T1 and T3 rows)
PASSK256 = {
    "reason_single": ("passk_reason_n256_{sc}.json", ["main-50", "main-100", "main-200", "main-400", "main-s1-200",
                                                     "main-s1-400", "long-s2-400", "long-s3-400", "long-s4-400",
                                                     "long-s2-3200", "long-s3-3200", "long-s4-3200", "g4-400", "g16-400",
                                                     "g16-s1-400", "beta0.01-400", "beta0.04-400", "beta0.04-s1-400",
                                                     "dapo-400", "dapo-s1-400", "main-long-1600", "main-s1-long-1600"]),
    "reason_tone_single": ("passk_reason_t1_n256_{sc}.json", ["main-t1-400", "main-s1-t1-400", "long-s2-t1-400",
                                                             "long-s3-t1-400", "long-s4-t1-400", "beta0.04-t1-400",
                                                             "dapo-t1-400", "dapo-s1-t1-400"]),
    "cap_two_k": ("passk_cap2048_{sc}.json", ["main-L2k-400", "len2k-400", "len2k-s1-400"]),
    "cap_one_twenty_eight": ("passk_cap128_{sc}.json", ["len128-400", "len128-s1-400"]),
    "cap_one_twenty_eight_tone": ("passk_cap128_t1_{sc}.json", ["len128-t1-400", "len128-s1-t1-400"]),
    "base_controls": ("passk_base_controls_{sc}.json", ["base-persist", "base-shot", "base-t0.8"]),
    "vs_base_tzero_three": ("passk_vs_base_t03_{sc}.json", ["main-400", "main-s1-400"]),
    "vs_base_greedy": ("passk_vs_base_greedy_{sc}.json", ["main-400", "main-s1-400", "main-greedy-400"]),
    "vs_dbase_tzero_three": ("passk_vs_direct_base_t03_{sc}.json", ["direct-400", "direct-s1-400"]),
    "vs_dbase_greedy": ("passk_vs_direct_base_greedy_{sc}.json", ["direct-400", "direct-s1-400", "direct-greedy-400"]),
    "base_hot": ("passk_base_hot_{sc}.json", ["base-t1.2", "base-t1.4"]),
    "t_one_two": ("passk_t12_{sc}.json", ["main-t1.2-400"]),
    "direct_single": ("passk_direct_n256_{sc}.json", ["direct-200", "direct-400", "direct-s1-400", "direct-s2-400",
                                                     "direct-s3-400", "direct-s4-400", "direct-s2-3200", "direct-s3-3200",
                                                     "direct-s4-3200", "direct-beta0.04-400", "direct-beta0.04-s1-400",
                                                     "direct-beta0.16-400", "direct-beta0.16-s1-400", "direct-g4-400",
                                                     "direct-g4-s1-400", "direct-g32r1024-400",
                                                     "direct-g32r1024-s1-400"]),
    "q_reason": ("passk_q17_reason_{sc}.json", ["q17-main-200", "q17-main-400", "q17-main-s1-400"]),
    "q_reason_tone": ("passk_q17_reason_t1_{sc}.json", ["q17-main-t1-400"]),
    "q_direct": ("passk_q17_direct_{sc}.json", ["q17-direct-200", "q17-direct-400", "q17-direct-s1-200",
                                                 "q17-direct-s1-400"]),
}


def report_short(key):
    return "".join(w[0].upper() + w[1:] for w in key.split("_"))


def add_passk256():
    for key, (pat, models) in PASSK256.items():
        rn = report_short(key)
        for sc in SCORES:
            src = pat.format(sc=sc)
            for m in models:
                d = f"{m} in {pat.format(sc=sc)} (n 256 against the report's base); 4-number; {sc}"
                vr = ("models", m, "vs_ref", "strata", "4_numbers")
                tail = f"{camel(m)}{rn}{SC[sc]}"
                for k in (1, 128):
                    spec(f"nT{k_name(k)}{tail}", f"pass@{k}, {d}", "T1/T3", "p3",
                         lookup(src, ("models", m, "pass_at_k", "4_numbers", str(k)),
                                ci=("models", m, "pass_at_k_ci", "4_numbers", str(k)), n=("models", m, "n")))
                    spec(f"nTDiff{k_name(k)}{tail}", f"model - base at k = {k}, {d}", "T1/T3", "d3",
                         lookup(src, vr + ("at", str(k), "mean"), ci=vr + ("at", str(k), "ci95")))
                spec(f"nTAheadTo{tail}", f"largest K certified ahead at every k <= K (k <= n/2), {d}", "T3", "int",
                     lookup(src, vr + ("certified", "ahead_up_to")))
                spec(f"nTBehindFrom{tail}", f"smallest k with the base certified ahead ('none' if never), {d}", "T3",
                     "int", lookup(src, vr + ("certified", "behind_from"), allow_null=True))
                spec(f"nTAboveLuck{tail}", f"change in above-luck coverage against the prior null (registered H1 "
                     f"measure), {d}", "H1", "d3", lookup(src, vr + ("above_luck_change", "prior", "mean"),
                                                         ci=vr + ("above_luck_change", "prior", "ci95")))
                spec(f"nTTrunc{tail}", f"share of samples cut by the cap, {d}", "T3", "pct0",
                     lookup(src, ("models", m, "truncated_by_stratum", "4_numbers")))


def add_trend():
    def pair(cap, model, field):
        def fn(inp):
            rows, prov = inp.get("trend_cap.json", ("trend", "pairs"))
            for i, r in enumerate(rows):
                if int(r["cap"]) == cap and r["model"] == model:
                    out = {"value": r[field], "prov": [dict(prov, json_path=prov["json_path"] + [str(i), field])]}
                    if field == "d":
                        out["interval"] = r["ci95"]
                    return out
            raise Missing(f"trend_cap.json: no pair cap {cap} model {model}")
        return fn
    for cap, models in ((128, ["len128-400", "len128-s1-400"]), (256, ["len256-L1k-400-cut256", "len256-s1-L1k-400-cut256"]),
                        (512, ["len512-L1k-400-cut512", "len512-s1-L1k-400-cut512"]),
                        (1024, ["main-400", "main-s1-400"]), (2048, ["len2k-400", "len2k-s1-400"])):
        for m in models:
            spec(f"nTrend{words(cap)}{camel(m)}", f"pass@128 of the training-cap-{cap} model {m} minus the base at the same "
                 f"cap, 4-number, T 0.6 (input of the cap trend)", "budget", "d3", pair(cap, m, "d"))
    spec("nTrendSpearman", "Spearman correlation of the change at k = 128 with log training cap", "budget", "p2",
         lookup("trend_cap.json", ("trend", "spearman_log_cap")))
    spec("nTrendP", "two-sided permutation p of that correlation", "budget", "pval",
         lookup("trend_cap.json", ("trend", "permutation_p")))


def add_extra_t2():
    for t in SD_TAGS + SD_DIRECT:
        src = "search_decompose_direct_v2.json" if t in SD_DIRECT else "search_decompose_v2.json"
        b = ("strata", "4_numbers", "tags", t)

        def fn(inp, src=src, b=b):
            toks, prov = inp.get(src, b + ("mean_tokens",))
            cands = inp.get(src, b + ("candidates_per_sample",))[0]
            if not cands:
                raise Missing("no candidates")
            return {"value": toks / cands, "prov": [prov], "extra": {"mean_tokens": toks, "candidates": cands}}
        spec(f"nTokPerCand{camel(t)}", f"mean tokens per sample / mean candidates per sample (a ratio of means), {t}, "
             f"extractor v2, 4-number", "inside a sample", "int", fn)
    for t in ["main-asdirect-400", "main-s1-asdirect-400", "main-asdirect-L1k-400", "main-s1-asdirect-L1k-400",
              "direct-400", "direct-base"]:
        m = ("models", t, "strata", "4_numbers")
        spec(f"nLiftOwnSingle{camel(t)}", f"pooled lift over the model's own shapes, single eval {t} under the "
             f"answer-only prompt, 4-number, strict", "inside a sample", "x2",
             lookup("direct_shapes.json", m + ("pooled_lift", "own", "value"), ci=m + ("pooled_lift", "own", "ci95")))
        spec(f"nLiftPriorSingle{camel(t)}", f"pooled lift over the prior, single eval {t}, 4-number, strict",
             "inside a sample", "x2",
             lookup("direct_shapes.json", m + ("pooled_lift", "prior", "value"), ci=m + ("pooled_lift", "prior", "ci95")))


def add_transition():
    for pat, pre, which in (("transition_split_{sc}.json", "nDropped", "T 1.0"),
                            ("transition_split_t06base_{sc}.json", "nDroppedTZeroSix", "T 0.6")):
        for sc in SCORES:
            src = pat.format(sc=sc)
            for mode, mn in (("reason", "Reason"), ("direct", "Direct")):
                for i, bn in enumerate(["Zero", "Low", "Mid", "High", "Top"]):
                    spec(f"{pre}{mn}Bin{bn}Four{SC[sc]}", f"share of the bin's 4-number problems the {mode} model never "
                         f"solves (bin {i} of edges 0, 1/64, 1/8, 1/2, 1 by half A of the {which} base seeds), {sc}",
                         "transition table", "p2", lookup(src, ("strata", "4_numbers", "modes", mode, i, "dropped"),
                                               ci=("strata", "4_numbers", "modes", mode, i, "dropped_ci95"),
                                               n=("strata", "4_numbers", "modes", mode, i, "problems")))
                    spec(f"{pre}{mn}BinSize{bn}Four{SC[sc]}", f"4-number problems in bin {i} (edges 0, 1/64, 1/8, 1/2, 1 "
                         f"by half A of the {which} base seeds) for the {mode} comparison, {sc}",
                         "transition table", "int",
                         lookup(src, ("strata", "4_numbers", "modes", mode, i, "problems")))
    # eval-seed spread of the 8-seed families (TA3), read from eval_seed_sd.json
    for fam in ("base-n2048", "main-400-n2048", "direct-base-n2048", "direct-400-n2048", "base-t1-n2048",
                "main-s1-400-n2048", "direct-s1-400-n2048"):
        for sc in SCORES:
            for k in ("1", "128"):
                b = ("families", fam, "strata", "4_numbers", sc, k)
                spec(f"nEvalSd{k_name(int(k))}{camel(fam)}Four{SC[sc]}", f"SD over the 8 eval seeds of pass@{k}, {fam}, "
                     f"4-number, {sc} (interval: min and max over seeds)", "TA3", "p3",
                     lookup("eval_seed_sd.json", b + ("sd",), ci=None,
                            extra={"min": b + ("min",), "max": b + ("max",), "mean": b + ("mean",)}))
            b = ("families", fam, "strata", "4_numbers", sc, "1")
            spec(f"nEvalSdRatio{camel(fam)}Four{SC[sc]}", f"observed / binomial SD of pass@1 over eval seeds, {fam}, "
                 f"4-number, {sc}", "TA3", "x2", lookup("eval_seed_sd.json", b + ("sd_ratio",)))


# The human validation of the extractor: scripts/annotation_score.py's report on the 120 traces of
# analysis/annotation/a11_main120 (two blind annotator sheets and the adjudicated one), beside analysis/paper.
A11 = "../annotation/a11_main120/report.json"
A11_SOURCES = (("base", "Base", "base"), ("main-400", "Main", "GRPO seed 0, step 400"))
A11_LABELS = (("any_hit", "AnyHit", "some candidate hits the target"),
              ("false_success", "FalseSucc", "the trace claims a false success"),
              ("m_ge_2", "MTwo", "at least two distinct candidates"))


def a11_pair(inp):
    """The one annotator pair of the annotation report ("HF~XY"); Missing until both annotators' sheets are scored."""
    data, _, _ = inp.load(A11)
    pairs = sorted(data.get("annotators", {}))
    if len(pairs) != 1:
        raise Missing(f"annotation report: {len(pairs)} annotator pairs in {A11}, needs both annotators' sheets")
    return pairs[0]


def a11_between(field):
    """A value of the annotator pair; field is the path below report["kappa"][pair] or ("annotators", key)."""
    def fn(inp):
        pair = a11_pair(inp)
        path = ("annotators", pair, field[1]) if field[0] == "annotators" else ("kappa", pair) + field
        out = lookup(A11, path, n=("annotators", pair, "traces"), allow_null=True)(inp)
        if out["value"] is None:      # kappa is undefined when both annotators give every trace the same label
            out["value"] = "undefined"
        return out
    return fn


def add_annotation():
    """The extractor against the adjudicated sheet, per source: v2 (the paper's version, which folds a chain of
    partial steps into one candidate) against the sheet's candidates and stepwise entries together, and v1 (suffix
    VOne) against its candidates; agreement between the two blind annotators. Names: nAnn<what><model>[VOne]."""
    for src, short, name in A11_SOURCES:
        d = f"{name} traces of the annotation set, against the adjudicated sheet"
        for block, vn, ref in (("extractor_v2", "", "candidates and stepwise entries"),
                               ("extractor", "VOne", "candidates")):
            p = (block, "adjudicated", src)
            ver = "v1" if vn else "v2"
            spec(f"nAnnPrec{short}{vn}", f"extractor {ver} candidate precision (micro) against its {ref}, {d}",
                 "annotation", "p3", lookup(A11, p + ("precision",), n=p + ("traces",)))
            spec(f"nAnnRec{short}{vn}", f"extractor {ver} candidate recall (micro) against its {ref}, {d}",
                 "annotation", "p3", lookup(A11, p + ("recall",), n=p + ("traces",)))
            spec(f"nAnnRefCands{short}{vn}", f"distinct {ref} in the adjudicated sheet, {d}", "annotation", "int",
                 lookup(A11, p + ("annotator",)))
        p = ("extractor", "adjudicated", src)
        spec(f"nAnnTraces{short}", f"traces, {d}", "annotation", "int", lookup(A11, p + ("traces",)))
    for label, short, what in A11_LABELS:
        spec(f"nAnnKappa{short}", f"Cohen's kappa between the two blind annotators on '{what}' (annotation set, "
             "120 traces)", "annotation", "p2", a11_between((label, "kappa")))
    spec("nAnnCandFOne", "candidate-set F1 between the two blind annotators (annotation set, 120 traces)",
         "annotation", "p3", a11_between(("annotators", "candidate_f1")))
    k = ("kappa", "adjudicated~extractor", "false_success")
    spec("nAnnFalseSuccRef", "traces the adjudicated sheet marks as claiming a false success (annotation set, "
         "120 traces)", "annotation", "int", lookup(A11, k + ("positives", 0)))
    spec("nAnnFalseSuccExt", "of the same traces, those the extractor marks as claiming a false success (a numeric "
         "claim of the target after a candidate)", "annotation", "int", lookup(A11, k + ("positives", 1)))
    spec("nAnnKappaFalseSuccExt", "Cohen's kappa between the adjudicated sheet and the extractor on false success "
         "(annotation set, 120 traces)", "annotation", "p2", lookup(A11, k + ("kappa",)))



# The trace pairs of release/qualitative/trace_pairs.md, read by scripts/trace_pair_facts.py (appendix, trace section).
TP = "../qualitative/trace_pair_facts.json"
TP_ONLY_BASE = "base sometimes, GRPO never"


def tp_value(path, check, why):
    """A value of the trace-pair report, pending unless check(report) holds: the sentence around the macro states it."""
    def fn(inp):
        out = lookup(TP, path)(inp)
        data, _, _ = inp.load(TP)
        if not check(data):
            raise Missing(f"trace pairs: the text says {why}, which the report no longer shows")
        return out
    return fn


def add_trace_pairs():
    """Base against GRPO seed 0, step 400 on the problems of the release's trace-pair file. Names: nTp<what>."""
    mm = lambda r: r["models"]["main-400"]["all"]
    bb = lambda r: r["models"]["base"]["all"]
    gg = lambda r: r["models"]["main-400"][TP_ONLY_BASE]
    M, B, G = ("models", "main-400", "all"), ("models", "base", "all"), ("models", "main-400", TP_ONLY_BASE)
    d = "trace-pair file (release/qualitative/trace_pairs.md)"
    c = "app. trace"
    spec("nTpProblems", f"problems in the {d}", c, "int", lookup(TP, M + ("problems",)))
    spec("nTpCompletions", f"completions per model in the {d}", c, "int",
         tp_value(M + ("completions",), lambda r: bb(r)["completions"] == mm(r)["completions"],
                  "both models have the same number of completions"))
    spec("nTpMainCorrect", f"correct GRPO completions in the {d}; every one answers with its first candidate that "
         "hits the target", c, "int",
         tp_value(M + ("correct",), lambda r: mm(r)["correct_answer_at_first_hit"] == mm(r)["correct"],
                  "every correct GRPO completion answers with its first hit"))
    spec("nTpMainTrunc", f"GRPO completions cut at the token cap in the {d}; these are all its completions without "
         "an answer, and none of its completions answers wrongly", c, "int",
         tp_value(M + ("truncated",), lambda r: mm(r)["truncated"] == mm(r)["no_answer"] == mm(r)["no_answer_truncated"]
                  and mm(r)["answered_wrong"] == 0, "the other GRPO completions are all cut at the cap, none wrong"))
    spec("nTpMainTruncHit", f"GRPO completions cut at the cap after a candidate hit the target, {d}", c, "int",
         lookup(TP, M + ("truncated_after_hit",)))
    for who, path in (("Main", M), ("Base", B)):
        name = "GRPO" if who == "Main" else "base"
        spec(f"nTp{who}CandsMed", f"median distinct candidates per {name} completion (extractor v2), {d}", c, "int",
             lookup(TP, path + ("candidates", "median")))
        spec(f"nTp{who}CandsMax", f"most distinct candidates in one {name} completion (extractor v2), {d}", c, "int",
             lookup(TP, path + ("candidates", "max")))
    spec("nTpBaseCorrect", f"correct base completions, {d}", c, "int", lookup(TP, B + ("correct",)))
    spec("nTpBaseWrong", f"base completions with a wrong answer (wrong value, malformed, wrong numbers), {d}", c,
         "int", lookup(TP, B + ("answered_wrong",)))
    spec("nTpBaseFalseSucc", f"base completions the extractor flags as claiming the target after a missing candidate, "
         f"{d}", c, "int", lookup(TP, B + ("false_success_claim",)))
    spec("nTpBaseNoAns", f"base completions without an answer, {d}", c, "int", lookup(TP, B + ("no_answer",)))
    spec("nTpBaseStopped", f"of those, the ones that end before the token cap, {d}", c, "int",
         lookup(TP, B + ("no_answer_not_truncated",)))
    spec("nTpOnlyBaseProblems", f"problems of the group '{TP_ONLY_BASE}' in the {d}; none of the base's completions "
         "shown for them is correct", c, "int",
         tp_value(G + ("problems",), lambda r: r["models"]["base"][TP_ONLY_BASE]["correct"] == 0,
                  "none of the base's completions on those problems is correct"))
    spec("nTpOnlyBaseMainTrunc", f"GRPO completions on those problems, every one cut at the token cap, {d}", c, "int",
         tp_value(G + ("truncated",), lambda r: gg(r)["truncated"] == gg(r)["completions"],
                  "every GRPO completion on those problems is cut at the cap"))
    spec("nTpOnlyBaseCandsMin", f"fewest candidates in a GRPO completion on those problems, {d}", c, "int",
         lookup(TP, G + ("candidates", "min")))
    spec("nTpOnlyBaseCandsMax", f"most candidates in a GRPO completion on those problems, {d}", c, "int",
         lookup(TP, G + ("candidates", "max")))

add_pooled()
add_seeds()
add_confirmatory()
add_exchange()
add_caps()
add_reach()
add_direct_shapes()
add_nll()
add_swap()
add_search()
add_counts()
add_dispersion()
add_transition()
add_fresh()
add_passk256()
add_trend()
add_extra_t2()
add_annotation()
add_trace_pairs()


# ---------------------------------------------------------------------------------------------- decisions

def decision(name, desc, fn):
    DECISIONS.append({"name": name, "desc": desc, "fn": fn})


def _certified(inp, src, st="4_numbers"):
    data = inp.load(src)[0]
    return {t: s["certified"] for t, s in data["vs_base"]["strata"][st]["seeds"].items()}


def rule5(inp):
    """Reason mode at T 1.0 against base-t1 (eval seeds pooled): a = every seed certified ahead at all k <= 512 under
    both scores; b = a certified crossover (base ahead somewhere) in a seed under either score; c = else."""
    per = {sc: _certified(inp, f"seeds_reason_t1_pooled_{sc}.json") for sc in SCORES}
    if any(c["behind"] for cs in per.values() for c in cs.values()):
        return "b", per
    if all((c["ahead_up_to"] or 0) >= 512 for cs in per.values() for c in cs.values()):
        return "a", per
    return "c", per


def rule6(inp):
    """Budget or format, read from analysis/paper/rule6_verdict.json (per seed, the base at the 128-token cap certified
    ahead somewhere at k <= 128 on 4-number problems at T 0.6 and at T 1.0, and a median of at most 2 distinct final
    answers per problem at T 0.6; both scores). The verdict is read from that file only, so text and analysis cannot
    disagree. 'budget' if both seeds collapse under both scores, 'format' if neither does under both scores,
    'unresolved' otherwise (including when the scores disagree). A verdict file in partial/ is not a decision."""
    data, path, note = inp.load("rule6_verdict.json")
    if note == PARTIAL_NOTE or data.get("partial"):
        raise Missing("rule6_verdict.json is partial (an input is missing)")
    outs = {sc: v["outcome"] for sc, v in data["scores"].items()}
    if all(o.startswith("both seeds collapse") for o in outs.values()):
        return "budget", outs
    if all(o.startswith("neither seed collapses") for o in outs.values()):
        return "format", outs
    if any(o.startswith("pending") for o in outs.values()):
        raise Missing(f"rule6_verdict.json: {outs}")
    return "unresolved", outs


def rule7(inp):
    """Late change (fresh seeds, T 0.6, k = 128): 'narrowing' only if the problem-bootstrap and the seed-level interval
    both lie below zero under both scores; otherwise 'change' (written as change of x [lo, hi])."""
    inputs = {sc: inp.get(f"seeds_reason_late_{sc}.json", ("late", "strata", "4_numbers", "rule7"))[0] for sc in SCORES}
    ok = all(r["narrowing"] and r["narrowing_over_seeds"] for r in inputs.values())
    return ("narrowing" if ok else "change"), inputs


def rule9margin(inp):
    """Proposals are 'about as good as the base' only if search_decompose.py's about_as_good holds (seed mean and
    both intervals within 20% at ranks 1-4), extractor v2; otherwise 'rise'."""
    r = inp.get("search_decompose_v2.json", ("strata", "4_numbers", "seed_mean", "decision_rule_9"))[0]
    return ("about" if r["about_as_good"] else "rise"), r


def rule9target(inp):
    """Target sensitivity: 'not better informed about the target' only if no trained model's target sensitivity is
    above the base's (CI of S - S_base above zero); 'reads' if every trained model's is; otherwise 'mixed'. Reason
    mode, v2."""
    data = inp.load("target_swap_reason.json")[0]
    above = {}
    for key, m in data["models"].items():
        e = m["strata"]["4_numbers"]["extractors"].get("v2", {})
        if "S_minus_base" in e:
            above[key] = e["S_minus_base"]["ci95"][0] > 0
    if not above:
        raise Missing("no trained model in target_swap_reason.json")
    if all(above.values()):
        return "reads", above
    if not any(above.values()):
        return "not", above
    return "mixed", above


def rule9targetdirect(inp):
    data = inp.load("target_swap_direct.json")[0]
    above = {key: m["strata"]["4_numbers"]["extractors"]["final"]["S_minus_base"]["ci95"][0] > 0
             for key, m in data["models"].items() if "S_minus_base" in m["strata"]["4_numbers"]["extractors"]["final"]}
    if not above:
        raise Missing("no trained model in target_swap_direct.json")
    return ("reads" if all(above.values()) else "not" if not any(above.values()) else "mixed"), above


def c1temp(inp):
    """Large-k prior qualifier: 'both' if the pooled T 1.0 base is also certified below the prior sampler at k = 512 (CI below zero) under
    both scores; otherwise 'default' (the claim names the base at its default temperature)."""
    inputs = {}
    for sc in SCORES:
        at = inp.get(f"passk_reason_t1_{sc}.json", ("models", "base-t1-n2048", "vs_nulls", "prior_sampler", "strata",
                                                    "4_numbers", "at", "512"))[0]
        inputs[sc] = at
    return ("both" if all(a["ci95"][1] < 0 for a in inputs.values()) else "default"), inputs


def loss_dapo(inp):
    """Dapo loss: 'same' if the dapo arm is 'not resolved' against the main-recipe seeds at k = 1 and 128 under both
    scores (the length-unbiased loss changes nothing beyond the seed spread); otherwise 'differs'."""
    v = {}
    for sc in SCORES:
        for k in ("1", "128"):
            v[f"{sc}@{k}"] = inp.get(f"seeds_reason_t06_{sc}.json", ("ablation", "arms", "dapo", "strata", "4_numbers",
                                                                     k, "verdict"))[0]
    return ("same" if all(x == "not resolved" for x in v.values()) else "differs"), v


def direct_cross(inp):
    """Answer-only crossover: 'all' if every answer-only seed has a certified crossover under both scores, else 'some'."""
    v = {sc: inp.get(f"seeds_direct_t06_{sc}.json", ("vs_base", "strata", "4_numbers", "verdicts"))[0] for sc in SCORES}
    return ("all" if all(x["certified_crossover"] == x["S"] for x in v.values()) else "some"), v


def hot_base(inp):
    """Large-k reference: 'hotter' if the base at T 1.2 or 1.4 beats the base at T 1.0 by at least 0.04 at k = 128 on
    4-number problems (it then becomes the large-k reference), else 't1'."""
    v = {}
    for sc in SCORES:
        for tag in ("base-t1.2", "base-t1.4"):
            v[f"{sc}:{tag}"] = inp.get(f"passk_base_hot_{sc}.json", ("models", tag, "vs_ref", "strata", "4_numbers", "at",
                                                                     "128", "mean"))[0]
    return ("hotter" if any(x >= 0.04 for x in v.values()) else "t1"), v


def c6reach(inp):
    """Reach wording: 'notnew' ('not new reach' may be written) only if reach_report.py allows it at both temperatures under both
    scores; otherwise 'sampleeff' (sample efficiency is the description)."""
    v = {}
    for sc in SCORES:
        for label in ("t0.6", "t1.0"):
            v[f"{sc}:{label}"] = inp.get(f"reach_{sc}.json", ("pairs", label, "strata", "4_numbers", "c6",
                                                              "not_new_reach_allowed"))[0]
    return ("notnew" if all(v.values()) else "sampleeff"), v


decision("rule5", "reason-mode verdict at large k, T 1.0 (a: ahead to 512 in all seeds; b: certified crossover; "
         "c: ahead up to K_min, unresolved beyond)", rule5)
decision("rule6", "budget or format: budget / format / unresolved", rule6)
decision("rule7", "late change with training: narrowing / change", rule7)
decision("rule9margin", "proposal quality at ranks 1-4: about / rise", rule9margin)
decision("rule9target", "reason-mode target sensitivity: reads / not / mixed", rule9target)
decision("rule9targetdirect", "answer-only target sensitivity: reads / not / mixed", rule9targetdirect)
decision("cOneTemp", "large-k prior qualifier: both temperatures / default temperature only", c1temp)
decision("lossDapo", "dapo loss: same / differs", loss_dapo)
decision("directCross", "answer-only crossover: certified in all / some seeds", direct_cross)
decision("ruleTen", "large-k reference: t1 / hotter", hot_base)
decision("cSixReach", "reach wording: notnew / sampleeff", c6reach)


# ---------------------------------------------------------------------------------------------- evaluation

def evaluate(inp):
    records = []
    seen = set()
    for s in REGISTRY:
        name = s["name"]
        if name in seen:
            raise ValueError(f"duplicate number name {name}")
        seen.add(name)
        rec = {"name": name, "desc": s["desc"], "claim": s["claim"], "kind": s["kind"], "status": "pending",
               "value": None, "display": None, "interval": None, "interval_display": None, "n": None, "seeds": None,
               "expect": None, "reason": None, "provenance": []}
        try:
            out = s["fn"](inp)
            kind = s["kind"]
            v = out["value"]
            if out.get("range"):
                rec["seeds"], rec["expect"] = out.get("seeds"), out.get("expect")
                if v is None:
                    rec["display"] = "none"
                else:
                    rec["display"] = fmt_range(v[0], v[1], kind)
                rec["per_seed"] = out.get("per_seed")
            elif v is None:
                rec["display"] = "none"
            else:
                rec["display"] = fmt_value(v, kind)
            rec["value"] = v
            if out.get("interval") is not None and v is not None:
                lo, hi = out["interval"]
                if lo is None or hi is None:
                    rec["interval"] = [lo, hi]
                    rec["interval_display"] = None
                else:
                    rec["interval"] = [lo, hi]
                    ci_kind = out.get("ci_kind") or (kind if kind != "pval" else "p3")
                    rec["interval_display"] = fmt_interval(lo, hi, ci_kind)
            rec["n"] = out.get("n")
            rec["extra"] = out.get("extra")
            rec["provenance"] = out["prov"]
            have = len(rec["seeds"]) if rec["seeds"] is not None else None
            rec["status"] = "partial" if (rec["expect"] and have is not None and have < rec["expect"]) else "ok"
            if out.get("partial"):
                rec["status"], rec["partial_note"] = "partial", out["partial"]
            from_partial = [pr for pr in rec["provenance"] if pr.get("note") == PARTIAL_NOTE]
            if rec["status"] == "ok" and from_partial and (out.get("range") or any(
                    k in AGGREGATE_KEYS for pr in from_partial for k in pr["json_path"])):
                rec["status"], rec["partial_note"] = "partial", "part"
        except Missing as e:
            rec["reason"] = str(e)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            rec["reason"] = f"unexpected report layout: {type(e).__name__}: {e}"
        if rec["reason"]:
            rec["reason"] = rec["reason"].replace(f" in {inp.input_dir}", "")   # the input dir is in the header
        records.append(rec)
    decisions = []
    for d in DECISIONS:
        rec = {"name": d["name"], "desc": d["desc"], "option": None, "provisional": None, "inputs": None,
               "reason": None, "sources": None, "rule_text": (d["fn"].__doc__ or "").strip()}
        inp.touched = []
        try:
            option, rec["inputs"] = d["fn"](inp)
            notes = sorted({f"{n}: {note}" for n, note in inp.touched if note})
            rec["sources"] = sorted({n for n, _ in inp.touched})
            if notes:
                # read from a partial run or a fix-run alias: the rule is not decided until its full inputs exist
                rec["provisional"], rec["reason"] = option, "provisional, inputs incomplete: " + "; ".join(notes)
            else:
                rec["option"] = option
        except Missing as e:
            rec["reason"] = str(e)
        except (KeyError, IndexError, TypeError) as e:
            rec["reason"] = f"unexpected report layout: {type(e).__name__}: {e}"
        decisions.append(rec)
    return records, decisions


def fmt_value(v, kind):
    if kind == "pval":
        return r"\ensuremath{<}0.001" if v < 0.001 else fmt(v, "p3")
    if kind == "num":
        return fmt(v, "int") if float(v).is_integer() else fmt(v, "r1")
    if kind == "text":
        return str(v)
    return fmt(v, kind)


def tex_escape_comment(s):
    return s.replace("\n", " ")


def write_outputs(records, decisions, inp, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = (f"% generated by scripts/paper_numbers.py on {stamp} from {inp.input_dir} (layout {inp.layout}); "
            f"do not edit.\n% {sum(r['status'] == 'ok' for r in records)} ok, "
            f"{sum(r['status'] == 'partial' for r in records)} partial, "
            f"{sum(r['status'] == 'pending' for r in records)} pending of {len(records)} numbers.\n")
    lines = [head]
    for r in records:
        prov = r["provenance"][0] if r["provenance"] else None
        where = (f"{Path(prov['source']).name} :: {'/'.join(prov['json_path'])}" if prov else f"PENDING: {r['reason']}")
        lines.append(f"% {r['name']}: {tex_escape_comment(r['desc'])} | {where}"
                     + (f" | n {r['n']}" if r['n'] is not None else "")
                     + (f" | seeds {len(r['seeds'])}/{r['expect']}" if r['seeds'] is not None and r['expect'] else ""))
        if r["status"] == "pending":
            body = rf"\pending{{{r['name']}}}"
            ci = rf"\pending{{{r['name']} CI}}"
        else:
            body = r["display"]
            if r["status"] == "partial":
                note = (f"{len(r['seeds'])}/{r['expect']}" if r.get("seeds") is not None and r.get("expect")
                        and len(r["seeds"]) < r["expect"] else r.get("partial_note") or "part")
                body += rf"\partialnote{{{note}}}"
            ci = r["interval_display"]
        lines.append(rf"\newcommand{{\{r['name']}}}{{{body}}}")
        # every number gets its CI macro, so a macro that exists while pending exists once filled, and vice versa
        if ci is None:
            ci = rf"\pending{{no interval: {r['name']}}}"
        lines.append(rf"\newcommand{{\{r['name']}CI}}{{{ci}}}")
    (out_dir / "numbers.tex").write_text("\n".join(lines) + "\n")
    dl = [head.replace("paper_numbers.py", "paper_numbers.py (decisions)")]
    for d in decisions:
        dl.append(f"% {d['name']}: {d['desc']}")
        if d["option"] is None:
            prov = f" [provisional reading: {d['provisional']}]" if d.get("provisional") else ""
            dl.append(f"%   PENDING ({d['reason']}){prov}: \\alt{{{d['name']}}}{{...}} shows every alternative")
        else:
            dl.append(rf"\setdecision{{{d['name']}}}{{{d['option']}}}")
    (out_dir / "decisions.tex").write_text("\n".join(dl) + "\n")
    payload = {"generated": stamp, "input_dir": str(inp.input_dir), "layout": inp.layout,
               "evals_roots": [str(r) for r in inp.evals_roots],
               "counts": {s: sum(r["status"] == s for r in records) for s in ("ok", "partial", "pending")},
               "decisions": decisions, "numbers": records}
    (out_dir / "numbers.json").write_text(json.dumps(payload, default=str, separators=(",", ":")) + "\n")
    return payload


# ---------------------------------------------------------------------------------------------- --check

UNIT = r"(?:pt|in|cm|mm|em|ex|bp|sp|pc|\\linewidth|\\textwidth|\\columnwidth|\\textheight|\\baselineskip|\\hsize)"
DECIMAL = re.compile(r"(?<![\w\\.])[-+]?\d*\.\d+(?!\.?\d)")
PERCENT = re.compile(r"(?<![\w\\.])\d+(?:\.\d+)?\s*\\%")
SKIP_ARGS = re.compile(r"\\(?:includegraphics|hspace\*?|vspace\*?|setlength|addtolength|resizebox|scalebox|rule|"
                       r"raisebox|fontsize|linespread|arraystretch|renewcommand\{\\arraystretch\}|setstretch|"
                       r"pending|label|ref|cref|Cref|eqref|cite[pt]?|citealp|url|href|input|include|bibliography|"
                       r"todo|partialnote)\s*(\[[^\]]*\])?\s*(\{[^{}]*\})?(\{[^{}]*\})?")


def strip_comment(line):
    out, i = [], 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2])
            i += 2
            continue
        if ch == "%":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def check_files(files):
    """[(file, line number, literal, line)] of hand-typed decimals and percentages."""
    hits = []
    for f in files:
        for no, raw in enumerate(Path(f).read_text().splitlines(), 1):
            if "numcheck: ok" in raw:
                continue
            line = strip_comment(raw)
            line = SKIP_ARGS.sub(" ", line)
            line = re.sub(r"\d*\.?\d+\s*" + UNIT, " ", line)
            for m in list(DECIMAL.finditer(line)) + list(PERCENT.finditer(line)):
                hits.append((str(f), no, m.group(0).strip(), raw.strip()))
    return hits


def paper_text_files(paper_dir):
    paper_dir = Path(paper_dir)
    main = paper_dir / "main.tex"
    sections = sorted((paper_dir / "sections").glob("*.tex"))
    return [main, *sections] if main.is_file() else sections


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT), help="the reports (default analysis/paper)")
    ap.add_argument("--layout", choices=["auto", "paper", "fix"], default="auto")
    ap.add_argument("--evals", default=None, help="an evals root searched before $GRPO_PASSK_DATA/evals")
    ap.add_argument("--no-default-evals", action="store_true", help="do not read $GRPO_PASSK_DATA/evals (tests)")
    ap.add_argument("--out-dir", default=str(PAPER_DIR / "generated"))
    ap.add_argument("--check", action="store_true", help="scan the paper's text for hand-typed numbers")
    ap.add_argument("--paper-dir", default=str(PAPER_DIR))
    ap.add_argument("--list", action="store_true", help="print every number with its status")
    args = ap.parse_args(argv)
    if args.check:
        hits = check_files(paper_text_files(args.paper_dir))
        for f, no, lit, raw in hits:
            print(f"{f}:{no}: {lit}    | {raw[:110]}")
        print(f"{len(hits)} hand-typed number(s)" if hits else "no hand-typed numbers")
        return 1 if hits else 0
    inp = Inputs(args.input_dir, args.layout, args.evals, not args.no_default_evals)
    records, decisions = evaluate(inp)
    payload = write_outputs(records, decisions, inp, args.out_dir)
    c = payload["counts"]
    print(f"input {inp.input_dir} (layout {inp.layout}): {c['ok']} ok, {c['partial']} partial, {c['pending']} pending "
          f"of {len(records)} numbers -> {args.out_dir}")
    for d in decisions:
        state = d["option"] or (f"PROVISIONAL {d['provisional']}" if d.get("provisional") else "PENDING")
        print(f"decision {d['name']}: {state}" + ("" if d["option"] else f" ({str(d['reason'])[:110]})"))
    if args.list:
        for r in records:
            print(f"{r['status']:8s} {r['name']:55s} {r['display'] or r['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
