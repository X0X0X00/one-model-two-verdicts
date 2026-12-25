#!/usr/bin/env python
"""The paper's tables T1-T3 and TA1-TA4 as booktabs LaTeX.

python scripts/paper_tables.py [--input-dir $GRPO_PASSK_DATA/analysis/paper] [--layout auto|paper|fix] [--evals DIR]
    [--out-dir docs/paper/generated/tables]

Every number in a table is a macro of generated/numbers.tex (scripts/paper_numbers.py), so a cell has the same value
and provenance as the text that quotes it. The script evaluates the same registry on the same inputs to know which
numbers exist: a row whose numbers are all missing is drawn as one \\pending{...} cell that names the missing report
and the experiment that will produce it; a row with some numbers missing keeps its cells, and the missing ones show
their own \\pending box. A cell template refers to a number as @Name (the macro \\nName); a name that is not in the
registry stops the script, so a typo cannot reach the paper. Writes t1_main.tex, t1b_three.tex, t2_inside.tex, t3_robust.tex,
ta1_hypotheses.tex, ta2_reach.tex, ta3_stats.tex, ta4_extractor.tex; each is a tabular to \\input inside a table
float whose caption the text supplies.
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

from grpo_passk.paper import DEFAULT_INPUT, PAPER_DIR, Inputs

_spec = importlib.util.spec_from_file_location("paper_numbers", Path(__file__).with_name("paper_numbers.py"))
pn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pn)

TOKEN = re.compile(r"@([A-Za-z]+)")
# the runs or analysis behind a report, printed after the report name in its pending cell
SOURCE_LABEL = [
    ("passk_reason_t1_n256", "T 1.0 evals"), ("passk_reason_t1", "T 1.0 evals"), ("seeds_reason_t1", "T 1.0 evals"),
    ("passk_direct_t1", "T 1.0 evals"), ("seeds_direct_t1", "T 1.0 evals"),
    ("passk_reason_adversarial", "T 1.0 evals"), ("seeds_reason_late", "long runs"),
    ("seeds_reason_200to400", "long runs"), ("seeds_direct_late", "answer-only long runs"),
    ("passk_cap128", "token-cap runs"), ("len128_answers", "token-cap runs"), ("trend_cap", "token-cap runs"),
    ("cap_arms", "token-cap runs"), ("passk_cap2048", "token-cap runs"), ("passk_q17", "Qwen3-1.7B runs"),
    ("seeds_q17", "Qwen3-1.7B runs"), ("passk_base_controls", "base prompt controls"),
    ("passk_vs_base", "decoding controls"), ("passk_vs_direct_base", "decoding controls"),
    ("passk_base_hot", "decoding controls"), ("passk_t12", "decoding controls"),
    ("passk_reason_n256", "n 256 single evals"), ("passk_direct_n256", "answer-only long runs and knobs"),
    ("search_decompose", "search decomposition"), ("search_diversity", "search diversity"),
    ("nll_report", "base NLL"), ("target_swap", "target-swap twins"), ("transition_split", "transition table"),
    ("reach_", "T 1.0 evals"), ("confirmatory", "long runs and T 1.0 evals"), ("direct_shapes", "answer-only shapes"),
    ("evals/q17", "Qwen3-1.7B runs"), ("evals/dapo", "dapo runs"), ("evals/len", "token-cap runs"),
    ("evals/base-persist", "base prompt controls"), ("evals/base-shot", "base prompt controls"),
    ("evals/base-t0", "decoding controls"), ("evals/base-greedy", "decoding controls"),
]


def tex_escape(s):
    return (s.replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("{", "").replace("}", ""))


class Builder:
    def __init__(self, records):
        self.rec = {r["name"]: r for r in records}

    def names(self, text):
        out = []
        for m in TOKEN.finditer(text):
            name = "n" + m.group(1)
            base = name[:-2] if name.endswith("CI") and name[:-2] in self.rec else name
            if base not in self.rec:
                raise SystemExit(f"paper_tables.py: unknown number {name} (not in the paper_numbers.py registry)")
            out.append(base)
        return out

    @staticmethod
    def render(text):
        return TOKEN.sub(lambda m: "\\n" + m.group(1) + "{}", text)

    def missing_reason(self, names):
        for n in names:
            r = self.rec[n]
            if r["status"] == "pending":
                reason = r["reason"] or "missing"
                f = re.search(r"([\w.-]+\.json|evals/[\w.-]+)", reason)
                key = f.group(1) if f else reason[:40]
                label = next((lab for pat, lab in SOURCE_LABEL if pat in key), None)
                key = re.sub(r"(_lenient|_strict)?\.json$", "", key)   # short: the report stem and the experiment
                return f"{key}" + (f": {label}" if label else "")
        return "missing"

    def row(self, label, cells, note=None, span=None):
        """One tabular row; all numbers missing -> the label and one \\pending cell spanning the rest (span = the
        number of columns after the label when a cell is itself a \\multicolumn)."""
        names = [n for c in cells for n in self.names(c)]
        if names and all(self.rec[n]["status"] == "pending" for n in names):
            why = note or self.missing_reason(names)
            return f"{label} & \\multicolumn{{{span or len(cells)}}}{{l}}{{\\pendingrow{{{tex_escape(why)}}}}} \\\\"
        return " & ".join([label] + [self.render(c) for c in cells]) + " \\\\"

    def status_of(self, name):
        return self.rec[name]["status"]

    def value(self, name):
        return self.rec[name]["value"], self.rec[name]["interval"]


def header(cols, spec, intro, font=r"\footnotesize", sep="3pt"):
    return [f"% generated by scripts/paper_tables.py; do not edit. {intro}", font + r"\compactpendingtrue",
            rf"\setlength{{\tabcolsep}}{{{sep}}}",
            rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]


def footer(lines):
    if lines[-1] == r"\midrule":
        lines.pop()
    return lines + [r"\bottomrule", r"\end{tabular}"]


def block(lines, title, ncols):
    if lines[-1] != r"\midrule":
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{{title}}}}} \\")


# ------------------------------------------------------------------------------------------------------------ T1

def t1(b):
    cols = ["", "$n$", "pass@1", "@16", "@128", "@1024", r"ahead\,/\,behind", r"gained\,/\,lost", "cut"]
    L = header(cols, "lrllllrrr", "T1 main results, 4-number problems unless stated; lenient, strict in parentheses "
               "for pass@1; 'ahead / behind' = K / k: the model certified ahead at every k <= K and the base certified "
               "ahead from k on (simultaneous band, k <= n/2; 'none' if never); gained / lost at matched pooled n, base "
               "rows give the split-half noise floor; cut = share of samples cut by the token cap. 'all seeds' rows: "
               "ranges over training seeds at n 256.", sep="2.5pt")
    nc = len(cols)

    def pooled(label, m, st="Four", base=False, n="2048"):
        k1024 = f"@PassTenTwentyFour{m}{st}" if n == "2048" else "--"
        gained = f"@Gained{m}{st}\\,/\\,@Lost{m}{st}" if n == "2048" else "--"   # gained / lost needs matched n
        if base:
            return b.row(label, [n, f"@PassOne{m}{st} (@PassOne{m}{st}Str)", f"@PassSixteen{m}{st}",
                                 f"@PassOneTwentyEight{m}{st}", k1024, "--", f"noise @NoiseFloor{m}{st}",
                                 f"@Trunc{m}{st}"])
        return b.row(label, [n, f"@PassOne{m}{st} (@PassOne{m}{st}Str)", f"@PassSixteen{m}{st}",
                             f"@PassOneTwentyEight{m}{st}", k1024, f"@AheadTo{m}{st}\\,/\\,@BehindFrom{m}{st}",
                             gained, f"@Trunc{m}{st}"])

    def seeds(label, s, n="256", st="Four"):
        return b.row(label, [f"{n}", f"@PassOneRange{s}{st}", "--", f"@PassOneTwentyEightRange{s}{st}",
                             "--", f"@AheadToRange{s}{st}\\,/\\,@BehindFromRange{s}{st}", "--", "--"])

    block(L, "Reasoning prompt, T 0.6 (GRPO at step 400)", nc)
    L.append(pooled("Base", "Base", base=True))
    L.append(pooled("GRPO seed 0", "Main"))
    L.append(pooled("GRPO seed 1", "MainSOne"))
    L.append(seeds("GRPO, all seeds", "Reason"))
    L.append(b.row("Base, T 0.3", ["256", "@KOneBaseTZeroPtThreeFour (@KOneBaseTZeroPtThreeFourStr)", "--", "--", "--",
                                   "--", "--", "@KTruncBaseTZeroPtThreeFour"]))
    L.append(b.row("Base, greedy", ["1", "@KOneBaseGreedyFour (@KOneBaseGreedyFourStr)", "--", "--", "--", "--",
                                    "--", "@KTruncBaseGreedyFour"]))
    block(L, "Reasoning prompt, T 1.0", nc)
    L.append(pooled("Base", "BaseTOne", base=True))
    L.append(pooled("GRPO seed 0", "MainTOne"))
    L.append(pooled("GRPO seed 1", "MainSOneTOne"))
    L.append(seeds("GRPO, all seeds", "ReasonTOnePooled", n="1k--2k"))
    for s, sw in ((2, "Two"), (3, "Three"), (4, "Four")):
        L.append(pooled(f"seed {s}, step 3200", f"LongS{sw}TOneEnd", n="1024"))
    block(L, "Answer-only prompt, T 0.6", nc)
    L.append(pooled("Base", "DirBase", base=True))
    L.append(pooled("GRPO seed 0", "Dir"))
    L.append(pooled("GRPO seed 1", "DirSOne"))
    L.append(seeds("GRPO, all seeds", "Direct"))
    block(L, "Answer-only prompt, T 1.0", nc)
    L.append(pooled("Base", "DirBaseTOne", base=True))
    L.append(pooled("GRPO seed 0", "DirTOne"))
    L.append(pooled("GRPO seed 1", "DirSOneTOne"))
    return footer(L)


def t1b(b):
    """T1b (appendix): the answer-only 3-number block of T1, same columns and macros."""
    cols = ["", "$n$", "pass@1", "@16", "@128", "@1024", r"ahead\,/\,behind", r"gained\,/\,lost", "cut"]
    L = header(cols, "lrllllrrr", "T1b answer-only prompt on 3-number problems, T 0.6 (the block of T1 that the main "
               "text does not need); same columns and macros as T1.", sep="2.5pt")
    nc = len(cols)

    def pooled(label, m, st="Three", base=False, n="2048"):
        k1024 = f"@PassTenTwentyFour{m}{st}"
        if base:
            return b.row(label, [n, f"@PassOne{m}{st} (@PassOne{m}{st}Str)", f"@PassSixteen{m}{st}",
                                 f"@PassOneTwentyEight{m}{st}", k1024, "--", f"noise @NoiseFloor{m}{st}",
                                 f"@Trunc{m}{st}"])
        return b.row(label, [n, f"@PassOne{m}{st} (@PassOne{m}{st}Str)", f"@PassSixteen{m}{st}",
                             f"@PassOneTwentyEight{m}{st}", k1024, f"@AheadTo{m}{st}\\,/\\,@BehindFrom{m}{st}",
                             f"@Gained{m}{st}\\,/\\,@Lost{m}{st}", f"@Trunc{m}{st}"])

    block(L, "Answer-only prompt, 3-number problems, T 0.6", nc)
    L.append(pooled("Base", "DirBase", base=True))
    L.append(pooled("GRPO seed 0", "Dir"))
    L.append(pooled("GRPO seed 1", "DirSOne"))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ T2

T2_ROWS = [("Base", "base"), ("Base, T 1.0", "base-t1"), ("seed 0, step 50", "main-50"),
           ("step 200", "main-200"), ("step 400", "main-400"), ("GRPO seed 1, step 400", "main-s1-400")]
T2_LATE = [("GRPO seed 2, step 3200", "long-s2-3200"), ("GRPO seed 3, step 3200", "long-s3-3200"),
           ("GRPO seed 4, step 3200", "long-s4-3200"), ("$\\beta$ 0.04, step 400", "beta0.04-400"),
           ("dapo loss, step 400", "dapo-400"), ("trained at 128 tokens", "len128-L1k-400"),
           ("trained at 2048 tokens", "len2k-L1k-400"), ("Base, persist", "base-persist"),
           ("Base, few-shot", "base-shot")]
T2_DIRECT = [("Answer-only base", "direct-base"), ("Answer-only GRPO, step 400", "direct-400")]
T2_Q17 = [("Base", "q17-base"), ("GRPO, step 400", "q17-main-400"), ("GRPO seed 1, step 400", "q17-main-s1-400"),
          ("Answer-only base (cut at 64 tok.)", "q17-direct-base"), ("Answer-only GRPO, step 400", "q17-direct-400")]
SWAP_OF = {"base": "Base", "main-400": "Main", "main-s1-400": "MainSOne", "direct-base": "DirBase", "direct-400": "Dir"}


def t2(b):
    from grpo_passk.paper import camel
    cols = ["", "cand.", "tok./cand.", "1st hit", "P(hit)", "P(c$\\mid$hit)", "P(c$\\mid$fin.)", "cut", "distinct",
            "1st entropy", "$S$"]
    L = header(cols, "lrrrrrrrrrr", font=r"\scriptsize", sep="2pt", intro="T2 inside one sample, 4-number problems, automatic extraction (extractor v2): "
               "candidates per sample, tokens per candidate (ratio of means), hit rate of the first candidate, "
               "P(some candidate hits), P(correct | hit), P(correct | finished), share cut by the cap; across 256 "
               "samples: distinct candidates and entropy (nats) of the first candidate; S = target sensitivity from "
               "the target-swap twins. Lenient score.")
    nc = len(cols)

    def row(label, t):
        from grpo_passk.paper import camel
        c = camel(t)
        s = SWAP_OF.get(t)
        return b.row(label, [f"@Cands{c}", f"@TokPerCand{c}", f"@FirstHitRate{c}", f"@PHit{c}", f"@Selection{c}",
                             f"@CorrFin{c}", f"@TruncSearch{c}", f"@Union{c}", f"@FirstEntropy{c}",
                             f"@SwapS{s}Four" if s else "--"])
    block(L, "Reasoning prompt", nc)
    for label, t in T2_ROWS:
        L.append(row(label, t))
    L.append(b.row("GRPO, all seeds, 400", ["@CandsRange", "--", "@FirstHitRateRange", "--", "--",
                                                 "@CorrFinRange", "@TruncSearchRange", "--", "--", "--"]))
    for label, t in T2_LATE:
        L.append(row(label, t))
    block(L, "Answer-only prompt", nc)
    for label, t in T2_DIRECT:
        L.append(row(label, t))
    block(L, "Qwen3-1.7B", nc)
    for label, t in T2_Q17:   # search_decompose on the 1.7B samples; the diversity and swap columns were not run
        c = camel(t)
        L.append(b.row(label, [f"@Cands{c}", "--", f"@FirstHitRate{c}", f"@PHit{c}", f"@Selection{c}", f"@CorrFin{c}",
                               f"@TruncSearch{c}", "--", "--", "--"]))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ T3

def t3(b):
    from grpo_passk.paper import camel
    cols = ["", "$\\Delta$pass@1", "$\\Delta$pass@128", "ahead to", "behind from", "cand."]
    L = header(cols, "lrrrrr", font=r"\scriptsize", sep="3pt", intro="T3 robustness and controls, 4-number problems, "
               "lenient: change against the base at the same setting (n 256 single evals unless stated; every number "
               "also has a \\...CI macro); ablations as contrasts against the main-recipe seeds, with the verdict of "
               "the t-interval on the pooled between-seed SD; cand. = candidates per sample (extractor v2).")
    nc = len(cols)

    def single(label, m, rep, tag_for_cands=None):
        c = camel(m)
        r = pn.report_short(rep)
        cand = f"@Cands{camel(tag_for_cands)}" if tag_for_cands else "--"
        return b.row(label, [f"@TDiffOne{c}{r}", f"@TDiffOneTwentyEight{c}{r}", f"@TAheadTo{c}{r}",
                             f"@TBehindFrom{c}{r}", cand])

    block(L, "Token budget", nc)
    L.append(single("Evaluated at 2048, seed 0", "main-L2k-400", "cap_two_k"))
    L.append(single("Trained at 2048, seed 0", "len2k-400", "cap_two_k", "len2k-L1k-400"))
    L.append(single("Trained at 2048, seed 1", "len2k-s1-400", "cap_two_k"))
    L.append(single("Trained at 128, seed 0, T 0.6", "len128-400", "cap_one_twenty_eight", "len128-L1k-400"))
    L.append(single("Trained at 128, seed 1, T 0.6", "len128-s1-400", "cap_one_twenty_eight"))
    L.append(single("Trained at 128, seed 0, T 1.0", "len128-t1-400", "cap_one_twenty_eight_tone"))
    L.append(single("Trained at 128, seed 1, T 1.0", "len128-s1-t1-400", "cap_one_twenty_eight_tone"))
    for cap, tags in ((256, ["len256-L1k-400-cut256", "len256-s1-L1k-400-cut256"]),
                      (512, ["len512-L1k-400-cut512", "len512-s1-L1k-400-cut512"])):
        for i, t in enumerate(tags):
            L.append(b.row(f"Trained at {cap}, seed {i} (cut at {cap})",
                           ["--", f"@Trend{pn.words(cap)}{camel(t)}", "--", "--", "--"]))
    L.append(b.row("Trend over training caps (Spearman, p)", ["--", "@TrendSpearman, $p$ = @TrendP", "--", "--", "--"]))
    block(L, "Loss and knobs (contrast against the main-recipe seeds)", nc)
    for arm, label in (("Dapo", "dapo (length-unbiased) loss"), ("BetaOne", "$\\beta$ 0.01"),
                       ("BetaFour", "$\\beta$ 0.04"), ("GFour", "$G$ 4"), ("GSixteen", "$G$ 16")):
        L.append(b.row(label, [f"@Abl{arm}OneReasonFour",
                               f"@Abl{arm}OneTwentyEightReasonFour",
                               f"\\multicolumn{{2}}{{l}}{{@AblVerdict{arm}OneTwentyEightReasonFour}}", "--"],
                       span=nc - 1))
    block(L, "Base decoding (trained model at T 0.6)", nc)
    L.append(b.row("against the base at T 1.0, seed 0", ["@DiffOneMainAdvFour",
                                                         "@DiffOneTwentyEightMainAdvFour",
                                                         "@AheadToMainAdvFour", "@BehindFromMainAdvFour", "--"]))
    L.append(single("against the base at T 0.3, seed 0", "main-400", "vs_base_tzero_three"))
    L.append(b.row("against the greedy base, seed 0", ["@TDiffOneMainFourHundredVsBaseGreedy", "--", "--", "--",
                                                       "--"]))
    L.append(single("base at T 1.2 against base at T 1.0", "base-t1.2", "base_hot"))
    L.append(single("base at T 1.4 against base at T 1.0", "base-t1.4", "base_hot"))
    block(L, "Prompt (base model, against the reasoning prompt)", nc)
    L.append(single("persist prompt", "base-persist", "base_controls", "base-persist"))
    L.append(single("few-shot prompt", "base-shot", "base_controls", "base-shot"))
    L.append(b.row("reason weights, answer-only prompt: lift",
                   ["\\multicolumn{2}{l}{@LiftOwnSingleMainAsdirectLOneKFourHundred @LiftOwnSingleMainAsdirectLOneKFourHundredCI}",
                    "\\multicolumn{3}{l}{answer-only base @LiftOwnSingleDirectBase}"], span=nc - 1))
    block(L, "Answer-only knobs (R12, against the answer-only base)", nc)
    for t, label in (("direct-beta0.04-400", "$\\beta$ 0.04"), ("direct-beta0.16-400", "$\\beta$ 0.16"),
                     ("direct-g4-400", "$G$ 4"), ("direct-g32r1024-400", "$G$ 32, 1024 rollouts")):
        L.append(single(label, t, "direct_single"))
    block(L, "Model size (Qwen3-1.7B, against its own base)", nc)
    L.append(single("reasoning prompt, step 400", "q17-main-400", "q_reason"))
    L.append(single("answer-only prompt, step 400", "q17-direct-400", "q_direct"))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ TA1

def verdict_ci_outside(b, names, bound):
    vals = [b.value(n) for n in names]
    if any(b.status_of(n) == "pending" or v[1] is None for n, v in zip(names, vals)):
        return r"\pending{verdict}"
    out = any(v[1][0] < -bound or v[1][1] > bound for v in vals)
    return "refuted" if out else "not refuted"


def ta1(b):
    cols = ["", "registered prediction (short)", "refuted if", "measured", "verdict"]
    rag = r">{\raggedright\arraybackslash}"  # narrow text columns: ragged right, and the verdict wraps inside the text width
    L = header(cols, "l" + "".join(f"{rag}p{{{w}}}" for w in ("2.8cm", "1.6cm", "3.6cm", "3.2cm")), font=r"\scriptsize",
               intro="TA1 hypotheses registered before any GPU run, "
               "4-number problems; n 256 single evals as registered; verdicts computed from the shown numbers by the "
               "registered rule.")
    h1r = ["nTAboveLuckMainFourHundredReasonSingle", "nTAboveLuckMainSOneFourHundredReasonSingle"]
    h1d = ["nTAboveLuckDirectFourHundredDirectSingle", "nTAboveLuckDirectSOneFourHundredDirectSingle"]
    L.append(b.row("H1, reasoning", ["above-luck coverage (prior null) unchanged", "CI leaves $\\pm 0.05$",
                                     "@TAboveLuckMainFourHundredReasonSingle @TAboveLuckMainFourHundredReasonSingleCI; "
                                     "@TAboveLuckMainSOneFourHundredReasonSingle @TAboveLuckMainSOneFourHundredReasonSingleCI",
                                     verdict_ci_outside(b, h1r, 0.05)]))
    L.append(b.row("H1, answer-only", ["same", "same",
                                       "@TAboveLuckDirectFourHundredDirectSingle @TAboveLuckDirectFourHundredDirectSingleCI; "
                                       "@TAboveLuckDirectSOneFourHundredDirectSingle "
                                       "@TAboveLuckDirectSOneFourHundredDirectSingleCI",
                                       verdict_ci_outside(b, h1d, 0.05)]))
    shares = [f"nHTwoShare{t}" for t in ("MainFourHundred", "MainSOneFourHundred")]
    if all(b.status_of(n) != "pending" for n in shares):
        hi = max(b.value(n)[1][1] for n in shares)
        lo = min(b.value(n)[1][0] for n in shares)
        h2 = "refuted" if hi <= 0.5 else ("not refuted" if lo > 0.5 else "unresolved")
    else:
        h2 = r"\pending{verdict}"
    L.append(b.row("H2", ["validity and breadth explain more than half of the gain in log pass@1",
                          "v+M share at most 0.5", "@HTwoShareMainFourHundred @HTwoShareMainFourHundredCI; "
                          "@HTwoShareMainSOneFourHundred @HTwoShareMainSOneFourHundredCI", h2]))
    L.append(b.row("H3", ["answer-only loses more above-luck coverage than reasoning", "(direction)",
                          "reasoning @AboveLuckPriorMainFour; answer-only @AboveLuckPriorDirFour (pooled n 2048)",
                          "see Section~\\ref{sec:results}"]))
    L.append(b.row("H4", ["larger $G$ and $\\beta > 0$ lose less coverage", "effect beyond the seed gap",
                          "$\\beta$ 0.04 at 128: @AblBetaFourOneTwentyEightReasonFour @AblBetaFourOneTwentyEightReasonFourCI; "
                          "$G$ 16: @AblGSixteenOneTwentyEightReasonFour @AblGSixteenOneTwentyEightReasonFourCI",
                          "see Section~\\ref{sec:budget}"]))
    lifts = ["nLiftOwnDirThreeStr", "nLiftOwnDirSOneThreeStr"]
    if any(b.status_of(n) != "pending" and b.value(n)[0] >= 2 for n in lifts):
        h5 = "refuted (lift)"
    elif all(b.status_of(n) != "pending" for n in lifts):
        own = ["nOwnCovChangeDirThreeStr", "nOwnCovChangeDirSOneThreeStr"]
        if any(b.status_of(n) == "pending" for n in own):
            h5 = r"lift below 2; own-null coverage \pending{missing}"
        elif all(b.value(n)[1] and b.value(n)[1][0] > 0 for n in own):
            h5 = ("refuted: lift below 2, but own-null coverage grows (@OwnCovChangeDirThreeStr "
                  "@OwnCovChangeDirThreeStrCI; @OwnCovChangeDirSOneThreeStr @OwnCovChangeDirSOneThreeStrCI)")
        else:
            h5 = ("kept: lift below 2, own-null coverage change @OwnCovChangeDirThreeStr "
                  "@OwnCovChangeDirThreeStrCI; @OwnCovChangeDirSOneThreeStr @OwnCovChangeDirSOneThreeStrCI")
    else:
        h5 = r"\pending{verdict}"
    L.append(b.row("H5", ["answer-only gains on 3-number problems come from frequent shapes (lift over own shapes "
                          "below 2)", "lift reaches 2 or own-null coverage grows",
                          "3-number lift, pooled seeds: @LiftOwnDirThreeStr @LiftOwnDirThreeStrCI; "
                          "@LiftOwnDirSOneThreeStr @LiftOwnDirSOneThreeStrCI; base @LiftOwnDirBaseThreeStr", h5]))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ TA2

def ta2(b):
    cols = ["", "$n$", "model only", "base only", "both", "neither", "BH model", "BH base", "ratio $>$ 1"]
    L = header(cols, "lrrrrrrrr", font=r"\scriptsize", intro="TA2 reach at matched n, 4-number problems, strict: problems solved at least once "
               "by one side only; BH = per-problem exact tests significant after Benjamini-Hochberg at 0.05; ratio "
               "> 1 = model-only problems whose 95% lower bound of the success-rate ratio exceeds 1.")
    nc = len(cols)
    block(L, "Pairs (8 eval seeds per side)", nc)
    for label, pn_ in (("Reasoning seed 0, T 0.6", "Main"), ("Reasoning seed 0, T 1.0", "MainTOne"),
                       ("Reasoning seed 1, T 0.6", "MainSOne"), ("Reasoning seed 1, T 1.0", "MainSOneTOne"),
                       ("Answer-only seed 0, T 0.6", "Dir"), ("Answer-only seed 0, T 1.0", "DirTOne")):
        t = f"{pn_}FourStr"
        L.append(b.row(label, [f"@ReachN{pn_}", f"@ReachModelOnly{t}", f"@ReachBaseOnly{t}", f"@ReachBoth{t}",
                               f"@ReachNeither{t}", f"@ReachBhModelOnly{t}", f"@ReachBhBaseOnly{t}",
                               f"@ReachRatioAboveOne{t}"]))
    L.append(r"\midrule")
    L.append(r" & problems & base solved & model solved & model only & base only & neither & & \\")
    L.append(r"\midrule")
    for label, sn, m in (("E7 gained set, seed 0", "ESeven", "MainGainedFourHundred"),
                         ("X4 lost set, seed 0", "XFourReason", "MainLostFourHundred"),
                         ("X4 lost set, seed 1", "XFourReason", "MainSOneLostFourHundred"),
                         ("X4 lost set, answer-only", "XFourDirect", "DirectLostFourHundred")):
        L.append(b.row(label, [f"@Set{sn}Problems", f"@Set{sn}BaseSolvedStr", f"@Set{sn}{m}SolvedStr",
                               f"@Set{sn}{m}ModelOnlyStr", f"@Set{sn}{m}BaseOnlyStr", f"@Set{sn}{m}NeitherStr", "", ""]))
    L.append(r"\midrule")
    L.append(r" & \multicolumn{8}{l}{share of the bin the trained model never solves (bins by the base at T 1.0 or T 0.6)} \\")
    L.append(r" & 0 & (0, 1/64] & (1/64, 1/8] & (1/8, 1/2] & (1/2, 1] & & & \\")
    L.append(r"\midrule")
    for pre, which in (("Dropped", "T 1.0 bins"), ("DroppedTZeroSix", "T 0.6 bins")):
        for mode, label in (("Reason", "Reasoning, seed 0"), ("Direct", "Answer-only, seed 0")):
            cells = []
            for bn in ("Zero", "Low", "Mid", "High", "Top"):   # a bin no problem falls into prints "empty"
                size = f"n{pre}{mode}BinSize{bn}Four"
                empty = b.status_of(size) != "pending" and b.value(size)[0] == 0
                cells.append("empty" if empty else f"@{pre}{mode}Bin{bn}Four")
            L.append(b.row(f"{label} ({which})", cells + ["", "", ""]))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ TA3

def ta3(b):
    cols = ["endpoint (4-number, lenient)", "$S$", "seed mean [seed-level CI]", "$p$", "Holm $p$"]
    L = header(cols, "lrlrr", font=r"\scriptsize", intro="TA3 the nine confirmatory endpoints (seed-level p = max of the "
               "combined and the seeds-only t test; Holm over the nine at 0.05), and the eval-seed dispersion test.")
    for label, short in pn.CONF.items():
        L.append(b.row(label, [f"@Conf{short}S", f"@Conf{short} @Conf{short}CI", f"@Conf{short}P",
                                                f"@Conf{short}Holm"]))
    L.append(r"\midrule")
    L.append(r"eval-seed dispersion (pooled tag, 4-number) & & ratio strict / lenient & $p$ strict & $p$ lenient \\")
    L.append(r"\midrule")
    from grpo_passk.paper import camel
    for tag in pn.POOLED_TAGS:
        c = camel(tag)
        L.append(b.row(tex_escape(tag), ["", f"@DispRatio{c}FourStr / @DispRatio{c}Four", f"@DispP{c}FourStr",
                                         f"@DispP{c}Four"]))
    return footer(L)


# ------------------------------------------------------------------------------------------------------------ TA4

def ta4(b):
    from grpo_passk.paper import camel
    cols = ["", "extractor", "cand.", "1st hit", "P(hit)", "no cand.", "P(c$\\mid$fin.)"]
    L = header(cols, "llrrrrr", "TA4 extractor v1 against v2 (chains), 4-number problems; and the human "
               "validation (two blind annotators and an adjudicated sheet, 120 traces).")
    for label, t in (("Base", "base"), ("GRPO seed 0, step 400", "main-400"), ("GRPO seed 1, step 400", "main-s1-400"),
                     ("Answer-only GRPO, step 400", "direct-400")):
        c = camel(t)
        for ver, vn in (("v1", "VOne"), ("v2", "")):
            L.append(b.row(label if ver == "v1" else "", [ver, f"@Cands{c}{vn}", f"@FirstHitRate{c}{vn}", f"@PHit{c}{vn}",
                                                          f"@NoCand{c}{vn}", f"@CorrFin{c}{vn}"]))
    L.append(r"\midrule")
    for label, m in (("precision / recall, base traces", "Base"), ("precision / recall, trained traces", "Main")):
        # v1 against the sheet's full expressions; v2 (chains folded) against its full expressions and step chains
        for ver, vn, what in (("v1", "VOne", f"hand-labelled candidates, @AnnTraces{m} traces"),
                              ("v2", "", r"incl.\ step chains")):
            L.append(b.row(label if ver == "v1" else "",
                           [ver, rf"\multicolumn{{5}}{{l}}{{@AnnPrec{m}{vn} / @AnnRec{m}{vn} (@AnnRefCands{m}{vn} "
                                 rf"{what})}}"], note="adjudicated sheet", span=6))
    L.append(b.row(r"Cohen's $\kappa$, two annotators",
                   [r"\multicolumn{6}{l}{any hit @AnnKappaAnyHit, false success @AnnKappaFalseSucc, "
                    r"$\ge$2 cand.\ @AnnKappaMTwo; candidate-set $F_1$ @AnnCandFOne}"],
                   note="needs both annotators' sheets", span=6))
    return footer(L)


TABLES = {"t1_main": t1, "t1b_three": t1b, "t2_inside": t2, "t3_robust": t3, "ta1_hypotheses": ta1, "ta2_reach": ta2,
          "ta3_stats": ta3, "ta4_extractor": ta4}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    ap.add_argument("--layout", choices=["auto", "paper", "fix"], default="auto")
    ap.add_argument("--evals", default=None)
    ap.add_argument("--no-default-evals", action="store_true", help="do not read $GRPO_PASSK_DATA/evals (tests)")
    ap.add_argument("--out-dir", default=str(PAPER_DIR / "generated" / "tables"))
    args = ap.parse_args(argv)
    inp = Inputs(args.input_dir, args.layout, args.evals, not args.no_default_evals)
    records, _ = pn.evaluate(inp)
    b = Builder(records)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in TABLES.items():
        lines = fn(b)
        (out / f"{name}.tex").write_text("\n".join(lines) + "\n")
        n_pend = sum(r"\pending" in l for l in lines)
        print(f"{name}.tex: {sum(l.endswith(chr(92) * 2) for l in lines)} rows, {n_pend} with a pending marker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
