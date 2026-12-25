"""scripts/paper_numbers.py: a missing report gives \\pending, a present one the right value with its provenance, the
fix-run aliases, partial seed ranges, decisions, macro names, and the --check scan for hand-typed numbers."""
import json

import pytest

from grpo_passk import paper
from test_passk_stats import script

pn = script("paper_numbers")


def pooled_reason(n=2048, p1=0.4215205078125, ci=(0.398, 0.446)):
    """The part of a passk_report.py file the T 0.6 reason numbers read."""
    return {"strata": {"all": 745, "3_numbers": 245, "4_numbers": 500},
            "models": {"main-400-n2048": {"n": n, "pass_at_k": {"4_numbers": {"1": p1, "1024": 0.86}},
                                          "pass_at_k_ci": {"4_numbers": {"1": list(ci), "1024": [0.84, 0.88]}}}}}


def write(d, name, obj):
    f = d / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj))
    return f


def records(inp):
    recs, decs = pn.evaluate(inp)
    return {r["name"]: r for r in recs}, {d["name"]: d for d in decs}


def test_missing_source_is_pending_and_rendered_as_pending(tmp_path):
    inp = paper.Inputs(tmp_path, "paper", evals=tmp_path / "evals", default_evals=False)
    recs, decs = records(inp)
    r = recs["nPassOneMainFour"]
    assert r["status"] == "pending" and r["value"] is None
    assert "passk_reason_t06_lenient.json missing" in r["reason"]
    out = tmp_path / "gen"
    pn.write_outputs(list(recs.values()), list(decs.values()), inp, out)
    tex = (out / "numbers.tex").read_text()
    assert r"\newcommand{\nPassOneMainFour}{\pending{nPassOneMainFour}}" in tex
    assert r"\newcommand{\nPassOneMainFourCI}{\pending{nPassOneMainFour CI}}" in tex
    assert decs["rule5"]["option"] is None
    assert r"\setdecision{rule5}" not in (out / "decisions.tex").read_text()
    payload = json.loads((out / "numbers.json").read_text())
    assert payload["counts"]["ok"] == 0 and payload["counts"]["pending"] == len(recs)


def test_present_source_gives_value_interval_and_provenance(tmp_path):
    f = write(tmp_path, "passk_reason_t06_lenient.json", pooled_reason())
    inp = paper.Inputs(tmp_path, "paper", evals=tmp_path / "evals", default_evals=False)
    recs, decs = records(inp)
    r = recs["nPassOneMainFour"]
    assert r["status"] == "ok"
    assert r["value"] == pytest.approx(0.4215205078125)
    assert r["display"] == "0.422" and r["interval_display"] == "[0.398, 0.446]"
    assert r["n"] == 2048
    prov = r["provenance"][0]
    assert prov["source"] == str(f) and prov["canonical"] == "passk_reason_t06_lenient.json"
    assert prov["json_path"] == ["models", "main-400-n2048", "pass_at_k", "4_numbers", "1"]
    assert recs["nPassTenTwentyFourMainFour"]["display"] == "0.860"     # k = n/2 for n 2048
    assert recs["nPassOneMainFourStr"]["status"] == "pending"           # the strict file is missing
    out = tmp_path / "gen"
    pn.write_outputs(list(recs.values()), list(decs.values()), inp, out)
    tex = (out / "numbers.tex").read_text()
    assert r"\newcommand{\nPassOneMainFour}{0.422}" in tex
    assert r"\newcommand{\nPassOneMainFourCI}{[0.398, 0.446]}" in tex


def test_k_beyond_half_n_is_pending(tmp_path):
    write(tmp_path, "passk_reason_t06_lenient.json", pooled_reason(n=1024))
    recs, _ = records(paper.Inputs(tmp_path, "paper", default_evals=False))
    r = recs["nPassTenTwentyFourMainFour"]
    assert r["status"] == "pending" and "beyond n/2" in r["reason"]
    assert recs["nPassOneMainFour"]["status"] == "ok"


def test_fix_layout_alias_is_used_only_in_fix_layout(tmp_path):
    write(tmp_path, "a1/pooled_reason_lenient.json", pooled_reason())
    inp = paper.Inputs(tmp_path, "auto", default_evals=False)
    assert inp.layout == "fix"
    recs, _ = records(inp)
    r = recs["nPassOneMainFour"]
    assert r["status"] == "ok" and "fix-run alias" in r["provenance"][0]["note"]
    recs, _ = records(paper.Inputs(tmp_path, "paper", default_evals=False))
    assert recs["nPassOneMainFour"]["status"] == "pending"
    # files whose setting differs from the canonical one have no alias
    assert "transition_split_lenient.json" not in paper.FIX_ALIASES


def seeds_report(seeds):
    strat = {"seeds": {s: {"pass_at_k": {"1": 0.38 + 0.04 * i, "128": 0.7}, "d": {"1": {"mean": 0.3, "ci95": [0.2, 0.4]}},
                           "certified": {"ahead_up_to": 128, "behind_from": None, "ahead": [[1, 128]], "behind": []}}
                       for i, s in enumerate(seeds)},
             "seed_mean": {"1": {"mean": 0.3, "seed_level_ci95": [0.1, 0.5], "S": len(seeds), "boot_ci95": [0.25, 0.35],
                                 "p_seed_level": 0.03}},
             "verdicts": {"seed_ahead_at_k": {"1": len(seeds), "128": len(seeds)}, "ref_ahead_at_k": {"1": 0, "128": 0},
                          "certified_crossover": 0}}
    return {"seeds": seeds, "vs_base": {"claim_k_max": 128, "strata": {"4_numbers": strat}}}


def test_seed_range_is_partial_below_the_expected_seed_count(tmp_path):
    write(tmp_path, "seeds_reason_t06_lenient.json", seeds_report(["main-400", "main-s1-400"]))
    inp = paper.Inputs(tmp_path, "paper", default_evals=False)
    recs, decs = records(inp)
    r = recs["nPassOneRangeReasonFour"]
    assert r["status"] == "partial" and r["display"] == "0.380--0.420" and r["expect"] == 5
    assert r["seeds"] == ["main-400", "main-s1-400"]
    assert recs["nSeedsReason"]["value"] == 2
    assert recs["nBehindFromRangeReasonFour"]["display"] == "none"
    pn.write_outputs(list(recs.values()), list(decs.values()), inp, tmp_path / "gen")
    tex = (tmp_path / "gen" / "numbers.tex").read_text()
    assert r"\newcommand{\nPassOneRangeReasonFour}{0.380--0.420\partialnote{2/5}}" in tex
    write(tmp_path, "seeds_reason_t06_lenient.json",
          seeds_report(["main-400", "main-s1-400", "long-s2-400", "long-s3-400", "long-s4-400"]))
    recs, _ = records(paper.Inputs(tmp_path, "paper", default_evals=False))
    assert recs["nPassOneRangeReasonFour"]["status"] == "ok"


def test_decision_rule_9_margin(tmp_path):
    sd = {"strata": {"4_numbers": {"seed_mean": {"decision_rule_9": {"about_as_good": False, "verdict": "rise"}}}}}
    write(tmp_path, "search_decompose_v2.json", sd)
    inp = paper.Inputs(tmp_path, "paper", default_evals=False)
    _, decs = records(inp)
    assert decs["rule9margin"]["option"] == "rise"
    sd["strata"]["4_numbers"]["seed_mean"]["decision_rule_9"]["about_as_good"] = True
    write(tmp_path, "search_decompose_v2.json", sd)
    recs, decs = records(paper.Inputs(tmp_path, "paper", default_evals=False))
    assert decs["rule9margin"]["option"] == "about"
    pn.write_outputs(list(recs.values()), list(decs.values()), inp, tmp_path / "gen")
    assert r"\setdecision{rule9margin}{about}" in (tmp_path / "gen" / "decisions.tex").read_text()


def test_macro_names_are_letters_unique_and_do_not_collide_with_ci_companions():
    names = [s["name"] for s in pn.REGISTRY]
    assert len(names) == len(set(names))
    assert all(paper.MACRO_NAME.match(n) for n in names)
    assert not [n for n in names if n.endswith("CI") and n[:-2] in set(names)]
    assert paper.words(128) == "OneTwentyEight" and paper.words(1024) == "TenTwentyFour"
    assert paper.words(400) == "FourHundred" and paper.words(3200) == "ThirtyTwoHundred"
    assert paper.camel("beta0.04-400") != paper.camel("beta0.4-400")
    assert paper.camel("main-s1-400") == "MainSOneFourHundred"


def test_formatting():
    assert paper.fmt(-0.0145, "d3") == r"\ensuremath{-}0.015" or paper.fmt(-0.0145, "d3") == r"\ensuremath{-}0.014"
    assert paper.fmt(0.235, "d3") == r"\ensuremath{+}0.235"
    assert paper.fmt(0.0001, "d3") == "0.000"
    assert paper.fmt(0.5624, "pct0") == r"56\%"
    assert paper.fmt(0.144, "rel1") == r"\ensuremath{+}14.4\%"
    assert paper.fmt(12345, "int") == "12{,}345"
    assert paper.fmt_range(17, 20, "int") == "17--20"
    assert paper.fmt_range(-0.02, 0.01, "d3") == r"\ensuremath{-}0.020 to \ensuremath{+}0.010"
    assert pn.fmt_value(0.0004, "pval") == r"\ensuremath{<}0.001"


def test_number_check_scans_entry_and_sections_only(tmp_path):
    main = tmp_path / "main.tex"
    section = tmp_path / "sections" / "results.tex"
    generated = tmp_path / "generated" / "numbers.tex"
    for path in (main, section, generated):
        path.parent.mkdir(exist_ok=True)
        path.write_text("Pass@1 reaches 0.42.\n")
    assert pn.paper_text_files(tmp_path) == [main, section]


def test_check_finds_hand_typed_numbers_only(tmp_path):
    d = tmp_path / "paper"
    (d / "sections").mkdir(parents=True)
    (d / "main.tex").write_text("\\input{sections/a}\n")
    (d / "sections" / "a.tex").write_text(
        "GRPO raises pass@1 to 0.42 here.\n"                      # hit
        "% a comment with 0.5 and 30\\% is fine\n"
        "\\includegraphics[width=0.9\\linewidth]{f1}\n"
        "\\vspace{0.5em} \\hspace{2.5pt}\n"
        "\\pending{0.3} and \\nPassOneMainFour{} [\\nPassOneMainFourCI]\n"
        "a fixed margin of 20\\% % numcheck: ok\n"
        "a share of 56\\% typed by hand\n"                         # hit
        "version 1.17.1 of a package, Section 4, step 400\n")
    hits = pn.check_files(pn.paper_text_files(d))
    assert [h[2] for h in hits] == ["0.42", "56\\%"]
    assert pn.main(["--check", "--paper-dir", str(d)]) == 1
    (d / "sections" / "a.tex").write_text("\\nPassOneMainFour{} only\n")
    assert pn.main(["--check", "--paper-dir", str(d)]) == 0


def test_shipped_paper_text_has_no_hand_typed_numbers():
    """The skeleton itself passes the check (the writer keeps it that way)."""
    hits = pn.check_files(pn.paper_text_files(paper.PAPER_DIR))
    assert hits == []


def test_partial_run_reports_are_read_and_their_aggregates_marked(tmp_path):
    write(tmp_path, "partial/passk_reason_t06_lenient.json", pooled_reason())
    write(tmp_path, "partial/seeds_reason_t06_lenient.json", seeds_report(["main-400", "main-s1-400", "long-s2-400",
                                                                          "long-s3-400", "long-s4-400"]))
    recs, _ = records(paper.Inputs(tmp_path, "paper", default_evals=False))
    r = recs["nPassOneMainFour"]                       # a per-model row of a partial run is final
    assert r["status"] == "ok" and r["provenance"][0]["note"] == paper.PARTIAL_NOTE
    assert "partial" in r["provenance"][0]["source"]
    s = recs["nSeedDiffOneReasonFour"]                 # a seed mean of a partial run will change
    assert s["status"] == "partial" and s["display"] == r"\ensuremath{+}0.300"
    assert recs["nPassOneRangeReasonFour"]["status"] == "partial"


def test_a_decision_read_from_a_partial_run_is_only_provisional(tmp_path):
    sd = {"strata": {"4_numbers": {"seed_mean": {"decision_rule_9": {"about_as_good": True}}}}}
    write(tmp_path, "partial/search_decompose_v2.json", sd)
    inp = paper.Inputs(tmp_path, "paper", default_evals=False)
    recs, decs = records(inp)
    d = decs["rule9margin"]
    assert d["option"] is None and d["provisional"] == "about" and "provisional" in d["reason"]
    pn.write_outputs(list(recs.values()), list(decs.values()), inp, tmp_path / "gen")
    assert r"\setdecision{rule9margin}" not in (tmp_path / "gen" / "decisions.tex").read_text()


def a11_report(pair=True):
    """The part of annotation_score.py's report.json the A11 numbers read."""
    def prf(n, ext, ann, both):
        return {"traces": n, "extractor": ext, "annotator": ann, "both": both, "precision": both / ext,
                "recall": both / ann, "f1": 2 * both / (ext + ann)}
    lab = lambda k, agree, pos: {"n": 120, "agreement": agree, "kappa": k, "positives": pos}
    rep = {"name": "a11_main120", "traces": 120,
           "extractor": {"adjudicated": {"all": prf(120, 690, 682, 680), "base": prf(60, 150, 151, 149),
                                         "main-400": prf(60, 540, 531, 531)}},
           "extractor_v2": {"adjudicated": {"all": prf(120, 702, 701, 700), "base": prf(60, 170, 169, 168),
                                            "main-400": prf(60, 532, 532, 532)}},
           "annotators": {}, "kappa": {"adjudicated~extractor": {"any_hit": lab(1.0, 1.0, [60, 60]),
                                                                 "false_success": lab(0.441, 0.908, [16, 5]),
                                                                 "m_ge_2": lab(1.0, 1.0, [85, 85])}}}
    if pair:
        rep["annotators"]["HF~XY"] = {"traces": 120, "candidate_f1": 0.987, "identical_sets": 0.9}
        rep["kappa"]["HF~XY"] = {"any_hit": lab(0.95, 0.975, [60, 61]), "false_success": lab(None, 1.0, [0, 0]),
                                 "m_ge_2": lab(0.9, 0.96, [85, 83])}
    return rep


def test_a11_annotation_numbers(tmp_path):
    """The A11 report sits next to analysis/paper; kappa between the annotators waits for both annotators' sheets."""
    (tmp_path / "paper").mkdir()          # the report path goes through analysis/paper/..
    write(tmp_path, "annotation/a11_main120/report.json", a11_report(pair=False))
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    # unsuffixed: extractor v2 against candidates + stepwise; VOne: v1 against candidates
    assert recs["nAnnPrecBase"]["display"] == "0.988" and recs["nAnnRecBase"]["display"] == "0.994"
    assert recs["nAnnPrecMain"]["display"] == "1.000" and recs["nAnnRefCandsMain"]["display"] == "532"
    assert recs["nAnnPrecBaseVOne"]["display"] == "0.993" and recs["nAnnRecBaseVOne"]["display"] == "0.987"
    assert recs["nAnnPrecMainVOne"]["display"] == "0.983" and recs["nAnnRecMainVOne"]["display"] == "1.000"
    assert recs["nAnnRefCandsMainVOne"]["display"] == "531" and recs["nAnnTracesBase"]["n"] is None
    assert recs["nAnnPrecBase"]["n"] == 60
    assert recs["nAnnPrecBase"]["provenance"][0]["json_path"] == ["extractor_v2", "adjudicated", "base", "precision"]
    assert recs["nAnnPrecBaseVOne"]["provenance"][0]["json_path"] == ["extractor", "adjudicated", "base", "precision"]
    assert (recs["nAnnFalseSuccRef"]["display"], recs["nAnnFalseSuccExt"]["display"]) == ("16", "5")
    assert recs["nAnnKappaFalseSuccExt"]["display"] == "0.44"
    for name in ("nAnnKappaAnyHit", "nAnnKappaFalseSucc", "nAnnKappaMTwo", "nAnnCandFOne"):
        assert recs[name]["status"] == "pending" and "both annotators" in recs[name]["reason"]
    write(tmp_path, "annotation/a11_main120/report.json", a11_report(pair=True))
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    assert recs["nAnnKappaAnyHit"]["display"] == "0.95" and recs["nAnnKappaAnyHit"]["n"] == 120
    assert recs["nAnnKappaFalseSucc"]["display"] == "undefined"     # one label only
    assert recs["nAnnCandFOne"]["display"] == "0.987"
    assert recs["nAnnKappaMTwo"]["provenance"][0]["json_path"] == ["kappa", "HF~XY", "m_ge_2", "kappa"]


def test_a11_missing_report_is_pending(tmp_path):
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    assert all(recs[n]["status"] == "pending" for n in recs if n.startswith("nAnn"))


def tp_report(main_wrong=0):
    """The part of trace_pair_facts.py's report the nTp numbers read."""
    def summ(n, correct, first, wrong, no_ans, no_ans_trunc, trunc, trunc_hit, med, lo, hi, fs=0, problems=None):
        return {"completions": n, "problems": problems or n // 2, "correct": correct,
                "correct_answer_at_first_hit": first, "answered_wrong": wrong, "no_answer": no_ans,
                "no_answer_truncated": no_ans_trunc, "no_answer_not_truncated": no_ans - no_ans_trunc,
                "truncated": trunc, "truncated_after_hit": trunc_hit, "false_success_claim": fs,
                "candidates": {"median": med, "min": lo, "max": hi}}
    g = "base sometimes, GRPO never"
    return {"models": {
        "main-400": {"all": summ(36, 23 - main_wrong, 23 - main_wrong, main_wrong, 13, 13, 13, 1, 12.0, 1, 21),
                     g: summ(4, 0, 0, 0, 4, 4, 4, 0, 17.5, 15, 21, problems=2)},
        "base": {"all": summ(36, 3, 2, 24, 9, 2, 3, 1, 3.0, 0, 7, fs=3),
                 g: summ(4, 0, 0, 3, 1, 0, 1, 0, 6.0, 3, 7, fs=1, problems=2)}}}


def test_trace_pair_numbers(tmp_path):
    (tmp_path / "paper").mkdir()
    write(tmp_path, "qualitative/trace_pair_facts.json", tp_report())
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    shown = {n: recs[n]["display"] for n in recs if n.startswith("nTp")}
    assert shown == {"nTpProblems": "18", "nTpCompletions": "36", "nTpMainCorrect": "23", "nTpMainTrunc": "13",
                     "nTpMainTruncHit": "1", "nTpMainCandsMed": "12", "nTpMainCandsMax": "21", "nTpBaseCandsMed": "3",
                     "nTpBaseCandsMax": "7", "nTpBaseCorrect": "3", "nTpBaseWrong": "24", "nTpBaseFalseSucc": "3",
                     "nTpBaseNoAns": "9", "nTpBaseStopped": "7", "nTpOnlyBaseProblems": "2",
                     "nTpOnlyBaseMainTrunc": "4", "nTpOnlyBaseCandsMin": "15", "nTpOnlyBaseCandsMax": "21"}
    # a sentence-level claim that stops holding turns its macro pending instead of printing a number
    write(tmp_path, "qualitative/trace_pair_facts.json", tp_report(main_wrong=1))
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    assert recs["nTpMainTrunc"]["status"] == "pending" and "none wrong" in recs["nTpMainTrunc"]["reason"]
    assert recs["nTpMainCorrect"]["status"] == "ok"
    rep = tp_report()
    rep["models"]["base"]["base sometimes, GRPO never"]["correct"] = 1
    write(tmp_path, "qualitative/trace_pair_facts.json", rep)
    recs, _ = records(paper.Inputs(tmp_path / "paper", "paper", default_evals=False))
    assert recs["nTpOnlyBaseProblems"]["status"] == "pending"
