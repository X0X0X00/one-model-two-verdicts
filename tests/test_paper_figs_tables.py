"""Smoke tests of scripts/paper_figs.py and scripts/paper_tables.py on a tiny fixture: every figure and table is
written whether its inputs exist or not, missing inputs are marked pending, present ones are drawn / filled, and the
PDFs embed TrueType (not Type 3) fonts."""
import json

import numpy as np
import pytest

from test_passk_stats import script

figs = script("paper_figs")
tables = script("paper_tables")

KS = [1, 2, 4, 8]


def model_block(n, level, ref=False, rng=None):
    rng = rng or np.random.default_rng(0)
    out = {"n": n, "pass_at_k": {}, "pass_at_k_ci": {}, "curve": {}, "truncated_by_stratum": {},
           "mean_tokens_by_stratum": {}, "outcomes": {}}
    for st in ("4_numbers", "3_numbers"):
        c = np.clip(level + 0.05 * np.log2(np.arange(1, n + 1)), 0, 1)
        out["curve"][st] = c.tolist()
        out["pass_at_k"][st] = {str(k): float(c[k - 1]) for k in KS}
        out["pass_at_k_ci"][st] = {str(k): [float(c[k - 1]) - 0.02, float(c[k - 1]) + 0.02] for k in KS}
        out["truncated_by_stratum"][st] = 0.1
        out["mean_tokens_by_stratum"][st] = 400.0
        out["outcomes"][st] = {"wrong_value": 0.3, "no_answer": 0.2, "correct": float(c[0]), "malformed": 0.1}
    return out


def pooled(base, models, n=8):
    rep = {"strata": {"all": 745, "3_numbers": 245, "4_numbers": 500},
           "guessing_floor": {st: {"pass_at_k": {str(k): 0.01 * k for k in KS}} for st in ("4_numbers", "3_numbers")},
           "template_prior": {st: {"prior_sampler": {str(k): 0.02 * k for k in KS},
                                   "greedy_list": {str(k): 0.05 * k for k in KS}} for st in ("4_numbers", "3_numbers")},
           "split_half_noise": {"tag": base, "strata": {"4_numbers": {"expected": 3.5, "range95": [1, 6]},
                                                        "3_numbers": {"expected": 0.5, "range95": [0, 2]}}},
           "models": {base: model_block(n, 0.1)}}
    for m in models:
        b = model_block(n, 0.3)
        b["vs_ref"] = {"n": n, "strata": {}}
        for st in ("4_numbers", "3_numbers"):
            d = [0.2 - 0.01 * i for i in range(n)]
            b["vs_ref"]["strata"][st] = {
                "d_k": {"mean": d, "lo": [x - 0.05 for x in d], "hi": [x + 0.05 for x in d]},
                "at": {str(k): {"mean": d[k - 1], "ci95": [d[k - 1] - 0.03, d[k - 1] + 0.03]} for k in KS},
                "certified": {"ahead": [[1, 4]], "behind": [], "ahead_up_to": 4, "behind_from": None},
                "gained": 7, "lost": 2, "headline": {"k": n // 2, "mean": d[n // 2 - 1], "ci95": [0.1, 0.2],
                                                     "band": [0.05, 0.25]},
                "above_luck_change": {"prior": {"mean": 0.3, "ci95": [0.25, 0.35]}}}
        rep["models"][m] = b
    return rep


@pytest.fixture
def fixture_dir(tmp_path):
    d = tmp_path / "paper"
    d.mkdir()
    for sc in ("lenient", "strict"):
        (d / f"passk_reason_t06_{sc}.json").write_text(json.dumps(pooled("base-n2048", ["main-400-n2048"])))
    return d


def test_figures_are_written_with_pending_marks_and_no_type3_fonts(fixture_dir, tmp_path):
    out = tmp_path / "figures"
    assert figs.main(["--input-dir", str(fixture_dir), "--layout", "paper", "--out-dir", str(out),
                      "--no-default-evals"]) == 0
    names = {p.stem for p in out.glob("*.pdf")}
    assert names == {"f1_passk", "f2_diff_exchange", "f3_mechanism", "f4_budget", "f5_dynamics", "f6_reach", "f7_knobs", "fa1_training",
                     "fa2_three_numbers", "fa3_nll_temperature"}
    for p in out.glob("*.pdf"):
        raw = p.read_bytes()
        assert raw.startswith(b"%PDF") and len(raw) > 2000
        assert b"/Type3" not in raw


def test_panel_records_missing_series():
    plt = figs.pyplot()
    fig, ax = plt.subplots()
    p = figs.Panel(ax, "(a)")
    from grpo_passk.paper import Missing

    def boom():
        raise Missing("x.json missing")
    assert p.need("series X", boom) is None
    assert p.missing == [("series X", "x.json missing")]
    figs.notes(fig, [p], -0.1)
    assert any("pending: (a) series X" in t.get_text() for t in fig.texts)
    plt.close(fig)


def test_tables_fill_present_rows_and_mark_missing_ones(fixture_dir, tmp_path):
    out = tmp_path / "tables"
    assert tables.main(["--input-dir", str(fixture_dir), "--layout", "paper", "--out-dir", str(out),
                        "--no-default-evals"]) == 0
    names = {p.stem for p in out.glob("*.tex")}
    assert names == {"t1_main", "t1b_three", "t2_inside", "t3_robust", "ta1_hypotheses", "ta2_reach", "ta3_stats", "ta4_extractor"}
    t1 = (out / "t1_main.tex").read_text()
    assert r"\toprule" in t1 and r"\bottomrule" in t1 and r"\begin{tabular}" in t1
    base_row = next(l for l in t1.splitlines() if l.startswith("Base &") and r"\nPassOneBaseFour{}" in l)
    assert r"\pending" not in base_row
    main_row = next(l for l in t1.splitlines() if l.startswith("GRPO seed 0 &") and "MainFour" in l)
    assert r"\nAheadToMainFour{}" in main_row and r"\nGainedMainFour{}" in main_row
    # T 1.0 reports do not exist: their rows collapse into one pending cell naming the report and the experiment
    t1_rows = [l for l in t1.splitlines() if r"\multicolumn{8}{l}{\pendingrow{passk\_reason\_t1" in l]
    assert t1_rows and "T 1.0 evals" in t1_rows[0]
    for p in out.glob("*.tex"):
        body = p.read_text()
        assert body.count(r"\begin{tabular}") == 1 and body.count(r"\end{tabular}") == 1


def test_unknown_number_in_a_table_template_stops(fixture_dir):
    b = tables.Builder([{"name": "nPassOneBaseFour", "status": "ok", "value": 0.1, "interval": None}])
    assert b.row("x", ["@PassOneBaseFour"]) == r"x & \nPassOneBaseFour{} \\"
    with pytest.raises(SystemExit):
        b.row("x", ["@NoSuchNumber"])


def test_ta4_validation_rows(fixture_dir, tmp_path):
    """TA4's human-validation rows: precision / recall filled from the adjudicated sheet; the kappa row pending until
    both annotators' sheets are scored."""
    cell = {"traces": 60, "extractor": 10, "annotator": 10, "both": 10, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    rep = {"extractor": {"adjudicated": {s: cell for s in ("base", "main-400")}},
           "extractor_v2": {"adjudicated": {s: cell for s in ("base", "main-400")}},
           "annotators": {}, "kappa": {"adjudicated~extractor": {"false_success": {"kappa": 0.44, "positives": [16, 5]}}}}
    f = tmp_path / "annotation" / "a11_main120" / "report.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(rep))
    out = tmp_path / "tables"
    assert tables.main(["--input-dir", str(fixture_dir), "--layout", "paper", "--out-dir", str(out),
                        "--no-default-evals"]) == 0
    ta4 = (out / "ta4_extractor.tex").read_text().splitlines()
    i = next(i for i, l in enumerate(ta4) if l.startswith("precision / recall, base traces"))
    assert r"& v1 & \multicolumn{5}{l}{\nAnnPrecBaseVOne{} / \nAnnRecBaseVOne{}" in ta4[i] and r"\pending" not in ta4[i]
    assert ta4[i + 1].startswith(r" & v2 & \multicolumn{5}{l}{\nAnnPrecBase{} / \nAnnRecBase{}")
    assert any(l.startswith("precision / recall, trained traces") and r"\nAnnRecMainVOne{}" in l for l in ta4)
    kappa = next(l for l in ta4 if l.startswith(r"Cohen's $\kappa$"))
    assert r"\pendingrow{needs both annotators' sheets}" in kappa
