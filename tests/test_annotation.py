"""scripts/annotation_sample.py and scripts/annotation_score.py: the tooling for validating the candidate extractor."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sample = load_script("annotation_sample")
score = load_script("annotation_score")
COLUMNS = ["id", "nums", "target", "candidates", "stepwise", "false_success", "final", "notes"]


@pytest.mark.parametrize("table, expected", [
    ((20, 5, 10, 15), 0.4),            # (yes-yes, yes-no, no-yes, no-no), Cohen's kappa examples on Wikipedia
    ((45, 15, 25, 15), 0.1304),
    ((25, 35, 5, 35), 0.2593),
    ((7, 0, 0, 3), 1.0),               # perfect agreement with both labels used
    ((0, 4, 6, 0), -0.48 / (1 - 0.48)),  # never agree
])
def test_kappa_tables(table, expected):
    yy, yn, ny, nn = table
    a = [1] * (yy + yn) + [0] * (ny + nn)
    b = [1] * yy + [0] * yn + [1] * ny + [0] * nn
    assert score.kappa(a, b) == pytest.approx(expected, abs=1e-4)
    assert score.kappa(b, a) == pytest.approx(expected, abs=1e-4)


def test_kappa_degenerate():
    assert score.kappa([False] * 5, [False] * 5) is None   # all agree on one label: chance agreement is 1
    assert score.kappa([], []) is None
    assert score.kappa(["y", "n", "y"], ["y", "n", "y"]) == 1.0


def test_parse_entry_up_to_reordering():
    key = score.parse_entry("(71 - 57) + 34", [71, 34, 57])
    assert key == (key[0], 48)
    for spelling in ["34 + 71 - 57", "71 - (57 - 34)", "71+34-57", "(34 + 71) − 57"]:
        assert score.parse_entry(spelling, [71, 34, 57]) == key
    assert score.parse_entry("71 \\times 34 \\div 57", [71, 34, 57])[0] == score.parse_entry("34 * 71 / 57")[0]
    assert score.parse_entry("15 x 8 - 41 - 77")[0] == score.parse_entry("15 * 8 - (77 + 41)")[0]
    assert score.parse_entry("\\frac{77 - 41}{15 - 8}")[0] == score.parse_entry("(77 - 41) / (15 - 8)")[0]
    assert score.parse_entry("87 / (29 - 29)", [87, 29, 29])[1] is None
    assert score.parse_entry("(71 - 34) - 57")[0] != key[0]


@pytest.mark.parametrize("entry, reason", [
    ("71 - 57 + 34 = 48", "does not parse"),
    ("71 - 57 +", "does not parse"),
    ("2 ** 3 + 71", "does not parse"),
    ("15 * 4.5", "does not parse"),
    ("71 - 57", "uses 71 57, not 71 34 57"),
    ("(57 + 34 - 71) / 48", "uses 57 34 71 48, not 71 34 57"),
])
def test_parse_entry_rejects(entry, reason):
    with pytest.raises(ValueError, match=reason):
        score.parse_entry(entry, [71, 34, 57])


def write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(COLUMNS)
        w.writerows(rows)
    return path


TRACES = [
    ("t1", [71, 34, 57], 48, "Try (71 - 34) - 57 = -20. Not 48.\n71 - 57 = 14, 14 + 34 = 48.\nSo 71 - 57 + 34 = 48.\n"
                             "<answer>(71 - 57) + 34</answer>"),
    ("t2", [15, 8, 41, 77], 70, "77 - 41 = 36, 36 + 15 = 51, 51 + 8 = 59.\n(77 - 41) * (15 - 8) = 70 ✅\n"
                                "<answer>(77 - 41) * (15 - 8)</answer>"),
    ("t3", [87, 29, 29], 88, "<answer>87 + 29 / 29</answer>"),
    ("t4", [92, 53, 29], 10, "92 - 53 = 39\n39 / 29 is not 10"),
]
SHEET_A = [["t1", "71 34 57", "48", "(71 - 34) - 57; 34 + 71 - 57", "(71 - 57) + 34", "n", "(71 - 57) + 34", ""],
           ["t2", "15 8 41 77", "70", "(77 - 41) * (15 - 8)", "77 - 41 + 15 + 8", "y", "(77 - 41) * (15 - 8)", ""],
           ["t3", "87 29 29", "88", "87 + 29 / 29", "", "n", "87 + 29 / 29", ""],
           ["t4", "92 53 29", "10", "", "(92 - 53) / 29", "n", "", "no full candidate"]]
SHEET_B = [["t1", "71 34 57", "48", "71 - (57 - 34)", "", "N", "34 + 71 - 57", ""],
           ["t2", "15 8 41 77", "70", "(77 - 41) * (15 - 8); 77 - 41 - 15 - 8 = 3", "", "n", "(77-41)*(15-8)", ""],
           ["t3", "87 29 29", "88", "87 + 29 / 29\n87 * 29", "", "no", "87 + 29 / 29", ""],
           ["t4", "92 53 29", "10", "", "", "", "", ""],
           ["", "", "", "", "", "", "", ""]]


@pytest.fixture
def scored(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    set_dir = tmp_path / "annotation" / "toy"
    set_dir.mkdir(parents=True)
    with open(set_dir / "traces.jsonl", "w") as f:
        for i, (tid, nums, target, c) in enumerate(TRACES):
            f.write(json.dumps({"id": tid, "source": "toy", "index": i, "sample": 0, "nums": nums, "target": target,
                                "completion": c}) + "\n")
    write_sheet(set_dir / "sheet_A.csv", SHEET_A)
    write_sheet(tmp_path / "sheet_B.csv", SHEET_B)
    write_sheet(set_dir / "adjudicated.csv", SHEET_A)
    score.main(["--name", "toy", "--sheets", "sheet_A.csv", str(tmp_path / "sheet_B.csv"), "adjudicated.csv",
                "--out-root", str(tmp_path / "annotation")])
    return json.loads((set_dir / "report.json").read_text()), (set_dir / "disagreements.md").read_text()


def test_score_by_hand(scored):
    report, md = scored
    assert {s: r["labeled"] for s, r in report["sheets"].items()} == {"A": 4, "B": 3, "adjudicated": 4}
    a, b = report["extractor"]["A"]["all"], report["extractor"]["B"]["all"]
    assert (a["extractor"], a["annotator"], a["both"], a["precision"], a["recall"]) == (4, 4, 4, 1.0, 1.0)
    assert (b["extractor"], b["annotator"], b["both"], b["precision"], b["recall"]) == (4, 3, 3, 0.75, 1.0)
    assert b["f1"] == pytest.approx(6 / 7) and report["extractor"]["B"]["toy"] == b
    assert report["extractor"]["adjudicated"]["all"] == a
    assert list(report["annotators"]) == ["A~B"]           # the adjudicated sheet is a reference, not an annotator
    assert report["annotators"]["A~B"] == pytest.approx({"traces": 3, "candidate_f1": 6 / 7, "identical_sets": 2 / 3})

    k = report["kappa"]
    assert set(k) == {"A~extractor", "B~extractor", "adjudicated~extractor", "A~B"}
    assert all(v["kappa"] == 1.0 for v in k["A~extractor"].values())
    assert k["A~B"]["any_hit"] == {"n": 3, "agreement": 1.0, "kappa": 1.0, "positives": [2, 2]}
    fs = k["A~B"]["false_success"]
    assert (fs["agreement"], fs["kappa"], fs["positives"]) == (pytest.approx(2 / 3), 0.0, [1, 0])
    assert k["A~B"]["m_ge_2"]["kappa"] == 0.0 and k["B~extractor"]["false_success"]["positives"] == [0, 1]

    assert report["stepwise"]["A"] == pytest.approx({"listed": 3, "not_extracted": 2, "share_not_extracted": 2 / 3,
                                                     "not_extracted_hits": 0, "recall_with_stepwise": 4 / 6})
    assert report["final"]["A"]["lenient"] == {"traces": 4, "agree": 4, "agreement": 1.0}
    # v2 also folds t2's three-step chain (= sheet A's stepwise 77 - 41 + 15 + 8) and t4's "92 - 53 = 39, 39 / 29"
    # (= its stepwise (92 - 53) / 29); t1's chain is its candidate 34 + 71 - 57 again. Against sheet A's candidates
    # and stepwise entries together: 2 + 2 + 1 + 1 extracted, the same 6 annotated, all in both
    v2 = report["extractor_v2"]["A"]["all"]
    assert (v2["extractor"], v2["annotator"], v2["both"], v2["precision"], v2["recall"]) == (6, 6, 6, 1.0, 1.0)
    assert report["extractor_v2"]["A"]["toy"] == v2 and report["extractor_v2"]["B"]["all"]["annotator"] == 3
    assert report["final"]["B"]["strict"]["agree"] == 3

    assert [(p["id"], p["column"], p["entry"]) for p in report["sheets"]["B"]["problems"]] == [
        ("t2", "candidates", "77 - 41 - 15 - 8 = 3"), ("t3", "candidates", "87 * 29")]
    assert report["sheets"]["A"]["notes"] == {"t4": "no full candidate"}
    assert "## t1" in md and "## t2" in md and "## t3" in md and "## t4" not in md
    assert "extractor only (71 - 34) - 57 = -20" in md and "false_success: A y, B n, adjudicated y, extractor y" in md


def test_sheet_problems(tmp_path):
    traces = {"t1": {"nums": [71, 34, 57], "target": 48}, "t2": {"nums": [71, 34, 57], "target": 48}}
    path = write_sheet(tmp_path / "s.csv", [["t1", "71 34 58", "48", "71 - 57 + 34; 71 - 57", "", "y", "7 1", ""],
                                            ["t1", "", "", "", "", "n", "", ""],
                                            ["t9", "", "", "", "", "n", "", ""],
                                            ["t2", "", "", "71 + 34", "", "maybe", "", ""]])
    labels, problems, _ = score.read_sheet(path, traces)
    assert list(labels) == ["t1"] and len(labels["t1"]["set"]) == 1 and not labels["t1"]["final_ok"]
    assert [(p["id"], p["column"], p["reason"].split(",")[0]) for p in problems] == [
        ("t1", "nums", "not the trace's numbers and target"), ("t1", "candidates", "uses 71 57"),
        ("t1", "final", "does not parse"), ("t1", "id", "second row for this id"), ("t9", "id", "unknown id"),
        ("t2", "false_success", "not y or n")]
    (tmp_path / "bad.csv").write_text("id,nums\n")
    with pytest.raises(SystemExit, match="no column candidates, stepwise, false_success, final"):
        score.read_sheet(tmp_path / "bad.csv", traces)


def probe_file(path, problems):
    with open(path, "w") as f:
        for i, (nums, completions) in enumerate(problems):
            f.write(json.dumps({"index": i, "nums": nums, "target": 10, "completions": completions}) + "\n")
    return path


@pytest.fixture
def probes(tmp_path):
    p1 = probe_file(tmp_path / "p1.jsonl", [([1, 2, 3], ["a", "b", "a", "c"]), ([4, 5, 6], ["d", "e", "f", "g"]),
                                            ([1, 2, 3, 4], ["h", "i", "j"])])
    p2 = probe_file(tmp_path / "p2.jsonl", [([7, 8, 9], [f"x{i}{j}" for j in range(5)]) for i in range(3)])
    return p1, p2


def test_allocate():
    assert sample.allocate({"a": 5, "b": 100, "c": 100}, 30) == {"a": 5, "b": 12, "c": 13}
    assert sample.allocate({"a": 50, "b": 50}, 24) == {"a": 12, "b": 12}
    assert sample.allocate({"a": 3, "b": 4}, 100) == {"a": 3, "b": 4}


def test_stratified_sampling_is_deterministic(probes, tmp_path):
    strata = sample.load_strata(tmp_path, [], probes)
    assert {s: sum(map(len, ps)) for s, ps in strata.items()} == {("p1", 3): 7, ("p1", 4): 3, ("p2", 3): 15}
    traces, counts = sample.sample_traces(strata, 12, seed=4705)
    assert counts == {("p1", 3): (7, 4), ("p1", 4): (3, 3), ("p2", 3): (15, 5)}
    assert [t["id"] for t in traces] == [f"t{i:02d}" for i in range(1, 13)]
    assert sample.sample_traces(strata, 12, seed=4705)[0] == traces
    assert sample.sample_traces(strata, 12, seed=1)[0] != traces
    drawn = [(t["source"], t["index"], t["completion"]) for t in traces]
    assert len(set(drawn)) == 12                                       # a duplicate text is drawn once at most
    per_problem = [sum(1 for s, i, _ in drawn if (s, i) == key) for key in [("p1", 0), ("p1", 1)] + [("p2", i)
                                                                                                    for i in range(3)]]
    assert per_problem[:2] == [2, 2] and sorted(per_problem[2:]) == [1, 2, 2]   # spread over the problems
    assert all(t["completion"] == json.loads(probes[0].read_text().splitlines()[t["index"]])["completions"][t["sample"]]
               for t in traces if t["source"] == "p1")
    assert len(sample.sample_traces(strata, 100, seed=0)[0]) == 25


def test_sample_writes_set_and_refuses_overwrite(probes, tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_PASSK_DATA", str(tmp_path))
    args = ["--probe", *map(str, probes), "--n", "12", "--name", "set", "--out-root", str(tmp_path / "out")]
    sample.main(args)
    out = tmp_path / "out" / "set"
    traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
    assert list(traces[0]) == ["id", "source", "index", "sample", "nums", "target", "completion"]
    with open(out / "sheet_template.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == COLUMNS and [r[0] for r in rows[1:]] == [t["id"] for t in traces]
    assert rows[1][1:] == [" ".join(map(str, traces[0]["nums"])), "10", "", "", "", "", ""]
    assert all(line.startswith('"') for line in (out / "sheet_template.csv").read_text().splitlines())
    md = (out / "traces.md").read_text()
    assert md.count("\n## t") == 12 and "p1" not in md and "p2" not in md     # blind: no source in what annotators read
    assert json.loads((out / "sample.json").read_text())["strata"]["p2/3"] == {"available": 15, "drawn": 5}

    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(SystemExit, match="exists"):
        sample.main(args)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_markdown_fence_is_longer_than_backticks_in_trace():
    md = sample.render_md("x", [{"id": "t1", "nums": [1, 2, 3], "target": 6, "completion": "```python\n1+2+3\n```"}])
    assert "````text\n```python" in md and md.rstrip().endswith("````")
