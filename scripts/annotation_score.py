#!/usr/bin/env python
"""Score the annotators' sheets of an annotation set against each other and against the candidate extractor.

python scripts/annotation_score.py --name main100 --sheets sheet_ab.csv sheet_cd.csv
python scripts/annotation_score.py --name main100 --sheets sheet_ab.csv sheet_cd.csv adjudicated.csv

A sheet is a copy of annotation_sample.py's sheet_template.csv filled in following docs/annotation_guide.md. It is
named after its file stem without a leading "sheet_"; the sheet named "adjudicated" is the reference made after
adjudication (the union of what the annotators found, corrected). A relative path that does not exist here is looked
up in the set's directory. A row counts as labeled when its false_success is y or n, so a partial sheet can be scored.

Every annotated expression is read the way the extractor reads a completion: attempts.normalize, the same parse, and
the canonical key that ignores reordering and regrouping of + - chains and * / chains, so "34 + 71 - 57" and
"(71 - 57) + 34" match. A candidate or stepwise entry that does not parse or does not use exactly the problem's
numbers, and a final that does not parse, are listed under problems and left out.

report.json (a summary goes to stdout):
- extractor: micro precision, recall and F1 of extract_attempts' candidate sets (extractor v1: full expressions only)
  against each sheet's candidates, overall and per source;
- extractor_v2: the same for extractor v2, which also folds a chain of partial steps into one candidate (the version
  the paper's candidate-level numbers use), against each sheet's candidates and stepwise entries together;
- annotators: candidate-set F1 between every two sheets other than the adjudicated one, and the share of traces where
  the two sets are identical;
- kappa: Cohen's kappa on three trace-level labels, for every two annotator sheets and for each sheet against the
  extractor. any_hit: some candidate's value is the target (for a sheet, computed from its candidates); false_success;
  m_ge_2: at least two distinct candidates. Kappa is None when it is undefined, i.e. when both raters give every trace
  the same label; the raw agreement and the positives of each rater are reported beside it;
- stepwise: of the stepwise attempts a sheet lists, the share not among the extractor's candidates, how many of those
  hit the target, and the extractor's recall if stepwise attempts counted as candidates;
- final: agreement of the final column with the answer countdown.verify reads (final_expression, lenient and strict),
  by canonical key. An empty final agrees with a completion in which verify reads no well-formed expression.
disagreements.md has one section per trace where anything differs: each sheet's candidates (with values), the
extractor's, the differences, the false_success and final labels, problem entries and notes, then the completion.
"""
import argparse
import ast
import csv
import itertools
import json
import os
import re
from collections import Counter
from pathlib import Path

from grpo_passk.attempts import canonical, extract_attempts, normalize
from grpo_passk.countdown import WELL_FORMED, _literals, _value, final_expression, parse_expression, verify

LABELS = ("any_hit", "false_success", "m_ge_2")
REQUIRED = ("id", "candidates", "stepwise", "false_success", "final")
YES, NO = ("y", "yes"), ("n", "no")
ADJUDICATED = "adjudicated"


def parse_entry(entry, nums=None):
    """(canonical key, value) of one annotated expression; value is None after a division by zero.

    Raises ValueError with the reason when the entry does not parse, or (given nums) does not use exactly them."""
    try:
        tree = ast.parse(" ".join(normalize(entry).split()), mode="eval").body
        literals = _literals(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        literals = None
    if literals is None:
        raise ValueError("does not parse")
    if nums is not None and Counter(literals) != Counter(nums):
        raise ValueError(f"uses {' '.join(map(str, literals))}, not {' '.join(map(str, nums))}")
    try:
        return canonical(tree), _value(tree)
    except ZeroDivisionError:
        return canonical(tree), None


def kappa(a, b):
    """Cohen's kappa of two equal-length label sequences, or None when it is undefined (no items, or one label only)."""
    n = len(a)
    agree = sum(x == y for x, y in zip(a, b, strict=True))
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca)  # n^2 times the chance agreement
    return None if expected == n * n else (n * agree - expected) / (n * n - expected)


def ratio(num, den):
    return num / den if den else None


def split_cell(cell):
    return [e.strip() for e in re.split(r"[;\n]", cell) if e.strip()]


def countdown_final(t, lenient):
    """Canonical key of the answer verify() reads, or None when it reads no well-formed expression."""
    if verify(t["completion"], t["nums"], t["target"], lenient=lenient) not in WELL_FORMED:
        return None
    return canonical(parse_expression(final_expression(t["completion"], lenient)))


def extractor_labels(t):
    attempts = extract_attempts(t["completion"], t["nums"], t["target"])
    return {"set": {a["key"]: (a["text"], a["value"]) for a in attempts},
            "any_hit": any(a["hit"] for a in attempts), "m_ge_2": len(attempts) >= 2,
            "false_success": any(c["false_target"] for a in attempts for c in a["claims"]),
            "final": countdown_final(t, True), "final_strict": countdown_final(t, False),
            "final_text": final_expression(t["completion"], lenient=True)}


def extractor_v2_set(t):
    return {a["key"] for a in extract_attempts(t["completion"], t["nums"], t["target"], extractor="v2")}


def read_sheet(path, traces):
    """({id: labels} of the labeled rows, problems, {id: notes}) of one sheet."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in [(h or "").strip().lower() for h in reader.fieldnames or []]]
        if missing:
            raise SystemExit(f"{path}: no column {', '.join(missing)}")
        rows = [{k.strip().lower(): (v or "").strip() for k, v in r.items() if isinstance(k, str)} for r in reader]
    labels, problems, notes = {}, [], {}
    for row in filter(lambda r: any(r.values()), rows):  # spreadsheets export trailing blank rows
        tid, t = row["id"], traces.get(row["id"])

        def report(column, entry, reason):
            problems.append({"id": tid, "column": column, "entry": entry, "reason": reason})

        if t is None or tid in labels:
            report("id", tid, "unknown id" if t is None else "second row for this id, skipped")
            continue
        if row.get("notes"):
            notes[tid] = row["notes"]
        nums = sorted(map(int, re.findall(r"\d+", row.get("nums", ""))))
        if nums and nums != sorted(t["nums"]) or row.get("target", "") not in ("", str(t["target"])):
            report("nums", f"{row.get('nums')} -> {row.get('target')}", "not the trace's numbers and target")
        flag = row["false_success"].lower()
        if flag not in YES + NO:
            if flag or any(row[c] for c in ("candidates", "stepwise", "final")):
                report("false_success", row["false_success"], "not y or n, row skipped")
            continue
        label = {"false_success": flag in YES, "final_text": row["final"], "final": None, "final_ok": True}
        for column in ("candidates", "stepwise"):
            label[column] = {}
            for entry in split_cell(row[column]):
                try:
                    key, value = parse_entry(entry, t["nums"])
                except ValueError as e:
                    report(column, entry, str(e))
                    continue
                label[column].setdefault(key, (entry, value))
        if row["final"]:
            try:
                label["final"] = parse_entry(row["final"])[0]
            except ValueError as e:
                report("final", row["final"], str(e))
                label["final_ok"] = False
        label |= {"set": label["candidates"], "m_ge_2": len(label["candidates"]) >= 2,
                  "any_hit": any(v == t["target"] for _, v in label["candidates"].values())}
        labels[tid] = label
    return labels, problems, notes


def prf(pairs):
    """Micro precision, recall and F1 of (predicted keys, reference keys) pairs."""
    both, pred, ref = sum(len(p & r) for p, r in pairs), sum(len(p) for p, _ in pairs), sum(len(r) for _, r in pairs)
    return {"traces": len(pairs), "extractor": pred, "annotator": ref, "both": both, "precision": ratio(both, pred),
            "recall": ratio(both, ref), "f1": ratio(2 * both, pred + ref)}


def kappas(x, y, ids):
    out = {}
    for label in LABELS:
        a, b = [x[i][label] for i in ids], [y[i][label] for i in ids]
        out[label] = {"n": len(ids), "agreement": ratio(sum(p == q for p, q in zip(a, b)), len(ids)),
                      "kappa": kappa(a, b), "positives": [sum(a), sum(b)]}
    return out


def stepwise_stats(labels, ext, target_of):
    listed = [(i, k, v) for i, lab in labels.items() for k, (_, v) in lab["stepwise"].items()]
    missed = [(i, v) for i, k, v in listed if k not in ext[i]["set"]]
    union = [(set(ext[i]["set"]), set(lab["candidates"]) | set(lab["stepwise"])) for i, lab in labels.items()]
    return {"listed": len(listed), "not_extracted": len(missed), "share_not_extracted": ratio(len(missed), len(listed)),
            "not_extracted_hits": sum(v == target_of[i] for i, v in missed),
            "recall_with_stepwise": prf(union)["recall"]}


def final_stats(labels, ext):
    out = {}
    for mode, field in (("lenient", "final"), ("strict", "final_strict")):
        ids = [i for i, lab in labels.items() if lab["final_ok"]]
        agree = sum(labels[i]["final"] == ext[i][field] for i in ids)
        out[mode] = {"traces": len(ids), "agree": agree, "agreement": ratio(agree, len(ids))}
    return out


def show(items):
    """'text = value; ...' of a {key: (text, value)} dict."""
    return "; ".join(f"{t} = {'undefined' if v is None else v}" for t, v in items.values()) or "(none)"


def minus(x, y):
    return {k: v for k, v in x.items() if k not in y}


def countdown_read(e):
    if e["final_text"] is None:
        return "no answer block"
    return e["final_text"] + ("" if e["final"] else " (not a well-formed expression)")


def disagreements(traces, sheets, ext, pairs):
    out = [f"# Disagreements: {', '.join(sheets)} and the extractor\n"]
    for tid, t in traces.items():
        labeled = {s: lab[tid] for s, (lab, _, _) in sheets.items() if tid in lab}
        problems = [(s, p) for s, (_, ps, _) in sheets.items() for p in ps if p["id"] == tid]
        if not labeled and not problems:
            continue
        e = ext[tid]
        lines = []
        for s, lab in labeled.items():
            if lab["set"].keys() != e["set"].keys():
                lines.append(f"- {s} vs extractor: extractor missed {show(minus(lab['set'], e['set']))}; "
                             f"extractor only {show(minus(e['set'], lab['set']))}")
        for a, b in pairs:
            if tid in sheets[a][0] and tid in sheets[b][0]:
                for col in ("candidates", "stepwise"):
                    x, y = sheets[a][0][tid][col], sheets[b][0][tid][col]
                    if x.keys() != y.keys():
                        lines.append(f"- {a} vs {b} ({col}): only {a} {show(minus(x, y))}; only {b} {show(minus(y, x))}")
        if len({lab["false_success"] for lab in labeled.values()} | {e["false_success"]}) > 1:
            lines.append("- false_success: " + ", ".join(f"{s} {'y' if lab['false_success'] else 'n'}"
                                                          for s, lab in labeled.items()) +
                         f", extractor {'y' if e['false_success'] else 'n'}")
        if any(lab["final_ok"] and lab["final"] != e["final"] for lab in labeled.values()):
            lines.append("- final: " + ", ".join(f"{s} {lab['final_text'] or '(empty)'}" for s, lab in labeled.items())
                         + f"; countdown (lenient) reads {countdown_read(e)}")
        lines += [f"- problem in {s}: {p['column']} \"{p['entry']}\": {p['reason']}" for s, p in problems]
        if not lines:
            continue
        sets = [f"- {s}: {show(lab['candidates'])}" + (f"  | stepwise: {show(lab['stepwise'])}" if lab["stepwise"]
                                                        else "") for s, lab in labeled.items()]
        notes = [f"- notes {s}: {sheets[s][2][tid]}" for s in sheets if tid in sheets[s][2]]
        fence = "`" * max(3, 1 + max(map(len, re.findall("`+", t["completion"])), default=0))
        out.append(f"## {tid}: {t['source']} index {t['index']} sample {t['sample']}; numbers "
                   f"{' '.join(map(str, t['nums']))}, target {t['target']}\n\n" +
                   "\n".join(sets + [f"- extractor: {show(e['set'])}"] + lines + notes) +
                   f"\n\n{fence}text\n{t['completion']}\n{fence}\n")
    return "\n".join(out)


def score(traces, sheets):
    """report.json and disagreements.md of {name: (labels, problems, notes)} sheets."""
    ext = {tid: extractor_labels(t) for tid, t in traces.items()}
    ext2 = {tid: extractor_v2_set(t) for tid, t in traces.items()}
    target_of = {tid: t["target"] for tid, t in traces.items()}
    annotators = [s for s in sheets if s != ADJUDICATED]
    pairs = list(itertools.combinations(annotators, 2))
    report = {"traces": len(traces), "sheets": {}, "extractor": {}, "extractor_v2": {}, "annotators": {}, "kappa": {},
              "stepwise": {}, "final": {}}
    for s, (labels, problems, notes) in sheets.items():
        report["sheets"][s] = {"labeled": len(labels), "problems": problems, "notes": notes}
        sources = sorted({traces[i]["source"] for i in labels})
        report["extractor"][s] = {"all": prf([(set(ext[i]["set"]), set(lab["set"])) for i, lab in labels.items()])} | {
            src: prf([(set(ext[i]["set"]), set(lab["set"])) for i, lab in labels.items() if traces[i]["source"] == src])
            for src in sources}
        v2 = {i: (ext2[i], set(lab["candidates"]) | set(lab["stepwise"])) for i, lab in labels.items()}
        report["extractor_v2"][s] = {"all": prf(list(v2.values()))} | {
            src: prf([v for i, v in v2.items() if traces[i]["source"] == src]) for src in sources}
        report["kappa"][f"{s}~extractor"] = kappas(labels, ext, list(labels))
        report["stepwise"][s] = stepwise_stats(labels, ext, target_of)
        report["final"][s] = final_stats(labels, ext)
    for a, b in pairs:
        x, y = sheets[a][0], sheets[b][0]
        ids = [i for i in x if i in y]
        both = sum(len(x[i]["set"].keys() & y[i]["set"].keys()) for i in ids)
        sizes = sum(len(x[i]["set"]) + len(y[i]["set"]) for i in ids)
        report["annotators"][f"{a}~{b}"] = {"traces": len(ids), "candidate_f1": ratio(2 * both, sizes),
                                            "identical_sets": ratio(sum(x[i]["set"].keys() == y[i]["set"].keys()
                                                                        for i in ids), len(ids))}
        report["kappa"][f"{a}~{b}"] = kappas(x, y, ids)
    return report, disagreements(traces, sheets, ext, pairs)


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def main(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="annotation set (a directory under --out-root)")
    ap.add_argument("--sheets", nargs="+", type=Path, required=True, help="annotated CSV sheets")
    ap.add_argument("--out-root", type=Path, default=data / "analysis" / "annotation")
    args = ap.parse_args(argv)
    set_dir = args.out_root / args.name
    with open(set_dir / "traces.jsonl") as f:
        traces = {t["id"]: t for t in map(json.loads, f)}

    sheets, paths = {}, {}
    for path in args.sheets:
        path = path if path.exists() or path.is_absolute() else set_dir / path
        if not path.exists():
            raise SystemExit(f"no sheet {path}")
        name = base = path.stem.removeprefix("sheet_")
        for i in itertools.count(2):
            if name not in sheets:
                break
            name = f"{base}_{i}"
        sheets[name], paths[name] = read_sheet(path, traces), str(path)
    report, md = score(traces, sheets)
    for s, p in paths.items():
        report["sheets"][s] = {"path": p} | report["sheets"][s]
    (set_dir / "report.json").write_text(json.dumps({"name": args.name} | report, indent=1) + "\n")
    (set_dir / "disagreements.md").write_text(md)

    for s, r in report["extractor"].items():
        a = r["all"]
        print(f"extractor vs {s}: {a['traces']} traces, precision {fmt(a['precision'])}, recall {fmt(a['recall'])}, "
              f"F1 {fmt(a['f1'])} ({a['extractor']} extracted, {a['annotator']} annotated, {a['both']} in both)")
    for s, r in report["extractor_v2"].items():
        a = r["all"]
        print(f"extractor v2 vs {s} (candidates + stepwise): precision {fmt(a['precision'])}, recall "
              f"{fmt(a['recall'])} ({a['extractor']} extracted, {a['annotator']} annotated, {a['both']} in both)")
    for pair, r in report["annotators"].items():
        print(f"{pair}: {r['traces']} traces, candidate-set F1 {fmt(r['candidate_f1'])}, identical sets "
              f"{fmt(r['identical_sets'])}")
    for pair, r in report["kappa"].items():
        print(f"kappa {pair}: " + ", ".join(f"{k} {fmt(v['kappa'])} (agree {fmt(v['agreement'])})" for k, v in r.items()))
    for s in sheets:
        st, fi = report["stepwise"][s], report["final"][s]
        print(f"{s}: stepwise {st['listed']} listed, {st['not_extracted']} not extracted; final agreement lenient "
              f"{fi['lenient']['agree']}/{fi['lenient']['traces']}, strict {fi['strict']['agree']}/{fi['strict']['traces']}; "
              f"{len(report['sheets'][s]['problems'])} problems")
    print(f"-> {set_dir / 'report.json'}, {set_dir / 'disagreements.md'}")


if __name__ == "__main__":
    main()
