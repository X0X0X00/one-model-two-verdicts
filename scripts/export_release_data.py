#!/usr/bin/env python
"""Export the per-problem eval data to release/ for the team (11/24, user: teammates get no HF access; put the data
they need on GitHub instead).

python scripts/export_release_data.py [--evals-root evals --evals-root evals_fresh]

Writes release/counts/<tag>.csv (one row per problem), release/tags.csv (what each tag is), release/nulls/*.csv (the
exact target-blind chance rates per problem) and release/qualitative/trace_pairs.md. Server paths are dropped: a
model is named by its run and checkpoint step only. Deterministic; a rerun rewrites the same files.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = Path(os.environ.get("GRPO_PASSK_DATA", Path(__file__).resolve().parents[1] / "data"))
OUT = ROOT / "release"
OUTCOMES = ["correct", "wrong_value", "div_by_zero", "wrong_numbers", "malformed", "no_answer"]
SPLITS = {}  # sha256 -> name


def split_name(sha):
    if not SPLITS:
        for name, f in (("fixed", "countdown_eval.jsonl"), ("target_swap", "countdown_eval_swap.jsonl"),
                        ("fresh", "countdown_fresh.jsonl")):
            p = ROOT / "splits" / f
            if p.exists():
                SPLITS[hashlib.sha256(p.read_bytes()).hexdigest()] = name
    return SPLITS.get(sha, "other")


def model_name(path):
    m = re.search(r"runs/([^/]+)/checkpoint-(\d+)", path or "")
    if m:
        return m.group(1), int(m.group(2))
    return Path(path or "").name, 0   # a base model: its directory name, e.g. Qwen3-0.6B


def export_counts(roots):
    (OUT / "counts").mkdir(parents=True, exist_ok=True)
    rows = []
    for root in roots:
        for f in sorted((D / root).glob("*/counts.json")):
            c = json.load(open(f))
            tag = f.parent.name if root == "evals" else f"fresh/{f.parent.name}"
            run, step = model_name(c.get("model"))
            s = c.get("sampling") or {}
            pooled = c.get("pooled_from") or {}
            seeds = s.get("seed")
            rows.append({"tag": tag, "split": split_name((c.get("eval_split") or {}).get("sha256", "")),
                         "model_run": run, "step": step, "prompt_style": (c.get("prompt") or {}).get("style"),
                         "n": c.get("n"), "temperature": s.get("temperature"), "top_p": s.get("top_p"),
                         "max_tokens": s.get("max_tokens"),
                         "eval_seeds": " ".join(map(str, seeds)) if isinstance(seeds, list) else seeds,
                         "pooled_from": " ".join(pooled.get("tags", [])), "problems": len(c["problems"])})
            dest = OUT / "counts" / f"{tag}.csv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["index", "n_nums", "n", "c_strict", "c_lenient"] + OUTCOMES + ["truncated", "mean_tokens"])
                for p in sorted(c["problems"], key=lambda r: r["index"]):
                    o = p.get("outcomes", {})
                    w.writerow([p["index"], p["n_nums"], c["n"], p["c"], p["c_lenient"]] + [o.get(k, 0) for k in OUTCOMES]
                               + [p.get("truncated", 0), round(p.get("mean_tokens", 0), 1)])
    with open(OUT / "tags.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def export_nulls():
    (OUT / "nulls").mkdir(parents=True, exist_ok=True)
    for name, sub in (("fixed", ""), ("fresh", "fresh/")):
        fl, tp = D / "analysis" / sub / "guessing_floor.json", D / "analysis" / sub / "template_prior.json"
        if not (fl.exists() and tp.exists()):
            continue
        floor = {p["index"]: p for p in json.load(open(fl))["problems"]}
        prior = {p["index"]: p for p in json.load(open(tp))["problems"]}
        with open(OUT / "nulls" / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "n_nums", "uniform_hits", "uniform_total", "uniform_rate", "template_rate", "greedy_k"])
            for i in sorted(floor):
                f, t = floor[i], prior[i]
                w.writerow([i, f["n_nums"], f["hits"], f["total"], f["hits"] / f["total"], t["rate"], t.get("greedy_k")])


def export_trace_pairs(k_problems=24, per_model=2, seed=4705):
    """Base and GRPO step-400 (seed 0) completions on the same 4- and 3-number problems, model named; problems of the
    annotation set are left out."""
    ann = set()
    t = ROOT / "docs" / "annotation" / "a11_main120" / "traces.md"
    if t.exists():
        for m in re.finditer(r"numbers?\W+([\d ,]+?)\W+target\W+(\d+)", t.read_text(), re.I):
            ann.add((tuple(sorted(int(x) for x in re.findall(r"\d+", m.group(1)))), int(m.group(2))))
    samples = {}
    for tag in ("base", "main-400"):
        with gzip.open(D / "evals" / tag / "samples.jsonl.gz", "rt") as fh:
            samples[tag] = {r["index"]: r for r in map(json.loads, fh)}
    cb = {p["index"]: p for p in json.load(open(D / "evals" / "base" / "counts.json"))["problems"]}
    cm = {p["index"]: p for p in json.load(open(D / "evals" / "main-400" / "counts.json"))["problems"]}
    probs = [json.loads(l) for l in open(ROOT / "splits" / "countdown_eval.jsonl")]
    rng = random.Random(seed)
    groups = {"base never, GRPO often": [], "both often": [], "base sometimes, GRPO never": []}
    for p in probs:
        key = (tuple(sorted(p["nums"])), p["target"])
        if key in ann:
            continue
        b, m = cb[p["index"]]["c"], cm[p["index"]]["c"]
        if b == 0 and m >= 64:
            groups["base never, GRPO often"].append(p)
        elif b >= 64 and m >= 64:
            groups["both often"].append(p)
        elif b >= 3 and m == 0:
            groups["base sometimes, GRPO never"].append(p)
    (OUT / "qualitative").mkdir(parents=True, exist_ok=True)
    L = ["# Trace pairs for the qualitative analysis (base vs GRPO step 400, seed 0; reasoning prompt, T 0.6)", "",
         "**Open this file only after your annotation sheet for a11_main120 is submitted**: it names the model of each "
         "trace, and the annotation must stay blind. None of these problems is in the annotation set.", "",
         "Counts are correct samples out of 256 (strict). Two completions per model, drawn at random.", ""]
    per = {"base never, GRPO often": 10, "both often": 6, "base sometimes, GRPO never": 8}
    for g, ps in groups.items():
        rng.shuffle(ps)
        L += [f"## {g} ({len(ps)} problems in the split; {min(per[g], len(ps))} shown)", ""]
        for p in ps[:per[g]]:
            i = p["index"]
            L += [f"### problem {i}: numbers {' '.join(map(str, p['nums']))}, target {p['target']} "
                  f"(base {cb[i]['c']}/256, GRPO {cm[i]['c']}/256)", ""]
            for tag, lab in (("base", "base"), ("main-400", "GRPO step 400")):
                comps = samples[tag][i]["completions"]
                for j in sorted(rng.sample(range(len(comps)), per_model)):
                    text = comps[j] if isinstance(comps[j], str) else comps[j].get("text", "")
                    L += [f"**{lab}, sample {j}**", "", "```", text.strip(), "```", ""]
    (OUT / "qualitative" / "trace_pairs.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals-root", action="append", default=None)
    a = ap.parse_args()
    rows = export_counts(a.evals_root or ["evals", "evals_fresh"])
    export_nulls()
    export_trace_pairs()
    print(f"{len(rows)} tags")


if __name__ == "__main__":
    main()
