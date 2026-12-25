#!/usr/bin/env python
"""Depth against breadth: how many candidates one sample writes, and how many different ones n samples find.

python scripts/search_diversity.py --tags base main-50 main-200 main-400 --base base --pairs main-400:main-200 \\
    --out search_diversity.json
python scripts/search_diversity.py --attempts-dir $GRPO_PASSK_DATA/analysis/attempts_v2 --tags base main-400

Per problem, over its n samples (problems in eval order; within one number count every problem weighs the same, and
"all" gives the counts the shares of --all-weights, default 245 : 255; the correlations over problems
are unweighted):
- from the candidates of scripts/analyze_attempts.py (its .npz in --attempts-dir; --attempts-dir picks the extractor):
  candidates per sample (depth); distinct candidates in the union of the n samples and its expected growth U(k) with
  the number of samples k (k of the n drawn without replacement: sum over candidates of 1 - C(n - n_c, k) / C(n, k),
  n_c the samples that write candidate c); union per candidate written (new / written); modal share and entropy
  (nats) of the first candidate, over the samples that write one; distinct solutions (candidates that hit) and their
  growth;
- extractor-free twins, from the samples themselves: the shared prefix of two samples in words (whitespace tokens;
  exact mean over all pairs), words per sample; lines containing "=" (attempts.normalize, whitespace collapsed):
  distinct per sample and in the union, with growth; final answers (attempts.final_answer_strings: the last <answer>
  block, whitespace removed; the definition direct_shapes.py and dynamics.py share): distinct in the union, with
  growth, and the modal share over the samples that give one;
- pass@k at k = --relate-k (default 128) from counts.json, lenient and strict.
Each measure gets a 95% CI from a problem-level bootstrap stratified by number count with the same indices for every
tag, and paired differences against --base and for every --pairs TAG:REF (e.g. step 400 against step 200 of the same
run). Measures undefined on some problems (no sample writes a candidate) are averaged over the problems where they are
defined; a difference uses the problems where both tags have them. Growth curves are compared at k up to the smallest
n of all tags. Relating breadth to coverage: for every checkpoint with the base's prompt style (a tag that samples the
base's own model and checkpoint again, such as base-s1, is left out), the change in pass@k against the base beside the
change in U(k) and in distinct final answers at k, the correlation of the two changes over problems (with a bootstrap
CI), and the correlation over those checkpoints.
"""
import argparse
import gzip
import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from grpo_passk import passk, search
from grpo_passk.attempts import final_answer_strings, normalize
from grpo_passk.countdown import fixed_split_only

STRATA = {"4_numbers": 4, "3_numbers": 3, "all": None}
SCALARS = ("candidates_per_sample", "union", "new_per_candidate", "first_modal_share", "first_entropy",
           "distinct_solutions", "prefix_words", "words_per_sample", "eq_lines_per_sample", "eq_lines_union",
           "final_answers_distinct", "final_modal_share")
GROWTH = ("union", "solutions", "eq_lines", "final_answers")


@lru_cache(maxsize=4)
def miss_table(n):
    """miss[c, k - 1] = C(n - c, k) / C(n, k)."""
    c, i = np.arange(n + 1)[:, None], np.arange(n)[None, :]
    return np.cumprod(np.clip(n - c - i, 0, None) / (n - i), axis=1)


def growth(item_counts, n, ks):
    """Expected distinct items in k of the n samples, for each k in ks (search.expected_distinct, cached table)."""
    counts = np.asarray(item_counts, dtype=int)
    if not counts.size:
        return np.zeros(len(ks))
    return (1 - miss_table(n)[counts][:, np.asarray(ks) - 1]).sum(axis=0)


def prefix_mean(seqs):
    """Mean length of the longest common prefix over all pairs of sequences (exact, O(total length + n log n)):
    in sorted order the LCP of a pair is the minimum of the adjacent LCPs between them, so the sum over pairs is the
    sum of the minima of all subarrays of the adjacent LCPs."""
    n = len(seqs)
    if n < 2:
        return float("nan")
    s = sorted(seqs)
    adj = []
    for a, b in zip(s, s[1:]):
        k = 0
        for x, y in zip(a, b):
            if x != y:
                break
            k += 1
        adj.append(k)
    total, stack = 0, []  # stack of (value, count of subarrays ending here with that minimum), running sum
    running = 0
    for v in adj:
        count = 1
        while stack and stack[-1][0] >= v:
            pv, pc = stack.pop()
            running -= pv * pc
            count += pc
        stack.append((v, count))
        running += v * count
        total += running
    return total / (n * (n - 1) / 2)


def modal_entropy(items):
    """(modal share, entropy in nats) of a list of hashable items; NaN for an empty list."""
    if not items:
        return float("nan"), float("nan")
    counts = np.array(list(Counter(items).values()), dtype=float)
    p = counts / counts.sum()
    return float(p.max()), float(-(p * np.log(p)).sum())


def presence_counts(per_sample_sets):
    """For each distinct item, the number of samples whose set contains it."""
    c = Counter()
    for s in per_sample_sets:
        c.update(s)
    return np.array(list(c.values()), dtype=int)


def problem_measures(ids, hits, texts, ks):
    """The per-problem measures: ids and hits are per-sample candidate lists (in order), texts the completions."""
    n = len(texts)
    m = np.array([len(x) for x in ids])
    sets = [set(x) for x in ids]
    sols = [{c for c, h in zip(x, hs) if h} for x, hs in zip(ids, hits)]
    union = set().union(*sets) if sets else set()
    firsts = [x[0] for x in ids if len(x)]
    modal, ent = modal_entropy(firsts)
    words = [t.split() for t in texts]
    lines = [{" ".join(line.split()) for line in normalize(t).split("\n") if "=" in line} for t in texts]
    answers = final_answer_strings(texts)  # strict extraction, whitespace removed (attempts.final_answer_strings)
    given = [a for a in answers if a is not None]
    fmodal, _ = modal_entropy(given)
    out = {"candidates_per_sample": float(m.mean()), "union": float(len(union)),
           "new_per_candidate": len(union) / m.sum() if m.sum() else float("nan"),
           "first_modal_share": modal, "first_entropy": ent,
           "distinct_solutions": float(len(set().union(*sols))),
           "prefix_words": prefix_mean(words), "words_per_sample": float(np.mean([len(w) for w in words])),
           "eq_lines_per_sample": float(np.mean([len(x) for x in lines])),
           "eq_lines_union": float(len(set().union(*lines))),
           "final_answers_distinct": float(len(set(given))), "final_modal_share": fmodal}
    curves = {"union": growth(presence_counts(sets), n, ks), "solutions": growth(presence_counts(sols), n, ks),
              "eq_lines": growth(presence_counts(lines), n, ks),
              "final_answers": growth(presence_counts([{a} if a is not None else set() for a in answers]), n, ks)}
    return out, curves


def read_tag(evals, attempts_dir, tag, ks_limit):
    """Per problem (eval order): the measures, the growth curves at k = 1..ks_limit, n, n_nums, c, c_lenient."""
    meta = json.loads((evals / tag / "counts.json").read_text())
    fixed_split_only(meta, tag)
    z = search.load_attempts(attempts_dir / f"{tag}.npz")
    starts = {}
    for i, ix in enumerate(z["index"]):
        starts.setdefault(int(ix), [i, i])[1] = i + 1
    counts = {p["index"]: p for p in meta["problems"]}
    off, cid, chit = z["cand_offsets"], z["cand_ids"], z["cand_hit"]
    ks = np.arange(1, ks_limit + 1)
    rows = {}
    with gzip.open(evals / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            ix = r["index"]
            lo, hi = starts.get(ix, (0, 0))
            if hi - lo != len(r["completions"]):
                raise SystemExit(f"{tag}: problem {ix} has {len(r['completions'])} samples but {hi - lo} rows in the "
                                 f".npz: run analyze_attempts.py on this tag again")
            ids = [cid[off[i]: off[i + 1]].tolist() for i in range(lo, hi)]
            hits = [chit[off[i]: off[i + 1]].tolist() for i in range(lo, hi)]
            n = len(r["completions"])
            meas, curves = problem_measures(ids, hits, r["completions"], ks[ks <= n])
            c = counts[ix]
            rows[ix] = {"n": n, "n_nums": int(z["n_nums"][lo]), "measures": meas,
                        "curves": {k: np.pad(v, (0, ks_limit - len(v)), constant_values=np.nan)
                                   for k, v in curves.items()},
                        "c": int(c["c"]), "c_lenient": int(c.get("c_lenient", c["c"]))}
    return meta, rows


def column_means(values, defined, idx, w=None):
    """(point, resamples) of the (w-weighted) mean of values over the problems where defined."""
    cols = np.stack([np.where(defined, values, 0.0), defined.astype(float)], axis=-1)
    point = cols.sum(axis=0) if w is None else passk.wmean(cols, w)
    boot = passk.resample_means(cols, idx, w)  # a ratio of means is the ratio of sums
    with np.errstate(divide="ignore", invalid="ignore"):
        return point[..., 0] / point[..., 1], boot[..., 0] / boot[..., 1]


def ci(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if x.size else None


def num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or x[ok].std() == 0 or y[ok].std() == 0:
        return None
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def build(args):
    tags = list(dict.fromkeys([args.base, *args.tags, *[t for p in args.pairs for t in p.split(":")]]))
    pairs = [tuple(p.split(":")) for p in args.pairs]
    if any(len(p) != 2 for p in pairs):
        raise SystemExit("--pairs takes TAG:REF")
    loaded = {t: read_tag(args.evals, args.attempts_dir, t, args.max_k) for t in tags}
    common = sorted(set.intersection(*[set(rows) for _, rows in loaded.values()]))
    if any(len(rows) != len(common) for _, rows in loaded.values()) and not args.intersect:
        raise SystemExit("the tags cover different problems: pass --intersect to keep the common ones")
    n_nums = np.array([loaded[args.base][1][ix]["n_nums"] for ix in common])
    n_min = min(args.max_k, *(min(rows[ix]["n"] for ix in common) for _, rows in loaded.values()))
    ks = passk.default_ks(n_min)
    rk = min(args.relate_k, n_min)
    idx = passk.bootstrap_indices(len(common), args.bootstrap, args.seed, groups=n_nums)
    style = {t: (m.get("prompt") or {}).get("style", "reason") for t, (m, _) in loaded.items()}
    model = {t: (m.get("model"), m.get("checkpoint_step")) for t, (m, _) in loaded.items()}

    arrays = {}
    for t, (_, rows) in loaded.items():
        a = {k: np.array([rows[ix]["measures"][k] for ix in common], dtype=float) for k in SCALARS}
        for g in GROWTH:
            a[f"{g}_k"] = np.array([rows[ix]["curves"][g][np.asarray(ks) - 1] for ix in common])
        n = np.array([rows[ix]["n"] for ix in common])
        for score, key in (("lenient", "c_lenient"), ("strict", "c")):
            c = np.array([rows[ix][key] for ix in common])
            a[f"pass_at_{rk}_{score}"] = np.array([passk.pass_at_k(int(ci_), int(ni), rk) for ci_, ni in zip(c, n)])
        a["n"] = n
        arrays[t] = a

    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    report = {"attempts_dir": str(args.attempts_dir), "base": args.base, "tags": tags, "pairs": [list(p) for p in pairs],
              "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "bootstrap": args.bootstrap, "seed": args.seed, "ks": ks, "relate_k": rk, "prompt_style": style,
              "problems": len(common), "strata": {}}
    for name, k in STRATA.items():
        mask = np.ones(len(common), bool) if k is None else n_nums == k
        if not mask.any():
            continue
        sub = passk.subset(idx, mask)
        w = passk.mask_weights(n_nums, mask, args.all_weights)
        st = {"problems": int(mask.sum()), "tags": {}, "vs_base": {}, "vs_ref": {}, "relate": {}}
        boots = {}
        for t, a in arrays.items():
            r, boots[t] = {}, {}
            for key in SCALARS + (f"pass_at_{rk}_lenient", f"pass_at_{rk}_strict"):
                v = a[key][mask]
                p, b = column_means(v, np.isfinite(v), sub, w)
                r[key] = {"value": num(p), "ci95": ci(b)}
                boots[t][key] = b
            for g in GROWTH:
                v = a[f"{g}_k"][mask]
                p, b = column_means(v, np.isfinite(v), sub, w)
                r[f"{g}_growth"] = {"k": ks, "value": [num(x) for x in p],
                                    "ci95": [ci(b[:, j]) for j in range(len(ks))]}
            st["tags"][t] = r

        def diff(t, ref):
            out = {}
            for key in SCALARS + (f"pass_at_{rk}_lenient", f"pass_at_{rk}_strict"):
                v1, v0 = arrays[t][key][mask], arrays[ref][key][mask]
                both = np.isfinite(v1) & np.isfinite(v0)
                p, b = column_means(np.where(both, v1 - v0, 0.0), both, sub, w)
                out[key] = {"diff": num(p), "ci95": ci(b), "problems": int(both.sum())}
            for g in GROWTH:
                v1, v0 = arrays[t][f"{g}_k"][mask], arrays[ref][f"{g}_k"][mask]
                p, b = column_means(v1 - v0, np.isfinite(v1 - v0), sub, w)
                out[f"{g}_growth"] = {"k": ks, "diff": [num(x) for x in p],
                                      "ci95": [ci(b[:, j]) for j in range(len(ks))]}
            return out

        for t in tags:
            if t != args.base:
                st["vs_base"][t] = diff(t, args.base)
        for t, ref in pairs:
            st["vs_ref"][f"{t}:{ref}"] = diff(t, ref)
        # relating breadth to coverage, over problems and over tags of the base's prompt style
        j = ks.index(rk) if rk in ks else len(ks) - 1
        rel = {}
        for t in tags:
            if t == args.base or style[t] != style[args.base] or model[t] == model[args.base]:
                continue
            dU = arrays[t]["union_k"][mask][:, j] - arrays[args.base]["union_k"][mask][:, j]
            dF = arrays[t]["final_answers_k"][mask][:, j] - arrays[args.base]["final_answers_k"][mask][:, j]
            row = {"delta_union_at_k": st["vs_base"][t]["union_growth"]["diff"][j],
                   "delta_final_answers_at_k": st["vs_base"][t]["final_answers_growth"]["diff"][j]}
            for score in ("lenient", "strict"):
                dP = arrays[t][f"pass_at_{rk}_{score}"][mask] - arrays[args.base][f"pass_at_{rk}_{score}"][mask]
                rs = [pearson(dU[i], dP[i]) for i in sub[: min(len(sub), args.corr_bootstrap)]]
                row[score] = {"delta_pass_at_k": st["vs_base"][t][f"pass_at_{rk}_{score}"]["diff"],
                              "corr_over_problems_union": pearson(dU, dP),
                              "corr_over_problems_union_ci95": ci([x for x in rs if x is not None]),
                              "corr_over_problems_final_answers": pearson(dF, dP)}
            rel[t] = row
        over = {}
        for score in ("lenient", "strict"):
            xs = [rel[t]["delta_union_at_k"] for t in rel]
            ys = [rel[t][score]["delta_pass_at_k"] for t in rel]
            over[score] = {"corr_over_tags_union": pearson(xs, ys),
                           "corr_over_tags_final_answers": pearson([rel[t]["delta_final_answers_at_k"] for t in rel], ys)}
        st["relate"] = {"k": rk, "tags": rel, "over_tags": over}
        report["strata"][name] = st
    return report


def fmt(x, spec):
    return format(x, spec) if x is not None else format("-", spec.split(".")[0].replace("+", ""))


def fci(c, spec=".2f"):
    return f"[{format(c[0], spec)}, {format(c[1], spec)}]" if c else "-"


def show(report):
    rk = report["relate_k"]
    cols = [("candidates_per_sample", "m", ".2f"), ("union", "union", ".1f"), ("new_per_candidate", "new/m", ".3f"),
            ("first_modal_share", "1stMod", ".3f"), ("first_entropy", "1stEnt", ".2f"),
            ("distinct_solutions", "sols", ".2f"), ("prefix_words", "prefix", ".1f"),
            ("eq_lines_union", "=lines", ".1f"), ("final_answers_distinct", "answers", ".1f"),
            ("final_modal_share", "ansMod", ".3f"), (f"pass_at_{rk}_lenient", f"p@{rk}L", ".3f")]
    print(f"problem means over n samples ('all': {report.get('all_weights', 'problems')}); "
          f"{report['bootstrap']} paired problem-bootstrap resamples; "
          f"growth at k = {report['ks']}")
    for name, st in report["strata"].items():
        print(f"\n=== {name}: {st['problems']} problems")
        print("  " + f"{'tag':16}" + "".join(f"{h:>9}" for _, h, _ in cols))
        for t, r in st["tags"].items():
            print("  " + f"{t[:16]:16}" + "".join(f"{fmt(r[k]['value'], '>9' + s)}" for k, _, s in cols))
        for label, block in (("vs base", st["vs_base"]), ("vs ref", st["vs_ref"])):
            for t, d in block.items():
                print(f"  {label} {t}: " + "  ".join(f"{h} {fmt(d[k]['diff'], '+' + s)} {fci(d[k]['ci95'], '+' + s)}"
                                                    for k, h, s in cols if k in ("union", "first_entropy",
                                                                                 "candidates_per_sample",
                                                                                 "prefix_words",
                                                                                 "final_answers_distinct")))
        print(f"  union growth U(k) at k = {report['ks']}")
        for t, r in st["tags"].items():
            print(f"  {t[:16]:16}" + " ".join(fmt(x, '.1f') for x in r["union_growth"]["value"]))
        rel = st["relate"]
        print(f"  relate at k = {rel['k']}: tag, Delta U(k), Delta answers(k), Delta pass@k lenient (corr over problems)")
        for t, r in rel["tags"].items():
            print(f"  {t[:16]:16}{fmt(r['delta_union_at_k'], '+8.1f')}{fmt(r['delta_final_answers_at_k'], '+8.1f')}"
                  f"{fmt(r['lenient']['delta_pass_at_k'], '+8.3f')} ({fmt(r['lenient']['corr_over_problems_union'], '+.2f')}"
                  f" {fci(r['lenient']['corr_over_problems_union_ci95'], '+.2f')})")
        o = rel["over_tags"]["lenient"]
        print(f"  over tags (lenient): corr(Delta U, Delta pass@k) {fmt(o['corr_over_tags_union'], '+.2f')}, "
              f"corr(Delta answers, Delta pass@k) {fmt(o['corr_over_tags_final_answers'], '+.2f')}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True, help="eval tags (samples in --evals, .npz in --attempts-dir)")
    ap.add_argument("--base", required=True, help="the reference tag for every difference")
    ap.add_argument("--pairs", nargs="*", default=[], help="TAG:REF pairs compared as well (e.g. main-400:main-200)")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--attempts-dir", type=Path, default=data / "analysis" / "attempts",
                    help="analyze_attempts.py output (analysis/attempts_v2 for extractor v2)")
    ap.add_argument("--relate-k", type=int, default=128, help="k at which pass@k and the union are related")
    ap.add_argument("--max-k", type=int, default=256, help="longest growth curve kept per problem")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--corr-bootstrap", type=int, default=500, help="resamples for the correlation CIs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--intersect", action="store_true", help="restrict every tag to the problems they all have")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
