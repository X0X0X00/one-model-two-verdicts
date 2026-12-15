#!/usr/bin/env python
"""Confidence intervals and a scale for the base-model NLL of trained models' correct answers (base_logprob.py files).

python scripts/nll_report.py                                      # every analysis/base_logprob/*_vs_*.json
python scripts/nll_report.py --files A_vs_base.json B_vs_base.json --scale base-t1_vs_base.json --out r.json

base_logprob.py scores the correct completions of a tag and of a reference tag (--ref-tag) under the base model and
compares the two on the problems both solved: per problem the token-weighted mean NLL, then the mean over problems.
For each such file (per number count, 4_numbers first, and for all problems: "all" is the share-weighted sum of the
number counts' results, --all-weights, default 245 : 255, decision rule 1, each resample alike) this script gives:
- the paired difference tag - ref (equal to the file's paired nll_diff) with a 95% CI from a problem bootstrap
  stratified by number count, and the token-pooled difference (all scored tokens of those problems) with its CI;
- drift on a reference scale: the difference divided by the gap between a hotter and a cooler sample of the same
  reference model, e.g. base-t1 against base (--scale files; a scale applies to the pairs whose ref is its ref).
  1.0 means "as far from the base's own correct answers as the base's T 1.0 answers are". The ratio's CI uses the
  same resampled problems for both files;
- a length-matched difference: correct completions are binned by token count (quantile edges of both tags' lengths
  on the common problems, --length-bins), the per-completion NLL difference is taken within each bin and averaged
  with the bins' pooled shares. The token counts come from the samples (lengths minus the unscored stop token) and
  must add up to the file's tokens per problem; problems where they do not are left out and counted. The unmatched
  per-completion difference on the same completions is shown beside it;
- drift against the training step: pairs whose tag is <run>-<step> with the same ref, in step order, each with the
  paired change from the run's previous step; and the candidates per completion (analyze_attempts.py's
  attempts_per_completion in --attempts-dir/<tag>.json) when that file exists.
A prefix-matched version (e.g. the NLL of the first 200 tokens of every completion) cannot be computed from these
files: base_logprob.py stores one mean NLL per completion. It would have to store, per completion, the token count
and the per-token log-probabilities (or the summed log-probability of a fixed prefix, e.g. the first 200 tokens).
"""
import argparse
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np

from grpo_passk import passk
from grpo_passk.countdown import CORRECT, fixed_split_only, load_eval, verify

STRATA = {"4_numbers": 4, "3_numbers": 3, "all": None}
STEP = re.compile(r"^(?P<run>.+)-(?P<step>\d+)$")


def load_pair(path):
    """A base_logprob.py file with a ref tag, or None for a file of one tag."""
    report = json.loads(Path(path).read_text())
    if not report.get("ref_tag"):
        return None
    report["path"] = str(path)
    for tag in (report["tag"], report["ref_tag"]):
        report["results"][tag]["rows"] = {r["index"]: r for r in report["results"][tag]["problems"]}
    return report


def combine(fn, m, n_nums, keep, shares):
    """fn(mask) (a number or an array) on the problems in mask; when mask holds several number counts among the
    problems in keep and shares is given, the share-weighted sum of fn on each of them (decision rule 1), the shares
    renormalized over the counts present."""
    groups = np.unique(n_nums[m & keep]).tolist()
    if shares is None or len(groups) < 2:
        return fn(m)
    total = sum(shares[g] for g in groups)
    return sum(shares[g] / total * fn(m & (n_nums == g)) for g in groups)


def weights(idx, size):
    """[resamples, problems]: how often each problem was drawn in each resample."""
    reps = idx.shape[0]
    return np.bincount((idx + size * np.arange(reps)[:, None]).ravel(), minlength=reps * size).reshape(reps, size)


def ci(value, boot):
    boot = boot[np.isfinite(boot)]
    lo, hi = np.quantile(boot, [0.025, 0.975]) if boot.size else (np.nan, np.nan)
    return {"value": None if value is None or not np.isfinite(value) else float(value),
            "ci95": [float(lo), float(hi)]}


class Pair:
    """Per-problem arrays of one file over the universe of eval problems (NaN where not both solved)."""

    def __init__(self, report, position, size):
        tag, ref = report["tag"], report["ref_tag"]
        a, b = report["results"][tag]["rows"], report["results"][ref]["rows"]
        both = sorted(set(a) & set(b))
        self.report, self.tag, self.ref = report, tag, ref
        self.mask = np.zeros(size, bool)
        self.d = np.zeros(size)
        self.tok = {tag: np.zeros(size), ref: np.zeros(size)}
        self.sum = {tag: np.zeros(size), ref: np.zeros(size)}
        for i in both:
            j = position[i]
            self.mask[j] = True
            self.d[j] = a[i]["nll"] - b[i]["nll"]
            for t, rows in ((tag, a), (ref, b)):
                self.tok[t][j] = rows[i]["tokens"]
                self.sum[t][j] = rows[i]["nll"] * rows[i]["tokens"]

    def mean(self, w, m):
        """Paired mean difference over the common problems in m, per resample weights w ([reps, problems])."""
        k = self.mask & m
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w[:, k] @ self.d[k]) / w[:, k].sum(axis=1)

    def pooled(self, w, m):
        """Token-weighted NLL of the tag minus that of the ref, over the common problems in m."""
        k = self.mask & m
        t, r = self.tag, self.ref
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w[:, k] @ self.sum[t][k]) / (w[:, k] @ self.tok[t][k]) \
                - (w[:, k] @ self.sum[r][k]) / (w[:, k] @ self.tok[r][k])


def token_counter(path):
    """texts -> token counts, tokenized as base_logprob.py tokenizes a completion (no special tokens)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    return lambda texts: [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def completion_lengths(evals, tag, verifier, cap, rows, cache, count):
    """{index: [token counts]} of the completions base_logprob.py scored for tag (its first cap correct ones,
    re-tokenized with count, as base_logprob.py does); None without the samples. Problems whose counts do not add up to
    the file's tokens are left out (none should be)."""
    key = (tag, verifier, cap)
    if key not in cache:
        path = Path(evals) / tag / "samples.jsonl.gz"
        if not path.exists():
            cache[key] = None
            return None
        fixed_split_only(json.loads((Path(evals) / tag / "counts.json").read_text()), tag)
        problems = {p["index"]: p for p in load_eval()}
        out = {}
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                p = problems[r["index"]]
                sel = [text for text in r["completions"]
                       if verify(text, p["nums"], p["target"], lenient=verifier == "lenient") == CORRECT][:cap]
                if sel:
                    out[r["index"]] = count(sel)
        cache[key] = out
    lengths = cache[key]
    if lengths is None:
        return None
    return {i: lengths[i] for i, row in rows.items()
            if i in lengths and len(lengths[i]) == row["completions"] and sum(lengths[i]) == row["tokens"]}


def length_matched(pair, evals, position, idx_w, masks, bins, cache, count, n_nums=None, shares=None):
    """Per-completion NLL difference within token-count bins, averaged with the pooled bin shares."""
    report = pair.report
    tags = (pair.tag, pair.ref)
    lengths = {t: completion_lengths(evals, t, report["verifier"], report["max_per_problem"],
                                     report["results"][t]["rows"], cache, count) for t in tags}
    if any(v is None for v in lengths.values()):
        return {"skipped": "no samples.jsonl.gz for " + ", ".join(t for t in tags if lengths[t] is None)}
    common = [i for i in sorted(position) if pair.mask[position[i]] and all(i in lengths[t] for t in tags)]
    dropped = int(pair.mask.sum()) - len(common)
    if not common:
        return {"skipped": "no common problem whose token counts match the file"}
    every = np.concatenate([lengths[t][i] for t in tags for i in common])
    # bins - 1 cuts at the inner quantiles; a completion of exactly a cut's length goes to the bin above it
    cuts = np.unique(np.ceil(np.quantile(every, np.linspace(0, 1, bins + 1)[1:-1]))).astype(int)
    nb = len(cuts) + 1
    low, high = [int(every.min())] + cuts.tolist(), (cuts - 1).tolist() + [int(every.max())]
    size = len(position)
    sums = {t: np.zeros((size, nb)) for t in tags}
    counts = {t: np.zeros((size, nb)) for t in tags}
    for t in tags:
        rows = report["results"][t]["rows"]
        for i in common:
            b = np.searchsorted(cuts, lengths[t][i], side="right")
            np.add.at(sums[t][position[i]], b, rows[i]["completion_nll"])
            np.add.at(counts[t][position[i]], b, 1)
    out = {"cuts": cuts.tolist(), "problems": len(common), "problems_left_out": dropped, "strata": {}}
    w = np.vstack([np.ones(size), idx_w])  # row 0: the point estimate
    in_common = np.zeros(size, bool)
    in_common[[position[i] for i in common]] = True
    def both(mm):
        k = in_common & mm
        st, sr = (w[:, k] @ sums[t][k] for t in tags)
        nt, nr = (w[:, k] @ counts[t][k] for t in tags)
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = st / nt - sr / nr
            share = np.where((nt > 0) & (nr > 0), nt + nr, 0)
            matched = np.nansum(np.where(share > 0, diff, 0) * share, axis=1) / share.sum(axis=1)
            unmatched = st.sum(axis=1) / nt.sum(axis=1) - sr.sum(axis=1) / nr.sum(axis=1)
        return np.stack([matched, unmatched]), nt, nr, diff, share

    for name, m in masks.items():
        k = in_common & m
        if not k.any():
            continue
        _, nt, nr, diff, share = both(m)
        if n_nums is None:
            matched, unmatched = both(m)[0]
        else:
            matched, unmatched = combine(lambda mm: both(mm)[0], m, n_nums, in_common, shares)
        out["strata"][name] = {
            "completions": {t: int(counts[t][k].sum()) for t in tags},
            "mean_tokens": {t: float(sum(sum(lengths[t][i]) for i in common if k[position[i]]) / counts[t][k].sum())
                            for t in tags},
            "unmatched": ci(unmatched[0], unmatched[1:]),
            "matched": ci(matched[0], matched[1:]),
            "bins": [{"tokens": [low[b], high[b]], pair.tag: int(nt[0, b]), pair.ref: int(nr[0, b]),
                      "diff": None if not share[0, b] else float(diff[0, b])} for b in range(nb)]}
    return out


def attempts(attempts_dir, tag):
    path = Path(attempts_dir) / f"{tag}.json" if attempts_dir else None
    if path is None or not path.exists():
        return None
    return {name: s.get("attempts_per_completion") for name, s in json.loads(path.read_text())["strata"].items()}


def build(args):
    files = args.files or sorted(p for p in args.dir.glob("*_vs_*.json"))
    pairs = [p for p in map(load_pair, files) if p is not None]
    scales = [s for s in (load_pair(p) for p in args.scale if Path(p).exists()) if s is not None]
    missing = [str(p) for p in args.scale if not Path(p).exists()]
    scale_paths = {str(Path(p).resolve()) for p in args.scale}
    pairs = [p for p in pairs if str(Path(p["path"]).resolve()) not in scale_paths]
    problems = load_eval()
    position = {p["index"]: j for j, p in enumerate(problems)}
    n_nums = np.array([len(p["nums"]) for p in problems])
    for rep in pairs + scales:
        for tag in (rep["tag"], rep["ref_tag"]):
            if unknown := set(rep["results"][tag]["rows"]) - set(position):
                raise SystemExit(f"{rep['path']}: {len(unknown)} problems of {tag} are not in the eval split")
    masks = {name: (n_nums == k if k else np.ones(len(problems), bool)) for name, k in STRATA.items()}
    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    idx = passk.bootstrap_indices(len(problems), args.bootstrap, args.seed, groups=n_nums)
    w = weights(idx, len(problems))
    both = np.vstack([np.ones(len(problems)), w])  # row 0: the point estimate, then the resamples
    scale_pairs = {(s["ref_tag"], s["verifier"]): Pair(s, position, len(problems)) for s in scales}

    def stat(fn, m, keep):
        """[point, resamples...] of fn(w, mask) over the problems in m; "all" combined from the number counts."""
        return combine(lambda mm: fn(both, mm), m, n_nums, keep, args.all_weights)

    report = {"bootstrap": args.bootstrap, "seed": args.seed, "length_bins": args.length_bins,
              "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "scales": [s["path"] for s in scales], "scales_missing": missing, "pairs": {}, "steps": {}}
    cache, count = {}, None
    objects = {}
    for rep in pairs + scales:
        pair = Pair(rep, position, len(problems))
        name = Path(rep["path"]).stem
        objects[name] = pair
        r = {"tag": rep["tag"], "ref": rep["ref_tag"], "file": rep["path"], "verifier": rep["verifier"],
             "sampling": {t: rep["results"][t]["sampling"] for t in (rep["tag"], rep["ref_tag"])},
             "strata": {}}
        scale = scale_pairs.get((rep["ref_tag"], rep["verifier"])) if rep["path"] not in report["scales"] else None
        for s, m in masks.items():
            if not (pair.mask & m).any():
                continue
            d = stat(pair.mean, m, pair.mask)
            pool = stat(pair.pooled, m, pair.mask)
            d0, db, p0, pb = d[0], d[1:], pool[0], pool[1:]
            row = {"problems": int((pair.mask & m).sum()), "nll_diff": ci(d0, db), "nll_diff_pooled": ci(p0, pb),
                   "nll": {t: float(combine(lambda mm: np.mean([rep["results"][t]["rows"][i]["nll"] for i in position
                                                                 if pair.mask[position[i]] and mm[position[i]]]),
                                            m, n_nums, pair.mask, args.all_weights))
                           for t in (rep["tag"], rep["ref_tag"])}}
            if scale is not None and (scale.mask & m).any():
                g = stat(scale.mean, m, scale.mask)
                g0, gb = g[0], g[1:]
                with np.errstate(invalid="ignore", divide="ignore"):
                    row["scale"] = {"file": scale.report["path"], "gap": ci(g0, gb), "ratio": ci(d0 / g0, db / gb)}
            r["strata"][s] = row
        if not args.no_length:
            count = count or token_counter(args.tokenizer)
            r["length_matched"] = length_matched(pair, args.evals, position, w, masks, args.length_bins, cache, count,
                                                 n_nums, args.all_weights)
        r["candidates_per_completion"] = {t: attempts(args.attempts_dir, t) for t in (rep["tag"], rep["ref_tag"])}
        report["pairs"][name] = r
    runs = {}
    for name, pair in objects.items():
        if (m := STEP.match(pair.tag)) and pair.report["path"] not in report["scales"]:
            runs.setdefault((m["run"], pair.ref, pair.report["verifier"]), []).append((int(m["step"]), name))
    for (run, ref, verifier), steps in sorted(runs.items()):
        steps.sort()
        rows = []
        for k, (step, name) in enumerate(steps):
            pair = objects[name]
            row = {"step": step, "pair": name, "strata": {}}
            for s, m in masks.items():
                if not (pair.mask & m).any():
                    continue
                cur = {"nll_diff": report["pairs"][name]["strata"][s]["nll_diff"]}
                if k:
                    prev = objects[steps[k - 1][1]]
                    if (prev.mask & m).any():
                        change = stat(pair.mean, m, pair.mask) - stat(prev.mean, m, prev.mask)
                        cur["change_from_previous"] = ci(change[0], change[1:])
                row["strata"][s] = cur
            row["candidates_per_completion"] = report["pairs"][name]["candidates_per_completion"][pair.tag]
            rows.append(row)
        report["steps"][f"{run} vs {ref}" + ("" if verifier == "strict" else f" ({verifier})")] = rows
    return report


def _ci(x, fmt="{:+.4f}"):
    if x["value"] is None:
        return "-"
    return f"{fmt.format(x['value'])} [{fmt.format(x['ci95'][0])}, {fmt.format(x['ci95'][1])}]"


def show(report):
    if report["scales_missing"]:
        print("scale files not found (no drift ratio for them): " + ", ".join(report["scales_missing"]))
    print("base-model NLL per token of correct completions, tag - ref on the problems both solved [95% CI]; "
          f"pooled = token-weighted; ratio = difference / scale gap; 'all' weighs {report.get('all_weights')}")
    for name, r in report["pairs"].items():
        print(f"\n{name}")
        for s, row in r["strata"].items():
            text = (f"  {s:10} {row['problems']:>4} problems  diff {_ci(row['nll_diff'])}"
                    f"  pooled {_ci(row['nll_diff_pooled'])}")
            if "scale" in row:
                text += f"  ratio {_ci(row['scale']['ratio'], '{:.2f}')} (gap {row['scale']['gap']['value']:+.4f})"
            print(text)
        lm = r.get("length_matched")
        if lm and "skipped" in lm:
            print(f"  length-matched: skipped ({lm['skipped']})")
        elif lm:
            print(f"  length-matched over {len(lm['cuts']) + 1} token bins, {lm['problems']} problems "
                  f"({lm['problems_left_out']} left out: token counts do not match)")
            for s, row in lm["strata"].items():
                tok = "/".join(f"{v:.0f}" for v in row["mean_tokens"].values())
                print(f"  {s:10} per completion: unmatched {_ci(row['unmatched'])}  matched {_ci(row['matched'])}"
                      f"  mean tokens {tok}")
        cand = r["candidates_per_completion"]
        if any(cand.values()):
            print("  candidates per completion (4_numbers): " + ", ".join(
                f"{t} {v['4_numbers']:.2f}" for t, v in cand.items() if v and v.get("4_numbers") is not None))
    for run, rows in report["steps"].items():
        print(f"\ndrift against training step, {run} (4_numbers)")
        for row in rows:
            s = row["strata"].get("4_numbers")
            if not s:
                continue
            ch = f"  change {_ci(s['change_from_previous'])}" if "change_from_previous" in s else ""
            cand = row["candidates_per_completion"]
            cand = f"  candidates {cand['4_numbers']:.2f}" if cand and cand.get("4_numbers") is not None else ""
            print(f"  step {row['step']:>5}  diff {_ci(s['nll_diff'])}{ch}{cand}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=data / "analysis" / "base_logprob",
                    help="directory of base_logprob.py files (used when --files is not given)")
    ap.add_argument("--files", nargs="*", type=Path, help="base_logprob.py files with a ref tag")
    ap.add_argument("--scale", nargs="*", type=Path,
                    default=[data / "analysis" / "base_logprob" / "base-t1_vs_base.json"],
                    help="files whose tag is a hotter sample of their ref (default base-t1_vs_base.json): "
                         "the drift of every pair with the same ref is also given in units of its gap")
    ap.add_argument("--evals", type=Path, default=data / "evals", help="samples for the completion lengths")
    ap.add_argument("--attempts-dir", type=Path, default=data / "analysis" / "attempts",
                    help="analyze_attempts.py files: candidates per completion beside the drift")
    ap.add_argument("--tokenizer", default=str(data / "models" / "Qwen3-0.6B"),
                    help="tokenizer for the completion lengths (base_logprob.py's --tokenizer)")
    ap.add_argument("--length-bins", type=int, default=5)
    ap.add_argument("--no-length", action="store_true", help="skip the length-matched version")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="JSON report")
    args = ap.parse_args(argv)
    if args.length_bins < 1:
        ap.error("--length-bins must be at least 1")
    report = build(args)
    show(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {args.out}")
    return report


if __name__ == "__main__":
    main()
