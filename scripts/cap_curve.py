#!/usr/bin/env python
"""pass@k against the token cap: cut the stored completions at L tokens, score them again, keep the cuts as tags.

python scripts/cap_curve.py --tags base main-400 --output-root $GRPO_PASSK_DATA/analysis/capped --out cap.json
python scripts/cap_curve.py --tags main-L2k-400 --check main-L2k-400:main-400 --output-root ... --out l2k.json
python scripts/cap_curve.py --pool base base-s1 base-s2 base-s3 base-s4 base-s5 base-s6 base-s7 \
    --pool main-400 main-seed1-400 main-seed2-400 ... --compare main-400+7:base+7 --output-root ... --out pooled.json

The cap (sample_eval.py --max-tokens) only stops generation, so the first L tokens of a sample drawn with cap C >= L
are distributed exactly as a sample drawn with cap L. A sample whose stored length (generated tokens, the stop token
included) is at most L stays as it is (text, length, truncated flag); a longer one is cut: its text up to the end of
its L-th token, L tokens, truncated. Every text is scored again with grpo_passk/countdown.py (strict and lenient). A
sample whose stop token was token L + 1 is truncated at cap L but keeps its whole text, as in vLLM. Caps above the
sampled cap are skipped; the cut at the sampled cap reproduces counts.json.

The tokens are those of the stored text re-tokenized with --tokenizer (the base model's). That is not always the
generated sequence: the model can emit a non-canonical tokenization, and special tokens are not in the stored text.
Then the re-tokenized length m differs from the stored one s (the length less the stop token when it finished), and
the true cut lies between token L and token L - (s - m) of the re-tokenization. The report counts these samples, and
the cut samples whose outcome differs at the two ends (ambiguous); also the samples whose stored outcome differs from
a fresh verify() of the whole text (0 unless the verifier changed after sampling).

--output-root gets <tag>-cut<L>/counts.json in sample_eval.py's format (passk_report.py --evals <root> reads it),
with sampling.max_tokens = L and a "derived" block: source tag, sha256 of its counts.json, cap, sampled cap,
tokenizer, and the counts above. --samples also writes the cut samples.jsonl.gz. A derived tag that exists with the
same source, cap and tokenizer is read back instead of cut again; one from another source is refused. Without
--output-root nothing but --out is written.

Curves: pass@k at 1, 2, 4, ... n per cap, all problems and per number count, strict and lenient, with mean tokens and
the truncated share ("all" gives the number counts the shares of --all-weights, default 245 : 255, decision rule 1;
the compare and check differences and their bands too). --pool TAG [TAG ...] adds the pool of several seeds of one sampler at each cap, named <first
tag>+<number of other tags> (grpo_passk/pooling.py). --compare MODEL:REF (tags or pool names) gives the paired
difference MODEL - REF at each cap: one bootstrap over problems, stratified by number count, shared by both sides;
pointwise 95% CI and the 95% simultaneous band over every k up to the smaller n; what the band certifies at k <= n/2
(decision rule 3, as passk_report.py reads it: "certified", passk.band_ranges), i.e. the k ranges where it puts one
side ahead and whether it certifies a crossover; model_ahead, ref_ahead and certified_crossover read the whole band. --check CUT:DIRECT cuts CUT at DIRECT's sampled cap and sets it
against DIRECT's own counts.json: the counts are identical when both are the same samples (CUT = DIRECT); otherwise
(another seed or another sampled cap) they share only the distribution, and the band should hold 0 at every k.
"""
import argparse
import contextlib
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from grpo_passk import passk, pooling
from grpo_passk.countdown import CORRECT, EVAL_SPLIT, OUTCOMES, load_eval, split_sha256, verify

CAPS = [64, 128, 256, 512, 1024, 2048]
SCORES = ("strict", "lenient")
ROW_FIELDS = ("c", "c_lenient", "outcomes", "outcomes_lenient", "mean_tokens", "truncated")


def derived_name(tag, cap):
    return f"{tag}-cut{cap}"


def eval_problems(meta, tag):
    """index -> problem, from the problem file the tag was sampled on."""
    if split_sha256(meta) == split_sha256():
        return {p["index"]: p for p in load_eval()}
    path = Path((meta.get("eval_split") or {}).get("path") or EVAL_SPLIT)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != split_sha256(meta):
        raise SystemExit(f"{tag} was sampled on {path}, which is gone or has changed since")
    return {p["index"]: p for p in load_eval(path)}


def token_ends(tokenizer, texts):
    """For each text, the end (in characters) of each of its tokens."""
    enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    return [[end for _, end in offsets] for offsets in enc["offset_mapping"]]


def cut_text(text, ends, cap):
    """The text up to the end of its cap-th token (all of it when it has at most cap tokens)."""
    if cap >= len(ends):
        return text
    return text[:ends[cap - 1]] if cap > 0 else ""


def score_row(index, n_nums, samples):
    """counts.json row of sample_eval.py from [(strict outcome, lenient outcome, tokens, truncated)]."""
    strict, lenient, lengths, truncated = map(list, zip(*samples))
    mix, mix_lenient = Counter(strict), Counter(lenient)
    return {"index": index, "n_nums": n_nums, "c": mix[CORRECT], "c_lenient": mix_lenient[CORRECT],
            "outcomes": {o: mix[o] for o in OUTCOMES}, "outcomes_lenient": {o: mix_lenient[o] for o in OUTCOMES},
            "mean_tokens": sum(lengths) / len(lengths), "truncated": sum(truncated)}


def cut_tag(evals, tag, caps, tokenizer, tokenizer_path, write_samples_to=None):
    """{cap: derived counts.json dict} for the caps (each at most the sampled cap) of one tag."""
    raw = (evals / tag / "counts.json").read_bytes()
    meta, sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    sampled = meta["sampling"]["max_tokens"]
    if bad := [cap for cap in caps if not 0 < cap <= sampled]:
        raise SystemExit(f"{tag} was sampled with cap {sampled}: it cannot be cut at {bad}")
    problems = eval_problems(meta, tag)
    rows = {cap: [] for cap in caps}
    stats, ambiguous, cut = Counter(), {cap: Counter() for cap in caps}, Counter()
    with contextlib.ExitStack() as stack:
        f = stack.enter_context(gzip.open(evals / tag / "samples.jsonl.gz", "rt"))
        out = {cap: stack.enter_context(gzip.open(write_samples_to[cap], "wt")) for cap in caps} \
            if write_samples_to else {}
        for row, line in zip(meta["problems"], f, strict=True):
            rec = json.loads(line)
            if rec["index"] != row["index"]:
                raise SystemExit(f"{tag}: samples.jsonl.gz and counts.json list the problems in another order")
            p = problems[rec["index"]]

            def score(text):
                return verify(text, p["nums"], p["target"]), verify(text, p["nums"], p["target"], lenient=True)

            texts, lengths, truncated = rec["completions"], rec["lengths"], rec["truncated"]
            ends = token_ends(tokenizer, texts)
            whole = [score(t) for t in texts]
            for i, (s, le) in enumerate(whole):
                stats["mismatch_strict"] += s != rec["outcomes"][i]
                stats["mismatch_lenient"] += "outcomes_lenient" in rec and le != rec["outcomes_lenient"][i]
            stored = [n if t else n - 1 for n, t in zip(lengths, truncated)]  # generated tokens less the stop token
            for s, e in zip(stored, ends):
                stats["equal" if s == len(e) else "shorter" if len(e) < s else "longer"] += 1
            for cap in caps:
                samples, texts_at = [], []
                for text, e, n, t, s, outcome in zip(texts, ends, lengths, truncated, stored, whole):
                    if n <= cap:
                        samples.append((*outcome, n, t))
                        texts_at.append(text)
                        continue
                    cut[cap] += 1
                    at = cut_text(text, e, cap)
                    got = outcome if at == text else score(at)
                    other = max(cap - (s - len(e)), 0)  # the other end of where the true cut lies
                    if other != cap:
                        alt = cut_text(text, e, other)
                        alt_outcome = got if alt == at else outcome if alt == text else score(alt)
                        ambiguous[cap]["strict"] += alt_outcome[0] != got[0]
                        ambiguous[cap]["lenient"] += alt_outcome[1] != got[1]
                    samples.append((*got, cap, True))
                    texts_at.append(at)
                rows[cap].append(score_row(row["index"], row["n_nums"], samples))
                if cap in out:
                    strict, lenient, lens, trunc = map(list, zip(*samples))
                    out[cap].write(json.dumps({"index": row["index"], "completions": texts_at, "lengths": lens,
                                               "truncated": trunc, "outcomes": strict,
                                               "outcomes_lenient": lenient}) + "\n")
    retokenized = {k: stats[k] for k in ("equal", "shorter", "longer")}
    mismatch = {"strict": stats["mismatch_strict"], "lenient": stats["mismatch_lenient"]}
    result = {}
    for cap in caps:
        d = {k: v for k, v in meta.items() if k != "problems"}
        d["sampling"] = meta["sampling"] | {"max_tokens": cap}
        d["derived"] = {"kind": "token_cut", "script": "scripts/cap_curve.py", "source_tag": tag,
                        "source_sha256": sha, "cap": cap, "source_max_tokens": sampled, "tokenizer": tokenizer_path,
                        "cut_samples": cut[cap], "ambiguous": {s: ambiguous[cap][s] for s in SCORES},
                        "retokenized": retokenized, "stored_outcome_mismatch": mismatch}
        result[cap] = d | {"problems": rows[cap]}
    return result


def same_cut(found, tag, sha, cap, tokenizer_path):
    d = found.get("derived") or {}
    return (d.get("source_tag"), d.get("source_sha256"), d.get("cap"), d.get("tokenizer")) == \
        (tag, sha, cap, tokenizer_path)


def derive(args, tag, caps, tokenizer_path, get_tokenizer):
    """{cap: derived counts.json dict}, read back from --output-root where it is there already, else cut."""
    sha = hashlib.sha256((args.evals / tag / "counts.json").read_bytes()).hexdigest()
    have, todo = {}, []
    for cap in caps:
        path = args.output_root / derived_name(tag, cap) / "counts.json" if args.output_root else None
        if path and path.exists() and (not args.samples or (path.parent / "samples.jsonl.gz").exists()):
            found = json.loads(path.read_text())
            if not same_cut(found, tag, sha, cap, tokenizer_path):
                raise SystemExit(f"{path} was cut from another source, cap or tokenizer than {tag} at {cap} with "
                                 f"{tokenizer_path}: pick another --output-root")
            have[cap] = found
        else:
            todo.append(cap)
    if todo:
        tmp = None
        if args.output_root and args.samples:
            tmp = {cap: args.output_root / derived_name(tag, cap) / "samples.jsonl.gz.tmp" for cap in todo}
            for path in tmp.values():
                path.parent.mkdir(parents=True, exist_ok=True)
        made = cut_tag(args.evals, tag, todo, get_tokenizer(), tokenizer_path, tmp)
        for cap, d in made.items():
            if args.output_root:
                out = args.output_root / derived_name(tag, cap)
                out.mkdir(parents=True, exist_ok=True)
                if tmp:
                    tmp[cap].replace(out / "samples.jsonl.gz")
                part = out / "counts.json.tmp"
                part.write_text(json.dumps(d, indent=1) + "\n")
                part.replace(out / "counts.json")
            print(f"cut {tag} at {cap}: {d['derived']['cut_samples']} samples cut, ambiguous "
                  f"{d['derived']['ambiguous']}" + (f" -> {args.output_root / derived_name(tag, cap)}"
                                                     if args.output_root else ""))
        have |= made
    return dict(sorted(have.items()))


def curve(meta, shares=passk.ALL_SHARES):
    """pass@k at 1, 2, 4, ... n per stratum and score, mean tokens and the truncated share."""
    n, ks = meta["n"], passk.default_ks(meta["n"])
    _, n_nums, tokens = pooling.arrays(meta)
    truncated = np.array([p["truncated"] for p in meta["problems"]]) / n
    counts = {s: pooling.arrays(meta, s)[0] for s in SCORES}
    out = {}
    for name, m in pooling.strata(n_nums).items():
        w = passk.mask_weights(n_nums, m, shares)
        out[name] = {s: {k: float(v) for k, v in zip(ks, passk.wmean(passk.per_problem(counts[s][m], n, ks), w))}
                     for s in SCORES}
        out[name] |= {"mean_tokens": float(passk.wmean(tokens[m], w)),
                      "truncated": float(passk.wmean(truncated[m], w))}
    return out


def paired(model, ref, bootstrap, seed, shares=passk.ALL_SHARES):
    """MODEL - REF at every k up to the smaller n, per stratum and score, with a shared stratified bootstrap."""
    if [p["index"] for p in model["problems"]] != [p["index"] for p in ref["problems"]]:
        raise SystemExit(f"{model['tag']} and {ref['tag']} were not sampled on the same problems")
    n = min(model["n"], ref["n"])
    every = np.arange(1, n + 1)
    n_nums = pooling.arrays(ref)[1]
    idx = passk.bootstrap_indices(len(n_nums), bootstrap, seed, groups=n_nums)
    claim = n // 2
    out = {"n": n, "claim_k_max": claim}
    for score in SCORES:
        d = passk.per_problem(pooling.arrays(model, score)[0], model["n"], every) \
            - passk.per_problem(pooling.arrays(ref, score)[0], ref["n"], every)
        out[score] = {}
        for name, m in pooling.strata(n_nums).items():
            w = passk.mask_weights(n_nums, m, shares)
            boot = passk.resample_means(d[m], passk.subset(idx, m), w)
            mean = passk.wmean(d[m], w)
            lo, hi, crit = passk.simultaneous_band(mean, boot)
            plo, phi = np.quantile(boot, [0.025, 0.975], axis=0)
            out[score][name] = {
                "at": {k: {"mean": float(mean[k - 1]), "ci95": [float(plo[k - 1]), float(phi[k - 1])],
                           "band": [float(lo[k - 1]), float(hi[k - 1])]} for k in passk.default_ks(n)},
                "band_crit": crit, "model_ahead": passk.runs(every, lo > 0), "ref_ahead": passk.runs(every, hi < 0),
                "certified_crossover": passk.certified_crossover(lo, hi),
                "certified": passk.band_ranges(every[:claim], lo[:claim], hi[:claim]) if claim else None,
                "band_holds_zero": bool(((lo <= 0) & (hi >= 0)).all()), "max_abs_diff": float(np.abs(mean).max())}
    return out


def setting(meta):
    s = meta.get("sampling") or {}
    return {"model": meta.get("model"), "prompt_style": (meta.get("prompt") or {}).get("style"),
            "temperature": s.get("temperature"), "top_p": s.get("top_p"), "max_tokens": s.get("max_tokens"),
            "seed": s.get("seed"), "n": meta["n"]}


def check(cut, direct, bootstrap, seed, shares=passk.ALL_SHARES):
    """A cut against a direct eval at the same cap: identical rows, and the paired difference."""
    rows = list(zip(cut["problems"], direct["problems"], strict=True))
    same = sum(all(a.get(f) == b.get(f) for f in ROW_FIELDS) for a, b in rows)
    a, b = setting(cut), setting(direct)
    return {"cut": cut["tag"], "direct": direct["tag"], "cap": b["max_tokens"],
            "settings": {"cut": a, "direct": b}, "differs_in": [k for k in a if a[k] != b[k]],
            "identical_rows": same, "problems": len(rows), "identical": same == len(rows),
            "paired": paired(cut, direct, bootstrap, seed, shares)}


def build(args):
    tokenizer_path = str(Path(args.tokenizer).resolve())
    tokenizer = []

    def get_tokenizer():
        if not tokenizer:
            from transformers import AutoTokenizer
            tokenizer.append(AutoTokenizer.from_pretrained(args.tokenizer))
        return tokenizer[0]

    checks = [c.split(":") for c in args.check]
    if bad := [c for c in checks if len(c) != 2]:
        raise SystemExit(f"--check takes CUT:DIRECT, got {bad}")
    sampled = {}
    for tag in dict.fromkeys(args.tags + [t for p in args.pool for t in p] + [t for c in checks for t in c]):
        sampled[tag] = json.loads((args.evals / tag / "counts.json").read_text())
    want = {}
    for tag in dict.fromkeys(args.tags + [t for p in args.pool for t in p]):
        sampled_cap = sampled[tag]["sampling"]["max_tokens"]
        want[tag] = [cap for cap in args.caps if cap <= sampled_cap]
        if skipped := [cap for cap in args.caps if cap > sampled_cap]:
            print(f"{tag} was sampled with cap {sampled_cap}: caps {skipped} skipped")
    for cut_tag_, direct_tag in checks:
        cap = sampled[direct_tag]["sampling"]["max_tokens"]
        want[cut_tag_] = sorted(set(want.get(cut_tag_, [])) | {cap})
    derived = {tag: derive(args, tag, caps, tokenizer_path, get_tokenizer) for tag, caps in want.items()}

    groups = {tag: [tag] for tag in args.tags} | {pooling.label(p): p for p in args.pool}
    n_nums = pooling.arrays(next(iter(sampled.values())))[1]
    if args.all_weights and (unshared := sorted(set(n_nums.tolist()) - set(args.all_weights))):
        raise SystemExit(f"--all-weights gives no share to the {unshared}-number problems")
    report = {"tokenizer": tokenizer_path, "caps": args.caps, "bootstrap": args.bootstrap, "seed": args.seed,
              "all_weights": passk.describe_shares(n_nums, args.all_weights),
              "tags": {}, "groups": {}, "compare": [], "check": []}
    for tag, by_cap in derived.items():
        first = next(iter(by_cap.values()), {}).get("derived", {})
        report["tags"][tag] = {"setting": setting(sampled[tag]), "retokenized": first.get("retokenized"),
                               "stored_outcome_mismatch": first.get("stored_outcome_mismatch"),
                               "caps": {cap: {k: d["derived"][k] for k in ("cut_samples", "ambiguous")}
                                        for cap, d in by_cap.items()}}
    pooled = {}
    for name, tags in groups.items():
        caps = sorted(set.intersection(*(set(derived[t]) for t in tags)))
        pooled[name] = {cap: pooling.pool([derived[t][cap] for t in tags], [derived_name(t, cap) for t in tags])
                        | {"tag": f"{name}@{cap}"} for cap in caps}
        report["groups"][name] = {"tags": tags, "n": {cap: m["n"] for cap, m in pooled[name].items()},
                                  "caps": {cap: curve(m, args.all_weights) for cap, m in pooled[name].items()}}
    for pair in args.compare:
        model, ref = pair.split(":")
        if model not in pooled or ref not in pooled:
            raise SystemExit(f"--compare {pair}: give both sides with --tags or --pool (known: {sorted(pooled)})")
        caps = sorted(set(pooled[model]) & set(pooled[ref]))
        report["compare"].append({"model": model, "ref": ref, "caps": {
            cap: paired(pooled[model][cap], pooled[ref][cap], args.bootstrap, args.seed, args.all_weights)
            for cap in caps}})
    for cut_tag_, direct_tag in checks:
        cap = sampled[direct_tag]["sampling"]["max_tokens"]
        direct = sampled[direct_tag] | {"tag": direct_tag}
        report["check"].append(check(derived[cut_tag_][cap] | {"tag": derived_name(cut_tag_, cap)}, direct,
                                     args.bootstrap, args.seed, args.all_weights))
    return report


def half(n):
    """The headline k: n / 2, or the power of two below it (1 for n = 1)."""
    return 1 << max((n // 2).bit_length() - 1, 0)


def _band(x):
    return f"{x['mean']:+.3f} [{x['band'][0]:+.3f}, {x['band'][1]:+.3f}]"


def _ranges(runs):
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) or "-"


def show(report):
    print(f"'all' weighs {report.get('all_weights', 'problems')}")
    for tag, t in report["tags"].items():
        cut = " ".join(f"{cap}:{c['cut_samples']}/{c['ambiguous']['strict']}/{c['ambiguous']['lenient']}"
                       for cap, c in t["caps"].items())
        print(f"{tag}: re-tokenized length equal/shorter/longer {t['retokenized']}; stored outcome mismatch "
              f"{t['stored_outcome_mismatch']}; per cap cut/ambiguous strict/lenient {cut}")
    for name, g in report["groups"].items():
        caps = list(g["caps"])
        if not caps:
            continue
        n = g["n"][caps[0]]
        print(f"\n{name} ({', '.join(g['tags'])}), n {n}: pass@1 / pass@{half(n)} strict (lenient), mean tokens, "
              f"truncated")
        print(f"{'cap':>16}" + "".join(f"{cap:>24}" for cap in caps))
        for stratum in g["caps"][caps[0]]:
            for k in (1, half(n)):
                print(f"{stratum + ' @' + str(k):>16}" + "".join(
                    f"{g['caps'][cap][stratum]['strict'][k]:>15.3f} ({g['caps'][cap][stratum]['lenient'][k]:.3f})"
                    for cap in caps))
            print(f"{'tokens, trunc':>16}" + "".join(f"{g['caps'][cap][stratum]['mean_tokens']:>16.0f} "
                                              f"{g['caps'][cap][stratum]['truncated']:>6.2f}t" for cap in caps))
    for c in report["compare"]:
        print(f"\n{c['model']} - {c['ref']} at each cap: difference [95% simultaneous band] at k = 1 and n/2; "
              f"k <= n/2 where the band has the model / the reference ahead (no claim beyond n/2)")
        for cap, r in c["caps"].items():
            n = r["n"]
            for score in SCORES:
                for stratum, s in r[score].items():
                    c = s["certified"] or {"ahead": [], "behind": [], "certified_crossover": False,
                                           "certified_reverse": False}
                    print(f"  cap {cap:>5} {score:8} {stratum:10} @1 {_band(s['at'][1])}  @{half(n)} "
                          f"{_band(s['at'][half(n)])}  ahead {_ranges(c['ahead'])}  behind {_ranges(c['behind'])}"
                          + ("  certified crossover" if c["certified_crossover"] else "")
                          + ("  certified reverse crossover" if c["certified_reverse"] else ""))
    for c in report["check"]:
        print(f"\ncheck: {c['cut']} against {c['direct']} at cap {c['cap']}: {c['identical_rows']} of "
              f"{c['problems']} problem rows identical; settings differ in {c['differs_in'] or 'nothing'}")
        n = c["paired"]["n"]
        for score in SCORES:
            for stratum, s in c["paired"][score].items():
                print(f"  {score:8} {stratum:10} @1 {_band(s['at'][1])}  @{half(n)} {_band(s['at'][half(n)])}  "
                      f"band holds 0 at every k: {s['band_holds_zero']}  max |d| {s['max_abs_diff']:.3f}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="*", default=[], help="eval tags to cut, each with its own curve")
    ap.add_argument("--pool", nargs="+", action="append", default=[], metavar="TAG",
                    help="seeds of one sampler, cut and pooled at each cap (repeat for more pools)")
    ap.add_argument("--caps", nargs="+", type=int, default=CAPS, help="token caps L (those above a tag's cap skipped)")
    ap.add_argument("--compare", nargs="*", default=[], metavar="MODEL:REF",
                    help="paired difference MODEL - REF at each cap (tags or pool names)")
    ap.add_argument("--check", nargs="*", default=[], metavar="CUT:DIRECT",
                    help="CUT cut at DIRECT's sampled cap against DIRECT's own counts")
    ap.add_argument("--evals", type=Path, default=data / "evals")
    ap.add_argument("--tokenizer", default=str(data / "models" / "Qwen3-0.6B"),
                    help="tokenizer that re-tokenizes the stored texts (the base model's)")
    ap.add_argument("--output-root", type=Path,
                    help="write the derived tags <tag>-cut<L> here (never into --evals); also read back from here")
    ap.add_argument("--samples", action="store_true", help="write the cut samples.jsonl.gz of each derived tag too")
    ap.add_argument("--all-weights", type=passk.shares_arg, default=passk.ALL_SHARES, help=passk.ALL_WEIGHTS_HELP)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if not (args.tags or args.pool or args.check):
        ap.error("nothing to do: give --tags, --pool or --check")
    if args.output_root and args.output_root.resolve() == args.evals.resolve():
        raise SystemExit("--output-root is the evals directory: derived tags do not go next to sampled ones")
    args.caps = sorted(set(args.caps))

    report = build(args)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)
    return report


if __name__ == "__main__":
    main()
