#!/usr/bin/env python
"""Pool the eval seeds of one model into one tag: n = the sum of the seeds' n, as if sampled at once.

python scripts/pool_counts.py --tags base base-s1 base-s2 base-s3 base-s4 base-s5 base-s6 base-s7 --out-tag base-n2048
python scripts/pool_counts.py --tags main-400 main-seed{1..7}-400 --out-tag main-400-n2048 --output-root DIR
python scripts/pool_counts.py --tags base base-s1 --out-tag base-gained-n512 --indices-file analysis/gained.json
python scripts/pool_counts.py --tags base base-s1 base-s2 base-s3 --check-only     # the iid test, writes nothing

Writes <output-root>/<out-tag>/counts.json and samples.jsonl.gz in the schema of sample_eval.py, so passk_report.py,
compute_matched.py, template_null.py and analyze_attempts.py read the pooled tag like any other. Per problem: c,
c_lenient, the outcome mixes and truncated are summed over the seeds, mean_tokens is weighted by each seed's n, and
the samples are the seeds' lists concatenated in --tags order (--no-samples leaves samples.jsonl.gz out: the pooled tag
then has counts only, and the scripts that read completions need the source tags). Every source line is checked
against its counts.json (problem index, n samples, correct counts) while it is copied. counts.json is written last
and atomically, as sample_eval.py does: its presence means the pooled tag is complete.

It refuses unless every listed tag has a counts.json and all of them agree in model, checkpoint step, tokenizer,
prompt, every sampling setting but the seed (temperature, top-p, top-k, min-p, max tokens, model length, stop
tokens, backend), eval split (sha256) and problem list (after --indices-file); the seeds must all differ (the same
seed repeats the same samples). Their n may differ. A tag that is itself pooled is refused: pool its sources. The
output records its sources under "pooled_from" (tags, seeds, n, the sha256 of each counts.json, the environments
when they differ) and sampling.seed becomes the list of seeds.

--indices-file (a JSON list of eval indices, as sample_eval.py --indices-file reads it) keeps only those problems,
e.g. to compare a pooled full-set tag with a tag sampled on a subset; every index must be in every source.

Before pooling it tests whether the seeds are iid binomial draws of each problem (passk.binomial_dispersion, the
test of tmp/paper_wf/stat/seedvar.py): per problem Pearson's homogeneity statistic over the seeds, summed per stratum
and score. A ratio near 1 (p not small) means the seeds behave like one larger sample; a ratio well above 1 means
they differ beyond binomial noise (a changed setting, a different checkpoint) and the pooled tag would understate the
spread. The test is printed and stored under "pooled_from.dispersion"; it does not stop the pooling, but every score
and stratum with p < 0.05 is named in a WARNING line (stdout and stderr): the pooled n is then not one sample of one
sampler, and the eval-seed spread should be reported beside the binomial one (base lenient and direct-400 on 11/21).
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from grpo_passk import passk
from grpo_passk.countdown import CORRECT, OUTCOMES

SUMMED = ("c", "c_lenient", "truncated")
SAME = ("model", "checkpoint_step", "tokenizer", "prompt")
SCORES = {"strict": ("c", "outcomes"), "lenient": ("c_lenient", "outcomes_lenient")}


def read_counts(evals, tag):
    path = Path(evals) / tag / "counts.json"
    if not path.exists():
        raise SystemExit(f"{tag}: no {path} (missing or unfinished eval)")
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def read_indices(path):
    if path is None:
        return None
    wanted = json.loads(Path(path).read_text())
    if not isinstance(wanted, list) or not all(isinstance(i, int) for i in wanted):
        raise SystemExit(f"{path} is not a JSON list of eval indices")
    return set(wanted)


def keep_problems(meta, tag, wanted):
    """The tag's problem rows, cut to the wanted indices (all if None)."""
    if wanted is None:
        return meta["problems"]
    have = {p["index"] for p in meta["problems"]}
    if missing := wanted - have:
        raise SystemExit(f"{tag} has no problem with index {sorted(missing)[:5]} ({len(missing)} of the "
                         f"--indices-file indices)")
    return [p for p in meta["problems"] if p["index"] in wanted]


def check_sources(tags, metas, rows):
    """Refuse unless the tags differ in the seed only; return the seeds."""
    if len(set(tags)) < len(tags):
        raise SystemExit(f"a tag is listed twice: {tags}")
    first, tag0 = metas[0], tags[0]
    for tag, meta, problems in zip(tags, metas, rows):
        if "pooled_from" in meta:
            raise SystemExit(f"{tag} is itself a pooled tag: pool its sources {meta['pooled_from']['tags']} instead")
        for key in SAME:
            if meta.get(key) != first.get(key):
                raise SystemExit(f"{tag} differs from {tag0} in {key}: {meta.get(key)!r} vs {first.get(key)!r}")
        settings = {k: v for k, v in (meta.get("sampling") or {}).items() if k != "seed"}
        settings0 = {k: v for k, v in (first.get("sampling") or {}).items() if k != "seed"}
        if settings != settings0:
            diff = sorted(k for k in settings.keys() | settings0.keys() if settings.get(k) != settings0.get(k))
            raise SystemExit(f"{tag} differs from {tag0} in sampling settings {diff}: "
                             + ", ".join(f"{k} {settings.get(k)!r} vs {settings0.get(k)!r}" for k in diff))
        if (meta.get("eval_split") or {}).get("sha256") != (first.get("eval_split") or {}).get("sha256"):
            raise SystemExit(f"{tag} was sampled on another problem file than {tag0} (eval_split sha256)")
        if [(p["index"], p["n_nums"]) for p in problems] != [(p["index"], p["n_nums"]) for p in rows[0]]:
            raise SystemExit(f"{tag} does not hold the same problems as {tag0}")
    seeds = [(m.get("sampling") or {}).get("seed") for m in metas]
    if any(s is None for s in seeds):
        raise SystemExit(f"a tag records no sampling seed: {dict(zip(tags, seeds))}")
    if len(set(seeds)) < len(seeds):
        raise SystemExit(f"repeated eval seed in {dict(zip(tags, seeds))}: the same seed repeats the same samples")
    return seeds


def dispersion(rows, ns, n_nums):
    """binomial_dispersion per score and stratum (all, 3_numbers, 4_numbers)."""
    out = {}
    for score, (key, _) in SCORES.items():
        if not all(key in p for problems in rows for p in problems):
            continue
        counts = np.array([[p[key] for p in problems] for problems in rows])
        strata = {"all": np.ones(len(n_nums), bool)} | {f"{k}_numbers": n_nums == k for k in (3, 4)}
        out[score] = {name: passk.binomial_dispersion(counts[:, m], ns) for name, m in strata.items() if m.any()}
    return out


def pool_rows(rows, ns):
    """Summed problem rows (c, c_lenient, outcome mixes, truncated; mean_tokens weighted by n)."""
    total = sum(ns)
    out = []
    for ps in zip(*rows, strict=True):
        row = {"index": ps[0]["index"], "n_nums": ps[0]["n_nums"]}
        for key in SUMMED:
            if all(key in p for p in ps):
                row[key] = sum(p[key] for p in ps)
        for key in ("outcomes", "outcomes_lenient"):
            if all(key in p for p in ps):
                mix = Counter()
                for p in ps:
                    mix.update(p[key])
                row[key] = {o: mix[o] for o in OUTCOMES} | {o: v for o, v in mix.items() if o not in OUTCOMES}
        row["mean_tokens"] = sum(p["mean_tokens"] * n for p, n in zip(ps, ns)) / total
        out.append(row)
    return out


def check_record(record, problem, n, tag):
    """One samples.jsonl.gz line against its counts.json row."""
    if record["index"] != problem["index"]:
        raise SystemExit(f"{tag}: samples.jsonl.gz line for index {record['index']} where counts.json has "
                         f"{problem['index']}")
    if len(record["completions"]) != n:
        raise SystemExit(f"{tag}: index {problem['index']} has {len(record['completions'])} completions, not n = {n}")
    for key, outcomes in SCORES.values():
        if key in problem and outcomes in record and record[outcomes].count(CORRECT) != problem[key]:
            raise SystemExit(f"{tag}: index {problem['index']} has {record[outcomes].count(CORRECT)} correct "
                             f"{outcomes} in samples.jsonl.gz but {key} = {problem[key]} in counts.json")


def next_record(reader, tag, index, wanted):
    """The next samples.jsonl.gz line of a source, skipping the problems an --indices-file leaves out."""
    for line in reader:
        record = json.loads(line)
        if wanted is None or record["index"] in wanted:
            return record
    raise SystemExit(f"{tag}: samples.jsonl.gz ends before index {index}")


def pool_samples(evals, tags, metas, rows, path, wanted=None):
    """Concatenate the seeds' per-problem lists into one samples.jsonl.gz, in --tags order, checking every line."""
    sources = [Path(evals) / t / "samples.jsonl.gz" for t in tags]
    if missing := [str(s) for s in sources if not s.exists()]:
        raise SystemExit(f"no samples file {missing}: pass --no-samples to pool the counts only")
    readers = [gzip.open(s, "rt") for s in sources]
    tmp = path.with_name(path.name + ".tmp")
    try:
        with gzip.open(tmp, "wt", compresslevel=6) as out:
            for problems in zip(*rows, strict=True):
                merged = None
                for tag, meta, reader, problem in zip(tags, metas, readers, problems):
                    record = next_record(reader, tag, problem["index"], wanted)
                    check_record(record, problem, meta["n"], tag)
                    if merged is None:
                        merged = {k: (list(v) if isinstance(v, list) else v) for k, v in record.items()}
                    else:
                        for k, v in record.items():
                            if isinstance(v, list):
                                merged.setdefault(k, []).extend(v)
                out.write(json.dumps(merged) + "\n")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        for r in readers:
            r.close()
    tmp.replace(path)


def pool(evals, tags, wanted=None):
    """(pooled counts.json dict, per-source rows, metas) for tags; refuses what cannot be pooled."""
    read = [read_counts(evals, t) for t in tags]
    metas, shas = [m for m, _ in read], [s for _, s in read]
    rows = [keep_problems(m, t, wanted) for t, m in zip(tags, metas)]
    if not rows[0]:
        raise SystemExit("no problems left to pool")
    seeds = check_sources(tags, metas, rows)
    ns = [m["n"] for m in metas]
    n_nums = np.array([p["n_nums"] for p in rows[0]])
    first = metas[0]
    envs = [m.get("environment") for m in metas]
    pooled_from = {"tags": list(tags), "seeds": seeds, "n": ns, "counts_sha256": shas, "evals": str(Path(evals)),
                   "indices_file": None, "samples": None, "dispersion": dispersion(rows, ns, n_nums)}
    if any(e != envs[0] for e in envs):
        pooled_from["environments"] = envs
    subset = first.get("subset")
    if wanted is not None:
        subset = {"indices_file": None, "limit": None, "indices": [p["index"] for p in rows[0]]}
    meta = {k: v for k, v in first.items() if k != "problems"}
    meta |= {"n": sum(ns), "sampling": (first.get("sampling") or {}) | {"seed": seeds}, "subset": subset,
             "pooled_from": pooled_from, "problems": pool_rows(rows, ns)}
    return meta, rows, metas


def not_iid(dispersion, alpha=0.05):
    """'score stratum (ratio r, p p)' for every test with p below alpha."""
    return [f"{score} {name} (ratio {d['ratio']:.3f}, p {d['p_value']:.2g})" for score, strata in dispersion.items()
            for name, d in strata.items() if d.get("p_value") is not None and d["p_value"] < alpha]


def show(meta):
    pf = meta["pooled_from"]
    print(f"{len(pf['tags'])} tags, seeds {pf['seeds']}, n {pf['n']} -> n {meta['n']}")
    print("iid binomial test over the seeds (Pearson homogeneity per problem, summed): ratio ~ 1 for iid draws")
    for score, strata in pf["dispersion"].items():
        for name, d in strata.items():
            if d["ratio"] is None:
                print(f"  {score:8}{name:10} no problem with 0 < pooled rate < 1, or one seed only")
                continue
            print(f"  {score:8}{name:10} {d['problems']:>4} problems  chi2 {d['statistic']:9.1f} on df {d['df']:>5}"
                  f"  ratio {d['ratio']:.3f}  z {d['z']:+.2f}  p {d['p_value']:.3g}")
    if bad := not_iid(pf["dispersion"]):
        line = ("WARNING: the seeds are not iid binomial draws (p < 0.05) for " + ", ".join(bad)
                + ": report the eval-seed spread beside the binomial one")
        print(line)
        print(line, file=sys.stderr)
    total = len(meta["problems"]) * meta["n"]
    line = (f"pooled: {len(meta['problems'])} problems, pass@1 {sum(p['c'] for p in meta['problems']) / total:.4f}")
    if all("c_lenient" in p for p in meta["problems"]):
        line += f" (lenient {sum(p['c_lenient'] for p in meta['problems']) / total:.4f})"
    print(line + f", solved at least once {sum(p['c'] > 0 for p in meta['problems'])}")


def main(argv=None):
    data = Path(os.environ.get("GRPO_PASSK_DATA", "."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", required=True, help="the eval tags of one model, one per eval seed")
    ap.add_argument("--out-tag", help="name of the pooled tag (required unless --check-only)")
    ap.add_argument("--evals", type=Path, default=data / "evals", help="where the source tags are")
    ap.add_argument("--output-root", type=Path, default=data / "evals",
                    help="the pooled tag goes to <output-root>/<out-tag>/ (default: next to the sources)")
    ap.add_argument("--indices-file", help="JSON list of eval indices: pool only these problems")
    ap.add_argument("--no-samples", action="store_true", help="write counts.json only, no samples.jsonl.gz")
    ap.add_argument("--check-only", action="store_true", help="check the tags and print the iid test; write nothing")
    args = ap.parse_args(argv)
    if not args.check_only and not args.out_tag:
        ap.error("--out-tag is required unless --check-only")
    out = args.output_root / args.out_tag if args.out_tag else None
    if out is not None:
        if args.out_tag in args.tags:
            raise SystemExit(f"--out-tag {args.out_tag} is one of the sources")
        if (out / "counts.json").exists():
            raise SystemExit(f"{out} already has counts.json; pick another --out-tag")

    wanted = read_indices(args.indices_file)
    meta, rows, metas = pool(args.evals, args.tags, wanted)
    if args.indices_file:
        meta["pooled_from"]["indices_file"] = str(Path(args.indices_file).resolve())
        meta["subset"]["indices_file"] = meta["pooled_from"]["indices_file"]
    show(meta)
    if args.check_only:
        return meta

    out.mkdir(parents=True, exist_ok=True)
    if args.no_samples:
        meta["pooled_from"]["samples"] = "not written: read the source tags' samples.jsonl.gz"
    else:
        pool_samples(args.evals, args.tags, metas, rows, out / "samples.jsonl.gz", wanted)
        meta["pooled_from"]["samples"] = "the sources' per-problem lists concatenated in tags order"
    tmp = out / "counts.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1) + "\n")
    tmp.replace(out / "counts.json")
    print(f"wrote {out}")
    return meta


if __name__ == "__main__":
    main()
