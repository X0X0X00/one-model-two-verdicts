#!/usr/bin/env python
"""Base-model likelihood of RL solutions: how surprising are a trained model's correct answers to the base model?

python scripts/base_logprob.py --tag main-400 --ref-tag base             # scoring model: base Qwen3-0.6B, vLLM
python scripts/base_logprob.py --tag main-400 --ref-tag base --lenient

If RL only sharpens, its correct completions are ones the base model already finds likely, so their per-token NLL
under the base model is close to that of the base model's own correct samples (--ref-tag base). Solutions the base
model finds unlikely point to new behavior. For each tag, the correct completions of every problem (strict verifier
unless --lenient; the first --max-per-problem of them) are scored under --model after the prompt is rebuilt in the
style recorded in that tag's counts.json ("reason" when the field is missing). The completion text is re-tokenized,
so the scored tokens are its canonical tokenization (almost always the sampled one); the stop token is not scored.

Writes analysis/base_logprob/<tag>[_vs_<ref>][_lenient].json: per problem the token-weighted mean NLL and the
perplexity; per stratum (all, 3 and 4 numbers) the mean over problems and the token-weighted mean; with --ref-tag, also
both tags on only the problems both solved, because a model that solves harder problems would otherwise look less
likely. Sampling settings change which completions get selected (a lower temperature picks likelier ones), so each
tag's settings are copied into the report and a mismatch between the two tags is printed as a warning.
vLLM scores with prompt_logprobs and max_tokens=1 (raw logits, bf16 like sample_eval.py); --backend hf (transformers,
fp32, CPU) exists for tests with a tiny model.
"""
import argparse
import gzip
import json
import math
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from grpo_passk.countdown import (CORRECT, DEFAULT_PROMPT, EVAL_SPLIT, PROMPTS, build_messages, fixed_split_only,
                                  load_eval, verify)

STRATA = {"all": None, "3_numbers": 3, "4_numbers": 4}
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "max_tokens")  # counts.json settings that must match to compare


def parse_args(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    base = str(data / "models" / "Qwen3-0.6B")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="eval tag whose correct completions are scored")
    ap.add_argument("--ref-tag", help="score this tag's correct completions too, e.g. base")
    ap.add_argument("--model", default=base, help="scoring model")
    ap.add_argument("--tokenizer", default=base)
    ap.add_argument("--lenient", action="store_true", help="select correct completions with the lenient verifier")
    ap.add_argument("--max-per-problem", type=int, default=16)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--evals", default=str(data / "evals"))
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.max_per_problem < 1:
        ap.error("--max-per-problem must be at least 1")
    if args.ref_tag == args.tag:
        ap.error("--ref-tag must differ from --tag")
    if args.out is None:
        name = args.tag + (f"_vs_{args.ref_tag}" if args.ref_tag else "") + ("_lenient" if args.lenient else "")
        args.out = str(data / "analysis" / "base_logprob" / f"{name}.json")
    return args


def prompt_style(meta):
    """The prompt style a tag was sampled with (counts.json from before the field existed: the default). A recorded
    template that no longer matches PROMPTS would score the completions under a prompt they were not sampled from."""
    prompt = meta.get("prompt", {})
    style = prompt.get("style", DEFAULT_PROMPT)
    if style not in PROMPTS or prompt.get("template", PROMPTS[style]) != PROMPTS[style]:
        raise SystemExit(f"counts.json prompt {prompt} does not match grpo_passk.countdown.PROMPTS")
    return style


def load_correct(evals, tag, lenient=False, cap=16):
    """(prompt style, sampling settings, problems with at least one correct completion, each with its first `cap`
    correct texts)."""
    meta = json.loads((Path(evals) / tag / "counts.json").read_text())
    fixed_split_only(meta, tag)
    by_index = {p["index"]: p for p in load_eval()}
    problems = []
    with gzip.open(Path(evals) / tag / "samples.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            if row["index"] not in by_index:
                raise SystemExit(f"{tag}: problem {row['index']} is not in {EVAL_SPLIT.name}")
            p = by_index[row["index"]]
            texts = [t for t in row["completions"] if verify(t, p["nums"], p["target"], lenient=lenient) == CORRECT]
            if texts:
                problems.append({"index": p["index"], "n_nums": len(p["nums"]), "texts": texts[:cap],
                                 "nums": p["nums"], "target": p["target"]})
    return prompt_style(meta), meta.get("sampling"), problems


def encode(tokenizer, problems, style):
    """(prompt ids, completion ids) for every text, the prompt built as sample_eval.py builds it."""
    seqs = []
    for p in problems:
        text = tokenizer.apply_chat_template(build_messages(p["nums"], p["target"], style), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer(text, add_special_tokens=False)["input_ids"]
        seqs += [(prompt, tokenizer(t, add_special_tokens=False)["input_ids"]) for t in p["texts"]]
    return seqs


def score_vllm(args, seqs, chunk=1024):
    """Log-probability of each completion token, as one array per sequence."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16", seed=0,
              max_model_len=max(len(p) + len(c) for p, c in seqs) + 1,
              gpu_memory_utilization=args.gpu_memory_utilization)
    # 0: only the actual token's log-prob; detokenize=False skips decoding every scored token to text
    params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
    scores = []
    for i in range(0, len(seqs), chunk):  # chunks keep the per-token Logprob objects from piling up
        part = seqs[i: i + chunk]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=p + c) for p, c in part], params)
        scores += [np.array([out.prompt_logprobs[len(p) + j][t].logprob for j, t in enumerate(c)])
                   for out, (p, c) in zip(outputs, part, strict=True)]
    return scores


def score_hf(args, seqs):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    scores = []
    for p, c in seqs:
        with torch.no_grad():
            logits = model(torch.tensor([p + c])).logits[0, len(p) - 1: -1]  # position i predicts token i + 1
        scores.append(torch.log_softmax(logits.float(), -1).gather(1, torch.tensor(c)[:, None])[:, 0].numpy())
    return scores


def per_problem(problems, scores):
    rows, it = [], iter(scores)
    for p in problems:
        lps = [next(it) for _ in p["texts"]]
        tokens = sum(len(x) for x in lps)
        nll = -float(sum(x.sum() for x in lps)) / tokens
        rows.append({"index": p["index"], "n_nums": p["n_nums"], "completions": len(lps), "tokens": tokens,
                     "nll": nll, "ppl": math.exp(nll), "completion_nll": [-float(x.mean()) for x in lps]})
    return rows


def strata(rows, keep=None):
    """Per stratum: mean over problems of the per-problem NLL, and the NLL over all their tokens pooled."""
    out = {}
    for name, n_nums in STRATA.items():
        sel = [r for r in rows if n_nums in (None, r["n_nums"]) and (keep is None or r["index"] in keep)]
        if sel:
            nll = float(np.mean([r["nll"] for r in sel]))
            tokens = sum(r["tokens"] for r in sel)
            pooled = sum(r["nll"] * r["tokens"] for r in sel) / tokens
            out[name] = {"problems": len(sel), "completions": sum(r["completions"] for r in sel), "tokens": tokens,
                         "nll": nll, "ppl": math.exp(nll), "nll_pooled": pooled, "ppl_pooled": math.exp(pooled)}
    return out


def main(argv=None):
    args = parse_args(argv)
    tags = [args.tag] + ([args.ref_tag] if args.ref_tag else [])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    loaded = {tag: load_correct(args.evals, tag, args.lenient, args.max_per_problem) for tag in tags}
    seqs = {tag: encode(tokenizer, problems, style) for tag, (style, _, problems) in loaded.items()}
    flat = [s for tag in tags for s in seqs[tag]]
    if not flat:
        raise SystemExit("no correct completions to score")
    if args.ref_tag:
        a, b = ({k: (loaded[tag][1] or {}).get(k) for k in SAMPLING} for tag in tags)
        if a != b:
            print(f"warning: {args.tag} was sampled with {a}, {args.ref_tag} with {b}")
    scores = score_vllm(args, flat) if args.backend == "vllm" else score_hf(args, flat)

    results, start = {}, 0
    for tag in tags:
        style, sampling, problems = loaded[tag]
        rows = per_problem(problems, scores[start: start + len(seqs[tag])])
        start += len(seqs[tag])
        results[tag] = {"prompt_style": style, "sampling": sampling, "strata": strata(rows), "problems": rows}
    report = {"tag": args.tag, "ref_tag": args.ref_tag, "scoring_model": str(Path(args.model).resolve()),
              "backend": args.backend, "verifier": "lenient" if args.lenient else "strict",
              "max_per_problem": args.max_per_problem, "results": results}
    for tag in tags:
        s = results[tag]["strata"]
        print(f"{tag} ({results[tag]['prompt_style']} prompt): "
              + "; ".join(f"{k} {v['problems']} problems, NLL {v['nll']:.4f} (ppl {v['ppl']:.3f})" for k, v in s.items()))
    if args.ref_tag:
        both = ({r["index"] for r in results[args.tag]["problems"]}
                & {r["index"] for r in results[args.ref_tag]["problems"]})
        a, b = strata(results[args.tag]["problems"], both), strata(results[args.ref_tag]["problems"], both)
        report["paired"] = {k: {"problems": a[k]["problems"], "nll": {args.tag: a[k]["nll"], args.ref_tag: b[k]["nll"]},
                                "nll_diff": a[k]["nll"] - b[k]["nll"]} for k in a}
        print("paired: " + "; ".join(f"{k} {v['problems']} problems, NLL {args.tag} - {args.ref_tag} "
                                       f"{v['nll_diff']:+.4f}" for k, v in report["paired"].items()))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {out}")
    return report


if __name__ == "__main__":
    main()
