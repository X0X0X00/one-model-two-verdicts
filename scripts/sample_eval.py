#!/usr/bin/env python
"""Draw n samples per eval problem from one model and score them with the verifier.

python scripts/sample_eval.py --model $GRPO_PASSK_DATA/models/Qwen3-0.6B --tag base --n 256
python scripts/sample_eval.py --model $GRPO_PASSK_DATA/runs/main/checkpoint-400 --tag main-400 --n 256
python scripts/sample_eval.py ... --temperature 1.0 --top-p 1.0 --tag base-t1      # sensitivity check
python scripts/sample_eval.py ... --n 2048 --indices-file gained.json --tag main-400-gained   # resample a subset
python scripts/sample_eval.py ... --eval-file splits/countdown_eval_swap.jsonl --tag base-swap   # target-swap twins
(scripts/eval_run.py runs this once per checkpoint of a training run.)

Writes $GRPO_PASSK_DATA/evals/<tag>/counts.json (correct count c per problem, strict and lenient; what
passk_report.py reads; plus the versions, prompt and sampling settings) and samples.jsonl.gz (every completion with
its strict and lenient outcome, token length and whether it hit --max-tokens). counts.json is written last and
atomically: its presence means the eval finished.

--eval-file samples another problem file than the fixed eval split (scripts/make_target_swap.py writes one). Its rows
may reuse the split's indices for other problems, so counts.json records the path and sha256 of the file that was
sampled, and the analysis scripts that look problems up by eval index refuse a tag sampled on another file.

Sampling is set in full here: top-k is off (0) and min-p is 0, because Qwen3's generation_config.json says top_k=20,
which would cap coverage at large k. The stop tokens are the eos ids of the --tokenizer directory's
generation_config.json (Qwen3-0.6B: <|im_end|> and <|endoftext|>), passed explicitly to both backends, and vLLM reads
its generation config from that directory too, so a training checkpoint's own file cannot change where sampling stops.
Every model runs in bf16, including fp32 training checkpoints, so base and trained models are sampled alike.
--backend hf (transformers on CPU) exists only for tests with a tiny model.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer, GenerationConfig

from grpo_passk.countdown import (CORRECT, DEFAULT_PROMPT, EVAL_SPLIT, OUTCOMES, PROMPTS, build_messages, load_eval,
                                  verify)

PROMPT_ROOM = 256  # vLLM max_model_len = max_tokens + this; eval prompts are 84-238 tokens ("shot" is the longest)


def parse_args(argv=None):
    data = Path(os.environ["GRPO_PASSK_DATA"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="name of the output directory under evals/")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--prompt-style", choices=sorted(PROMPTS), default=DEFAULT_PROMPT)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=str(data / "models" / "Qwen3-0.6B"),
                    help="tokenizer and stop tokens (generation_config.json) of the base model")
    ap.add_argument("--eval-file", default=str(EVAL_SPLIT),
                    help="JSONL of problems (index, nums, target) to sample; default: the fixed eval split")
    ap.add_argument("--indices-file", help="JSON list of eval indices: sample only these problems")
    ap.add_argument("--limit", type=int, help="first N eval problems only (tests)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--output-root", default=str(data / "evals"))
    return ap.parse_args(argv)


def checkpoint_step(model):
    """N for a .../checkpoint-N directory, else None."""
    m = re.fullmatch(r"checkpoint-(\d+)", Path(model).resolve().name)
    return int(m.group(1)) if m else None


def stop_token_ids(tokenizer_dir):
    eos = GenerationConfig.from_pretrained(tokenizer_dir).eos_token_id
    if eos is None:
        raise SystemExit(f"{tokenizer_dir}/generation_config.json has no eos_token_id")
    return [eos] if isinstance(eos, int) else list(eos)


def select_problems(problems, indices_file=None, limit=None):
    """The eval problems listed in indices_file (all if None), in eval split order, then the first `limit`."""
    if indices_file:
        wanted = set(json.loads(Path(indices_file).read_text()))
        unknown = wanted - {p["index"] for p in problems}
        if unknown:
            raise SystemExit(f"{indices_file}: {len(unknown)} indices are not in the eval split, "
                             f"e.g. {sorted(unknown)[:5]}")
        problems = [p for p in problems if p["index"] in wanted]
    return problems[:limit]


def prompt_ids(tokenizer, problems, style=DEFAULT_PROMPT):
    texts = [tokenizer.apply_chat_template(build_messages(p["nums"], p["target"], style), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for p in problems]
    return [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]


def sample_vllm(args, prompts, stop_ids):
    """[(text, num_tokens, truncated)] * n for each prompt. A stop token sampled as the last allowed token is not a
    truncation, so this is vLLM's finish reason, not num_tokens >= max_tokens."""
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(model=args.model, tokenizer=args.tokenizer, generation_config=args.tokenizer, dtype="bfloat16",
              seed=args.seed, max_model_len=args.max_tokens + PROMPT_ROOM,
              gpu_memory_utilization=args.gpu_memory_utilization)
    params = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=0, min_p=0.0,
                            repetition_penalty=1.0, max_tokens=args.max_tokens, stop_token_ids=stop_ids)
    outputs = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids in prompts], params)
    return [[(o.text, len(o.token_ids), o.finish_reason == "length") for o in out.outputs] for out in outputs]


def sample_hf(args, prompts, tokenizer, stop_ids):
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    stop = torch.tensor(stop_ids)
    results = []
    for ids in prompts:
        x = torch.tensor([ids])
        with torch.no_grad():
            out = model.generate(x, attention_mask=torch.ones_like(x), do_sample=True, temperature=args.temperature,
                                 top_p=args.top_p, top_k=0, min_p=None, repetition_penalty=1.0,
                                 max_new_tokens=args.max_tokens, num_return_sequences=args.n,
                                 eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
        samples = []
        for c in out[:, len(ids):]:
            ends = torch.isin(c, stop).nonzero()
            n = int(ends[0]) + 1 if len(ends) else len(c)  # counts the stop token, as vLLM does
            samples.append((tokenizer.decode(c[:n], skip_special_tokens=True), n, not len(ends)))
        results.append(samples)
    return results


def score(problem, completions):
    """(row for counts.json, record for samples.jsonl.gz) of one problem, with strict and lenient outcomes."""
    texts, lengths, truncated = map(list, zip(*completions))
    strict = [verify(t, problem["nums"], problem["target"]) for t in texts]
    lenient = [verify(t, problem["nums"], problem["target"], lenient=True) for t in texts]
    mix, mix_lenient = Counter(strict), Counter(lenient)
    row = {"index": problem["index"], "n_nums": len(problem["nums"]), "c": mix[CORRECT],
           "c_lenient": mix_lenient[CORRECT], "outcomes": {o: mix[o] for o in OUTCOMES},
           "outcomes_lenient": {o: mix_lenient[o] for o in OUTCOMES},
           "mean_tokens": sum(lengths) / len(lengths), "truncated": sum(truncated)}
    record = {"index": problem["index"], "completions": texts, "lengths": lengths, "truncated": truncated,
              "outcomes": strict, "outcomes_lenient": lenient}
    return row, record


def environment(backend):
    """Versions and hardware that can change samples (call after sampling: it touches CUDA)."""
    import torch
    import transformers

    env = {"torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")}
    if backend == "vllm":
        import vllm
        env["vllm"] = vllm.__version__
    return env


def eval_split(path):
    """What counts.json records about the problem file that was sampled."""
    path = Path(path).resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_meta(args, problems, stop_ids):
    subset = None
    if args.indices_file or args.limit is not None:
        subset = {"indices_file": args.indices_file and str(Path(args.indices_file).resolve()), "limit": args.limit,
                  "indices": [p["index"] for p in problems]}
    return {"model": str(Path(args.model).resolve()), "checkpoint_step": checkpoint_step(args.model),
            "tokenizer": str(Path(args.tokenizer).resolve()), "n": args.n,
            "prompt": {"style": args.prompt_style, "template": PROMPTS[args.prompt_style], "enable_thinking": False},
            "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": 0, "min_p": 0.0,
                         "max_tokens": args.max_tokens, "max_model_len": args.max_tokens + PROMPT_ROOM,
                         "stop_token_ids": stop_ids, "seed": args.seed, "backend": args.backend},
            "environment": environment(args.backend),
            "eval_split": eval_split(args.eval_file),
            "subset": subset}


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_root) / args.tag
    if (out_dir / "counts.json").exists():
        raise SystemExit(f"{out_dir} already has counts.json; pick another --tag")

    problems = select_problems(load_eval(args.eval_file), args.indices_file, args.limit)
    if not problems:
        raise SystemExit("no eval problems selected")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    stop_ids = stop_token_ids(args.tokenizer)
    prompts = prompt_ids(tokenizer, problems, args.prompt_style)
    if max(map(len, prompts)) > PROMPT_ROOM:
        raise SystemExit(f"a prompt has {max(map(len, prompts))} tokens, more than the {PROMPT_ROOM} reserved")
    if args.backend == "vllm":
        samples = sample_vllm(args, prompts, stop_ids)
    else:
        samples = sample_hf(args, prompts, tokenizer, stop_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with gzip.open(out_dir / "samples.jsonl.gz", "wt") as f:
        for p, completions in zip(problems, samples, strict=True):
            row, record = score(p, completions)
            rows.append(row)
            f.write(json.dumps(record) + "\n")

    meta = run_meta(args, problems, stop_ids) | {"problems": rows}
    tmp = out_dir / "counts.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1) + "\n")
    tmp.replace(out_dir / "counts.json")
    total = len(rows) * args.n
    print(f"wrote {out_dir}: {len(rows)} problems x {args.n} samples, "
          f"pass@1 {sum(r['c'] for r in rows) / total:.3f} (lenient {sum(r['c_lenient'] for r in rows) / total:.3f}), "
          f"solved at least once {sum(r['c'] > 0 for r in rows)}")


if __name__ == "__main__":
    main()
