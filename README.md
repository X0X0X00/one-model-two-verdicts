# One Model, Two Verdicts

Code and data for the paper *One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines*. On Countdown with Qwen3-0.6B, we train with GRPO under two output formats (answer-only and a reasoning prompt), pair every trained model against the identically decoded base with simultaneous pass@k bands at n = 2048 samples per problem, and compare both against exact target-blind chance curves.

Paper: [arXiv:2612.19439](https://arxiv.org/abs/2612.19439)

> This repository contains the analysis library (`grpo_passk/`), the training, sampling and analysis scripts (`scripts/`), the fixed evaluation splits (`splits/`), per-problem evaluation counts and chance rates for every reported model (`release/`), the paper's LaTeX source with its generated numbers, tables and figures (`docs/paper/`), and unit tests (`tests/`).

---

## Layout

```
one-model-two-verdicts/
├── grpo_passk/                 # analysis library
│   ├── countdown.py                # prompts, verifier, reward, split helpers
│   ├── floor.py                    # exact uniform-guessing floor
│   ├── templates.py                # target-blind template nulls
│   ├── passk.py                    # unbiased pass@k, simultaneous bands, crossovers, above-chance tests
│   ├── attempts.py                 # candidate expressions inside a reasoning trace
│   ├── search.py                   # first-hit curves; persistence / proposal split of the search in a sample
│   ├── pooling.py, evalset.py      # eval seeds of one setting pooled in memory
│   ├── inference.py                # t quantiles, exact tests, Holm and BH (no scipy)
│   └── paper.py                    # input layer of the paper pipeline
├── scripts/
│   ├── bootstrap.sh                # builds .venv from env/requirements-lock.txt
│   ├── fetch_assets.py             # models and datasets at pinned revisions into $GRPO_PASSK_DATA
│   ├── make_split.py, make_fresh_split.py, make_target_swap.py   # the splits in splits/
│   ├── guessing_floor.py, template_prior.py, template_null.py    # exact chance curves
│   ├── train_grpo.py               # GRPO training (TRL + vLLM); continue_from.sh resumes from a checkpoint
│   ├── sample_eval.py, eval_run.py # sampling evaluations of a base model / of a run's checkpoints
│   ├── passk_report.py, pool_counts.py, seed_report.py, reach_report.py   # pass@k comparisons and seeds
│   ├── analyze_attempts.py, decompose.py, search_decompose.py, search_diversity.py   # what changes inside a sample
│   ├── cap_curve.py, exchange_rate.py, dynamics.py, transition_split.py, direct_shapes.py,
│   │   compute_matched.py, target_swap.py, nll_report.py, base_logprob.py   # budget, format and robustness analyses
│   ├── annotation_sample.py, annotation_score.py   # validation of the candidate extractor
│   ├── paper_numbers.py, paper_tables.py, paper_figs.py, paper_trace.py, trace_pair_facts.py   # the paper's numbers, tables, figures
│   ├── export_release_data.py      # writes release/
│   ├── push_hf.py                  # uploads runs and evals to a Hugging Face repo
│   └── smoke_test.py               # CPU check of the whole pipeline on a tiny random model
├── splits/                     # fixed eval split, its target-swap twins and the fresh confirmation split
├── release/                    # per-problem counts, chance rates and trace pairs (see release/README.md)
├── docs/
│   ├── paper/                      # LaTeX source of the arXiv version (main.tex), with generated/ and figures/
│   ├── fresh_split_prereg.md       # registration of the confirmation on the fresh split
│   ├── confirmatory_endpoints.json # the confirmatory family used by seed_report.py --endpoints
│   └── annotation_guide.md         # instructions for the extractor-validation annotation
├── tests/                      # unit tests (pytest)
├── env/                        # requirements.txt (top-level pins) and requirements-lock.txt (all packages)
├── LICENSE                     # Apache-2.0
└── README.md
```

## Environment

| Package | Version |
|---|---|
| Python | 3.12 |
| torch | 2.11.0 (CUDA 13.0, driver >= 580) |
| vLLM | 0.24.0 |
| TRL | 1.17.1 |
| transformers | 5.9.0 |
| accelerate / peft / datasets | 1.15.0 / 0.21.2 / 5.1.0 |

`env/requirements.txt` has the top-level pins and `env/requirements-lock.txt` all packages.

```bash
git clone https://github.com/X0X0X00/one-model-two-verdicts.git
cd one-model-two-verdicts
scripts/bootstrap.sh                 # .venv from the lock file (PYTHON=/path/to/python3.12 to choose the interpreter)
source .venv/bin/activate
export PYTHONPATH=$PWD               # makes grpo_passk importable
export GRPO_PASSK_DATA=/path/to/data # models, runs, evals and analysis outputs; set it, the scripts' default is our machine's path
python scripts/fetch_assets.py       # pinned models and datasets into $GRPO_PASSK_DATA
pytest                               # unit tests
python scripts/smoke_test.py         # CPU: the whole pipeline on a tiny random model
```

## Data

- `splits/countdown_eval.jsonl`: the fixed 745-problem evaluation split (245 three-number and 500 four-number problems); `python scripts/make_split.py` only checks that it is unchanged.
- `splits/countdown_eval_swap.jsonl`: 716 target-swap twins (same numbers, another target), for the test of whether a model reads the target.
- `splits/countdown_fresh.jsonl`: 745 problems generated after training, on which the three headline claims were registered (`docs/fresh_split_prereg.md`) and tested again.
- `release/`: for every evaluated model and setting, per-problem correct counts under the strict and the lenient score, failure types, truncation and length (`counts/`), the exact target-blind chance rates of every problem (`nulls/`), and base vs. GRPO trace pairs (`qualitative/`). `release/README.md` documents the columns and gives spot-check values.

## Reproduce

The main runs (reasoning prompt and answer-only), each from Qwen3-0.6B:

```bash
python scripts/guessing_floor.py     # exact uniform-guessing chance per problem (seconds)
python scripts/template_prior.py     # target-blind template sampler fitted on training problems (seconds)

python scripts/sample_eval.py --model $GRPO_PASSK_DATA/models/Qwen3-0.6B --tag base                     # reasoning prompt, T 0.6, n 256
python scripts/sample_eval.py --model $GRPO_PASSK_DATA/models/Qwen3-0.6B --tag base-s1 --seed 1         # second eval seed
python scripts/sample_eval.py --model $GRPO_PASSK_DATA/models/Qwen3-0.6B --tag base-t1 --temperature 1.0 --top-p 1.0
python scripts/sample_eval.py --model $GRPO_PASSK_DATA/models/Qwen3-0.6B --tag direct-base --prompt-style direct --max-tokens 64

python scripts/train_grpo.py --run-name main                                                  # reasoning prompt, 400 steps
python scripts/train_grpo.py --run-name direct --prompt-style direct --max-completion-length 64   # answer-only
python scripts/eval_run.py --run-dir runs/main --steps 50 100 200 400 --n 256

python scripts/passk_report.py --base base --base2 base-s1 --kernel-base base-t1 \
    --models main-50 main-100 main-200 main-400 --out $GRPO_PASSK_DATA/analysis/main.json
python scripts/analyze_attempts.py --tags base main-50 main-100 main-200 main-400
```

- Training seeds: `--run-name main-s1 --seed 1` (only the data order changes).
- n = 2048 per problem: eight n-256 eval seeds of one model pooled with `pool_counts.py` (it refuses tags that differ in anything but the seed). Claims stop at k = n/2.
- Ablations: `--beta 0.04` (KL), `--num-generations 16`, `--loss-type dapo` or `dr_grpo`, longer training, and Qwen3-1.7B; see `python scripts/train_grpo.py --help`.
- Every script documents its inputs and outputs in its docstring and `--help`.

## Paper

`docs/paper/main.tex` is the LaTeX source of the arXiv version; its numbers, tables and figures come from `scripts/paper_numbers.py`, `scripts/paper_tables.py` and `scripts/paper_figs.py` (outputs in `docs/paper/generated/` and `docs/paper/figures/`). `python scripts/paper_numbers.py --check` verifies that the text contains no hand-typed numbers. The bibliography is in `refs.bib`, and `main.bbl` is included, so `pdflatex main` builds the paper without BibTeX.

## Citation

```bibtex
@misc{zhang2026onemodel,
  title         = {One Model, Two Verdicts: When {GRPO} Sharpens and When It Expands, Measured Against Exact Luck Baselines},
  author        = {Zhang, Zhenhao and Fan, Hancen and Yang, Xinyi},
  year          = {2026},
  eprint        = {2612.19439},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

Apache-2.0 (see `LICENSE`).
