# One Model, Two Verdicts

When a model trained with Group Relative Policy Optimization (GRPO) solves more Countdown problems, where does the advantage appear? In the revised study, **the trained models led by 27.3 percentage points after one response and by 28.6 points after all retries** under a shared restart policy.

| Version | Question | Materials |
|---|---|---|
| [Revised manuscript](docs/paper_v4/) | How much of the gain on Qwen3-1.7B appears within the first response? | [Anonymous version, ICML 2027 format](docs/paper_v4/icml.tex) · [Signed version](docs/paper_v4/arxiv.tex) · [Tables](docs/paper_v4/tables/) · [Figures](docs/paper_v4/figures/) |
| [Original preprint](https://arxiv.org/abs/2612.19439) | How do output format and budget affect pass@k on Qwen3-0.6B relative to exact chance baselines? | [Manuscript](docs/paper/) · [Code](grpo_passk/) · [Evaluation data](release/) · [Reproduction instructions](#reproduce-original-paper) |

The original paper is public on arXiv. The revised manuscript is released only in this repository; it has not been posted to arXiv and has not been peer reviewed. The anonymous build uses the ICML 2027 style file unchanged, so its footer carries the template's standard submission notice; this does not mean the manuscript is under review.

## Most of the GRPO Gain on Countdown Appears Before the First Retry

Suppose a model asked to make 24 first writes an expression worth 29. It can try another expression within the same response, or it can submit 29 and wait for a controller to request a new response. Only the second path uses an external retry. Because pass@k counts complete responses, we examine the candidates inside each response as well as the final submission.

**Evaluation design.** Qwen3-1.7B and three GRPO-trained checkpoints each receive two trials on each of 128 four-number problems. The main comparison uses the compact training prompt with thinking disabled and an allowance of 8,192 output tokens per problem and trial.

| Procedure | Call limit | Context after a rejected submission |
|---|---|---|
| Native | One call, up to 8,192 tokens | The trial ends |
| Restart | Up to 2,048 tokens per call | The problem alone |
| History | Up to 2,048 tokens per call | The problem and up to four filtered failed responses |

Restart and History share the first response for each checkpoint, problem and repetition. Both stop at strict success or budget exhaustion. We average the three trained checkpoints equally and report differences from the base model in percentage points.

| Success measure | Base | GRPO | Gap (95% interval) |
|---|---:|---:|---:|
| After the shared first response | 21.9% | 49.2% | +27.3 [21.2, 33.6] |
| End of Restart | 36.7% | 65.4% | +28.6 [20.8, 37.0] |
| End of History | 26.6% | 60.4% | +33.9 [25.7, 42.4] |

Gaps use unrounded rates. The first-response interval is pointwise. The final intervals are simultaneous 95% intervals for the two procedure gaps and their difference. History lowered strict success for both groups. The estimated change in the gap was +5.2 points [−1.3, 12.0].

**Inside the first response.** In an exploratory breakdown of Restart successes, the largest difference occurred when the first candidate missed, a later candidate reached the target before submission and the response ended in strict success. This sequence occurred in 14.5% of all base trajectories and 38.0% of trained trajectories, a gap of +23.6 points [16.9, 30.2]. The gap in first-candidate accuracy alone was +2.73 points [−1.30, 6.77]. An exploratory check on 372 other problems in the response archive showed a similar pattern.

**Fixed inputs and prompting.** Three probes give each checkpoint identical inputs. A separate single-call experiment checks how sensitive the comparison is to the prompting protocol.

| Probe | Result |
|---|---|
| Same incorrect draft | Strict success fell from 12.5% to 3.6% for Base and from 46.1% to 35.4% for GRPO. The difference in changes was −1.8 points [−7.7, 4.2]. |
| Four rejected expressions | The trained models had higher target specificity by 5.8 points [3.5, 8.2]. |
| Fixed candidate list | The decision score rose by 7.3 points [4.0, 10.5]. Missing or uninterpretable choices fell by 5.66 points. |
| Single-call evaluation on a separate set of 128 problems | The gap was +37.0 points with thinking disabled and +7.4 [2.7, 11.3] with four-fold cross-validation. Each checkpoint selected a protocol on three folds and used it on the remaining fold. |

## Original pass@k study

The [original paper](https://arxiv.org/abs/2612.19439) compares Qwen3-0.6B before and after GRPO training with either answer-only or reasoning prompts. Base and trained models are decoded identically. The main comparisons pool eight evaluation seeds into 2,048 samples per problem and report simultaneous pass@k bands. Exact target-blind guessing curves provide a reference for coverage at large k.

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
│   ├── plot_passk.py               # PNG figures from one passk_report.py report
│   ├── export_release_data.py      # writes release/
│   ├── push_hf.py                  # uploads runs and evals to a Hugging Face repo
│   └── smoke_test.py               # CPU check of the whole pipeline on a tiny random model
├── splits/                     # fixed eval split, its target-swap twins and the fresh confirmation split
├── release/                    # per-problem counts, chance rates and trace pairs (see release/README.md)
├── docs/
│   ├── paper/                      # original paper: LaTeX source of the arXiv version, with generated/ and figures/
│   ├── paper_v4/                   # revised study: icml.tex (anonymous) and arxiv.tex (signed) over a shared body/
│   ├── fresh_split_prereg.md       # registration of the confirmation on the fresh split
│   ├── confirmatory_endpoints.json # the confirmatory family used by seed_report.py --endpoints
│   └── annotation_guide.md         # instructions for the extractor-validation annotation
├── tests/                      # unit tests (pytest)
├── env/                        # requirements.txt (top-level pins) and requirements-lock.txt (all packages)
├── LICENSE                     # Apache-2.0
└── README.md
```

## Environment

These pins are for the original paper's code. `env/requirements.txt` has the top-level pins and `env/requirements-lock.txt` all packages.

| Package | Version |
|---|---|
| Python | 3.12 |
| torch | 2.11.0 (CUDA 13.0, driver >= 580) |
| vLLM | 0.24.0 |
| TRL | 1.17.1 |
| transformers | 5.9.0 |
| accelerate / peft / datasets | 1.15.0 / 0.21.2 / 5.1.0 |

```bash
git clone https://github.com/X0X0X00/one-model-two-verdicts.git
cd one-model-two-verdicts
scripts/bootstrap.sh                 # .venv from the lock file (PYTHON=/path/to/python3.12 to choose the interpreter)
source .venv/bin/activate
export PYTHONPATH=$PWD               # makes grpo_passk importable
export GRPO_PASSK_DATA=/path/to/data # models, runs, evals and analysis outputs; set it before running the Python scripts
python scripts/fetch_assets.py       # pinned models and datasets into $GRPO_PASSK_DATA
pytest                               # unit tests
python scripts/smoke_test.py         # CPU: the whole pipeline on a tiny random model
```

## Data

**Original release.** The [data guide](release/README.md) documents the columns and gives reference values for pass@k.

- [Fixed evaluation split](splits/countdown_eval.jsonl) contains 245 three-number and 500 four-number problems.
- [Target-swap split](splits/countdown_eval_swap.jsonl) changes the target while keeping the same numbers for 716 problems (sha256 `f127a9295c8f0a9c49a42593845d75144961cb6aacbad9a7ec6b88ab6c84fdfa`).
- [Fresh split](splits/countdown_fresh.jsonl) contains 745 problems generated after training for a [preregistered check](docs/fresh_split_prereg.md).
- [Per-problem counts](release/counts/) include strict and lenient successes, failure types, truncation and output lengths. The release also provides [chance rates](release/nulls/) and [paired traces](release/qualitative/trace_pairs.md).

**Revised manuscript.** The study draws on the 500 four-number problems of the fixed evaluation split above. Its new experiments use a panel of 454 of them; its response archive covers all 500, and the archive analyses that must stay disjoint from the main comparison use the other 372. For each problem, the second target comes from the target-swap split. The third is chosen so that the numbers of valid expressions reaching the three targets differ by at most a factor of two. The main comparison uses 128 problems from that panel. [Appendix A](docs/paper_v4/body/appendix.tex) describes the selection procedure.

The [revised manuscript directory](docs/paper_v4/) contains the manuscript and precomputed numbers, tables and figures. The new evaluation code and response archives are outside this release.

## Reproduce (original paper)

The reasoning and answer-only runs both start from Qwen3-0.6B.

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

| Topic | How |
|---|---|
| Training seeds | `--run-name main-s1 --seed 1`. Only the data order changes. |
| n = 2048 per problem | Pool eight n-256 eval seeds of one model with `pool_counts.py`. It refuses tags that differ in model, checkpoint, prompt, problem set or any sampling setting other than the seed (n may differ). Claims stop at k = n/2. |
| Ablations | `--beta 0.04` (KL), `--num-generations 16`, `--loss-type dapo` or `dr_grpo`, longer training, and Qwen3-1.7B. See `python scripts/train_grpo.py --help`. |
| Script inputs and outputs | Documented in each script's docstring and `--help`. |

## Building the manuscripts

For the [original paper](docs/paper/main.tex), run `latexmk -pdf main.tex` in `docs/paper/`. The scripts `scripts/paper_numbers.py`, `scripts/paper_tables.py`, `scripts/paper_figs.py` and `scripts/paper_trace.py` generate the files in `docs/paper/generated/` and `docs/paper/figures/`. With the environment above, run `python scripts/paper_numbers.py --check` from the repository root to check the original text for hard-coded results.

The [revised manuscript](docs/paper_v4/) has two entry files that share the body, tables, figures and bibliography. The repository includes both compiled bibliographies.

```bash
cd docs/paper_v4
latexmk -pdf icml.tex     # anonymous version, ICML 2027 format
latexmk -pdf arxiv.tex    # signed version
```

## Citing the original paper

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
