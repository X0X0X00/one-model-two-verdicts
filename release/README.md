# Released data (per-problem eval counts, chance rates, trace pairs)

These files support checks of the original preprint's evaluation results ([arXiv:2612.19439](https://arxiv.org/abs/2612.19439))
without the model checkpoints. They include per-problem counts, run metadata (`tags.csv`), exact chance rates and
paired base/GRPO traces. The revised manuscript's per-trajectory outputs are not included; see
[Data](../README.md#data) for the release scope. The data files are written by `scripts/export_release_data.py`
(rerun it to refresh); do not edit them by hand.

## `tags.csv`: one row per evaluated model and setting

`tag` (file name under `counts/`), `split` (`fixed` = the 745-problem dev split in `splits/countdown_eval.jsonl`;
`target_swap` = the same numbers with another target, `splits/countdown_eval_swap.jsonl`; `fresh` = the confirmation
split `splits/countdown_fresh.jsonl`); fresh-split tags are under `counts/fresh/`, `model_run` (training run, or `Qwen3-0.6B` / `Qwen3-1.7B` for a base model),
`step` (checkpoint; 0 = base), `prompt_style` (`reason`, `direct` = answer-only, `persist`, `shot`), `n` (samples per
problem), decoding (`temperature`, `top_p`, `max_tokens`), `eval_seeds`, and `pooled_from` (an `-n2048` / `-n1024`
tag is several eval seeds of one model added together).

## `counts/<tag>.csv`: one row per problem

`index` (problem id in the split file), `n_nums` (3 or 4), `n`, `c_strict` / `c_lenient` (correct samples under the
strict and the lenient score), the strict outcome of every sample (`correct`, `wrong_value`, `div_by_zero`,
`wrong_numbers`, `malformed`, `no_answer`; they add up to `n`), `truncated` (samples cut by the token cap) and
`mean_tokens`. A sample is *valid* if its outcome is `correct`, `wrong_value` or `div_by_zero`.

Unbiased pass@k of one problem: `1 - C(n - c, k) / C(n, k)` (Chen et al. 2021), averaged over the problems of a number
count. The fixed split contains 245 three-number and 500 four-number problems; a proportional draw would include 255
four-number problems. To account for this oversampling, `scripts/passk_report.py` uses 245 : 255 stratum weights by
default for means, fractions, curves and confidence intervals over "all"; `--all-weights problems` gives each problem
equal weight. Summary counts are not reweighted. The original preprint limits claims to k <= n/2.

Spot-check targets (4-number problems, pooled n = 2048, from these files; the paper quotes the lenient score):

| tag | lenient pass@1 | pass@128 | pass@1024 | strict pass@1 |
|---|---|---|---|---|
| `base-n2048` | 0.166 | 0.587 | 0.743 | 0.100 |
| `main-400-n2048` | 0.422 | 0.768 | 0.862 | 0.422 |
| `direct-base-n2048` | 0.025 | 0.285 | 0.360 | 0.025 |
| `direct-400-n2048` | 0.117 | 0.139 | 0.140 | 0.117 |

In [the base model counts](counts/base-n2048.csv), problem 19206 has 6 lenient successes in 2,048 samples.
Its pass@1 is 6 / 2048 = 0.0029 and its pass@128 is 1 − C(2042, 128) / C(2048, 128) ≈ 0.321.
Averaging the two estimates separately over the 500 rows with `n_nums` = 4 gives 0.166 and 0.587.

## `nulls/<split>.csv`: exact target-blind chance per problem

`uniform_hits / uniform_total` = the share of all fully parenthesized expressions over the problem's numbers that
hit the target (`uniform_rate`); `template_rate` = the chance that the train-fitted template sampler hits it in one
draw; `greedy_k` = the position of the first hitting template in the fixed greedy list. A guesser's pass@k is
`1 - (1 - rate)^k`; the greedy list covers a problem at k >= `greedy_k`.

## `qualitative/trace_pairs.md`

Base and GRPO step-400 completions on the same problems, with the model named.
