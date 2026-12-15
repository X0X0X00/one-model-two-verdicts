# Fresh-split confirmation: registered before any sample was drawn (2026-11-24, ~01:00 CST)

Why: the fixed 745-problem split was also used for the pilot and every analysis decision, so its results are a
single-split study. This run re-tests the two headline verdicts on problems no model has seen and no analysis has used.

Split: `splits/countdown_fresh.jsonl` (`scripts/make_fresh_split.py --seed 20261124`): 245 three-number and 500
four-number problems, numbers uniform 1..99, target uniform 10..100, solvable, none in the training file. Its
number and target distributions and its exact guessing-floor hit rates match the fixed split and the training file
(mean number 43.7 / 44.9 / 44.6, mean 4-number floor hit rate 0.0040 / 0.0044 / 0.0044).

Models (weights unchanged): base Qwen3-0.6B; reasoning GRPO step 400 seed 0 (`runs/main-long/checkpoint-400`, byte-identical
to `runs/main/checkpoint-400` on HF) and seed 1 (`runs/main-s1-long/checkpoint-400`); answer-only GRPO step 400 seed 4
(`runs/direct-s4/checkpoint-400`; seeds 0 and 1 are deleted locally). Sampling exactly as on the fixed split: n 256
per eval seed, T 0.6, top-p 0.95, no top-k, 1024 tokens (reasoning) / 64 (answer-only); four eval seeds pooled to
n 1024 for the base and seed-0 models; T 1.0 / top-p 1.0 for one base and one seed-0 eval.

Confirmatory claims (4-number stratum, strict score, paired simultaneous band as in the paper, k <= n/2):
1. Reasoning GRPO (seed 0, pooled n 1024) is certified ahead of the base at every k <= 512, with no k at which the
   base is certified ahead. Also holds for seed 1 (n 256, k <= 128).
2. Answer-only GRPO (seed 4, pooled n 1024) has a certified crossover: ahead at k = 1, the base certified ahead from
   some k <= 128 on.
3. At T 1.0 the reasoning model (n 256) is certified ahead of the base at T 1.0 at every k <= 128.
A claim that fails is reported as failed, in the paper's main text.
