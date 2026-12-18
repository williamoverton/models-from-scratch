# Waltzer nano-model experiments

**Question:** Which looping design produces the best continuations on one RTX 2080, with fewer than 60 million trainable parameters? A model that has simply seen more text is not evidence for its architecture.

**Window:** 18 December 2026 22:47 to 22 December 2026 22:47 UTC. Local data and checkpoints stay out of Git. All new runs use the existing eight-source 32K packs. No external training or judging service.

## Starting point · 18 December

At `39a5cf9b9a`, the original run had reached step 76,000 (182.4M nominal targets, validation loss 3.20707, 29 skipped FP16 attempts, no service restarts). I copied both the full optimizer checkpoint and best weights to `trained-models/waltzer-rd-20261218/baseline/start-{latest,best}.pt`. Both describe step 76,000. The original run remains separate from the trials.

The baseline has 53,676,477 parameters. Three blocks run once, eight run twice, then three run once. The model reads pass one's global context and a 128-position local history on pass two. See [cross-loop attention](design-log/2026-12-18-waltzer-cross-loop-attention.md) and [the vocabulary decision](design-log/2026-12-18-waltzer-mixed-vocabulary.md). The old 8K-tokenizer runs are not controls. Their validation excerpts and token boundaries differ.

Loss has been falling, but at 168M targets the sample about Nottinghamshire drifted from implausible elevation units to animal species and rivers. A smoother loss curve is not enough. I want to know whether the model can preserve the subject, keep facts straight within a prompt, and avoid repeating itself.

## How to read the trials

- Keep the tokenizer, 800-token context, data order, seed, batch, learning-rate schedule, and validation rows fixed for matched runs. Compare both **same number of targets** and **same active training time**. Time includes validation and checkpointing. Extra loops cost real time even when they barely change the parameter count.
- Check per-source and weighted validation cross-entropy, fixed-prompt generations, repetition, premature endings and paired context choices. A model cannot win by ending every continuation early. Read the samples: fewer repeated phrases do not establish coherence.
- Keep fresh prompts for confirmation. A small, single-seed screen can reject large regressions but cannot settle a close contest. Repeat promising comparisons before recommending a change. Keep the strongest recoverable checkpoints, not just the last checkpoint.
- An ordinary training run is open-ended. Only named research trials use explicit evaluation boundaries. A stopped trial can continue with its original optimizer and data cursor.

### Fixed evaluation protocol

`uv run --locked python -m pretraining.trial score CHECKPOINT` stores the raw evidence beside each checkpoint. At each evaluation:

1. Sample 12 prompts twice (seeds 42 and 1729, up to 96 new tokens). Use the normal preview sampler: temperature 0.9, top 50 then nucleus 0.95, a 1.15 penalty over 128 generated tokens. Count repeated token four-grams within each sample, short completions under 16 tokens and EOD. Inspect factual prose, stories, explanations, categories and entity tracking.
2. Ask 64 two-choice questions about facts supplied in the prefix. Swap the assignments and require both to be right for a pair to pass. Compare whole-answer log probabilities. Always picking the same room number cannot pass a pair.
3. Score 512 real passages (64 per source). For each 256-token span, score the last 64 tokens twice, replacing the first 160 tokens with a different passage from the same source for the second score. Leave the immediately preceding 32 tokens intact. **Prefix gain** is shuffled minus real loss in nats/token. Positive means the more distant context helped on average; check absolute real loss too, since a model could be especially bad on splices. Exclude normal validation rows for both training seeds. This probe favours documents long enough to supply a continuous passage.

Periodic and confirmation prompts, names and passage rows are separate. These are held-out validation diagnostics, not a clean external benchmark. See [how to run a trial](src/waltzer/README.md#compare-architectures).

## 18 December · Baseline and first screen

The original trainer stopped cleanly at 77,426 updates, leaving a resumable checkpoint in `trained-models/tool-calling/runs/waltzer-v1.1-54m`. Use **76,000**, not the stop step, for the comparison because we have the exact weights and validation at that step.

| Original two-pass baseline | Observed |
| --- | ---: |
| Validation loss at steps 12k / 42k / 76k | 3.92839 / 3.39388 / 3.20707 |
| Active training seconds at those steps | 2,014 / 7,002 / 12,652 |
| Correct context choices at 76k | 31/64 |
| Both assignments correct | 5/32 |
| Real suffix loss / distant-prefix gain | 2.80346 / 0.36145 nats |
| Real prefix beats shuffled | 496/512 |
| Duplicate four-grams / short samples | 0.72% / 0 of 24 |

Evidence: `baseline/periodic-76000.json` under the local research directory. The model uses distant context in ordinary text but struggles to bind a specific fact to the right person. In one continuation it turned a European robin into “an endangered fish”. Neither reptile list stayed on category. This is why we need more than a repetition count.

### Three passes · started 22:51 UTC

`three-s42-b3`: 53,684,685 parameters, 30 block applications instead of 22. Same eight-block core and 512 width. The third pass has separate write gates and, like pass two, queries the first pass's global history alongside its own local history. Train from scratch. First evaluation boundaries: 12k, 42k and 76k steps. Record active-time comparisons from `token_timing`, not just equal step counts. The extra 8,208 parameters are the third pass's residual gates. The first step validated, saved both checkpoints and fit with about 815 MiB free after preview.

## Research notes and hypotheses

**Does another pass pay for itself?** [Miles, BabyLM 2026](https://aclanthology.org/2026.babylm-main.41/) reported 1.3222 → 1.3175 bits/byte across three seeds on a 50M model with tied depth, without a clear downstream win. [Intra-Layer Recurrence](https://arxiv.org/html/2505.01855) found a small perplexity gain at 100M for more compute. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) uses three passes but different message routing. [GLM-5.4](https://z.ai/blog/glm-5.4) used continued training, not our from-scratch recipe. Test a trained third pass, not a third pass bolted onto an untrained gate.

**What needs to be repeated?** [Allocating Recurrent Compute](https://arxiv.org/abs/2608.18230) separates cross-position mixing from per-token feed-forward work. First isolate the number of short convolutions versus local attention layers while retaining the same two cross-loop reads. A separate wider, shallower model trades depth for token width at a similar total size. That last comparison changes several things and tests a package, not width alone.

**Working memory.** [Maglev](https://arxiv.org/abs/2608.02870) learns a recurrent history with a training-time teacher. [Latent recurrent thoughts](https://arxiv.org/abs/2609.01117) relies on a large frozen decoder. Neither result proves that a small autonomous state will help here. A useful test needs a state the model can write, retain and read without inserting tokens in the text, with no access to future tokens or another sequence's history.

**Multi-token prediction.** [Gloeckle et al.](https://proceedings.mlr.press/v235/gloeckle24a.html) train extra heads to predict future tokens. Training a head is not an inference speedup: proposals have to be verified, and rejected ones cost time. Compare training throughput, quality and draft agreement separately. Only claim a decoding speedup from measured end-to-end generation.

[BabyLM's 130M MTP study](https://aclanthology.org/2025.babylm-main.41.pdf) found task-dependent gains and roughly 10% extra training time. [The ACL curriculum paper](https://aclanthology.org/2025.acl-long.1243.pdf) found that reducing auxiliary training late could sacrifice draft acceptance. [Hyena Edge](https://www.liquid.ai/blog/convolutional-multi-hybrids-for-edge-devices) favoured about two-thirds convolution in a mobile search; [Nemotron-Flash](https://arxiv.org/html/2511.18890v1) found different depth optima at equal parameters versus equal latency. Different mixers and hardware make those hypotheses, not recipes for a 2080.
