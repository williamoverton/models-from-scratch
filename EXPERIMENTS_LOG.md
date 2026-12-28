# Waltzer nano-model experiments

**Selected model:** [Waltzer v1.1](src/waltzer/README.md) is the model called `read-copy` in these experiments. See [the one-billion-position comparison](#23-december--base-and-copy-at-one-billion-positions) and [the decision](design-log/2026-12-23-waltzer-v1-1-copy-head.md). The shortlist and trial names below describe the experiments as run.

**Question:** Which two general-purpose looping base models below 60 million trainable parameters should we try on a larger GPU? They must work on the RTX 2080. Judge language across domains, coherence, reasoning, use of changing context and learning per hour. Test whether separate copies can learn to use unfamiliar tools from their definitions. We're not training a fixed toolbox into the base or delivering a finished chat model.

**Window:** 18 December 2026 22:47 to 22 December 2026 22:47 UTC (four days). Local data and checkpoints stay out of Git. Matched runs use the existing eight-source 32K packs; 64K has separate packs and matched-text evaluation. No external training or judging service.

## Two candidates for the larger GPU

**Take `read-base` and `read-copy`.** Both are general-purpose, two-pass Waltzers trained on the RTX 2080. Start with standard for a task that needs to choose between plausible facts. Try copy alongside it for a task that needs to carry names and values across turns. They share the same trunk. Their one architectural difference is small enough that a future head-to-head run can tell us something.

| Same 76,000 updates · seed 42 · 182.0M scored targets | Standard | With copy |
|---|---:|---:|
| Parameters | 53,678,525 | 53,744,638 |
| Active training minutes | 229.5 | 231.3 |
| Validation loss, lower is better | 3.1900 | **3.1329** |
| Story endings exactly right / 4,869 | 540 | **804** |
| Of 826 endings with a new word | 2 | 3 |
| Both science questions right in both passage orders / 367 | **63** | 7 |
| Fresh topical first item after a literal trailing space / 32 | 0 | 0 |
| After basic lessons: correct city / 32 | 23 | **30** |
| Both answers right when a follow-up asks about another person / 64 | 2 | **39** |
| After instruction lessons: valid uppercase / correct meaning, of 48 | 48 / 24 | 48 / **33** |

The last three rows use separately trained assistant copies, not the base weights. These are **development results**, not estimates of production accuracy. [Selection evidence and limits](#22-december-2000-utc--freeze-the-architecture-shortlist) · [what the names mean](#how-to-read-the-trials) · [current evaluation commands](src/waltzer/docs/evaluation.md).

## Find an experiment

The notebook is chronological. To follow one question across several days:

- **How is the main 8K run doing?** [Checkpoint recovery and early reasoning](#23-december--the-main-8k-run), [RTX 2080 generation speed](#23-december--sampling-at-8k-on-the-rtx-2080) and [what changed over five billion tokens](#24-december--what-changed-over-five-billion-tokens).
- **Was it worth continuing to 10B?** [Validation by dataset, cost and recovery](#25-december--continuing-the-8k-run-to-10b-tokens) and [the matched tool-calling repeat](#25-december--tool-calling-after-10b-tokens).
- **Did the 5B base learn tool calls?** [Fine-tuning and the v1 comparison](#24-december--tool-calling-after-5325b-tokens) and [why menu order matters](#why-can-a-shuffled-menu-still-change-the-call).
- **Would reasoning practice help an assistant?** [Why compare it with lookup?](#proposed-pilot-reasoning-practice-or-more-direct-qa) · [10B post-training runs and results](#25-december--teaching-the-10b-base-to-answer-or-call).
- **Does a thinking step change the answer?** [Control tokens, counterfactuals and outcome rewards](#25-december--does-a-thinking-step-change-the-answer).

- **What changed in the loop?** [Pass conditioning](#19-december-0329-utc--keep-the-existing-gates-drop-extra-conditioning), [working memory](#20-december-1226-utc--working-memory-at-1008m-targets), [two versus three passes](#20-december-1955-utc--neither-removing-convolution-nor-adding-a-third-reader-pass-pays-off), [attention residuals](#20-december-1504-utc--default-to-attention-residuals-in-new-experiments) and [MTP](#20-december-2122-utc--verified-mtp-speed-at-1008m).
- **Where should the parameters go?** [Narrow centres](#19-december-0433-utc--more-small-layers-helped-context-not-yet-coherent-output), [wider edges](#20-december-0942-utc--wider-edges-at-1008m), [parallel branches](#19-december-2203-utc--close-the-parallel-comparison) and [convolution versus local attention](#21-december-1049-utc--the-original-and-all-three-local-attention-counts-at-76k).
- **Does compression buy better thinking?** [Four-token versus sixteen-token states](#20-december-1058-utc--the-hierarchy-uses-phrases-much-more-than-concepts), [same time versus same data](#21-december-1148-utc--the-hierarchy-is-still-ahead-by-time-not-by-exposure) and [the fresh equal-hour comparison](#21-december-1227-utc--pre-register-an-equal-hour-comparison).
- **How much text fits?** [Training a tokenizer on more text](#21-december-0046-utc--eight-times-the-tokenizer-sample), [the larger vocabulary after more training](#21-december-1746-utc--did-the-larger-vocabulary-just-need-more-exposure), [4K context on the 2080](#21-december-1921-utc--can-we-actually-use-4k-on-this-rtx-2080) and [browser download sizes](#21-december-1738-utc--what-would-a-browser-download-weigh).
- **Does the model track what happened?** [Story endings](#21-december-0725-utc--can-waltzer-finish-a-story-when-copying-is-not-enough), [moving objects](#21-december-1056-utc--a-model-can-retrieve-the-object-yet-ignore-the-trade), [changing plans](#21-december-1302-utc--actually-change-it-vs-i-considered-it) and [copying inside the hierarchy](#21-december-1448-utc--the-copy-enabled-hierarchy-at-1824m-targets).
- **Can it select relevant evidence?** [Reading protocol](#21-december-2252-utc--can-the-base-pick-the-relevant-passage), [training overlap](#21-december-2257-utc--is-the-faster-model-seeing-new-data) and [competing science passages](#21-december-2304-utc--the-blue-whale-or-a-virtual-image).
- **Can it learn to be an assistant?** [What we measure](#21-december--decision-criteria-before-the-extended-assistant-tests), [choosing versus spelling a tool name](#21-december-1321-utc--is-the-assistant-choosing-badly-or-just-misspelling-the-name), [problem-solving data](#21-december-1549-utc--more-qa-and-maths-improved-those-sources-not-tool-use) and [why tool order matters](#21-december-1710-utc--the-first-description-can-pull-the-pointer-towards-the-second-name).

## Starting point · 18 December

At `39a5cf9b9a`, the original run had reached step 76,000 (182.4M nominal targets, validation loss 3.20707, 29 skipped FP16 attempts, no service restarts). I copied both the full optimizer checkpoint and best weights to `trained-models/waltzer-rd-20261218/baseline/start-{latest,best}.pt`. Both describe step 76,000. The original run remains separate from the trials.

The baseline has 53,676,477 parameters. Three blocks run once, eight run twice, then three run once. The model reads pass one's global context and a 128-position local history on pass two. See [cross-loop attention](design-log/2026-12-18-waltzer-cross-loop-attention.md) and [the vocabulary decision](design-log/2026-12-18-waltzer-mixed-vocabulary.md). The old 8K-tokenizer runs are not controls. Their validation excerpts and token boundaries differ.

Loss has been falling, but at 168M targets the sample about Nottinghamshire drifted from implausible elevation units to animal species and rivers. A smoother loss curve is not enough. I want to know whether the model can preserve the subject, keep facts straight within a prompt, and avoid repeating itself.

## How to read the trials

The short names below are experiment IDs, not model families. **“Reader” means a model with attention residuals.** It does not mean an encoder, a retrieval system or a separate component that reads documents.

- **Attention residuals (`read-`):** normal attention asks which earlier *tokens* matter. Attention residuals ask which earlier *layers* matter at this position. For example, `read-base` groups the eight shared blocks in pairs. After each pair, the model can put extra weight on updates from particular groups completed so far. It keeps the ordinary gated residual path. `read-base-carry` also offers the previous pass’s groups.
- **Standard, or flat:** the loop runs at every token position. `read-base`, `read-local` and `read-conv` have two, one and zero dedicated local attention layers per pass. All three keep cross-loop attention.
- **Hierarchical:** the model also works on shorter sequences of contextual representations. `hierarchy-phrase-read` uses attention residuals in its phrase loop. A “phrase” here is a position updated every four tokens, not necessarily a grammatical phrase.
- **Copy head, or pointer (`-copy`):** an extra way to predict the next token by selecting an earlier occurrence. It changes output probabilities. Attention residuals instead change the internal representation.

**Selection priority (19 December, Will):** prefer better language capability and faster learning over raw generation speed. Judge useful continuations, consistency when facts change, and prediction on unseen text together. Check how quickly each run reaches the same quality in targets **and** in active training time. Do not promote a fast model that loses the thread more often, or rule out a stronger model just because it decodes more slowly. Use inference speed to break close quality ties, especially when its gain costs little or nothing. No single validation number, repetition rate or synthetic question set measures intelligence.

- Keep the tokenizer, 800-token context, data order, seed, batch, learning-rate schedule, and validation rows fixed for matched runs. Compare both **same number of targets** and **same active training time**. Time includes validation and checkpointing. Extra loops cost real time even when they barely change the parameter count.
- Check per-source and weighted validation cross-entropy, fixed-prompt generations, repetition, premature endings and paired context choices. A model cannot win by ending every continuation early. Read the samples: fewer repeated phrases do not establish coherence.
- Keep fresh prompts for confirmation. Use one training seed (42) per architecture, per Will's 19 December decision. A single-seed screen can reject large regressions but cannot settle a close contest. Keep the strongest recoverable checkpoints, not just the last checkpoint.
- An ordinary training run is open-ended. Only named research trials use explicit evaluation boundaries. A stopped trial can continue with its original optimizer and data cursor.

### Fixed evaluation protocol

`uv run --locked python -m pretraining.trial score CHECKPOINT` stores the raw evidence beside each checkpoint. At each evaluation:

1. Sample 12 prompts twice (seeds 42 and 1729, up to 96 new tokens). Use the normal preview sampler: temperature 0.9, top 50 then nucleus 0.95, a 1.15 penalty over 128 generated tokens. Count repeated token four-grams within each sample, short completions under 16 tokens and EOD. Inspect factual prose, stories, explanations, categories and entity tracking.
2. Ask 64 two-choice questions about facts supplied in the prefix. Swap the assignments and require both to be right for a pair to pass. Compare whole-answer log probabilities. Always picking the same room number cannot pass a pair.
3. Score 512 real passages (64 per source). For each 256-token span, score the last 64 tokens twice, replacing the first 160 tokens with a different passage from the same source for the second score. Leave the immediately preceding 32 tokens intact. **Prefix gain** is shuffled minus real loss in nats/token. Positive means the more distant context helped on average; check absolute real loss too, since a model could be especially bad on splices. Exclude normal validation rows for both training seeds. This probe favours documents long enough to supply a continuous passage.

Periodic and confirmation prompts, names and passage rows are separate. These are held-out validation diagnostics, not a clean external benchmark. See [how to run a trial](src/waltzer/docs/evaluation.md#score-a-short-trial).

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

### Memory, MTP and validation workspace · 18 December

- `memory` inserts a working-memory block between the two halves of the repeated core. Inspired by [Gated Slot Attention](https://proceedings.neurips.cc/paper_files/paper/2024/file/d3f39e51f5f634fb16cc3e658f8512b9-Paper-Conference.pdf), but deliberately simpler than [GSA-2](https://arxiv.org/abs/2610.02816): each token proposes a vector and eight write strengths. Each slot keeps `(1 − write) × old + write × proposal`. A query reads a weighted sum, then a gate chooses how much to add. Initial retention times run from 4 to 256 positions. The initial vectors are trainable; no extra vocabulary IDs or forced memory tokens. Two 2 KiB states per sequence, one per pass. State resets with a new sequence, not at each packed document boundary. Training computes the same recurrence in 32-token chunks, with FP32 accumulation.
- `mtp` keeps the regular next-token head. Following the [DeepSeek-V3 conditional approach](https://arxiv.org/abs/2412.19437), a small MLP sees the current hidden state plus the true next token and predicts the token after that. Unlike DeepSeek there is no extra attention layer. Reuse the embedding and vocabulary projection. Sample one position in eight to control memory. Optimize next-token loss plus 0.2 times auxiliary loss. Next-token validation and ordinary generation never get the teacher. Measure top-one agreement over the real suffixes as a screening statistic, not a speed claim.
- At update 500 of `three` the CUDA allocator retried a mapping at validation with only 155 MiB free. No update failed. Changed validation to project the same hidden states one row at a time, reducing peak FP32 vocabulary workspace. The scoring pass now projects just the scored suffix. Timings spanning this change include the earlier schedule. Same batch and examples, possible last-digit reduction differences.
- Periodic and confirmation passages are row-disjoint, not necessarily document-disjoint. Two packed rows may contain parts of a longer document. Keep that limitation in mind. Before confirmation, record the selected comparison and checkpoints.

### Screen order and checks · 22:57 UTC

Round robin on one GPU: each model gets 12,000 updates, then 42,000, then 76,000 total if still worth testing. Evaluate each boundary before moving to the next model. Same seed (42), batch (3), 800-token windows and 200M-target learning-rate schedule. Counts include the tied embedding once.

| Run | Parameters | Change from control |
| --- | ---: | --- |
| `three` | 53,684,685 | Three passes through the same eight blocks |
| `memory` | 53,780,942 | Eight learned memory slots after block four of each pass |
| `wide` | 53,897,005 | Width 640, ten heads, FFN 1,280, four outer and four shared blocks. No local attention blocks |
| `more-conv` | 53,679,293 | Both local attention blocks become short convolutions, six convolutions per pass |
| `less-conv` | 53,673,661 | Replace the first and fifth core convolutions with 64- and 128-token local attention, two convolutions per pass |
| `mtp` | 54,464,957 | One auxiliary predictor, same trunk |
| `control` | 53,676,477 | Repeat original run to recover matched early generations and check reproducibility |

The first 1,000 updates gave validation 6.1157 for three passes vs 6.1152 for two. Much too early to call. Paused at 1,202, verified the new code and resumed at 1,203. The user service `waltzer-rd` reports live step, loss, rate and overflows. A watchdog responds to stalled updates. Each stage keeps an immutable checkpoint link and per-example JSON under `<run>-s42-b3/`. This is a queue, not a claim that every stage has run.

CUDA checks before resuming: compared memory states and gradients against a sequential recurrence at lengths 1, 31, 32, 33 and 800 (largest state error 0.0000024). Cached logits agreed with full causal evaluation through the final position within 0.0021 on initial weights. Tested saturated writes, MTP alignment and ignored labels, including all-masked pairs. Both experimental variants completed a captured forward, backward and optimizer step. Row-wise validation matched full loss, and the suffix-only calculation reproduced all three original prefix metrics.

[ARLoop](https://arxiv.org/abs/2611.05234) reports that selecting among recent layers' residual outputs can beat a single residual stream, especially with deeper recurrence. It studies larger models and mixes across depth, not across token positions. If three passes fail, look at gate use and pass similarity before assuming the model needs more parameters.

### 28.8M-target screen · started 23:39 UTC

Loss is measured in nats per predicted token. `Δ time` means **loss difference at equal active time**, not elapsed time: use each trial's 12k time and linearly interpolate the original control between its neighbouring validation reports. Positive is worse. `Pairs` counts facts recovered in both assignments out of 32; `Repeat` counts duplicate four-grams. Compare generated text against the fresh control when available.

| Model | Loss | Active s | Δ time | Real suffix loss | Prefix gain | Pairs | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original control | 3.92839 | 2,014 | 0 | — | — | — | — |
| Three passes | 3.92508 | 2,749 | +0.15731 | 3.49166 | 0.32922 | 6 | 2.33% |
| Memory | 3.92033 | 2,151 | +0.02733 | 3.48716 | 0.33653 | 11 | 3.14% |
| Hourglass | 3.96074 | 2,254 | +0.09312 | 3.52687 | 0.32803 | 3 | 1.63% |
| Pyramid-16 | 3.92092 | 1,774 | −0.07559 | 3.49372 | 0.33566 | 5 | 3.35% |
| Pass conditioning | 3.92855 | 2,034 | +0.00341 | 3.49799 | 0.32173 | 6 | 1.91% |
| Pyramid-64 | 3.96723 | 1,774 | −0.02929 | 3.54242 | 0.32467 | 4 | 0.32% |
| Deep-64 | 3.96004 | 1,980 | +0.02094 | 3.52470 | 0.33743 | 6 | 1.18% |
| Wide edges | 3.91842 | 1,797 | −0.07302 | 3.48405 | 0.35546 | 3 | 1.88% |
| Wide | 3.91408 | 1,626 | −0.13860 | 3.48337 | 0.34139 | 6 | 2.18% |
| More convolution | 3.90858 | 1,959 | −0.03690 | 3.47339 | 0.33997 | 7 | 0.79% |
| Less convolution | 3.92670 | 2,100 | +0.01275 | 3.49851 | 0.32661 | 2 | 2.24% |
| No convolution | 3.92109 | 2,221 | +0.04753 | 3.49080 | 0.31501 | 9 | 1.84% |
| MTP | 3.95901 | 2,069 | +0.03946 | 3.53028 | 0.32556 | 3 | 4.44% |

**Three passes:** 36.5% more active time for a 0.0033 loss improvement at equal targets. The model is using its third pass: its average reentry gate went from 0.014 at 3,500 updates to 0.262 at 12,000. Passes two and three had cosine similarity 0.832, not identical states. Both reptile lists wandered off category, and the towel explanation included “the sun’s neck”. No evidence yet that the third pass pays for itself. Revisit after the learning curve flattens. The snapshot and evaluation completed before the memory trial started.

**Memory:** The small equal-target gain did not pay for the extra training time at 12k. It got both assignments right more often than three passes but the same total choices (32/64), and one reptile list collapsed into repeated “1” entries. Keep testing rather than interpreting the ablation as a quality win.

**Hourglass:** lower repetition did not mean better recall. It passed 3/32 swapped pairs, both lists were off topic and one sample ended early. Suffix loss was higher than memory in all eight sources. Mean paired difference +0.0397 nats/token, 95% interval +0.0300 to +0.0499 from 3,000 within-source passage resamples. This describes uncertainty across these passages, not training seeds. The repeat gate recovered to 0.301. No clear instability, but the narrower, deeper stack trails the original control on loss and time.

**Pyramid-16:** first model to beat the original on both time and validation loss at 12k. It saved four minutes, but the 16-wide centre itself contributed little: bypassing only that block in both passes increased suffix loss by **0.00072**. Real suffix loss relative to memory was +0.0066 (paired 95% interval −0.0037 to +0.0169). Neither reptile list worked and one repeated invented names. The speed result is stronger than the coherence result. Advance for a longer comparison and test whether the 64-wide centre contributes more.

### 19 December · U-shaped channel widths

Will suggested a U-Net-like bottleneck to spend more layers on a smaller representation. [Variable-Width Transformers](https://arxiv.org/abs/2606.18246) tested exactly this width pattern at 200M–2B dense parameters. Their reported roughly 3% relative perplexity gain was at matched depth and parameter count, not on a looping 54M model. [Autoregressive U-Nets](https://proceedings.neurips.cc/paper_files/paper/2025/file/871d547a8922ca600eea526a1bd40b2c-Paper-Conference.pdf) instead change the number of positions. Keeping all 800 positions avoids having to delay pooled tokens to preserve causality.

`hourglass`: keep the original three outer blocks on either side. Run one 448-wide convolution block, twelve 384-wide blocks twice, then a different 448-wide convolution block. At each narrowing, set 64 channels aside. Restore them at the matching expansion by concatenation, without learned projections. This permits details to bypass the bottleneck; it does not force the inner layers to learn abstractions. Head dimension stays 64. This tests depth plus width allocation together. Extra serial layers may cost more wall time even with similar parameter counts.

The hourglass has **54,441,555 parameters** and 32 block applications. All eight configs round-tripped through JSON. Its CUDA Graph backward and optimizer update passed, row-wise validation matched, and causal cached decode differed from full logits by at most 0.00293 at the tested boundaries through position 799. Inserted it after memory in the queue. Scheduled the same comparisons with seed 73 as replication, subject to evidence at the screen boundaries. Within each seed, all models see the same training rows and routine validation rows. The extra passage probe stays fixed across seeds.

### 19 December · Does the model actually use the slots?

Paused the memory trial at 8,598 updates for an inference-only ablation on the same 512 passages. Resumed the intact model at 8,599. No training with the altered states.

| Treatment | Suffix loss | Prefix gain |
| --- | ---: | ---: |
| Unmodified | 3.70620 | 0.29911 |
| Start each token from the learned initial slots, keeping its own write | 3.82951 | 0.24444 |
| Bypass the whole slot block | 3.75012 | 0.30398 |

Resetting the state hurt more than skipping the block. The model relies on previous writes, but **this is not a comparison against training without slots**. Removing a trained path also changes the distribution of activations. The unmodified model did not show more distant-prefix gain than bypass here. Look for independent evidence in the matched control.

### 19 December · Spend the same budget at the edges

Will's alternative: widen the input and output instead of lengthening the loop. `wide-edges` has 54,581,049 parameters versus 54,441,555 for the deeper hourglass (0.26% apart). Keep the same 384-wide bottleneck and two passes, but use the original **eight** shared blocks. The input embedding and tied output projection go from 512 to 640 channels, costing 4,194,304 extra parameters counted once. Each side has two 640-wide blocks and a 512-wide convolution bridge. The two narrowing steps each bypass 128 channels. This restores the control's 22 block applications versus 32 for `hourglass`.

This is a comparison of two ways of spending a fixed budget, not a pure embedding ablation. The input side now uses two global blocks before the convolution bridge, rather than alternating global, convolution, global. Compare both against uniform `wide`, which has only four shared blocks and no width bottleneck.

### 19 December · Put the U inside every pass

Will proposed progressively halving the shared stack itself. Both new models have eleven blocks per pass and restore the full 512 channels before reentry. They use the same outer layers, gates, and mixer order. The middle block uses one global attention head and can read first-pass history on pass two. The skip stack starts empty on each pass. Each expansion puts back exactly the channels saved by the matching contraction at the same token.

- `pyramid-16`: 512 → 256 → 128 → 64 → 32 → 16 → 32 → 64 → 128 → 256 → 512.
- `pyramid-64`: 512 → 256 → 128 → 64 → 64 → 64 → 64 → 64 → 128 → 256 → 512.

At 16 dimensions only 3.125% of the original channels reach the centre directly. The surrounding layers can still mix information into or out of them. To see if the model actually uses that central block, score the same held-out suffixes with its output replaced by its input in both passes. Positive bypass-minus-normal loss indicates reliance, not necessarily superiority to a different trained architecture. These are smaller models, so compare the two floors directly before comparing them with the larger control.

Exact counts: **39,639,450** for the 16 floor and **39,741,706** for the 64 floor. Both completed a CUDA Graph optimizer update, matched the full validation calculation and decoded through position 799 with maximum tested logit differences below 0.0027. Verified the centre intervention fired twice at the intended width and that removing the hook restored the original logits. These were engineering checks only. Neither 39M variant began training on the corpus.

### 19 December · Match the pyramid budgets before training

At Will's request, replace the two unstarted pyramids with larger input, output and outer layers. This removes most of the parameter-count difference versus the other trials. Use 640-wide tied embeddings, ten heads and 1,152 FFN channels at full width. Scale the FFN proportionally, rounding to groups of 32. Keep the local attention at 128 channels (two 64-wide heads) and the same two eleven-block passes.

- `pyramid-16`: 640 → 320 → 128 → 64 → 32 → 16 → 32 → 64 → 128 → 320 → 640.
- `pyramid-64`: 640 → 320 → 128 → 64 → 64 → 64 → 64 → 64 → 128 → 320 → 640.

The new 16-channel centre sees 2.5% of the outer channels at once. No learned skips, extra tokens, or added depth. Only the revised shapes enter the training comparison.

Measured **54,284,062** parameters for `pyramid-16` and **54,386,318** for `pyramid-64`. All eleven configurations survived a JSON round trip. Both scaled pyramids passed CUDA Graph training, validation, centre bypass and restoration, and cached decode through the final position (maximum tested logit difference 0.00293). Rechecked both other variable-width variants for training and validation. Hourglass resumed at update 1,034 after the checks.

### 19 December · More processing at the narrowest width

Will proposed spending the savings on extra layers at the bottom. `deep-64` keeps `pyramid-64`'s outer layers, skips and middle global attention block. Add four short convolutions and four local attention blocks with a 64-token window, split evenly around the middle. The number of consecutive 64-wide blocks grows from five to thirteen. The model now applies 19 blocks per pass, 44 total including the six outer blocks. Only **338,464 extra parameters** (54,724,782 total, +0.62%). The middle-block bypass probe still measures one block, not the whole stack.

This comparison asks if extra depth can usefully transform a narrow representation. Wide projections scale quadratically in width, but attention over positions, kernel launches, normalization and serial latency do not. Compare measured loss per active hour and actual samples before deciding whether the extra depth is cheap in practice.

**First speed check:** after a warm-up, median of seven synchronized CUDA Graph forward/backward replays on a fixed 3 × 800 batch was 121.10 ms for `pyramid-64` vs 132.51 ms for `deep-64` (+9.4% time, not +0.62%). Excludes data loading, optimizer, previews, validation and checkpoint writes. The deeper model passed a real CUDA Graph optimizer step, validation parity, the centre intervention and full/cached comparison through position 799. Queued immediately after `pyramid-64`. Hourglass resumed from update 3,959. The longer queue makes it especially important to drop weak candidates before full replication and leave time for confirmation.

### 19 December · What are the short convolutions buying us?

[Liquid's LFM3 write-up](https://www.liquid.ai/blog/lfm3) reports 13 short convolutions, five 256-token local attention and six global attention blocks in 24 layers. Their search actually replaced some convolutions with local attention to improve quality per unit time. Their long-context device speeds aren't our 800-token RTX 2080 case. [Zoology](https://arxiv.org/abs/2312.04927) found that associative recall accounted for 82% of the average perplexity gap in its attention-free comparisons starting at 70M. Not a direct estimate for our hybrids, which all retain global attention. [Convolution for Large Language Models](https://arxiv.org/abs/2607.18413) found gains putting short *residual* filters on Q/K/V. That complements attention rather than replacing it as we do.

Measured all four 512-wide models with fresh weights and identical shapes on the RTX 2080. Repeated in reverse order. Counts below are **applications**, not distinct modules: the loop runs twice. Keep the same global layers. `no-conv` substitutes 64- and 128-token local attention even outside the core. The four models differ by less than 13k parameters.

| Model | Conv / local applications | Update ms | Sampled tokens/s | Peak allocated MiB | Mixer history KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no-conv` | 0 / 15 | 159.02 | 204.77 | 3152 | 11456 |
| `less-conv` | 7 / 8 | 149.73 | 221.99 | 3130 | 10132 |
| `control` | 11 / 4 | 144.62 | 236.39 | 3116 | 9412 |
| `more-conv` | 15 / 0 | 140.39 | 249.76 | 3102 | 8692 |

Reverse-order run: median of seven warm CUDA Graph updates (3 × 800, autocast, scaler and fused AdamW, no I/O), then median of three warm sampled decodes (512-token prompt, warm-up, 128 cache advances including sampling and host readout, no prefill). First order gave 158.28 / 149.92 / 145.16 / 139.82 ms and 204.32 / 222.46 / 233.46 / 250.95 tokens/s in table order. Measured peak allocated through capture and optimizer initialization, not just replay, since graph workspaces are already allocated during replay. History counts K/V and convolution state, not weights or graph buffers. The preview caches six FP32 values per channel (12 KiB per convolution) versus two FP16 vectors per position (128 or 256 KiB per local attention).

**Finding:** real speed savings, small absolute memory savings. Compared with zero convolutions the control cut update time by 9%, raised sampled throughput by 15% and saved 36 MiB peak training allocation. Switching the last four local applications saved only another 4 ms/update. Keep the zero-convolution trial for matched quality and recall. Random weights cannot tell us which distribution of mixers produces better text. Resumed hourglass at 5,447.

### 19 December 00:43 UTC · One seed per architecture

Will chose to spend the remaining time on distinct experiments, not training-seed replications. Removed all 39 seed-73 stages and the three duplicate control stages before any had started. Verified 12 alternatives × 3 cumulative checkpoints, all seed 42. The two generation seeds stay fixed: those sample the same weights, not additional training runs. Leave passage selection unchanged so every comparison still uses identical rows. Hourglass saved at 7,668 and resumed at 7,669.

The existing control supplies validation and time curves at all boundaries, but a full paired generation evaluation only at 76k. Don't infer early control sample scores from later weights. Treat small differences as provisional, compare curve trends and reserve the separate confirmation prompts for finalists. This supersedes the replication plan above.

### 19 December · Tell the shared blocks where they are

Will suggested code-supplied pass number, layer number and progress. [Universal Transformers](https://arxiv.org/abs/1807.03819) add separate fixed sinusoidal signals for token position and recurrent step. [LoopFormer](https://arxiv.org/abs/2602.11451) conditions on elapsed fraction and step size so inference can use different numbers of passes. [LoopMoE](https://arxiv.org/abs/2606.04438) combines the token state with the iteration to modulate normalization. [What Makes Recurrence Effective?](https://arxiv.org/abs/2609.36636) found that even scalar branch gates can compete with channel-wise modulation, with gains dependent on layout and inference depth. Those results don't establish a win for two fixed passes at 54M.

Waltzer already selects a different pair of token-dependent residual gates for every shared block and pass. At step 76k, block eight's mean mixer gate changed from 0.411 to 0.661, and its feed-forward gate from 0.782 to 0.271. These are write strengths, not semantic importance scores. The shared feature projections still have no explicit pass input. Each block has distinct weights from the other blocks, and at fixed depth the pass and block already determine percent complete.

Candidate test: give each shared block a learned, zero-initialized vector for its mixer input and another for its feed-forward input. Multiply normalized channels by `1 + s × vector`, where code supplies `s = −1` on pass one and `+1` on pass two. This costs 8 × 2 × 512 = 8,192 parameters, no input tokens and no additional KV cache. Keep existing write gates. Compare against the control and evaluate with the new signal zeroed or swapped. This tests pass-specific feature selection, not whether a model can be told automatically which facts will matter.

### 19 December · Pass conditioning decision rule

Run `control-timed` immediately after `pyramid-16`. Use the same eight shared blocks as the original control, in the same order and with identical initial trunk weights. Fold the two zero-initialized scaling vectors per block into the RMSNorm weights; no new token positions or dense projections. Only repeated blocks receive the signal. Two passes use −1 and +1, with intermediate passes evenly spaced if present.

Before seeing the result: compare mean validation loss over steps 10k, 10.5k, 11k, 11.5k and 12k (original control 3.97814), the 12k endpoint and active-time cost. Check sampled text and whether disabling or reversing the progress signal hurts suffix prediction. If the gain is consistent rather than one noisy checkpoint and quality doesn't regress, start the remaining new variants with `-timed` and compare them with the timed control. If marginal, extend the comparison before changing the baseline. No new parameters will be grafted into checkpoints already in progress.

### 19 December · Quality before decode speed

This priority applies to pass conditioning and the later architecture decisions. Training speed matters through **quality reached per hour**, not raw tokens processed. Retain a candidate that clearly improves coherence or recall at the same exposure even if it processes fewer tokens per second, then test the cost to reach that quality. Where loss, recall and actual text disagree, inspect more matched examples before deciding. The Pyramid-16 speed lead and convolution benchmarks alone do not settle promotion.

### 19 December · Does the model change its mind for the right reason?

Add 96 small contrast pairs to periodic scores. Inspired by [BLiMP](https://aclanthology.org/2020.tacl-1.25/) and [SyntaxGym](https://aclanthology.org/2020.acl-demos.10/), these are our own prompts, not results on those suites. Four groups of 24: subject–verb agreement across a distracting noun, category membership in both directions, relative properties (which of two things is taller or shorter?), and changing plans (first versus final choice). The latter two query both ends of each story so always copying the last noun cannot solve both.

Score each complete answer after both prefixes. Does changing the premise move the odds in the right direction? This cancels a fixed preference for a more common or shorter answer. Separately, did it actually choose correctly **both times**? A model can show the first signal long before it can do the second. Report by family, not as an IQ score. Similar prompts and just 12 underlying contrasts per group mean one-pair leads aren't decisive. Finalists see a reserved set of new nouns in these same frames, not a claim of generalization to new tasks.

### 19 December 02:03 UTC · The model uses the signal, but does it help?

At 12k the conditioned model trailed the original at all five recent validations (mean 3.98114 vs 3.97814), ending only 0.00016 behind. Disabling progress on the trained model increased natural suffix loss by 0.00091, reversing it by 0.00398. This shows dependence on the signal, **not** an advantage over learning without it. Both reptile lists failed and the swimming list repeated “Bridges”. The original has no 12k snapshot to compare those examples directly. No rollout yet. Resume this checkpoint to 42k before deciding, comparing against the original's mean of 3.40299 over 40k–42k and endpoint of 3.39388. No second seed or restart from scratch.

First matched capability readings, `direction correct / both answers correct`, each out of 24. Earlier snapshots were rescored without touching their original reports. All 384 original fact-choice decisions stayed unchanged with the new variable-length answer scorer.

| Snapshot | Agreement | Categories | Relations | Changing plans |
|---|---:|---:|---:|---:|
| Three 12k | 24 / 19 | 12 / 3 | 11 / 5 | 11 / 0 |
| Memory 12k | 24 / 14 | 17 / 1 | 12 / 4 | 12 / 2 |
| Hourglass 12k | 24 / 20 | 18 / 2 | 12 / 6 | 12 / 4 |
| Pyramid-16 12k | 24 / 14 | 14 / 1 | 13 / 8 | 12 / 1 |
| Pass conditioning 12k | 24 / 18 | 12 / 2 | 12 / 3 | 13 / 4 |
| Original **76k**, later reference only | 24 / 23 | 20 / 5 | 12 / 1 | 14 / 1 |

Agreement is learned early. None convincingly handles reversing comparisons or distinguishing first from final choices. A consistent “copy the most recent object” strategy can solve one of each story's two questions, so even eight strict relation successes out of 24 are weak evidence without an improvement in direction.

### 19 December 03:29 UTC · Keep the existing gates, drop extra conditioning

At 100.8M targets `control-timed` ended at **3.39529** vs **3.39388** original. Mean of the last five validations 3.40360 vs 3.40299, with only one point favouring conditioning. Active time 7,126 vs 7,002 seconds. No detectable improvement. This is a decision not to add complexity, not evidence of a meaningful disadvantage.

The pass signal mattered more *inside* the trained model: removing it cost 0.00241 suffix loss and reversing it cost 0.01059. Real suffix loss was 2.98240, prefix benefit 0.35244, repeat rate 1.26%. Fact swaps remained at 6/32. It passed both alternatives in 24/24 agreement, 4/24 category, 2/24 comparison and 2/24 changed-plan pairs. Neither comparisons nor changed plans had a single underlying story correct in both question directions. One swimming list turned into camping after “A sleeping bag”. No matched original 42k text is available. Resume the remaining queue with ordinary learned residual gates only, starting with Pyramid-64. Reconsider an explicit progress signal if loop counts become variable.

### 19 December 03:59 UTC · A wider centre did not win

Both pyramids took 1,774 active seconds to 12k. The 64-wide version trailed the 16-wide one at all five recent validations, with a mean loss gap of 0.0495. It also scored worse on real suffixes across all eight sources (paired difference +0.0487, 95% interval +0.0383 to +0.0589) and gained 0.0110 less from the true distant prefix. Bypassing the middle block cost 0.00222 vs 0.00072 at width 16. A model relying more on its middle block need not be a better model. Both have 11 blocks per pass. The central three widths change together from 32–16–32 to 64–64–64, so this is not an isolated change to the centre block.

Pyramid-64 got 20/24 agreement pairs, 1/24 categories, 2/24 comparisons and 4/24 changed plans. Repetition was low, yet the swimming list followed “A towel” with “Bonds” and then wandered into teeth. Prefer Pyramid-16 so far. Deep-64 tests whether *several* narrow transformations buy more capability.

### 19 December 04:33 UTC · More small layers helped context, not yet coherent output

Deep-64 extends Pyramid-64 from 11 to 19 blocks per pass. It cost 11.6% more training time, despite adding only 339,488 parameters. Real suffix loss improved by 0.01772 (paired 95% interval 0.00703 to 0.02893 better), and the benefit of the true prefix increased by 0.01276 (0.00470 to 0.02079). Validation loss improved by 0.00719 over Pyramid-64 but remained 0.03912 worse than Pyramid-16. Removing just the central global block had negligible effect (−0.00009); that intervention leaves the eight additional blocks intact.

Both reptile completions turned into arithmetic. Strict pairs: agreement 14, categories 2, relations 3 and changed plans 0, each out of 24. Narrow depth can help predict the suffix, but this screen doesn't justify preferring it to the smaller-centre pyramid.

### 19 December 04:46 UTC · Is training looping through the same data?

No source needs even 1% of its shuffled row indices at 76k updates (three 800-token windows per update). That rules out cycling through the packs as a source of repetition, not duplicates in their content. I sampled roughly 512 training windows per source across shards (NumPy seed 619). At least one end-of-document marker appeared in 92% of Q&A windows, 63% of FineWeb, 55% of FineWeb-Edu, 26% of Wikipedia, 13% of YouTube and 4% of arXiv. The two math sources were 94% and 78%. A marker can be at the edge, so these are not exact rates of unrelated text mixing.

[Sequence composition research](https://aclanthology.org/2024.acl-long.427/) found that cross-document context can distract the model. [SkyLadder](https://arxiv.org/html/2503.15450v2) also found benefits from shorter early training windows. A possible follow-on is to test whether unrelated text *before* a document boundary changes our predictions after it. Don't assume the cause from marker counts or change the comparison data mid-screen. Boundary isolation would need to address convolutions as well as attention.

### 19 December 05:03 UTC · Wide edges make better use of the distant prefix

Two blocks on each side of a 384-wide, eight-block recurrent core with a 512 bridge and 640-wide embeddings. At 12k this has the best validation loss so far and takes 217 fewer seconds than the original. Relative to Pyramid-16, the difference in real suffix loss isn't decisive (−0.00967, paired interval −0.02126 to +0.00086), but the benefit of a correct distant prefix is larger by 0.01980 (interval +0.01108 to +0.02895).

It identified both assignments in only 3/32 fact swaps. Agreement 19/24, categories 3/24, relations 3/24, changed plans 4/24. A swimming list started with a swimming bag then switched to baking. Keep this candidate for longer comparisons: evidence for using topic information, not yet precise recall. The next trial keeps width 640 throughout but halves the number of shared blocks.

### 19 December 05:31 UTC · A shallower, uniformly wide trunk

Wide beat the original on the last five validation readings (mean 3.96002 vs 3.97814) using 19% less training time at 12k. It also beat Wide edges by 171 seconds. Real suffix loss was practically tied across the two wide models (difference −0.00068, paired 95% interval −0.01134 to +0.01008). The shallower model got **less** benefit from the correct distant prefix (−0.01407, interval −0.02332 to −0.00475). Short-term likelihood and long-context use need not move together.

Strict pairs: agreement 19/24, categories 1/24, comparisons 5/24, changed plans 0/24. It put “Cats” in the reptile list, and switched from a swimming bag to units of time. Prefer both wide variants for further training rather than picking one based only on this small loss difference. A useful next combination is Wide plus the trace memory, testing whether cheap recurrent state can improve its context use.

### 19 December 06:04 UTC · Six convolutions and two global reads per pass

Replacing the two local attention blocks in the core with convolutions improved the last five validation readings against the original (mean 3.95890 vs 3.97814), saving 55 seconds by step 12k. Real suffix loss beat Wide by 0.00998 (paired interval 0.00019 to 0.01945 better), but the estimated difference in benefit from distant context was only −0.00142 (−0.00915 to +0.00625). Wide still learns more quickly per hour.

Category odds shifted correctly 20/24 times but only 2/24 pairs actually flipped correctly. Strict agreement 18/24, comparisons 1/24, changed plans 4/24. One sample put a mouse under reptiles and the swimming list offered “A painting sheet”. Low repetition and good likelihood don't solve the category errors. Advance this one and check whether the opposite change shows a consistent trend.

### 19 December 07:17 UTC · Two shared convolutions versus none

The two-convolution variant retained the outer convolutions. At 12k it trailed six on suffix prediction in all eight sources (+0.02512 nats, paired interval +0.01537 to +0.03524), using 141 extra seconds. It passed 17 agreement, 1 category, 3 comparison and 2 changed-plan pairs out of 24 each. One swimming list repeated “a gently” while counting upwards.

The all-attention variant replaced the outer convolutions too. At 4k it led six convolutions on validation (4.77083 vs 4.82348), but by 12k it trailed by 0.01251 and had used 262 extra seconds. Suffix loss was 0.01741 higher (interval +0.00780 to +0.02735) and distant prefix benefit 0.02495 lower (interval −0.03220 to −0.01741). It passed 9/32 fact swaps versus 7 for six convolutions, but had 32/64 individual answers correct. Strict transfer pairs 20, 3, 0 and 2 in the same order. Its reptile list included carp and cats. At this point, keep convolutions. Test whether the early ranking changes again with more training.

### 19 December 07:52 UTC · MTP can accelerate sampling but hurt learning

The auxiliary two-token objective trailed the original by 0.03505 on mean validation loss over the last five readings and by 0.03062 at 12k. It added 2.7% active training time. Repeated four-grams reached 4.44%, the worst of the screen, and one reptile list began with “105% (9/2 x 8/2) = 4465”. Strict transfer pairs: agreement 15, categories 1, comparisons 6, changed plans 2 of 24. Teacher-forced draft/target top-1 agreement was 54.93%. This is **not** sampled acceptance.

I paused the queue and timed the trained 12k draft on the 2080. A temporary two-position CUDA Graph took one confirmed token, proposed a successor from the head, and checked both in a single causal trunk pass. Accept the proposal only when it matches the target's own draw, otherwise keep the target draw and discard the speculative state. Retain convolution history for the actual number consumed; give local key/value rings spare slots so the second write can't evict a key the first query needs. At sampled positions including local wrap boundaries, cached vs full-prefix logits differed by at most 0.007813 for both modes. The check exercised 58 accepts / 106 rejects sampled and 137 / 27 greedy.

| Decode mode | One token per replay | Verified draft | Median acceptance |
|---|---:|---:|---:|
| Sample, standard preview settings | 304.8 tok/s | 336.1 tok/s | 25.2% |
| Greedy | 314.2 tok/s | 557.3 tok/s | 98.0% |

Medians across every other periodic prompt (six), 256 measured replays per prompt, FP16 weights, fused QKV, CUDA events, seed 42, excluding setup, prefill and streaming. Fixed-length throughput test, not stopping at end-of-document. Both paths used the same residual math and sampling policy. PyTorch warned that FP16 norm weights with FP32 query/key inputs prevented fused RMSNorm. Greedy on repetitive text is especially easy to predict, so **10% faster sampling** is the more relevant result. No change to the default generation path. Consider training a draft on frozen features later, rather than accepting a quality loss for speed.

### Next comparison · 100.8M targets

All initial screens are complete. Resume the existing checkpoints to 42k, prioritizing more convolution, Wide, Wide edges, memory and Pyramid-16. Include the contrasting architectures to check for ranking changes. The three-pass run saved one additional step (12,001) before the benchmark pause; its 12k comparison snapshot remains intact. No second training seed.

### 19 December 08:07 UTC · What else could improve a small recurrent LM?

[RecursiveGPT's controlled study](https://arxiv.org/html/2608.26973v1#S5.T3) found benefits from factoring vocabulary maps on a 10M-word corpus. Its recurrent depth sweep peaked near 16 applications of a single block, **not** 16 full Waltzer passes. [RecGPT at BabyLM 2026](https://aclanthology.org/2026.babylm-main.51/) also used an auxiliary future hidden-state predictor, but its five-seed ablation was mixed. [StateHead](https://aclanthology.org/2026.babylm-main.40/) likewise found good grammatical discrimination didn't imply reliable semantic or entity tracking. [BabySteps](https://aclanthology.org/2026.babylm-main.63/) found learning rate and optimizer choices especially valuable. The local BF16 limitation in the [optimizer decision](design-log/2026-11-21-tool-calling-pretraining-schedule.md) still argues against stock Muon on this card.

Wide spends 20,971,520 parameters on one tied word table, about 39% of its total. A 384-wide table and two 384↔640 projections would free 7,897,088 parameters for other computation or a smaller model. A competing hypothesis from [LM head gradient research](https://arxiv.org/abs/2603.10145) is that limiting the output rank makes learning harder. A fair trial should measure the projection by itself **before** reallocating the savings to extra core layers. Our vocabulary is tied and we train on far more varied data than BabyLM, so neither result determines the outcome here.

### 19 December · Can the narrow layers choose which earlier updates to reuse?

Will suggested combining attention residuals with the narrow pyramid. [GLM-5.4](https://z.ai/blog/glm-5.4) describes separate per-token update gates, which we already have. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini) describes attention over block outputs plus a gated message from the previous pass. Neither is evidence that adding our explicit signed progress scale will help. [Kimi's Block AttnRes](https://github.com/MoonshotAI/Attention-Residuals) uses a learned query and normalized keys to choose among prior block sums. We test a small variation, not a reproduction of those models.

At each group boundary, keep the initial input and the changes made by completed groups. Each token scores its own history using a learned vector for that boundary. A softmax across depth, not time, produces weights. Multiply by the number of entries and subtract one so a uniform read adds **zero** correction. This preserves the ordinary residual path and the initial model, including reentry. We read only the leading channels present at every depth. All other channels keep their existing skip paths. No token history or cross-request state is added. This tests a direct depth connection, not whether narrow features should be projected into all wider channels.

| Trial | Same initial trunk as | Width read | Read after shared blocks | Earlier pass visible to depth reader |
|---|---|---:|---|---|
| read-base | Original | 512 | 2, 4, 6, 8 | No |
| read-16 | Pyramid-16 | 16 | 3, 6, 8, 11 | No |
| read-deep | Deep-64 | 64 | 5, 8, 11, 14, 19 | No |
| read-carry | Deep-64 | 64 | 5, 8, 11, 14, 19 | Yes |

Compare against the matching existing checkpoints. Remove learned preferences at evaluation to measure their effect on suffix loss separately from removing the middle block. A positive delta means the model uses those preferences, not necessarily that it's better than its simpler counterpart.

### 19 December · Eight independent paths, 16 layers deep

Will proposed parallel narrow blocks instead of adding depth one layer at a time. [Multi-Branch Transformer](https://arxiv.org/abs/2611.19800) studied shared outer blocks surrounding parallel paths at much larger scale. Here the prelude projects **all** 640 input channels into eight independently learned 64-wide representations. Batched matrix multiplication applies different weights in a single operation per projection. Each path runs local 64, local 64, local 128 and global attention four times, with its own gates and feed-forward network. The two passes share weights, not cache entries. Global attention still reads the first pass's keys and values. All branches are concatenated and projected back to 640 with an input skip each pass.

`branch-8` adds a dense residual exchange after layer 8. `branch-independent` omits it, `branch-frequent` exchanges after 4, 8 and 12, and `branch-read` adds a learned exit read over all eight outputs at depths 4, 8, 12 and 16 alongside midpoint mixing. `branch-4` trades depth for width (4 × 128, 8 layers, exchange after 4) at the same main matrix parameter cost. Exchanges and read preferences start at zero. Interventions remove each separately at scoring. These runs change the internal attention schedule as well as connectivity relative to the original; the matched eight-branch variants isolate communication better.

Eight times 16 blocks gives 128 applications per pass, but only **16 sequential transformations**. Projecting the smaller features cuts dense arithmetic, not the total width of activations saved for backpropagation. Measure actual memory and learning per GPU hour before judging this trade.

### 19 December 09:17 UTC · Parallel block checks on the RTX 2080

CUDA graph optimizer steps, full/cached logits through position 799, causality, graph sampling, mixed and independent paths, and layer-isolation checks passed on all five branch variants. Changing the first stream of one example left every other stream and batch element unchanged before exchange. The eight-branch variants started with the same output. The full-logit reference comparison triggered one allocator retry for the selective read, without failing. The real run uses chunked validation. Midpoint mixing started with 526 MiB free after the first validation, so watch memory pressure.

| Path layout | Parameters | Update ms | Peak allocated MiB | Preview tok/s |
|---|---:|---:|---:|---:|
| 8 × 64 × 16, exchange at 8 | 51,864,109 | 193.15 | 4,242 | 148.0 |
| Same plus selective exit read | 51,864,621 | 199.87 | 4,324 | 146.6 |
| 4 × 128 × 8, exchange at 4 | 51,847,709 | 128.84 | 3,015 | 227.2 |

Seven warmed updates at 3 × 800, median preview speed over three warm samples after 512 prompt tokens. The 16-deep variant costs 50% more time per update despite virtually equal weights. These are execution measurements, not trained capability. Began `branch-8` first, then resume Wide, four depth-read trials and the other branch controls before continuing the remaining longer comparisons.

### 100.8M targets · results

| Architecture | Loss | Mean last five | Active s | Suffix loss | Prefix gain | Fact pairs /32 | Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 3.39388 | 3.40299 | 7,002 | — | — | — | — |
| Pass conditioning | 3.39529 | 3.40360 | 7,126 | 2.98240 | 0.35244 | 6 | 1.26% |
| More convolution | 3.39101 | 3.39921 | 6,886 | 2.97650 | 0.35568 | 13 | 1.53% |
| Wide | 3.40345 | 3.41241 | 5,683 | 2.98835 | 0.36305 | 7 | 2.91% |
| Read-conv | 3.38041 | 3.38915 | 7,393 | 2.96726 | 0.36349 | 9 | 6.43% |
| Read-base | 3.37781 | 3.38652 | 7,608 | 2.95671 | 0.35846 | 12 | 0.58% |
| Read-local | 3.38377 | 3.39273 | 7,483 | 2.97062 | 0.35359 | 6 | 0.89% |

**More convolution:** still ahead of the original on each of the five latest validations, but the endpoint advantage shrank from 0.01982 to 0.00287. The 13 successful fact pairs came from only 32 correct decisions out of 64. Strict agreement 22/24, categories 7/24, comparisons 4/24, changed plans 1/24. Neither relation nor plan reversals survived both question directions on a single story. A reptile list drifted to dogs, faucets and meat. No clear reasoning breakthrough.

**Wide:** at 42k the mean of the last five validations trails the original on all eight sources. Nevertheless, Wide reached loss below 3.5 in 4,404 active seconds versus 5,161 for more convolution and 5,340 for the original (first of two consecutive readings below the threshold). At 5,683 seconds it beat the interpolated original by 0.07025. Versus more convolution on identical passages: suffix loss +0.01184 [0.00308, 0.02034], prefix gain +0.00737 [0.00081, 0.01390]. Greater sensitivity to swapped context did not make predictions better on unmodified text. Strict pairs: agreement 23/24, categories 7/24, comparisons 1/24, changed plans 1/24. The reptile list became a sequence of numbers. Keep Wide as the learning-per-hour reference, not the quality winner.

Wide already uses convolution and global attention only. A useful midpoint between Wide's four 640-wide recurrent layers and the convolution leader's eight 512-wide layers is six 576-wide layers with nine 64-wide heads. At about 54M parameters we can either use four outer layers and a 1,280-wide MLP, or six outer layers and a 960-wide MLP. This compares two ways of distributing the same budget, not an isolated MLP-width test.

Queued both after the parallel screens. CUDA graph optimizer replay, summed validation parity and full versus cached logits through position 799 passed for both (maximum absolute logit gap 0.00293). Same warm timing protocol as above:

| 576-wide layout | Parameters | Update ms | Peak allocated MiB | Warm preview tok/s |
|---|---:|---:|---:|---:|
| `middle-depth`, 3 + 6×2 + 3 | 54,898,615 | 138.94 | 2,861 | 271.2 |
| `middle-mlp`, 2 + 6×2 + 2 | 54,437,939 | 129.79 | 2,801 | 286.6 |

### 19 December · Mixed-width paths

Will proposed `2 × 128 + 4 × 64 + 8 × 32`. Each width group gets 256 channels. They use three batched operations per projection rather than 14 serial projections. All run 16 layers with a 768-wide exchange after layer eight. Compare `branch-mixed` to `branch-12` (12 × 64, same activation width and depth) and `branch-8` (same depth, 512 channels). `branch-mixed-read` also reads every fourth depth at exit, splitting wider results into 32-channel tiles so every feature is available without padding. The width-matched control does **not** match every parameter or FLOP.

For 768 channels, process two rows then one within a CUDA Graph. Divide each summed loss by the **whole batch's** number of valid targets, accumulate gradients, then do a single scaler and AdamW update. This preserves example order, nominal 2,400 targets per update and the learning-rate schedule, but introduces additional launches and floating-point rounding.

| 16-layer paths | Parameters | Update ms | Peak allocated MiB | Warm preview tok/s |
|---|---:|---:|---:|---:|
| 12 × 64 | 55,157,309 | 262.05 | 3,766 | 145.6 |
| 2 × 128 + 4 × 64 + 8 × 32 | 56,468,045 | 307.66 | 3,788 | 63.3 |
| Mixed + tiled read | 56,468,813 | 319.24 | 3,906 | 62.8 |

Same microbenchmark as above. Three width groups cost 17% more training time than the 12-branch control and more than halve preview speed. GPU graph replay matched a single forward/backward on 65-token examples within 0.47% relative gradient error under FP16, including uneven valid counts and a completely ignored final row. All three designs passed isolation, split/join, causal, cached through position 799 and graph sampling checks. Training screens are queued, not yet evidence of quality.

### 28.8M targets · Parallel results

| Paths | Loss | Active s | Suffix loss | Prefix gain | Fact pairs /32 | Repeat | Loss change without exchange |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8 × 64, midpoint | 3.97921 | 2,732 | 3.54774 | 0.32791 | 5 | 2.82% | +0.00047 |
| 8 × 64, independent | 3.97810 | 2,729 | 3.54650 | 0.33236 | 4 | 4.58% | — |
| 8 × 64, midpoint + exit read | 3.98487 | 2,792 | 3.55038 | 0.33098 | 3 | 1.84% | −0.00047 |
| 8 × 64, three exchanges | 3.98563 | 2,761 | 3.54820 | 0.32703 | 5 | 1.88% | +0.00054 |
| 4 × 128, midpoint | 3.97634 | 1,833 | 3.55516 | 0.35446 | 7 | 2.91% | +0.00398 |
| 8 × 64, integrated | 3.98602 | 2,960 | 3.55263 | 0.34260 | 3 | 0.37% | −0.00035 |
| 4 × 128, integrated | 3.97498 | 1,920 | 3.53555 | 0.34224 | 6 | 3.23% | +0.00142 |

Midpoint exchange removal barely changed suffix prediction. `branch-8` was 0.0508 worse than the original per target and 0.2084 worse at matched time. The second-pass reentry gate fell to 0.00034 by 8k. This limits the direct message, not the separate earlier-pass attention route. Lists still drifted away from their categories and neither comparisons nor plans survived both question directions. Wait for the no-exchange and shallower controls before attributing this to communication or depth.

**Independent paths:** the last five validations averaged 4.02957 with no exchange versus 4.02973 with one. Suffix difference −0.00123 [−0.00917, +0.00663]. Mean reentry gate 0.00012, pass cosine 0.97855. The camping list repeated “a die” and a reptile list switched to a URL. Midpoint exchange alone did not materially affect early prediction or prevent the gate closing.

**Selective branch exit:** zeroing the read raised suffix loss by 0.01122. The model used it but did not outperform the simpler midpoint model: suffix difference +0.00264 [−0.00531, +0.01056]. The direct gate still closed (0.00010). Repetition fell, but the reptile list included cats, women and men and only 3/32 fact pairs succeeded. No further allocator retries after the validation change through completion.

**More exchange or more width?** Three exchanges made almost no difference to suffix quality versus one (+0.00047 [−0.00710, +0.00792]). The camping list included walking, swimming and traveling pools. Four wider paths saved 899 seconds versus eight narrow ones and were more sensitive to swapped prefixes (+0.02655 [0.01788, 0.03508]), without a clear improvement on real suffixes (+0.00743 [−0.00221, +0.01697]). The reptile list still included cats and files. Neither layout fixed first-pass dependence. Do not extend these five layouts; test moving the full-width output block and the separately queued mixed widths instead.

### 19 December 10:09 UTC · Is the first pass actually doing useful work?

[Huang et al., Table 3](https://arxiv.org/html/2610.23036#S3.SS4.SSS2) separated injecting the original features from the surrounding architecture. At 730M parameters, prelude injection helped several context tasks but hurt both math tasks. Waltzer already injects those features. My question is the reverse: **can the initial features make it so easy to skip the first pass that we pay for almost no refinement?**

Intervene on frozen checkpoints, not training. On the same 512 periodic passages, (a) force the direct message gate to zero while keeping reentry normalization, (b) force the cross-loop attention blend to use only the current local window, (c) do both, or (d) stop after the first core pass and send that result to the ordinary output layers. Each number is the change in real suffix loss in nats/token. Positive means worse without that route. Restoring weights and pass count reproduced every reference score. Raw per-passage evidence: `routes-STEP.json` beside each periodic score.

| Model | No direct message | No earlier KV | Neither route | Stop after first |
|---|---:|---:|---:|---:|
| 8 × 64, 12k | −0.000005 | +0.00149 | +0.00148 | +0.04555 |
| 8 × 64, three exchanges, 12k | −0.000019 | +0.00199 | +0.00198 | +0.03651 |
| 4 × 128, 12k | −0.000009 | +0.00778 | +0.00777 | +0.12491 |
| 8 × 64, integrated, 12k | +0.03952 | +0.00894 | +0.05448 | +0.22168 |
| 4 × 128, integrated, 12k | +0.00970 | +0.00339 | +0.01354 | +0.13222 |
| Wide, 12k | +0.15819 | +0.08283 | +0.33251 | +0.22114 |
| More convolution, 12k | +0.11855 | +0.10101 | +0.34845 | +0.29010 |
| Read-base, 12k | +0.09092 | +0.10356 | +0.20486 | +0.34901 |
| Read-conv, 12k | +0.10243 | +0.12213 | +0.23256 | +0.29055 |
| Read-wide, 12k | +0.15800 | +0.11084 | +0.27110 | +0.30044 |
| Original, 76k (later reference) | +0.21094 | +0.14454 | +0.32484 | +0.46453 |

The eight-branch checkpoint hardly uses pass one. Removing both routes costs 0.00148 [0.00099, 0.00201] versus Wide's 0.33251 [0.30974, 0.35503] (95% paired bootstrap, 3,000 draws within sources). Its four cross-pass attention weights averaged 0.518–0.525. **An open gate is not evidence the model needs what it carries.** Sending pass one straight to the output still hurts, because pass two has different normalization, attention masks and gates. That is not the same as removing the information from pass one. These interventions measure reliance, not what a trained one-pass competitor could achieve.

If this persists, test the expansion itself. In the current branch design an uninterrupted 640-wide skip bypasses the entire repeated computation. One full-width block *inside* the loop after widening would let each pass integrate the branches before reentry, rather than leaving most integration to the non-recurrent output layers.

### 19 December 11:52 UTC · Can attention over depth transfer to other trunks?

| 28.8M targets | Validation | Last five | Active s | Suffix | Prefix gain | Fact pairs /32 | Repeat | Uniform read Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `read-base` | 3.89083 | 3.94459 | 2,178 | 3.46065 | 0.33298 | 6 | 4.35% | +0.20793 |
| `read-deep` | 3.96812 | 4.01395 | 2,026 | 3.53935 | 0.33607 | 7 | 1.20% | +0.01600 |
| `read-carry` | 3.94670 | 3.99429 | 2,043 | 3.51686 | 0.32980 | 5 | 1.77% | +0.01847 |
| `read-16` | 3.93065 | 3.97714 | 1,787 | 3.50218 | 0.34026 | 7 | 1.19% | −0.00100 |
| `read-conv` | 3.88098 | 3.92664 | 2,113 | 3.45222 | 0.34098 | 8 | 5.91% | +0.28465 |
| `read-wide` | 3.94074 | 3.99110 | 1,816 | 3.50255 | 0.34335 | 6 | 2.24% | +0.13857 |
| `read-base-carry` | 3.92247 | 3.97986 | 2,298 | 3.48939 | 0.33013 | 7 | 1.62% | +0.37909 |

`read-base` beat the original on **all eight sources** over the latest five validations (mean difference −0.03356). It beat even more convolution on the separate real suffixes by 0.01274 [0.00370, 0.02156], but trailed the original by 0.00905 at equal time. Removing learned depth preferences hurt suffix prediction substantially. The 4.35% repetition deserves scrutiny: three list continuations contributed 81 of 97 duplicate four-grams. It turned a camping list into repeated “A cockpit”. Strict pairs 18/24 agreement, 3 categories, 7 relations, 4 changed plans, with no fully consistent relation or plan reversals.

Promote `read-base` to 42k. Try `read-base-carry` to separate cross-pass access from the narrow bottleneck; `read-conv` and `read-wide` to see if the same trick transfers to the best token- and time-efficient trunks. Keep four read points per pass: once per pair of blocks in the eight-layer models and after each block in Wide. All preserve the base model's initial output. These are promising loss results, **not yet evidence of improved coherence**.

**Within-pass reads at width 64:** unlike the full-width model, `read-deep` failed to improve on `deep-64`. Last-five mean +0.00153, real suffix +0.01465 [0.00606, 0.02349], worse on all eight suffix sources. Bypassing the centre changed loss by −0.00039. One short continuation, and the reptile list became a string of invented names. Repeated phrases were less frequent than in `read-base`, but the answers weren't more coherent. Do not promote this variant.

**Carry across passes at width 64:** with the same parameters as `read-deep`, making the first pass's completed groups available on pass two improved suffix loss on all eight sources (−0.02249 [−0.03207, −0.01287]) for 17 extra active seconds. Against **no reads** (`deep-64`), the interval still includes zero (−0.00784 [−0.01708, +0.00185]) and distant prefix benefit declined by 0.00763. No comparison pairs passed and only one semantic pair passed. Centre bypass −0.00019. Carry helped the read design, but this remains worse than the plain full-width model. Test the carry idea at full width rather than training this one longer.

**16-channel reads:** zeroing learned read preferences or bypassing the centre marginally improved suffix loss (−0.00100 and −0.00052). Against `pyramid-16`, average validation +0.00850, suffix +0.00846 [−0.00003, +0.01623] and no clear prefix-gain difference. The camping prompt turned into a recipe. Keep the original pyramid for the longer run. Full-width reads are the only clear early win among these four and only on prediction per target.

### 19 December · Moving the first output block into the loop

Even with no midpoint exchange, `branch-independent`'s mean direct gate was just 0.00441 at 2k, with cosine 0.9861 between outputs. Rather than adding a new block, `branch-integrated` and `branch-4-integrated` move the **existing** first output convolution and its MLP inside the loop after expansion. Both passes will process all 640 channels together before the next stage. The only extra parameters are second-pass write gates. Compare against `branch-8` and `branch-4` respectively, including the route knockouts. A larger gate on its own is not a win.

### 19 December 14:22 UTC · Validation memory pressure

`branch-read` completed validation and sampling at 500 but the CUDA allocator twice retried a 20 MiB mapping with about 170 MiB free. Reduced validation vocabulary projection from one 800-token row at a time to chunks of at most 400 positions **after** the complete causal forward. No change to the attention context or training loss. On 3 × 800 the isolated validation peak went from 481 to 381 MiB for this variant and 550 to 496 MiB for mixed reads. Summed cross-entropy matched the old and unchunked calculations on control, MTP and both read layouts, including ignored labels and non-divisible chunks. Resumed at 650; validation and preview at 1,000 succeeded without allocator warnings. Subsequent active timings include the extra projection calls.

### 19 December 17:02 UTC · More convolution plus depth reads

`read-conv` improved the last-five mean on every source versus each parent, though the Q&A difference from `read-base` is tiny. At matched time it beat the original by 0.02742. Suffix loss versus `more-conv` changed by −0.02117 [−0.03038, −0.01164] and versus `read-base` by −0.00843 [−0.01776, +0.00081]. Promising enough to continue to 42k, not enough to choose a winner.

Where did the repetition come from? Count duplicate four-grams separately across the four list continuations and the other 20 completions. At 12k, `read-conv` repeated 118/372 list four-grams (31.72%) versus 14/1,860 elsewhere (0.75%). `read-base` was 22.58% vs 0.70%, and `more-conv` 3.49% vs 0.23%. The two reptile continuations alone account for 104/132 repeats in `read-conv`. Strict agreement only 13/24, category pairs 2/24, comparisons 4/24, changed plans 3/24. We need to distinguish a list-format failure from general repetition without excusing either.

### 19 December 17:04 UTC · One space changes what the model expects

The reptile prompt ends with a hyphen **and a space**. Encoding `- Lizards` produces `-`, ` Liz`, `ards`. Encoding `- ` first instead commits to a standalone space token (32), which cannot then merge into ` Liz`. But `- 1` does contain that standalone space. This is the [partial token problem](https://arxiv.org/abs/2601.23223), not a change in learned knowledge. [Token healing](https://guidance.readthedocs.io/en/stable/example_notebooks/tutorials/token_healing.html) can reconsider the last token while preserving the user's text.

Paired six prompts (reptiles, camping, flowers, tools, colours, kitchen) ending at a bullet or number marker, with and without exactly one extra space. Report the mean raw probability of the next token being a single digit (IDs 48–57), then the duplicate four-gram rate across two 96-token samples per prompt. Evidence: `boundary-STEP.json`. Checkpoints at different steps are **not** a ranking here.

| Checkpoint | Digit probability without space | With space | Repeat without space | With space |
|---|---:|---:|---:|---:|
| Read-conv 12k | 0.20% | 46.11% | 6.01% | 22.22% |
| Read-base 12k | 0.19% | 70.45% | 12.46% | 16.94% |
| More convolution 42k | 0.02% | 82.16% | 11.83% | 6.83% |
| Original 76k | 0.01% | 52.63% | 3.14% | 3.96% |

The effect on digit probability is clear. The effect on repetition varies, and removing the space still did not yield good reptile lists. One no-space read-conv continuation ended early. For manual tests end the prompt at `-`, not `- `. Keep the original stress prompt and sampler unchanged so the comparison remains paired. Do not count this as an architecture improvement.

### 19 December 17:33 UTC · Wide does not benefit from residual reads

`read-wide` takes 190 more seconds than Wide, loses 0.02666 validation nats per target and is worse on identical suffixes by 0.01919 [0.01043, 0.02855]. There is no clear improvement in context gain (+0.00196 [−0.00572, +0.00967]). The depth queries are used, but introducing them after every block of a four-block core performs worse than leaving that core alone. Keep plain Wide for longer comparisons.

### 19 December 17:36 UTC · Matched 64K tokenizer

Could spending half as many dimensions on each of twice as many entries help? Keep the 32K tokenizer and packs intact. Retrain from the same 8,000 four-row excerpts (32,768,000 original IDs, training only) to isolate vocabulary size. One random excerpt per stratum, with strata allocated according to source update share, not raw file size. This represents the training mix, not necessarily rare words or the world. All 32,500 original BPE merges are an exact prefix of the new 65,268. Twelve control IDs still follow the merges. SHA-256: `3676220da2006c883cf09caa0490f0e1bd367a4f5d36dbed9894d3ea767fc7dc`.

| Validation source | Update share | 32K IDs | 64K IDs | Saving |
|---|---:|---:|---:|---:|
| Wikipedia | 15.0% | 44,587 | 42,414 | 4.87% |
| Q&A | 3.6% | 36,435 | 34,977 | 4.00% |
| FineWeb | 28.7% | 36,245 | 34,682 | 4.31% |
| arXiv | 16.5% | 38,134 | 37,178 | 2.51% |
| YouTube | 14.6% | 34,278 | 32,822 | 4.25% |
| PrimeIntellect Math | 0.5% | 41,253 | 40,625 | 1.52% |
| Swallow Math | 6.1% | 40,694 | 39,995 | 1.72% |
| FineWeb-Edu | 15.0% | 36,002 | 34,305 | 4.71% |

Sixteen held-out excerpts per source. Ratio of mix-weighted counts: **3.96% fewer tokens**, not the much larger improvement reported against 8K by the training script. This tells us nothing yet about prediction quality or speed.

The native pack converter used to consume the start of the next character after a stray leading UTF-8 continuation byte. It now preserves split-edge fragments as bytes and rejects malformed interior sequences. Python/native checks passed for both vocabularies on 54 sampled documents/fragments plus Unicode, long runs, literal control text, EOD (including ID 65,535), truncated edges and invalid inputs. Python Unicode database 16.0.0. Full 1,024-target repack launched separately under `trained-models/pretrain-packs` using the original 8K streams.

### 19 December 17:42 UTC · Separate the projection cost from the vocabulary change

Keep the same read-conv core. Use a shared token table for input lookup and vocabulary scoring, with **separate** bias-free 256→512 and 512→256 projections. The output logits now have only 256 content dimensions plus a vocabulary bias. Potential drawback: rare words have fewer examples and the lower-rank output can restrict learning. `factor-32k` isolates the projection change. `factor-64k` restores almost the same parameter count as `read-conv`. Use `pretraining.byte_quality` to compare the same text, not per-token losses from different vocabularies. Repacking and sampling different rows means training examples are not paired byte-for-byte.

| Model | Parameters | Median update ms | Peak allocated MiB | Cached samples/s (tokens) |
|---|---:|---:|---:|---:|
| Read-conv | 53,681,341 | 153.31 | 3,300 | 230.8 |
| Factor 32K | 45,554,877 | 149.91 | 3,256 | 239.5 |
| Factor 64K | 53,976,253 | 160.57 | 4,054 | 229.6 |
| Factor 64K, 2+1 rows | 53,976,253 | 173.34 | 2,800 | 230.6 |

Single-GPU microbench, random weights, three rows of 800, seven timed updates, three warm decodes after 512 input tokens. Use the unsplit batch: ample headroom and faster. The 4.7% increase in time per update for 64K roughly cancels the measured compression benefit. Quality will decide. The volume of vocabulary logits grows even when the weight matrix stays the same size.

### 19 December 17:46 UTC · Pack and projection checks

All seven new manifests match the original source hashes. Checked every shard's SHA-256, ID bounds and row overlap, including between shards. **53,723,574 training and 4,685 validation windows** at 1,024 targets each, 800 used by the trial. `verified-64k.json` records source counts and manifest identity.

Of 18,257,811 resulting IDs on the fitting sample, just 718,682 (3.94%) use the extra merges. A typical new entry appeared 20 times versus 77 for an older merge. 210 added entries never surfaced as final tokens because later merges can absorb them. On held-out excerpts the added entries cover 3.90% of tokens (mix weighted). “ photosynthesis” and “ mitochondria” each go from three tokens to one, but “ Lizards” and “ Geckos” are unchanged. Don't assume a larger table solves that particular prompt. See `token-frequency-64k.json`.

CUDA checks: both projections and the shared table received finite nonzero gradients, including training with the maximum ID. Graph training, optimizer and cached decoding through position 799 worked. Largest measured incremental logit difference from full-prefix inference was below 0.0015. A full unchunked reference loss calculation triggered an allocator retry at 64K; it completed and agreed with the ordinary chunked validation path within 0.000004 nats per token. Monitor the live 64K job separately. The original 76k suffix results reproduced, and all 34 configurations round-tripped. Both tokenizers preserved the same continuation boundaries across all 512 passages (112,491 scored bytes). Read-conv at 12k: **1.44642 bits/byte**.

[Lotz et al.](https://aclanthology.org/2025.acl-long.1546/) found limited English task differences across their tokenizer choices. [Huang et al.](https://proceedings.mlr.press/v267/huang25bb.html) instead expanded **input** vocabulary with multi-grams, without making the model predict every extra symbol. Neither predicts a guaranteed improvement from doubling a tied output vocabulary. This is why the narrowed 32K model matters as a separate control.

### 19 December 18:16 UTC · First-pass depth history at full width

Letting the second pass look up first-pass groups **hurt** relative to within-pass reads on all eight sources: suffix +0.02874 [0.01950, 0.03827], 119 more active seconds, no clear improvement in prefix gain. The two paths gave similar fact-pair results (five lost, six gained). Subject–verb agreement 20/24, category pairs 3/24, relations 4/24, changed plans 0/24. Less list repetition (4.9% vs 22.6%) but one list stopped early and another switched from camping gear to cooking. High sensitivity to flattening read weights (+0.37909 nats) means the model used its depth preferences, not that history made it better. Don't advance this over `read-base`.

### 19 December 19:30 UTC · Does 64K repay the bottleneck?

Same read-conv core and 28.8M targets. Lower bits per byte is better. Scores are paired on 512 periodic passages; time includes validation and checkpoint writes. Four-gram rates refer to each tokenizer's own tokens, not identical spans.

| Vocabulary × token width | Bits/byte | Active s | Fact pairs /32 | Agreement /24 | Categories /24 | Relations /24 | Plans /24 | List repeat | Other repeat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32K × 512 | 1.44642 | 2,113 | 8 | 13 | 2 | 4 | 3 | 31.72% | 0.75% |
| 32K × 256 | 1.49046 | 2,042 | 8 | 20 | 1 | 4 | 4 | 11.02% | 1.29% |
| 64K × 256 | 1.47673 | 2,291 | 8 | 21 | 2 | 2 | 1 | 28.23% | 0.73% |

At fixed width, increasing the vocabulary recovered **0.01372 bits/byte** [0.00733, 0.02032], helping six of eight sources, not either math source. It did not recover the full cost of narrowing. Compared with the full-width 32K table, 64K lost 0.03031 bits/byte [0.02395, 0.03661] and took 8.4% longer. Worse on all eight sources. Intervals use 3,000 paired within-source resamples, not additional training seeds. Subject–verb agreement improved in both narrow variants, but no gain on swapped facts, and both reptile samples still degenerated into numbers. One 64K sample stopped before 16 tokens. Keep 32K × 512 for now. This doesn't settle larger vocabularies with long training or a different head. [RecursiveGPT](https://arxiv.org/html/2608.26973v1) used **untied** factorized input and output tables, unlike our shared table.

An additional intervention on `read-base-carry`: removing only prior depth history hurts suffix loss by 0.11797, versus 0.00640 for only the direct message or 0.03468 for only previous-pass KV. Keeping only depth history costs 0.04815; removing all three routes costs 0.25666 [0.23673, 0.27762]. Restoring reproduced the original score. Depth history became the main pathway rather than a free extra benefit.

### 19 December 19:31 UTC · Mixed branch memory recovery

The 64K run finished. The next trial (`branch-mixed`) ran out of memory on its **first validation** with the graph and optimizer resident, before a checkpoint. The 2+1 configuration had passed isolated training but left too little space on this shared desktop. Switch all three 768-channel variants to 1+1+1 rows, still one AdamW update for 2,400 nominal targets. No other GPU processes were interrupted. Checked three different target masks including a fully ignored row: relative gradient differences below 0.48% against unsplit FP16. Optimizer and validation with graph retained passed for mixed, mixed-read and 12×64, peaking at 2,487, 2,546 and 2,457 MiB allocated respectively. At least 1,825 MiB free in those checks. Earlier timing estimates used 2+1; use actual training times for selection.

### 19 December 19:41 UTC · Independent concept and state-tracking check

Do our tiny hand-written probes miss real knowledge? Use [BabyLM 2026 public evaluation data](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Evals/tree/8d52da9424a9ff30b9e8266c4f751aba9c504233) following its [choice ordering and “nothing” exclusion](https://github.com/babylm-org/babylm-eval/blob/main/strict/evaluation_pipeline/sentence_zero_shot/read_files.py). This is a local diagnostic, not an official benchmark submission. [The 58M BabyLM corpus comparison](https://arxiv.org/html/2611.07812v1) motivates measuring these skills separately. Use only COMPS and regular box tracking. EWoK's archive was encrypted; it was not used.

`pretraining.knowledge` measures summed conditional log probability of the answer, not the prompt. For each of 256 properties sample one concept and retain all four distractor types. Ask which concept fits the property, then repeat via made-up names with and without another definition. For tracking, use five choices and split by scene; move a trailing space to the answer so the encoding matches complete text. A tie is not a win. Checked all 13,642 completion boundaries under both tokenizers and compared batched GPU scores against independent full forward passes (max discrepancy 0.013 nats in the sampled cases). Reserve 256 other properties and the other 99 scenes for confirmation. Public examples might occur in pretraining; this is not a contamination audit.

| Checkpoint | Property | Via invented name | Distractor first | Distractor second | Static box | After operations |
|---|---:|---:|---:|---:|---:|---:|
| Read-conv 12k | 49.12% | 47.85% | 46.68% | 55.08% | 49.81% | 11.31% |
| Factor 32K 12k | 46.97% | 48.63% | 48.24% | 50.88% | 45.17% | 10.59% |
| Factor 64K 12k | 51.07% | 51.07% | 46.58% | 55.18% | 50.19% | 10.83% |
| Memory 12k | 46.00% | 46.68% | 48.44% | 51.46% | 48.65% | 11.43% |
| Original 76k (later reference) | 49.22% | 53.91% | 45.02% | 54.20% | 34.36% | 15.28% |

1,024 comparisons in each concept column (chance 50%), 259 static and 831 changed box questions (chance 20%). Bootstrap by property or scene, **not** by individual question. The 64K minus read-conv property difference spans −2.73 to +6.74 percentage points at 95%; no convincing vocabulary win. All three 12k models can often find text already in the prompt but are **below chance** once the state changes. A stale answer matching a literal substring can beat the correct updated state. The original 76k model still struggles. Do not equate improved next-token loss with working memory. Recheck on longer runs.

### 19 December 20:37 UTC · Retire mixed-width branches

Stopped `branch-mixed` at update 9,869 (23,685,600 nominal targets), preserving the latest model and optimizer. At the last common validation, update 9,500, it needed **3,719 s vs 1,598 s** for the original (2.33×) and **1,677 s** for read-conv. Loss was worse too: 4.12982 vs 4.06444 and 3.99887 respectively. Even 8×64 was faster (2,166 s) at similar loss (4.12087). This measures the cost on our GPU, including the one-row memory workaround.

Per Will's speed cutoff, drop mixed widths, the selective mixed-read follow-up and the 12×64 control intended to isolate width at 768 channels. No 12k quality result for these three. Preserve the implementation and checkpoint for reproducibility. The separate 512-channel integrated trials still test whether a full-width block inside each pass restores use of the first pass.

### 19 December 20:40 UTC · Integrated 8×64 preview headroom

Validation at 500 passed, but the subsequent generated preview needed an allocator retry. It recovered without losing the update. Resumed at 605 using 2+1 rows, same data cursor, optimizer, batch and schedule. Three uneven-target tests gave relative gradient error below 0.41% versus unsplit FP16. The retained training graph, AdamW update, validation and two successive previews passed with 1,587 MiB free. This means the integrated and ordinary 8×64 runs use different memory schedules after 605. Do not attribute all their wall-clock difference to architecture.

### 19 December 20:59 UTC · Do slots help update box contents?

Tested the saved memory checkpoint on the independent tasks above. After changes it scored 11.43% vs read-conv's 11.31% (paired 95% interval on the difference −2.20 to +2.46 percentage points). These are different trunks, not a clean slot ablation. The model uses the slots, but no evidence of useful state updating yet. The 104,465 extra parameters (+0.195%) and 4 KiB of FP32 state per sequence are small; active time increased 6.8% relative to the original. Keep the longer comparison.

### 19 December 21:00 UTC · Combine slot memory with the strongest early trunk

`read-conv-memory`, 53,785,806 parameters. Add the same eight-slot module after the fourth block's read in each pass, without moving the reads relative to the original core blocks. The next group now includes the slot update. Compare directly with `read-conv` at 12k, including held-out suffixes, independent tracking, and active seconds. The centre bypass now measures the effect of removing slots from the trained combination. A useful intervention result alone is not enough to promote it. Queue after the two 576-wide models. Model settings round-tripped; CUDA graph training and optimizer, chunked validation parity, cached prefill and decoding through position 799 passed (max checked logit difference 0.00293).

### 19 December 21:07 UTC · Does a dedicated local layer help keep the topic?

`read-local` (53,679,933 parameters) keeps the 128-token attention at block six but drops the 64-token attention at block two. Compare against `read-conv` and `read-base` at 12k, with zero and two dedicated locals respectively. All retain global attention, second-pass local attention over the current stream, and block reads. CUDA graph update, config round-trip, chunked validation and cached predictions across 127–129 and up to position 799 passed (max checked logit gap 0.00244).

The existing 160-token prefix swap mixes near and distant effects. Instead use the first 128 tokens of the same 512 development excerpts: swap the first 64 within source, preserve 32, predict 32. All cues fit a 128-token window, but none is in direct reach of three successive seven-token convolutions alone. Measure real NLL and the cost of swapping, then inspect matched generations for drift. A sensitivity increase alone can indicate a penalty for an unnatural splice, not better writing. Compare the trained models, not just the attention masks.

### 19 December 21:32 UTC · Longer local attention comparison and integrated 8 × 64

Will's hypothesis: useful local retrieval may emerge late. Do not eliminate `read-local`, `read-base` or `read-conv` on the early screen. Queue all three through 100.8M and 182.4M targets at identical schedules. At 28.8M, two locals minus zero on the 128-token probe: NLL +0.00697 [−0.00577, +0.01913], prefix benefit −0.00432 [−0.01405, +0.00601]. Neither difference is conclusive. Save individual scores beside the checkpoints as `near-STEP.json`.

Moving the full-width block inside the eight-branch loop restored **some use of pass one**. Removing both routes cost 0.05448 [0.04896, 0.05982] instead of 0.00148. Restoring the original reproduced the reference exactly. Yet real suffix loss changed by +0.00489 [−0.00517, +0.01459] and validation was slightly worse. More prefix sensitivity (+0.01469) and little repetition didn't prevent a reptile list drifting into arithmetic. Don't promote this layout.

### 19 December 22:03 UTC · Close the parallel comparison

Moving the output block into each pass improved 4 × 128 suffix prediction by 0.01961 [0.00947, 0.02987] versus its own control, while reducing the benefit of the true prefix by 0.01222. Removing both first-pass routes cost only 0.01354 [0.01095, 0.01610], up from 0.00777, far below read-conv's 0.23256. Restoring the weights reproduced both scores. The reptile list repeated equations and cats. Neither comparisons nor changed plans survived both question directions. Integrating after expansion can reopen the gate, but neither parallel design beats the simpler alternatives on learning or coherence. Retire the remaining branch variants.

### 19 December 22:26 UTC · Knowledge per stored parameter

Do not pursue MoE: Will cares about total stored weights, not just active weights. [Allen-Zhu & Li](https://arxiv.org/html/2404.05405) found even attention-only models could store facts at high exposure and that gated FFNs sometimes learned less effectively at lower exposure. [A later capacity study](https://arxiv.org/html/2610.34553v1) shows why counting embeddings matters. These controlled memorization results do not establish a universal natural-text capacity or localize all facts to FFNs.

Queue `read-relu` after the local screen. Instead of three 512 × 1,024 matrices use two 512 × 1,536 matrices per FFN (transposing the output). Same 22,020,096 unique FFN matrix weights, 7,168 fewer biases, 53,674,173 total. This compares whole FFN designs, not the gate in isolation: activation, precision path and width change too. Preserve the residual gates and depth reads. Compare to `read-conv` on independent properties, generalization, tracking and language loss, not just speed. Verified all 14 distinct FFNs and the matrix count, config round-trip, CUDA graph update, validation parity and cached predictions through 799 (max checked logit gap 0.00098).

### 19 December 23:07 UTC · How to spend the 576-wide budget

| At 28.8M targets | Loss | Last five | Active s | Suffix | Prefix gain | Fact pairs /32 | Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 outer layers, 960 FFN | 3.90949 | 3.95709 | 1,951 | 3.48101 | 0.33887 | 5 | 2.46% |
| 4 outer layers, 1,280 FFN | 3.93719 | 3.98476 | 1,846 | 3.50817 | 0.33175 | 7 | 1.61% |

The wider FFN saved 105 seconds but lost on real continuations from all eight sources (+0.02716 [0.01683, 0.03820]). It managed “A sleeping bag” before drifting to “A swimming table” and “A flying shirt”. The deeper version turned reptiles into equations. Neither consistently reversed a relation or a plan in both question directions. The deeper layout essentially tied `more-conv` on time and validation but trailed `read-conv` by 0.02879 [0.01874, 0.03868] on suffix loss. Neither beats Wide for learning per hour. Do not extend either. This tests allocation between depth and FFN, not width alone.

### 19 December 23:11 UTC · Are the larger vocabulary's entries undertrained?

Will's question is about learned representations, not compression. Replayed the first 12,000 successful updates' row indices with seed 42, original source schedule and citation cleaning, counting next-token targets (not retries, masked padding, or negative softmax gradients). Each pack samples its own rows. Exclude 12 control IDs per vocabulary from the distributions.

| IDs | Median positive targets per ID | Under 10 | Under 50 | Never a target |
|---|---:|---:|---:|---:|
| 32K ordinary | 141 | 584 | 3,352 | 173 |
| 64K ordinary | 50 | 5,805 | 32,572 | 1,317 |
| 64K newly added merges only | 29 | 4,518 | 26,663 | 993 |

The 32,768 extra merges accounted for 1,047,094 of 28,731,890 valid targets (3.64%). Sparse exposure is plausible, not a demonstrated explanation: the 64K model already beats 32K at 256 channels, and may still be constrained by that output width. Continue both factorised models to 100.8M alongside full-width 32K. Compare change in bits per byte on identical passages and property knowledge. Deprioritize hourglass and pyramid-64 extensions to make room: both lost on matched-target and suffix quality, with stronger narrow alternatives retained.

### 19 December 23:45 UTC · Slots on the convolution and depth-read trunk

| 28.8M targets | Active s | Validation | Suffix | Prefix gain | Facts /32 | Static box | Changed box | Property | Via invented name |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Read-conv | 2,113 | 3.88098 | 3.45221 | 0.34098 | 8 | 49.81% | 11.31% | 49.12% | 47.85% |
| + slots | 2,167 | 3.89354 | 3.46894 | 0.33898 | 6 | 40.93% | 9.99% | 47.85% | 50.00% |

Adding slots cost 2.6% more time. Bypassing them after training hurt suffix loss (+0.04781), yet training with them also hurt versus the matched control (+0.01673 [0.00717, 0.02607]). Box recall fell 8.88 points [−14.82, −2.36] when nothing moved. Tracking changes was inconclusive (−1.32 points [−4.03, +1.53]). No comparisons or changed plans survived both question directions. Repeated four-grams fell in lists (31.72% to 17.47%) but rose elsewhere (0.75% to 2.85%). The camping list cycled through types of “bag”. Do not add slots to the leader. The original-trunk memory extension remains an independent check for later gains.

### 20 December 00:21 UTC · Early topic continuity

| Targets | Dedicated locals | Validation | Near NLL ↓ | Near gain ↑ | Lists repeat | Other repeat |
|---|---|---:|---:|---:|---:|---:|
| 28.8M | None | 3.88098 | 3.50985 | 0.28621 | 31.72% | 0.75% |
| 28.8M | 128 | 3.92753 | 3.53201 | 0.27507 | 5.38% | 2.04% |
| 28.8M | 64 + 128 | 3.89083 | 3.51682 | 0.28189 | 22.58% | 0.70% |
| 100.8M | None | 3.38041 | 3.04332 | 0.29873 | 16.13% | 4.43% |
| 100.8M | 128 | 3.38377 | 3.03858 | 0.30093 | 1.34% | 0.80% |
| 100.8M | 64 + 128 | 3.37781 | 3.03215 | 0.29798 | 2.96% | 0.11% |

One local took 2,147 active seconds. It trailed zero on the 128-token passages by 0.02216 [0.00881, 0.03615] and on the standard longer suffixes by 0.05055 [0.03892, 0.06243]. It repeated less on four lists but invented reptile names and switched from geckos to a code heading. Zero locals mostly emitted numbers; two switched to kitchen units and cats. No clear topic winner. Continue all three to distinguish early learning speed from later retrieval.

### 20 December 00:52 UTC · Dense FFN result

ReLU saved 16% of training time (1,775 vs 2,113 s), but validation was 3.91543 vs 3.88098. Suffix loss rose on all eight sources (+0.03217 [0.02296, 0.04165]). ReLU got 5/32 fact pairs and suggested “How will I eat a ball?” for a camping list. Property knowledge (48.05%), invented names (50.59%) and changing boxes (12.39%) were not convincingly better. Static box recall fell to 40.15% (difference −9.66 points [−17.05, −1.91]). Keep SwiGLU. ReLU may suit a compute-limited budget, but no evidence it buys more knowledge for our stored weights.

### 20 December 00:52 UTC · When does a third pass help?

Will proposed learned stopping after 1–4 passes. [Wu et al.](https://arxiv.org/html/2610.32246) found that training a mixture of depths can misrepresent actual exits. [Mishra et al.](https://arxiv.org/html/2610.09013) address missing KV entries and encourage varied depths with an aggregate budget. Waltzer would also need a policy for skipped convolutions' history. First measure the opportunity without a new head.

Run the 12k three-pass checkpoint with one, two or three full passes on 512 development passages. Suffix NLL was 4.27279, 3.82998 and 3.49166 (last reproduces the normal score). Calibrate thresholds on 32 passages per source and evaluate on the other 32. On 16,384 predictions, pass three improved NLL by over 0.5 on 31.45% and worsened it by over 0.5 on 11.34%. By increasing quartiles of pass-two uncertainty, average reductions were 0.135, 0.262, 0.332 and 0.569 nats/token.

Exit the most confident third after one pass, then the more confident half of remaining tokens after two. On the evaluation half, selecting these precomputed outputs averaged 1.990 passes with NLL 3.75617, better than forcing two (3.85529), worse than three (3.53173). This is **offline routing**, not a speedup: full prefixes, output projections and every depth were computed. Nor is forcing this checkpoint to stop early equivalent to training for two passes. No evidence yet it beats a two-pass specialist. Keep the per-token losses and uncertainties in `three-s42-b3/depth-12000.npz` for comparison at 42k.

### 20 December 02:21 UTC · Do the depth reads keep helping?

At 100.8M `read-conv` still beats `more-conv` on suffix NLL (−0.00925 [−0.01644, −0.00201]) and prefix benefit (+0.00781 [0.00162, 0.01396]). The NLL advantage narrowed from 0.02117, a change of 0.01193 [0.00024, 0.02328] resampling the same passages across both ages. Uniform reads now cost 0.29518. It learns more per token but reached validation below 3.4 in 7,042 active seconds vs 6,722 without reads. Automatic inter-stage scoring now includes near-context, byte and external checks on the relevant trials.

The better loss did not buy consistent reasoning. Agreement 22/24, categories 4/24, relations 4/24 and changed plans 3/24. Property 49.51%, invented name 51.86%, static box 40.54%, changed box 13.12%. One geography example mixed continents and repeated dashes, accounting for 50 of 80 repeated non-list four-grams. “A large backpack” was followed by a truck and repeated inch measurements. Keep measuring at 182.4M, not a conclusive quality win.

### 20 December 03:53 UTC · Two local layers overtake zero

The 128-token NLL gap (two locals minus none) flipped from +0.00697 to −0.01116. Paired change −0.01814 [−0.03479, −0.00215] across the same passages. The standard suffix NLL also favours two (−0.01055 [−0.01855, −0.00258]). Cost: 215 s more, 2.9%. A difference in sensitivity to the swapped near prefix is not established (−0.00075 [−0.00965, +0.00787]). Better prediction is not proof of better retrieval.

At 100.8M the two-local model repeated far less on these samples and started the camping list with “A sleeping bag”, but soon drifted into kitchen measurements. Reptiles became percentages or battery capacity. Agreement 23/24 and categories 8/24, but only 1/24 relations and 0/24 plan changes. Property 49.32%, invented name 49.12%, static box 39.77%, changed box 12.03%. No clear independent reasoning advantage. Treat `read-base` as a quality contender, not a settled result. Recheck at 182.4M.

### 20 December 05:23 UTC · One local closes the early gap

Compared with zero, the 128-token layer went from 0.02216 worse to 0.00474 better on near NLL (paired change −0.02690 [−0.04393, −0.00993]). The endpoint alone is inconclusive. Two locals remain better on longer passages by 0.01392 [0.00587, 0.02241] vs one. Both local layouts repeat less than zero on the current samples. The one-local camping list began “A sleeping bag” but switched to a truck; reptiles became cats and arithmetic. Property 48.63%, invented name 54.10%, static box 45.56%, changed box 14.80%. No reliable independent win. The two-local layout leads on prediction quality for now.

Reconstructed 42k scheduled exposures using the same seed and masks. Median ordinary target counts: 491 (32K) and 174 (64K). New 64K merges: median 102, 6,056 below 50, 501 unseen, 3,648,190 of 100,565,093 valid targets. Compare to the earlier median of 29 when both resumed models finish.

### 20 December 08:26 UTC · Does 64K catch up as its tokens get more exposure?

| Vocabulary × width at 100.8M | Active s | Bits/byte ↓ | Property | Invented name | Static box | Changed box | Repeated 4-grams |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K × 512 | 7,393 | 1.24368 | 49.51% | 51.86% | 40.54% | 13.12% | 6.43% |
| 32K × 256 | 7,137 | 1.27174 | 47.17% | 50.49% | 37.45% | 11.55% | 1.21% |
| 64K × 256 | 7,977 | 1.27076 | 51.46% | 54.88% | 45.17% | 13.84% | 1.00% |

Same 112,491 continuation bytes. The 64K gap to full-width 32K shrank from 0.03031 to 0.02708 bits/byte, an uncertain change of −0.00324 [−0.01078, +0.00435]. Full-width 32K still wins on all eight sources. The smaller factorised 32K narrowed its deficit more (−0.01597 [−0.02130, −0.01079]); the two factorised models are now effectively tied (64K minus 32K −0.00099 [−0.00622, +0.00436]).

On the 357 continuations containing a new merge, 64K beat factorised 32K by 0.02256 bits/byte at 12k but only 0.00258 at 42k. Against full-width 32K, the deficit on these passages actually went from 0.02511 to 0.02728. Most of the overall narrowing came from the 155 continuations without a new merge (0.04492 to 0.02649). This exploratory split is not a controlled measure of rare-word learning: prompts can include new merges too.

64K got 10/24 semantic pairs, 5/32 fact swaps, and 45.61% on both distractor orders versus 39.55% for full-width 32K (difference +6.06 points [2.25, 9.96]). No clear basic property or state-tracking advantage. One towel answer mentioned evaporation, another denied it. Camping wandered from a bicycle to cats. Given the slight narrowing and transfer signal, queue 64K to 182.4M against `read-conv` before ruling it out. Keep full-width 32K as default.

### 20 December 09:20 UTC · Does processing fewer positions encourage topic continuity?

The width pyramid still produced one state per token and barely needed its 16-channel centre. Try the other axis: 800 contextual states → 200 phrases → 50 concepts → 200 → 800, all width 512. Three token blocks precede and follow the hierarchy. Sample contextual vectors starting at index zero at each 4× reduction. Two passes through six global attention blocks at the slowest rate. Add each normalised coarse message to its skip **from its anchor onward**, not backwards over its inputs. These are clocks, not annotated semantic boundaries. A fixed decode graph revisits the latest coarse attention slot between anchors; it does not skip that compute.

Inspired by [H-Net](https://arxiv.org/abs/2507.07955) and [DLCM](https://arxiv.org/abs/2512.24617), but use fixed strides instead of a learned segmenter. [Future Summary Prediction](https://proceedings.iclr.cc/paper_files/paper/2026/file/693d7541bd31cca2dcb780abfd8d204c-Paper-Conference.pdf) tested substantially larger models. We do not know if that benefit transfers here.

Four matched seed-42 trials to 12k (28.8M targets each), same 32K data, optimiser and initial trunk:

- `hierarchy` (53,670,873): plain next-token control.
- `hierarchy-bow` (54,197,209): predict the distribution of future token occurrences with the tied table. Repetitions count; no guessed stopword list.
- `hierarchy-semantic` (54,197,209): cosine distance to the mean of detached current token embeddings. No external teacher. This is a lexical proxy, not a guarantee of semantics.
- `hierarchy-contrastive` (54,197,209): identify that mean among the three batch rows at the same offset, temperature 0.1. Two possible negatives, sometimes fewer; no overlapping negatives from the same row.

At phrase and concept anchors respectively, predict the next 16 and 64 shifted labels, each weighted 0.1. Skip windows extending beyond the row; exclude padding, the document delimiter and everything after it in a window. Targets never enter the causal path. Compare plain next-token loss, near and far passage scores, topic drift in paired samples, factual transfer and active time. Separately zero each bridge to check whether the model actually uses the slow path. Compare auxiliary variants with `hierarchy`, not just the older flat model.

All 41 profiles round-tripped through JSON. CUDA Graph forward/backward and replay passed at batch 3 × 800 with finite gradients for the four new models, original and MTP. Initial token losses matched across all four. Checked masked, empty and short targets, gradients to both heads, and unchanged prefixes under suffix edits across anchor boundaries. Cached vs full logits: maximum absolute error 0.00269 across prompts of 1, 7, 16 and 783 tokens, including position 799. The first probe reused convolution history from warmup; fresh prefill before capture fixed the measurement. Released probe-only autograd references before capture as well. Queued immediately after `wide-edges` at 42k.

### 20 December 09:42 UTC · Wider edges at 100.8M

`wide-edges` finished in 6,299 active seconds, validation 3.39885 (last five mean 3.40936). The wide input/output helped slightly versus `wide` (3.40345 in 5,683 s), but the paired suffix difference was inconclusive (−0.00824 [−0.01781, +0.00109]). Compared with `read-base` it benefited more from a real prefix (+0.00769 [0.00052, 0.01488]), yet still predicted the actual suffix worse on seven sources (+0.02340 [0.01455, 0.03202]). Only 0.50% repetition, but the camping list became a kitchen and office. 6/32 fact swaps, 50% property, 33.20% static and 13.00% changed boxes. Not a reason to displace either the quality or speed leader.

### 20 December 10:58 UTC · The hierarchy uses phrases much more than concepts

All four reached 28.8M targets. Bridge columns are the **increase** in suffix loss after zeroing one message. Larger means the trained model relied on it more, not necessarily that the architecture is better.

| Objective | Active s | Validation ↓ | Suffix ↓ | Prefix gain ↑ | Remove 4× | Remove 16× | Repeat | Swaps /32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 1,054 | 4.00105 | 3.57453 | 0.34459 | 0.60549 | 0.00060 | 2.82% | 7 |
| Bag | 1,116 | 3.99924 | 3.56778 | 0.33192 | 0.24329 | 0.00296 | 1.76% | 4 |
| Cosine | 1,059 | 3.99937 | 3.57172 | 0.33541 | 0.40058 | 0.00172 | 3.18% | 4 |
| Contrastive | 1,058 | 3.99251 | 3.56266 | 0.33384 | 0.19267 | 0.00187 | 0.73% | 2 |

Contrastive improved suffix loss versus no extra objective (−0.01187 [−0.02088, −0.00281]) but not clearly on nearer passages (−0.00786 [−0.02081, +0.00513]). The benefit of the true distant prefix actually fell (−0.01075 [−0.01885, −0.00310]). The camping list veered into keyboard controls and a toilet. Basic properties improved from 43.16% to 47.46%, still compatible with chance; solving both distractor orders stayed at 41.50%. Changed-box accuracy stayed under 16% for every variant. None solved topic drift. Reentry saturated near one on plain and cosine, near zero on bag and contrastive. Cross-loop attention can still read the first pass.

`read-base` scored 3.89083 validation and 3.46065 suffix in 2,178 seconds. The hierarchy trails per token but trains about twice as fast. Extend contrastive to 24,500 steps (58.8M targets, projected 2,160 seconds) for a fairer time comparison after `memory`. Same schedule, so it will also be further into decay.

Measured median CUDA Graph teacher-forced decode on identical random IDs, 32 prompt + 128 timed positions, three warm trials without sampling. `read-base` 233.2 tokens/s; plain, bag, cosine and contrastive 205.5, 206.1, 205.5 and 205.5. Fixed graph replay revisits coarse layers every token. Cached vs full FP16 logits differed by at most 0.01172, with 127/128 matching argmaxes on plain and 128/128 on the others. Training speed does not imply faster decoding.

### 20 December 12:26 UTC · Working memory at 100.8M targets

`memory` took 7,337 s and scored 3.39898 vs original 3.39388 in 7,002 s. Against `read-base`, suffix loss was +0.02282 [0.01486, 0.03111] with no reliable prefix gain. It solved both distractor orderings more often (43.75%, difference +5.66 points [1.56, 9.77]), but changed-box accuracy stayed at 12.27%, basic properties 49.12% and fact swaps 4/32. The camping list went from “A sleeping bag” to an owl and half an egg. Repetition 1.79%. No general improvement in retaining state. Do not promote the slots.

### 20 December 12:46 UTC · The hierarchy wins on prediction per hour, not yet on reasoning

Compare contrastive at 24,500 updates (2,158 s) with `read-base` at 12,000 (2,178 s). Validation **3.68591 vs 3.89083**. Real suffix loss fell on all eight sources, −0.19177 [−0.20773, −0.17565] on the longer passages and −0.18459 [−0.20335, −0.16538] nearby. Distant prefix benefit rose +0.01102 [0.00070, 0.02071]. This includes exposure to twice as many tokens and more LR decay. At identical 24,500 steps the original still scores better (3.59846 in 4,094 s).

Both distractor orders improved to 47.66% (+6.64 points [2.34, 10.94]), but basic properties 44.63%, changed boxes 14.32%, fact swaps 4/32, semantics 3/24, relations 0/24. Repetition 2.47%; camping switched to calories after a sleeping bag. Removing the concept message cost 0.00341 vs 0.22570 for phrases. The weak conceptual path remains a concern. Extend to 42k and 76k: test whether the wall-time advantage survives later training and reaches tasks other than word prediction.

### 20 December 14:09 UTC · Spend the loop where the model actually reads

`pyramid-16` finished 100.8M targets in 6,172 s, validation 3.41769. Disabling the centre cost just 0.00116 suffix loss, up from 0.00072 at 12k. Against `read-base`, suffix loss was higher on every source (+0.04059 [0.03206, 0.04892]); no extra prefix benefit. 24/24 agreement but 5/24 semantics, 1/24 discourse, 8/32 fact swaps, 14.56% changed boxes. Camping produced a succession of bags. Stop this width pyramid.

For sequence compression the contrastive 4× message mattered much more than the 16× one. Move four of six repeated global blocks to phrase rate **after** adding the concept message. Keep two passes at both scales, six shared blocks overall, all six outer token blocks and both auxiliary targets. This also introduces a second reentry gate. Compare `hierarchy-phrase` (54,199,258) to the existing contrastive result, then isolate two block reads inside that phrase loop with `hierarchy-phrase-read` (54,200,282). Queue both to 12k after the 42k contrastive stage. Look for improved prediction per token without losing the earlier advantage per hour, more consistent topic use and better transfer. No change to production defaults.

All 43 profile configs round-tripped. Both new models and the original contrastive model passed CUDA training-graph replay, finite gradients, target masking, prefix causality and cached decode checks through position 799. Max absolute cached logit error 0.00293. Both phrase variants started at identical next-token loss 10.50106.

### 20 December 15:04 UTC · Default to attention residuals in new experiments

Will chose to spend the GPU time on combined models rather than repeating the no-read comparison. Removed `hierarchy-phrase` before it trained. `hierarchy-phrase-read` runs directly after `three`. Treat block attention residuals as the default for all new experiments, not as a proven benefit in every architecture. Existing checkpoint extensions retain their original weights and topology. The comparison with `hierarchy-contrastive` now tests moving compute and adding reads together; it cannot isolate their effects.

### 20 December 15:52 UTC · Three passes at 100.8M

Validation 3.37450 vs original 3.39388 and `read-base` 3.37781. Active time 9,378 vs 7,002 and 7,608 s. Against `read-base`, no clear real suffix advantage (+0.00641 [−0.00190, +0.01473]) or prefix gain (−0.00158). Both distractor orders 45.70% (+7.62 points [3.32, 12.01]), changed boxes 15.88% (+3.61 [0.60, 6.96], still below chance), properties 47.66%, 8/32 fact swaps, 2.20% repeat. Camping started with a sleeping bag and drifted to beds. Some encouraging transfer but little prediction gain over the two-pass reader for 23% more time.

Within the three-pass checkpoint, evaluation-half loss at depths 1/2/3 was 3.67655/3.44187/3.00111. The offline entropy policy averaged 2.0003 passes and 3.24783. Third-pass gains by increasing second-pass uncertainty quartile: 0.160, 0.368, 0.456, 0.780. Useful allocation signal, not evidence for deploying early exits: full histories still available, no speed measurement and no improvement demonstrated over a separately trained two-pass model.

### 20 December 16:13 UTC · Combined phrase recurrence and attention residuals

`hierarchy-phrase-read` at 12k: 1,165 s vs 1,058 s for `hierarchy-contrastive`. Validation 3.99005 vs 3.99251, last-five mean 4.04012 vs 4.04971. Neither near nor far suffix prediction separated clearly (−0.00623 [−0.01851, 0.00589] and +0.00232 [−0.00778, 0.01219]). Removing phrase messages now costs 0.63495 instead of 0.19267; uniform reads cost 0.01888. Removing concept messages still costs just 0.00114.

Repetition 0.67% and 4/32 fact swaps. Both distractor orders fell from 41.50% to 35.94% (−5.56 points [−9.96, −1.07]); changed boxes 14.80%. The reptile list became arithmetic. No clear early win. Extend both checkpoints to 42k before deciding, given the substantial learned reliance on phrase processing and small advantage in recent validation.

### 20 December 17:30 UTC · Combined hierarchy at 100.8M targets

| Model | Active seconds | Validation | Suffix | Prefix gain | Swaps /32 | Both distractor orders | Static / changed boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hierarchy-contrastive` | 3,695 | 3.49728 | 3.07905 | 0.35190 | 1 | 46.78% | 30.89 / 15.40% |
| `hierarchy-phrase-read` | 4,068 | 3.49331 | 3.07729 | 0.35358 | 6 | 41.41% | 35.91 / 13.72% |

Moving the blocks and adding reads cost 10% more time for a small validation improvement. The real suffix differences are unresolved: −0.00176 [−0.00968, +0.00618] on longer passages and +0.00411 [−0.00771, +0.01558] nearby. The combined model won five more swapped pairs but lost 5.37 points [−9.57, −1.37] on both distractor orders and got just 1/24 semantic pairs. The camping list started with a tent but wandered into serving suggestions. Repetition rose from 1.10% to 1.84%.

The combined model relies on phrases (+0.66679 vs +0.26790 suffix loss when removed), barely on concepts (+0.00131 vs +0.00303). Uniform reads cost 0.00785. Reentry gates are near zero (concept 0.00096, phrase 0.01109); this does not disable first-pass attention. Both hierarchies trail `read-base` by about 0.12 suffix loss at equal targets. Extend the combined checkpoint to 76k too: projected 7,360 s vs 7,608 s for the flat reader at 42k. That comparison should show whether faster learning per hour still outweighs lower quality per token.

### 20 December 18:21 UTC · Does a third pass help the strongest flat reader?

`read-three` combines the original three-pass trial with the four within-pass residual reads of `read-base`. Keep the two local layers, 512 width and 32K token table, 53,686,733 parameters. The third pass improved some transfer scores without reads at 42k. Screen at 12k against `read-base` and `three` before spending more: look for better suffix prediction and knowledge, not just a cheaper early exit. Training the earlier three-pass model left only 814 MiB free mid-run. Split each batch of three into 2+1 rows with a common valid-target denominator for gradient accumulation. Timing includes that cost.

All 43 configurations round-tripped. CUDA Graph replay passed with finite gradients. Split vs full loss 10.496719 vs 10.496729 including ignored labels. Causal prefix and cached decode through token 800 passed with max absolute logit error 0.00513. Queue after `no-conv`, before the MTP extension.

### 20 December 18:25 UTC · Rank future large runs by learning per GPU hour

Will prioritised quality reached within the same training time. Use active training seconds for the primary learning curves, report held-out transfer, topic continuity and generation alongside loss, and retain equal-target comparisons as a diagnostic. This is not the optimizer learning rate. Compare the nearest logged validation readings; time to 3.6 is the first of two consecutive validations below that value.

| Model | ~20 min | ~36 min | ~60 min | Minutes to 3.6 |
|---|---:|---:|---:|---:|
| Original | 4.315 | 3.881 | 3.648 | 68.2 |
| Two-local reader | 4.325 | 3.891 | 3.657 | 71.1 |
| Wide | 4.067 | 3.775 | 3.574 | 56.6 |
| Three passes | 4.698 | 4.082 | 3.766 | 88.2 |
| Contrastive hierarchy | 3.936 | 3.686 | 3.504 | 46.3 |
| Combined phrase reader | 3.975 | 3.718 | 3.537 | 50.1 |

At one hour the hierarchy leads, but its advantage over the two-local reader has narrowed from 0.389 to 0.153. These pilot schedules decay by tokens, so the faster models reach a lower learning rate earlier. For finalist training, align warmup and decay fractions by active-time budget and compare at multiple time points. Do not extrapolate a constant advantage to multi-day runs.

### 20 December 19:55 UTC · Neither removing convolution nor adding a third reader pass pays off

`no-conv` reached sustained 3.6 loss in 80.1 minutes vs 65.3 for `more-conv`. At 100.8M targets, validation 3.41104 in 7,767 s. Worse real suffix prediction on all eight sources (+0.02320 [0.01527, 0.03154]) and less help from the true prefix (−0.01106 [−0.01763, −0.00392]). 6/32 fact swaps; reptiles turned into fractions. Keep convolution.

`read-three` used its learned reads (uniform preferences cost 0.19237) but reached sustained 4.0 loss in 48.7 minutes vs 30.3 for `read-base`. At 12k validation 3.93306 in 3,046 s vs 3.89083 in 2,178 s. Near suffix difference uncertain (+0.00538), longer suffix worse (+0.03932 [0.02742, 0.05211]), prefix gain lower (−0.02173 [−0.03346, −0.01086]). 8/32 fact swaps; static boxes 28.96% vs 41.70%; changed boxes 16.25%, still below chance. No extension. This rejects the present cost/quality tradeoff, not the possibility of a late crossover. Split-batch overhead is included.

### 20 December 21:22 UTC · Verified MTP speed at 100.8M

MTP validation 3.43100 in 7,222 s vs original 3.39388 in 7,002. Suffix loss worse than `read-base` on all sources (+0.05635 [0.04784, 0.06482]). 5/32 fact swaps, 0/24 relations; 0.90% repeat but camping became a restaurant then car ownership. Teacher-forced top-choice agreement was 61.15%, not the acceptance rate in free generation.

On the idle 2080, six warm runs per mode with the earlier two-position verification prototype: median sampling **303.3 → 341.2 tokens/s** (+12.5%, 27.7% median acceptance); greedy 312.7 → 556.2 (97.7% acceptance, susceptible to repetitive text). Both accepted and rejected paths exercised; maximum logit discrepancy 0.01172. The RMSNorm dtype warning indicates a non-fused path for these timings. Do not sacrifice language quality for this gain. A separate draft fitted after training would be a different experiment.

### 20 December 21:25 UTC · Calibrate longer runs to active time

Use `--schedule-steps` to isolate the long runs. Estimate 16 active hours per model from measured seconds/update, round to validation boundaries, warm up for 2% and cosine-decay to the existing floor. The clock does not enter optimizer math: interruptions cannot change the schedule. Compare actual active times, not nominal ones. `--until-step` remains the only explicit trial boundary.

Started the two-local `read-base` reference at seed 42, 320,000 schedule steps (768M targets). First 500 CUDA updates in `read-base-decay320000-s42-b3`: validation 8.03388, 0 skips, LR 0.0000234375. Paused for the ongoing screens. Verified schedule metadata, already-completed stage reuse for old and new directories, rejection of 0, negative and non-aligned schedules, and peak/midpoint/floor/after-floor LR 0.0003/0.000165/0.00003/0.00003. No held-back evaluations opened.

### 21 December 00:15 UTC · Close the 100.8M screen

`less-conv` scored 3.39474 in 7,333 s, essentially level with the original but slower. Sustained 3.6 took 71.4 min vs 65.3 with `more-conv`. Compared with the latter, no clear suffix difference (+0.00587 [−0.00240, 0.01440]); 4/32 fact swaps, losing nine and gaining none. Repeated 4-grams only 0.18%, yet camping went from a sitting bag to a house and an animal. Low repetition alone is not coherence.

`deep-64` scored 3.42646 in 6,904 s; 74.1 min to sustained 3.6. Worse than `pyramid-16` on all eight suffix sources (+0.01227 [0.00356, 0.02065]); 7/32 swaps, 2.76% repetition. Bypassing the single central block cost just 0.00068. This does not ablate the entire stack, but neither extra depth nor narrow channels justified their cost here.

Audited all 18 extended research snapshots: 42k validation and score steps match, tokenizer hashes match their reports, optimizer states present and strict model loading on meta succeeds. Parameter range 45,554,877–54,724,782. Proceed with the three local-attention counts, two hierarchies, 64K and the two faster flat controls at 76k. Keep confirmation data closed.

### 21 December 00:36 UTC · Learn both compression boundaries

Started `hierarchy-routed` (54,331,354 parameters) at seed 42 for 12k updates. Compare with `hierarchy-phrase-read`. Same tokenization, two passes at both coarse scales, phrase residual reads and contrastive objectives. [H-Net §2.2](https://arxiv.org/html/2507.07955#S2.SS2) learns where to select contextual vectors, not how to average a fixed window. Here two independent 64-wide query/key projections score adjacent states at each scale. Keep the first position, then accept cosine distance scores ≥0.5 on the paper's [0,1] scale, with one input of cooldown. Each selected vector updates a confidence-weighted causal moving average. Straight-through confidence supplies gradients even at skipped positions. Add 0.03 times each fourfold ratio loss. Future labels start at the actual underlying token.

Unlike the paper we still have BPE, and the cooldown bounds graph storage without dropping the tail. The maximum buffers are 400/200 rather than 200/50. The GPU processes padding, so measure actual time. Report both compression ratios and fractions collapsing to one anchor on paired validation passages. The earlier `read-conv` trial resumes after this screen.

CUDA checks passed: scan vs serial interpolation for lengths 1–800, ragged packing, cooldown, fixed/routed auxiliary alignment, EOD and padding, gradients and 3×800 graph replay (2,291 MiB allocated peak). Changing future tokens left prefixes unchanged. Cached graph logits vs full forward differed by at most 0.00293 for both routed and fixed phrase models at four prompt lengths through position 799. All 44 configurations round-tripped.

### 21 December · Why some vocabulary IDs receive no targets

Reconstructed the exact 42k schedule including ignored labels. Of 32,756 ordinary 32K IDs, 105 had zero targets: 13 impossible UTF-8 bytes, 27 other bytes, 37 intermediate and 28 terminal merges. Of 65,524 ordinary 64K IDs, 647 had zero: 13 impossible bytes, 23 other bytes, 257 intermediate and 354 terminal merges. Eleven reserved control IDs per vocabulary are separate. An intermediate merge can be absorbed into a longer one; terminal zeros need another explanation. We measured targets, not whether a row ever supplied an input or received a softmax gradient.

The original tokenizer used 8,000 stratified 4,096-ID excerpts from the old 8K packs. More representative samples may improve merge ranking, but cannot guarantee more exposures to rare pieces. Compare on the same held-out text before changing tokenization or packs.

### 21 December 00:39 UTC · Coarse reasoning followed by token refinement

Queued `hierarchy-refine` at 12k following `hierarchy-routed`: 3 concept passes, 3 phrase passes with reads, then 2 passes through the same three token output layers. 54,342,645 parameters, only 11,291 above routed. This tests the combined compute allocation, not which extra pass helps. No explicit topic or grammar labels.

A 783-token cache check exposed a real issue: during routed prompt prefill, padding displaced valid keys from later passes' local attention rings. The first new phrase then differed despite matching boundary decisions. Trim the two prompt buffers before filling caches (two scalar reads at prefill, none per generated token). The original 0.5343 maximum logit error at this prompt fell to 0.00195. CUDA checks passed on routed, refinement, fixed phrase and contrastive models: 3×800 training graph with finite gradients, masked targets, causal prefix changes, six decode starts from 1 through 783, maximum logit difference 0.00342. Refinement peaked at 2,873 MiB allocated. Rechecked EMA and label alignment, and all 45 config round trips. No training math changed for the running routed checkpoint.

The research cutoff has moved to **22 December 00:24 UTC**. The original two 16-hour schedules no longer fit. Preserve the eight 76k studies and use remaining time for a shorter matched-hour comparison, calibrating fresh schedules from measured throughput. Keep the earlier 500-step calibration separate; never compress a schedule mid-run.

### 21 December 00:46 UTC · Eight times the tokenizer sample

Fit 65,268 BPE merges on 64,000 stratified training excerpts (262,144,000 old IDs, 555,309,529 text bytes); take the 32K prefix and relocate the controls. Same eight-source proportions, leading spaces and single-digit rules. 216 s CPU, 1.76 GiB peak. No GPU interruption or active pack changes. Procedure, source selections, hashes and counts: `trained-models/waltzer-rd-20261218/tokenizer-study/{procedure,comparison}.json` and adjacent matrices. Both new merge-prefix and artifact digest checks passed.

Independent 48,000-block exposure sample excludes blocks in either fit. These are not the scheduled target counts above.

| Ordinary IDs | Zero uses | Of those, terminal merges | 1–9 uses | 1–99 uses |
|---|---:|---:|---:|---:|
| 32K original → larger fit | 89 → 57 | 26 → 4 | 166 → 118 | 1,200 → 862 |
| 64K original → larger fit | 635 → 155 | 367 → 19 | 1,379 → 526 | 16,239 → 14,398 |

On the 512 periodic validation excerpts the new 32K saved 0.209% [0.105–0.317%] of tokens, 64K saved 0.338% [0.237–0.444%]. On 918 routine validation rows: 0.206% and 0.406%. All four tokenizers round-tripped 146,651 fragments each. More samples substantially reduce slots spent on extremely rare merges, especially at 64K. They barely change sequence length. Prefer the larger fit for a new tokenizer trial; no measured improvement in model capability yet. Changing vocabulary identities needs new packs and new weights, not a swap into a running checkpoint.

### 21 December 00:47 UTC · Selection target: future assistant

Will wants **two tested base architectures** for larger-GPU runs, not a finished training run here. Spend the remaining comparison time on architecture and post-training response. Do not select on prose loss alone. The existing v3 code masks tools, user messages, host-supplied `<ASSISTANT>` and results. It trains call names, ordered arguments, terminators and answers. The standard loader assumes a flat FP32 release and the prepared local bundles have 8K IDs. Retokenize sampled structured interactions with the actual trial tokenizer and initialize isolated copies using their own architecture. Never run generated calls.

[BFCL multi-turn](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) motivates separating tool use from deciding not to call. [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) targets further task-specific training even at 270M parameters. Neither establishes that our sub-60M model can transfer. Test argument accuracy, changed tool results, direct replies with distractors and corrections to earlier messages. Separate a supplied correct call from the model producing the call itself.

### 21 December 00:59 UTC · Assistant transfer pilot

`scripts/waltzer_assistant` takes local v3 structured histories, not old 8K IDs. Sample 30,000 bundled tool rows, 3,000 direct Stack Exchange answers and 9,216 controlled interactions. Separate 400-row selection and confirmation sets: 20 cases per each of 12 unseen tool schemas (tasks disjoint between splits), 32 QA with distractors, 32 without, 24 weather questions with two conflicting results each, and 48 chat prompts. Half the weather catalogs use new aliases. Chat includes a prior turn or correction and social replies. Station names and phrasings are split-specific. The synthetic probes are template transfer, not open-ended chat quality.

Match the exact example stream on fresh FP32 weight copies at seed 42, batch six, 200-update warmup to 3e-5, fused AdamW and autocast. Retry the same batch on overflow. Report next-assistant cross-entropy only, not the hierarchy's auxiliary objectives. First-call exact requires every greedy token through `<EXECUTE>` to agree along the reference prefix (checking these jointly is equivalent to exact deterministic generation). For the answer, generate up to 48 tokens after the supplied result; require EOD, correct station, value and unit, and absence of the conflicting number. Joint success also requires the exact call. No tool dispatch, no forced choice.

| Base at 42k, after 500 updates | Multi-tool name / exact (228) | Exact weather calls (24 distinct) | Grounded / joint (48) | Chat criteria (48) | False QA calls with tools (32) |
|---|---:|---:|---:|---:|---:|
| read-base | 65 / 3 | 8 | 22 / 6 | 14 | 15 |
| hierarchy-phrase-read | 75 / 4 | 2 | 28 / 2 | 10 | 16 |
| factor-64k | 65 / 4 | 3 | 22 / 0 | 19 | 13 |

All three handled both numbers for every paired weather result, yet often garbled the station. After resuming `read-base` to 1,000, multi-tool exact stayed at 3, weather joint rose to 10, chat criteria to 27 (12/12 recalled but 0/12 corrected destinations) and false QA calls fell to 10. Early evidence points at copying arguments and distinguishing tools from ordinary conversation. Do not pick winners at 500 updates.

Both vocabularies produced identical structured hashes, all interactions fit (maximum 649/625 input positions). Verified role masks, disjoint probe entities/aliases, paired histories, wrong-argument rejection, pristine base digests, sampler cursors and optimizer recovery. A mistaken second concurrent GPU launch ran out of memory; no saved state was advanced by it. Run one GPU worker at a time. Mismatched base, tokenizer and wrong confirmation endpoint were rejected. No confirmation model performance inspected.

### 21 December 01:04 UTC · Copy a token without reconstructing it

Try [Copy-Paste Language Models](https://arxiv.org/html/2610.19247v1#S2.SS2) on both the full reader (`read-copy`, 53,744,638) and fixed phrase reader (`hierarchy-copy`, 54,266,395). The paper reports gains from 135M upwards, not at our size. [Hard-Wiring the Induction Head](https://aclanthology.org/2026.babylm-main.3/) also found copying useful in a much smaller, structurally different model. Our pilot failure on names and arguments makes this worth testing. Neither result says a pointer learns when **not** to call.

Each trunk starts byte-identical to its control. Add 66,113 parameters: 64-wide query/key projections, a sink key and a separate scalar sigmoid gate rather than adding a vocabulary entry. Sum probability across all past positions holding the candidate token. Sink probability returns to the ordinary LM. No copy labels. Train on the exact target probability without constructing a second vocabulary-sized distribution; evaluate the full distribution. Restore the vocabulary head's logit offset before applying the existing sign-dependent repetition penalty. Cache only the past keys and IDs once per position.

CUDA checks passed for both: identical starting trunks, target loss and derivatives vs dense mixture, masked labels, repeated IDs, closed-gate logits, causal mutation, selected positions, training graph and cached decode through token 800. Maximum cached logit error across the two and four controls was 0.00550 or less. Peaks 3,332 and 1,928 MiB allocated. Both completed a real supervised update and 400-case assistant assessment. Knowledge and paired choice scores agreed on identical completions; context and 512-passage byte scoring ran on the flat pointer. 47 configurations round-tripped. Queue both for 12k; check repetition and non-copy tasks as well as overall prediction.

### 21 December 01:15 UTC · The router learns segments, but where is the benefit?

At 12k updates, `hierarchy-routed` used 1,510 active seconds vs 1,165 for `hierarchy-phrase-read` (+30%). Validation 3.99461 vs 3.99005. Around 20 minutes: 4.13274 vs 3.97505. No decisive difference on near or long suffix loss: +0.00554 [−0.00606, +0.01657] and −0.00098 [−0.00957, +0.00773]. The long prefix gained 0.00801 [0.00066, 0.01556] more over the shuffled control, but fact swaps fell from 4 to 2 of 32. Repeated 4-grams: prose 0.32% → 1.23%, lists 2.42% → 5.65%. One reptile continuation listed years.

Compression 3.77× then 4.01×; no phrase collapse, one concept-only anchor in about 0.1% of real and swapped passages. On 512 real passages median phrase gap 3 everywhere, 90th percentile 6–7, maximum 28. Punctuation was selected 42% of the time, space-prefixed word pieces 25% and digits 16% (unweighted source means, excluding the first token). Only 0.61% of first-router probabilities were within 0.001 of the threshold.

> The temperature | in North Beach | is 23 degrees | . In | South Bay | it is 18 degrees | . What is the temperature | in North Beach | ?

Bars show **where** the model selected a causal state, not future-aware chunks it could already read. Bypassing phrases cost 0.73556 nats/token; bypassing concepts cost 0.00051. Nonuniform boundaries and sensible-looking groups do not establish an abstraction hierarchy. Keep the fixed approach for speed unless the refinement variant changes this conclusion. Raw diagnostics: `hierarchy-routed-s42-b3/boundaries-12000.json`.

### 21 December 01:16 UTC · Does a different request actually change the tool?

Audit: all 228 multi-tool validation prompts use names never offered by the sampled 30,000 tool examples; there are only **12 held-out schemas**. All reference arguments occur as case-insensitive substrings in the user turns, though some require selection or reordering. Uniform choice from a valid catalog would score 78.87/228 names in expectation, always choosing the last 81. A simple lexical heuristic (count shared lowercase words between request and name + description, omitting common function words, split ties) scored 188.58. These baselines assume a legal name, not free generation. The training corpus does not systematically put the right tool last: 19.5% of five-tool real cases and 53% of two-tool weather cases.

[Li et al.](https://arxiv.org/html/2610.14334v1) varied metadata and balanced order. [Liu et al.](https://arxiv.org/html/2609.34971v2) found that even strong models can fail on equivalent schema changes. Here, give two tools the same parameter and names `read_1`/`read_2`. Swap description assignments and both catalog orders. For each combination, ask for **both** measurements separately, supplying `<TOOL_CALL>read_` and comparing the two digits only. Try literal and paraphrased questions. Reused places and prompts: 96 pairs/style, not 192 independent tests. Also isolate exact arguments after the reference name on the ordinary unconstrained benchmark.

At 1,500 adaptation updates, the 42k `read-base` chose the **last tool for all 384 prompts**. Correct shift in 43/96 literal and 47/96 paraphrased pairs, both choices right in 0. Multi-tool: 64/228 names, 16/228 argument strings after supplying the name, 3/228 complete calls. Weather: 10/48 calls with grounded answers. Corrected destinations 1/12 vs remembering 11/12. It can copy well before it can select. Don't mistake 50% forced choice for understanding. Verified digit encoding and argument order/stop/error cases at both vocabularies, 24 distinct stations per split, resumed CUDA evaluation, finite logits and full permutation grids. No confirmation predictions made.

### 21 December 01:46 UTC · More thinking after compression

`hierarchy-refine` used 1,975 s for 12k, vs 1,510 routed and 1,165 fixed. Validation 3.98189, 3.99461 and 3.99005 respectively. At about 20 active minutes, 4.29306, 4.13274 and 3.97505. The extra looping **did** improve long suffix prediction at equal tokens vs routed (−0.01412 [−0.02468, −0.00346]), but reliance on real long prefixes fell (−0.00998 [−0.01896, −0.00124]). No clear near suffix gain. Compression 3.85× then 3.92× without single-anchor collapse, yet one math passage went 133 tokens without another phrase. Removing concept updates still costs only 0.00107, vs 0.435 at the phrase level.

Both distractor placements correct 43.26% vs 32.13% routed; static tracking 36.68% vs 29.34%, but **changed** boxes 10.47% vs 15.64%. 5/32 numeric swaps. Repeated 4-grams 1.10% in prose, 15.05% in lists. The camping continuation included “An outdoor sauce” and “Battery butter.” More layers helped some tests; they did not make the model a more reliable tracker of changing information. Don't extend this variant over the faster fixed hierarchy.

### 21 December · Decision criteria before the extended assistant tests

[Zeng et al.](https://arxiv.org/html/2504.12491v2) found perplexity a poor predictor of adapted performance among 50 similarly sized 1B models. [Han et al.](https://arxiv.org/html/2602.11137v2) showed pretraining regularization can reverse the ranking after fine-tuning. Different regimes; no change to the common training recipe here. Measure actual transfer.

Compare matched 1,500 and 6,000 successful adaptation updates (9,000 and 36,000 draws), including earlier flat snapshots near the active training time of the 76k hierarchies. Look for generalization across unseen tool schemas, correct weather calls **and** answers, use of corrected chat state and restraint on ordinary questions. Separate unseen names, supplied names, counterfactual results, literal requests and paraphrases. Measure general-text loss again after adaptation. For paired uncertainty group multi-tool cases by schema, weather by station and chat by destination. These intervals capture example variation, not training-seed variation.

Require two working looping models below 60M, with strong language prediction on real text, useful context, tolerable repetition and credible assistant learning. Check results per token and per hour, as well as late gains. A win on easy copies alone is not enough. Prefer quality and learning rate over decode speed. Give the second run to a credible alternative, not a duplicate marginal tweak. Freeze choices before evaluating confirmation splits.

### 21 December 02:25 UTC · The first copy head wins by reusing text

`read-copy` at 12k: 3.75986 vs `read-base` 3.89083 in 2,192 vs 2,178 s. Reached sustained 3.8 in 2,010 vs 2,634 s. This shortcut works even before learning: first validation 8.102 vs 10.488. The gap fell from 0.633 at 2k to 0.131 at 12k. Long suffix loss improved on all eight sources (−0.13509 [−0.15370, −0.11668]), near −0.09101. Long prefix gain increased 0.10387. Fact swaps 6 → 8 of 32 but five previous successes lost. No clear improvement in property knowledge or tracking changes.

Partition the **same** 32,768 scored target positions by whether their token ID occurred in the earlier passage. This is not word frequency across the training corpus. Bootstrap passages within source.

| Previous occurrence | Targets | Reader NLL | With pointer | Difference [95%] |
|---|---:|---:|---:|---:|
| None | 11,379 | 5.949 | 6.182 | +0.233 [0.210, 0.257] |
| Only more than 32 positions back | 9,221 | 2.741 | 2.277 | −0.463 [−0.499, −0.431] |
| Within 32 positions | 12,168 | 1.679 | 1.449 | −0.231 [−0.262, −0.201] |

The pointer took 45.1% of probability mass, still 28.3% when the target was new to the passage. The vocabulary head alone scored those new tokens at 5.780. It is **allocating** too much to copying on those positions, not necessarily losing the ability to predict fresh text. We cannot know the next token's category in advance. Multiplying all pointer mass by 0.9 changed aggregate suffix NLL only from 3.32556 to 3.32232. Raw `copy-detail-12000.npy` columns: group (0,1,2), mixture NLL, vocabulary-only NLL, total pointer mass and pointer share of correct-token probability.

Separate decode-only intervention: keep full prompt copy scores but return some of the mass on **generated** positions to the vocabulary. Full strength reproduced 24/24 samples. At full / half / zero self-copy, prose repetition was 0.95 / 0.43 / 0%, lists 15.59 / 1.61 / 0%. No short answers. Without self-copy, the camping list still went from a bag to “a high bowl” and the reptile list wandered into a math problem. Not a coherence fix. Keep the original decoder for ranking. Follow both prediction and assistant performance at longer exposure.

### 21 December 02:54 UTC · Does a long prefix help beyond copying it?

The fast `hierarchy-copy` reached 3.85879 at 12k in 1,187 s vs 3.99005 in 1,165 for `hierarchy-phrase-read`. At nearly the same time the flat pointer scored 4.053 (6,500 steps, 1,193 s). At equal targets the flat pointer still wins. On the ordinary 256-token test the hierarchical pointer improved every source (−0.14348 [−0.16430, −0.12337]); novel/distant-only/recent changes +0.286/−0.494/−0.279. Static box tracking improved 29.34 → 40.54% but changed boxes fell 14.80 → 11.31%. 7/32 fact swaps. Repeated 4-grams 1.02% prose and 9.14% lists. Halving self-copy reduced prose repeats to 0.16% but lists were still 9.81%. The yeast prompt produced “The yeast is a small yeast that connects your bakers from the dough”.

New [distant context diagnostic](src/waltzer/src/pretraining/distant_context.py): 24 passages per source on unused rows, 640 tokens each. Score the last 64 while replacing the initial portion with unrelated text from the same source. The column headings are the **untouched** preceding tokens. The last column removes the initial 192 rather than replacing them. Positive = the real longer context helped.

| 12k checkpoint | Real NLL ↓ | 32 | 192 | 384 | Drop first 192 |
|---|---:|---:|---:|---:|---:|
| Full reader | 3.296 | 0.445 | 0.116 | 0.032 | 0.033 |
| Full + copy | 3.077 | 0.649 | 0.205 | 0.064 | 0.056 |
| Phrase reader | 3.383 | 0.474 | 0.125 | 0.033 | 0.036 |
| Phrase + copy | 3.185 | 0.670 | 0.209 | 0.064 | 0.059 |

For the full reader, the extra gain at 384 with a pointer was +0.03142 [0.02003, 0.04269]. But only 322/12,288 target positions had the token available in the real history and **not** in the swapped one. Those 2.62% of positions account for 79.7% of the full pointer's total far-context gain and 79.3% of the hierarchical pointer's. The 2,790 targets absent in both histories do not benefit on average. This is retrospective grouping by the target, not evidence that every copied token is trivial or that the model has no topical understanding. It is evidence against equating this prefix metric with reasoning.

Verified strict prior-only matching at every suffix position, full and cropped likelihoods vs dense CUDA scores, no row overlap or EOD breaks across all splits and both vocabularies, and identical 512 reference text hashes and original context scores. No confirmation model scores. All four 12k distance evaluations completed.

### 21 December 04:22 UTC · Copying after 100.8M targets

`read-copy` reached sustained validation loss 3.4 in 94.5 vs 119.3 minutes for `read-base`. Validation at 42k: 3.29984 in 7,676 s vs 3.37781 in 7,608. Both still learning. Copy improved 256-token suffixes in every source, but its lead narrowed from 0.13509 at 12k to 0.07188 at 42k, a 0.06321 change [0.04857, 0.07860]. The near-context gap also narrowed, 0.09101 → 0.04376.

The penalty on new-to-passage tokens fell from +0.233 to +0.091 nats. Gains on distant-only and recent repeats fell to 0.220 and 0.112. Average copy mass now 35.8%, very close to its 35.5% share of target probabilities. Reducing all copy scores by 10% no longer helps. On 640-token passages the model gained 0.116 over the control, but lost 0.127 on shared uncopyable positions. The 322 real-only positions still account for 69% of the gain from preserving the first 192 tokens.

Mixed transfer: invented-name property questions improved 49.12 → 54.00%, changed boxes stayed poor (12.03 → 11.79%), fact swaps fell 12 → 9 of 32. Prose repeats 0.11 → 1.29%, lists 2.96 → 28.49%, including repeated percentages of frogs. Halving generated-position copy mass brought these to 0.17% and 2.96%, but the camping list now needed “20 pounds of steel”. Full-strength replay matched 24/24. The checkpoint's clear prediction advantage does not establish better free writing.

The worker accidentally scheduled a distance probe on another diagnostic rather than a model. It stopped on a nonexistent path after saving both 42k distance results. Removed the generated duplicate stages and verified the restored queue’s 73 task dependencies. No training or scoring artifacts were overwritten.

### 21 December 04:50 UTC · Is the assistant learning a task or a spelling?

The flat control after 6k adaptation updates answered all 48 supplied measurements with the right number, but only 22 included the correct station and unit. All 22 were the “at Alder Basin?” form; **none** of the 26 station-first prompts worked. Example: “Alder Gardens: current relative humidity, please.” → “The relative humidity at the current relative humidity is 52%.” There are 24 distinct first requests, each with two possible observations, not 48 independent call decisions.

Three supplementary development checks, kept out of the common ranking recipe:

1. Repeat every weather question five ways with the same station, reading, aliases, order and two results. Compare station-first with just a leading space, “At …” at the start, and “at” vs “for” at the end. No adaptation. This separates a word boundary issue from a learned phrase or location.
2. In `prepare.py --variant spaced`, add **one** literal space before each argument, not to the user's question. Byte BPE often gives “ Alder” and “Alder” different token sequences. The change lets all arguments be copied as literal spans in 28,501 vs 7,452 of 29,761 training multi-tool examples; 180 vs 96 of 228 development examples. Weather training 0 → 4,608 of 4,608 but development 26 → 22 of 48: argument spelling alone could fail on the inverted word order. Compare exact decisions, not loss per payload byte.
3. Separately `--variant rebind` assigns shuffled `measure_3` through `measure_6` names to 1,145 of 2,304 paired training stations and 1,201 chat rows with distractors. Both observations retain the same catalog. Never train on the blind `read_1`/`read_2` task. Check sensitivity to descriptions, not the ability to recall an alias.

For both variants, adapt the same 42k flat pair, same update endpoints and sampler. Verified all 43,016 rows per variant, label masks, tokenization, unchanged source hashes, paired catalog mappings, reversible values including empty arguments and deliberate leading and trailing spaces, and maximum lengths of 655 and 650. The standard datasets stay unchanged.

The 2080 ran out of memory during pointer adaptation between 5,900 and 6,000. The batch at 5,905 had 642 padded positions × 6 and 901 supervised labels. Above 3,072 padded positions, now accumulate smaller row groups normalized by the **whole** batch's supervised count, then take one optimizer step. No truncated turns or dropped draws. CUDA split vs unsplit gradient cosine 0.999998 on unequal label counts; worst-length, most-label and joint-heavy batches on both pointer encodings and factorized 64K passed, at most 4,231 MiB allocated by PyTorch. Resumed from the 5,500 cursor, not a fresh seed. Earlier updates used unsplit batches; FP16 rounding can differ.

### 21 December 04:52 UTC · First matched transfers at 42k pretraining

| Flat model / SFT updates | Name / given-name args / full call of 228 | Distractor QA false calls /32 | Weather full calls /24 requests | Call + grounded reply /48 results | Recall / correction (each /12) | Unwanted chat calls /48 |
|---|---:|---:|---:|---:|---:|---:|
| Reader 1,500 | 64 / 16 / 3 | 11 | 9 | 10 | 11 / 1 | 7 |
| Reader 6,000 | 63 / 17 / 9 | 2 | 4 | 4 | 5 / 1 | 1 |
| Pointer 1,500 | 48 / 10 / 4 | 8 | 0 | 0 | 11 / 5 | 16 |
| Pointer 6,000 | 50 / 14 / 4 | 1 | 4 | 8 | 10 / 4 | 5 |

The pointer predicted unseen tool text better (0.480 vs 0.523 bits/byte at 6k), but matched **fewer** first calls in the multi-tool test (−2.19 percentage points [−4.33, −0.44] across 12 schemas). Some informal replies contained the destination without answering the question, e.g. “You're next to Moss Basin.” Both missed the blind routing test. The reader preferred `read_2` in every placement; the pointer usually picked the last listed tool. No model got both requests right across all reorders at any station. Base-language suffix loss after adaptation rose by 0.126 reader and 0.109 pointer. Verified 36,000 matched draws, base and data identities on both saved runs.

Now change **only the question** at the 6k endpoints. Correct station, measurement and unit in 48 supplied-result replies:

| Wording | Reader | Pointer |
|---|---:|---:|
| “Alder Basin: current visibility, please.” | 0 | 0 |
| Same, with a space before “Alder” | 10 | 17 |
| “At Alder Basin: current visibility, please.” | 46 | 48 |
| “Can you look up the visibility at Alder Basin?” | 48 | 48 |
| Same, with “for” instead of “at” | 46 | 48 |

The unchanged questions reproduced every original decision. Even the station-first condition contained the correct station in the supplied tool call. A leading space helped, but matching how the model saw a place **used** helped more. Across all five wordings the pointer did win more complete weather interactions (+9.2 points [2.5, 16.7], paired by station), but no station had a correct call across all five for either model. This looks like fragile copying, not proof of understanding. Don’t promote based on a favorite template or lowest loss.

### 21 December 05:24 UTC · A token boundary can dominate the weather task

After 6k updates, compare the same 24 stations × five questions. The first call is shared between two possible results. “Args” supplies the correct name. “Complete” requires a correct call **and** the grounded reply given the reference result. No tool ran.

| 42k base / argument format | Name /120 | Args /120 | Exact call /120 | Complete /240 | Unseen multi-tool calls /228 |
|---|---:|---:|---:|---:|---:|
| Reader / plain | 75 | 22 | 14 | 16 | 9 |
| Reader / spaced | 63 | 82 | 41 | 65 | 13 |
| Pointer / plain | 100 | 27 | 24 | 38 | 4 |
| Pointer / spaced | 88 | 94 | 70 | 135 | 2 |

The spaced pointer's improvement in complete weather interactions was 40.4 percentage points [25.0, 55.0] across stations, but depends on how the question is written. For station-first prompts it supplied the correct arguments **0/24** times given the name. Adding one leading space to the same user text made that **22/24**, and the remaining three phrasings were **24/24 each**. Neither model completed a call consistently across all five phrasings at any station. More copyable arguments also did not teach which tool to pick.

Across 132 **other** multi-tool prompts whose arguments newly became literal token spans, exact arguments given the name stayed 12/132 for the reader and 11/132 for the pointer. The reader's extra calls were entirely on numeric cases. Don't change the main protocol yet. For future assistant training, standardize word boundaries on **both** sides, retain the original untrimmed payload, include names at the beginning as well as inside the request and vary the mapping from descriptions to tool names. Test argument order separately from copying.

### 21 December 05:57 UTC · New aliases reduced bias without teaching reliable routing

The two rebind adaptations each drew 1,905 renamed weather observations, with all 16 alias/reading combinations represented (81–162 draws each). At 6k, unseen multi-tool exact calls changed 9 → 9 for the reader and 4 → 5 for the pointer. Correct weather calls **plus** grounded replies stayed at 4/48 and 8/48. Neither rebind model picked both requested readings correctly for any `read_1`/`read_2` catalog in the primary literal or paraphrase test (96 placements each). The same-seed training cursors, data identities and all unchanged weather decisions checked out across the six adaptations.

Maybe the problem is unfamiliar names. Cross `read_` vs `measure_` with `1/2` vs `3/4`, two intents, both catalog and alias orders, all 24 stations, four wordings including the exact training question pattern. The trained `measure_3` and `measure_4` appeared together in 1,111 training draws. Even on that pair with training wording, the reader got 97/192 choices and the pointer 101/192, near a fixed-choice strategy's 96. Across all four name sets, neither achieved a single station with both answers correct in every order for any wording. Different batching changed some near-tie margins (at most 0.015625); use the primary run for exact counts.

With `measure_3/4` and a literal held-out request, average absolute preference fell from 1.70 to 0.16 for the reader and 0.67 to 0.13 for the pointer. Less confidence in an arbitrary alias did not produce better decisions. A better next curriculum would contrast different requests **under the same catalog** and insist on the right switch. The counterfactual examples here varied results, not the requested reading under a fixed catalog. Don't assume a larger pretraining allocation fixes that supervision gap.

Replayed the exact seeded 76k sampler and citation filtering ahead of the late vocabulary comparison. From 42k to 76k, ordinary IDs never targeted fall 105 → 77 (32K) and 647 → 484 (64K). The added 32,768 IDs in the 64K vocabulary have a median 186 targets each; 6,816 still get fewer than 100. Counted exposure is not evidence of learning, and the remaining late model runs have not finished.

### 21 December 07:25 UTC · Can Waltzer finish a story when copying is not enough?

[Paperno et al. (ACL 2016)](https://aclanthology.org/P16-1144/) selected stories where human readers could guess the last word with the story but not with the last sentence alone. Used the authors' [original lowercase text](https://zenodo.org/records/2630551), CC BY 4.0. All 4,869 development passages, including two duplicate lines. Reserve the 5,153 test passages from different novels for **after** selection. We have not established that this public material is absent from all pretraining sources.

Measure the log loss of the word including its leading space. A greedy hit requires all its BPE pieces in order, not a following boundary. Compare the intact story with (a) only the final 12 whitespace fields before the target, and (b) shuffling earlier fields, retaining the first and last 12. Shuffling preserves the token multiset here, but also makes text unnatural. Not an official score or a test of narrative generation. Paired intervals group repeated answers, not novels (no novel IDs in this file).

| Base / step | Full hits /4,869 | Local | Shuffled | Previous two-word phrase /1,304 | Word only /2,739 | New word /826 |
|---|---:|---:|---:|---:|---:|---:|
| Reader 42k | 459 | 17 | 25 | 413 | 44 | 2 |
| Pointer 42k | 780 | 22 | 51 | 655 | 123 | 2 |
| Conv reader 76k | 572 | 17 | 40 | 488 | 79 | 5 |

A deliberately simple control: find the longest suffix of the prompt that appeared earlier, break ties by recency and take the following word. No match counts as wrong. **704/4,869** with no model. Of the pointer's 780 hits, 465 overlap this lookup and 315 do not. It improves hit rate by 6.59 points [5.68, 7.51] over the matched reader, but on words absent from the story it increases loss by 0.133 nats [0.042, 0.228]. Use these splits, not the headline number, when judging the longer runs. An unseen word here can still share subword pieces with the prefix.

`read-conv` 42k → 76k: validation 3.38041 → 3.19832, suffix −0.17323 across all eight sources, near suffix −0.19051. Near prefix benefit grew by 0.01174 [0.00509, 0.01820], but no clear improvement at 256 tokens. Changed boxes 12.88%, fact pairs 9 → 6 of 32. Prose repeats fell 4.43 → 0.32%, yet Anna still picked up the piano instead of the violin. Better writing statistics do not imply better tracking.

Verified the archive hash, all development conditions and BPE boundaries in both vocabularies, oversized-input rejection and no overwrites. On CUDA, independent unpadded gold-prefix replay agreed on all 144 greedy outcomes across the reader, pointer, phrase reader and 64K models; max word loss difference 0.011 nats in mixed precision. Training resumed from the local-attention cursor. [Current evaluation commands](src/waltzer/docs/evaluation.md).

### 21 December 09:02 UTC · One versus zero local attention layers at 182.4M positions

`read-local` reached 3.19956 validation in 13,532 active seconds, `read-conv` 3.19832 in 13,371. One local layer helped on 256-token passages between 42k and 76k (−0.17832 nats/token), but so did continuing without one. Comparing the two at 76k, one minus zero: +0.00545 [−0.00489, +0.01572] on 128-token passages, −0.00172 [−0.00953, +0.00678] at 256 and −0.00450 [−0.01746, +0.00843] at 640. Far prefix benefit differed by only +0.00095 [−0.00345, +0.00548].

On stories, one local layer was more sensitive to shuffling (+0.114 nats/word), **not** better at the intact task: 578 vs 572 endings, including 4 vs 5 without a prior mention. One local still gave Anna the wrong instrument, turned the reptile list into a mix of numbers and names, and put the bread yeast in an eggplant. Changed boxes 13.72%, fact pairs 7/32. Both snapshots have optimizer state, 24 samples and 512 paired passage measurements. Wait for the two-layer model before deciding.

### 21 December 09:52 UTC · Test the improvement over original Waltzer directly

The reference is the frozen 54M model from the start of this study, not the published 40M model with a different tokenizer. Its 483 model tensors match exactly between the saved best and latest checkpoints at 76k. Link the latest snapshot under `original-s42-b3` for the new assessments, without continuing its pretraining. Compare its **actual** training times from the original metrics database. It needed 68.2 active minutes to sustain validation below 3.6, versus 46.3 with `hierarchy-contrastive`. At 42k steps attention residuals reduced validation from 3.39388 to 3.37781 but took 7,608 rather than 7,002 seconds. Neither statistic says whether a story makes sense.

Repeat the existing periodic, near, distant, story and external diagnostics on the original, and adapt an isolated copy on the same 9,000 and 36,000 interactions as the new models. Check that rescoring has not moved the baseline. For longer continuations, use `pretraining.coherence._samples` with `_LIMIT=384` instead of 96, same seed and prompt, no other changes. Require the short text to be an exact prefix apart from an incomplete last UTF-8 character. Count how many new four-grams after token 96 already occurred in the same continuation. Also record early stops, list vs prose and whole-word duplicates. Inspect the text; a topic change can still have zero duplicates. Use all 76k arms and the two standard 42k checkpoints closest in GPU hours to the longer hierarchies.

### 21 December · A targeted learning question: who has which object?

Waltzer gives Anna the wrong instrument even when both instruments are present. [Kim and Schuster](https://aclanthology.org/2023.acl-long.213/) found that supervised state tracking can transfer to new entities and longer examples. [Drożdż and Heilbron](https://aclanthology.org/2026.emnlp-main.2231/) also show why artificial tracking scores should not stand in for natural reading. Neither result establishes such transfer at 54M.

Test isolated 76k copies of `read-base` and `hierarchy-phrase-read`. Both get the same short scenes, both assignments of two possessions to two people, and a question about each person. Compare putting all four versions into the **same optimizer update** with shuffling the same examples across updates. Measure before and after training. The latter contrast tests batching, not whether including counterfactuals beats an otherwise different corpus. Require all four choices to be right to defeat strategies like always choosing the first or last object. Also score unrestricted next-token accuracy. Test unfamiliar words, syntax, intervening text and exchanges of belongings. No updates to the base, no assistant data and no opening the finalists' reserved tests. This is a diagnostic of learnability, not a new selection benchmark.

Two other ideas remain hypotheses. [Token weighting](https://aclanthology.org/2025.findings-naacl.79/) and [LongCE](https://arxiv.org/abs/2410.23771) suggest modestly upweighting positions where older context helps prediction. Check new versus repeated tokens separately to avoid rewarding copying alone. For hierarchical training, use distractor continuations with the same characters and topic but different events. Coarse representations that can spot the wrong **event**, rather than just the wrong subject, might be more useful.

### 21 December 10:10 UTC · Can the tool corpus teach intent without call syntax?

Of 30,000 sampled v3 training interactions, 18,016 have multiple offered tools and a single call. Matching by schema and the **set of descriptions** rather than temporary tool names gives 2,053 groups across 925 schemas with at least two different requested actions. Only 23 catalogs recurred with identical names, order and parameter spellings but different actions. A random example is unlikely to show Waltzer the comparison directly.

For `read-base` 76k, take two real requests from one catalog and just their two relevant descriptions. Cross both requests, label assignments (A/B) and orders. Train only the answer letter, 512 updates × 16. This is extra work before the same 1,500 assistant updates, not an equal-compute comparison or a new base candidate. Compare against ordinary adaptation on the same snapshot. No execution of model outputs.

- Training: 1,024 pairs from 633 schemas. Choice evaluation only: 128 pairs from 128 other training schemas. No shared descriptions or requests. These schemas are reserved **only** for this exercise, not for subsequent assistant training. Use the regular 12 unseen schemas for transfer.
- Checked all 9,216 formatted rows against the original call and offered catalog, both label tokenizations, absence of tool controls, no clipping (maximum 210 tokens), training hash and insufficient-data rejection.
- Baseline: sum `log((D+1)/(document_frequency+1))` over distinct lowercase `[a-z]+` words common to request and description, using the D unique training descriptions. On the 256 questions, 194 right and 19 ties. Both requests strictly correct for 76/128. Compare model success across **all eight** versions to that baseline. A model that only exploits overlapping words may never learn to route tools under paraphrase.

[Run the choice and transfer studies](src/waltzer/docs/assistant-experiments.md#check-transfer-from-intent-lessons-or-a-different-source-mix). The [possession exercise](src/waltzer/docs/assistant-experiments.md#track-possessions-and-locations) uses the same single-token training code. Verified 8,192 possession rows, disjoint training and evaluation names and objects, all 1,536 answers under six conditions, and matching exposure at 256 and 512 steps. Report both the trained exercise and transfer to unrelated numeric facts and language questions.

### 21 December 10:49 UTC · The original and all three local attention counts at 76k

**Keep both local layers in the standard architecture.** Across the three attention-residual runs they cost 3% more time than replacing both with convolutions. They gave us the best prediction per token and the least-bad tracking of changed state. No clear advantage on the 128-token passage task itself, or evidence they solve topic drift.

| 182.4M positions | Minutes | Validation | 128-token loss | 256-token loss | Story hits /4,869 | Changed boxes /831 |
|---|---:|---:|---:|---:|---:|---:|
| Original, two local | 210.9 | 3.20707 | 2.86230 | 2.80346 | 530 | 127 |
| Zero local + attention residuals | 222.8 | 3.19832 | 2.85281 | 2.79403 | 572 | 107 |
| One local + attention residuals | 225.5 | 3.19956 | 2.85826 | 2.79231 | 578 | 114 |
| Two local + attention residuals | 229.5 | 3.18997 | 2.84876 | 2.78426 | 540 | 161 |

Two versus zero: 128-token loss −0.00405 [−0.01461, +0.00677], 256-token loss −0.00976 [−0.01697, −0.00238]. No clear difference in benefit from the first 192 positions of a 640-token passage. Two versus one: changed boxes +5.65 percentage points [2.72, 8.63]; two versus zero +6.49 [3.49, 9.69]. The high score, 19.37%, is still compatible with random choice among five options. Two local layers got 9/24 category pairs but just 2/24 relations and 3/24 plan changes. In sampled text Anna picked up a solo rather than an instrument. The camping list began sensibly with a table and chairs, then switched to recipe measures.

**Isolate attention residuals:** `read-base` adds 2,048 parameters to the original 53,676,477. Last-five validation means improved on all eight sources at equal exposure. Versus original, passage loss fell at 128 (−0.01354), 256 (−0.01919) and 640 (−0.01544) with all three paired intervals below zero. But at the original's 210.9 minutes, validation was **3.20796 vs 3.20707**, essentially tied. Story word loss −0.134 [−0.178, −0.093], yet the difference in exact hits includes zero. Original vs new: 4 vs 2 hits with no previous mention. Real prefix advantage did not clearly change.

The numeric fact test has an important weakness: getting both room assignments right for Alice can just mean always preferring the first person’s room. Require both people **and** both assignments. None of these four models solved even one of the 16 complete scenes. The two-local version with attention residuals never changed its top choice when just the queried name changed (0/32). Use this stricter score alongside the previous one.

All four snapshots passed strict loading under 60M with optimizer state. Replaying the original reproduced all 24 texts, 512 paired passages and external knowledge scores exactly. The variable-length scorer changed the numeric margins by at most 0.00141 nats and none of the 64 decisions.

### 21 December 10:56 UTC · A model can retrieve the object yet ignore the trade

Standard Waltzer with attention residuals, 76k. Fresh copies only. “Ada has the mug and Ben has the pen” makes four questions: ask about either person, then swap the initial assignments and ask both again. We score the first word of the answer against the whole vocabulary, and separately check which of the two objects the model prefers in **all four** versions. New names and objects throughout evaluation.

| After 512 updates | New words | 64–100 tokens in between | New sentence | New question | Kept | Traded |
|---|---:|---:|---:|---:|---:|---:|
| Before training | 81 | 38 | 7 | 34 | 62 | 50 |
| Group the four versions | 256 | 256 | 127 | 91 | 255 | 1 |
| Shuffle exactly the same rows | 255 | 255 | 127 | 82 | 255 | 0 |
| Vary the language and include single events, shuffled | 131 | 112 | 128 | 127 | 130 | 125 |

Numbers are correct first tokens /256. After the plain training both arrangements got **zero** of 64 complete scenes with either new sentence structure or a new question. Both picked the original object even after a trade, with roughly 9.7 nats of confidence against the new one. The plain training didn't teach changes. It also didn't produce a broader ability to track numeric facts. Grouping was actually behind at halfway (56 vs 61 complete scenes with new words); no reason to prefer grouping.

**Try variation:** 1,025 unchanged scenes, 524 keeps, 499 trades. Same 8,192 supervised answers and order as the shuffled arm, 281,372 vs 227,064 input tokens. The apparent improvement from 0 to 125 trade answers is **not learning to trade**. Even simple retrieval fell back to chance. Just 6/256 individual questions were right for both keeping and trading, 3/256 for the untrained synonyms exchanged/retained, 4/256 across every possible two-event sequence. No complete scenes in any of these joint checks. This bundles difficulty and phrasing and is not evidence that adding a particular verb causes the failure. A staged curriculum is more promising than mixing this straight into pretraining.

Checks: 33–34s of RTX 2080 training per copy, same initial scores, original base hash intact. Matched 72 unpadded top choices with batched scoring (largest margin difference 0.01172). Validated all 3,072 labels and prompt boundaries including trade twice reversing the first trade; the original six tests have identical hashes. No existing report may be overwritten. Paused the concurrent pretraining at 43,815 and resumed that checkpoint.

**Longer free generation:** replayed all 24 original and 24 attention-residual prefixes exactly, then continued up to 384 tokens. Neither had a prose sample with ≥25% late four-token repetition. Lists were different: original 5.96% vs 24.13% mean late repetition with attention residuals (only four lists). Both lost the subject, e.g. the camping list became a fraction calculation. Repetition underestimates the coherence problem.

### 21 December 11:02 UTC · Same examples, different teaching order

[Roque and Velasco](https://arxiv.org/abs/2509.24356) found simpler-first pretraining helpful for smaller models. [Mordig et al.](https://arxiv.org/abs/2603.27226) found no consistent easy-first advantage in deductive post-training. Test both orders rather than changing the number of lessons and attributing the gain to a curriculum. [Jung et al.](https://arxiv.org/abs/2611.29171) also found operation wording important when recurrent Transformers face longer sequences. Our two-event check is deliberately tiny, not their length benchmark.

`read-base`, 76k. Join the exact two 8,192-row datasets above. Compare **plain then varied** vs **shuffle all** for 1,024 updates on fresh copies. Same 508,436 unpadded input tokens, padded width, labels, schedule, initial scores, test sets and content hash. Only the presentation order changes. The mixed arm had 4,163 plain examples in its first half vs all 8,192 for staged. Training took 68.1 vs 68.8 seconds.

| Check | Plain then varied | Shuffle all |
|---|---:|---:|
| New scene, syntax, question and long gap all correct /64 scenes | 63 | 54 |
| Traded /256 questions | 246 | 241 |
| Both kept and traded correct /64 scenes | 53 | 50 |
| “Exchanged” instead of “traded” /256 | 28 | 16 |
| Trade then keep /256 | 179 | 196 |
| Trade twice /256 | 7 | 19 |
| All four two-event sequences /64 scenes | 0 | 0 |

A complete scene requires the right object in the two-way comparison for both people under both assignments. Per-question scores require the right word across the whole vocabulary. With staged training, phrasing robustness improved 14.1 percentage points [6.2, 23.4] over mixed. No clear advantage on the joint one-event check (+4.7 [−4.7, 15.6]). The big jump from the 512-update runs changes both data and training time. **Don't credit it to sorting.** Both models learned something close to “if I see traded anywhere, flip once.” Neither solved a numeric scene. The apparent comparative-language gain (2 → 8 paired answers for staged) came entirely on questions whose answer was mentioned second. It solved no complete comparative scene across both question directions.

A better assistant exercise would include multiple ways to request the same action, changes that cancel each other out, and questions about either the original **or** final state. Reserve different paraphrases and longer chains to test actual transfer. Do not add this narrow exercise to general pretraining on this evidence. Verified the old three row/order hashes, new permutations, split identities, base hash and argument guards. Resumed pretraining at 45,767 with its own optimizer.

### 21 December 11:48 UTC · The hierarchy is still ahead by time, not by exposure

`hierarchy-contrastive`, the 54,197,209-parameter hierarchy **without** phrase-loop attention residuals, reached 76k in 111.4 active minutes. Validation loss interpolated at common times:

| Model | 30 min | 60 min | 90 min | 111.4 min | At 76k |
|---|---:|---:|---:|---:|---:|
| Original | 3.991 | 3.648 | 3.495 | 3.412 | 3.207 |
| Standard with attention residuals | 4.003 | 3.661 | 3.504 | 3.425 | 3.190 |
| Hierarchical, contrastive | 3.755 | 3.505 | 3.370 | 3.321 | 3.321 |

The hierarchy still leads on every source at 111.4 minutes. But its lead over standard with attention residuals shrank from 0.248 to 0.104. Over the last common half hour, least-squares improvement was 0.159 vs 0.224 nats/hour. The faster model was near the floor of its decay (LR 3.53e−5 vs 1.94e−4). **This does not identify a crossover or a ceiling.** On the larger GPU, measure each architecture’s actual speed and align the decay with the planned hours.

- Even against the **later** standard 42k snapshot (126.8 minutes), the hierarchy did better on real 256-token passages (−0.04509 [−0.05595, −0.03419]) and story hits (547 vs 459). No clear gain on target words absent from the story.
- Against the **same exposure** standard 76k snapshot (229.5 minutes), it did worse on those passages (+0.12735 [0.11866, 0.13602]) and absent story words (+0.345 nats/word [0.270, 0.422]). Similar exact counts hide the difference. Just 4/826 absent words correct. Both relied similarly on the most distant 192 positions in the 640-token probe.
- Disabling the four-token path cost 0.363 nats/token vs 0.268 at 42k. Disabling the sixteen-token path cost just 0.0077 vs 0.0030. More reliance on compression does not imply more reliable state tracking: 14.68% on changed boxes vs 19.37%, zero complete numeric scenes. Anna picked up a violin, then played “her piano”. Jack got his boots back, but an unexplained Nick appeared immediately. Check the phrase-loop residuals and copy head before selecting a speed candidate.

### 21 December 12:27 UTC · Pre-register an equal-hour comparison

The cutoff moved to 22 December 12:25 UTC. Use the extra time to test the biggest remaining uncertainty: the 76k screen gives a faster model less time before its learning rate drops. We don't know whether its lead persists when both models have equally long to learn.

Finish the screen and matched assistant tests. Choose a strong standard architecture and a contrasting candidate on development evidence, including responsiveness to fine-tuning. **Do not use confirmation splits for this choice.** Start both afresh with seed 42, batch 3, 800 tokens and the original data order, not an extension of nearly decayed optimizers. This changes schedules, not seeds. No promotion into the ordinary training config.

- Budget 315 active minutes each. Divide 18,900 seconds by observed active seconds/update through 76k, round to the nearest 1,000 updates. `--schedule-steps` sets 2% warmup and cosine decay to the usual floor. `--until-step` independently sets each stopping point. Keep the original calibration as a separate run.
- At half and full time, compare held-out text, narrative prediction, context use, tracking, writing and matched assistant adaptation. Also save 76k for a comparison against each model’s first schedule. Report actual times and interpolate validation at common times. An extra training token is not free if the dataset is repeating.
- At today’s speeds, standard with attention residuals would see about 250M positions and the phrase-loop version about 468M. These are estimates, not assumed final choices or a prediction of throughput on another GPU. Freeze the two recommendations before opening any reserved tests.

### 21 December 12:47 UTC · A data experiment for the assistant we actually want

The goal is to use information: choose a tool for the right reason, know when not to call one, retain the arguments and use the returned or corrected value. Keep general language and world knowledge as checks, not the objective to maximize. [Vaira et al.](https://aclanthology.org/2026.babylm-main.33/) found an encyclopaedia could help **synthetic** tracking at 58M. The source of the gain remains unclear. Don't eliminate sustained factual writing just because we're not building a trivia bot.

**Question:** Does extra exposure to question/answer and mathematical writing make a fixed amount of tool and chat training more effective? These are source proxies, not verified reasoning traces. In 96 sampled windows per source, 84 Q&A and 92 PrimeIntellect windows contained “problem”, “question”, “solution” or “answer”, versus 18 general web and 30 transcripts. [Frontloading](https://proceedings.iclr.cc/paper_files/paper/2026/hash/82eac7050fb44b662062ac64aa6637c3-Abstract-Conference.html) concerns learning order, not proof this particular redistribution will help.

- Fork the **same** 42k hierarchical checkpoint with phrase-loop attention residuals. Fresh fused AdamW on both, 100 steps warming to 0.0001, cosine to 0.00003 at 4,000 steps. This is a short continuation pilot, not an uninterrupted training run or a new default.
- Control: continue normal sampling. Intervention: FineWeb 28.7 → 18.7%, Q&A 3.6 → 13.6%, YouTube 14.6 → 4.6%, PrimeIntellect 0.5 → 5.5%, Swallow 6.1 → 11.1%. Wikipedia, arXiv and FineWeb-Edu stay unchanged. Same 9.6M positions each.
- Compare the original validation mix, passage prediction, tracking and **transfer after the same 1,500 assistant updates**. A math-only gain doesn't qualify. Keep selection of architectures on the original mix separate from this comparison.

`mix.py` compiled. Checked both schedules against the frozen metadata and real pack sizes: 12,000 distinct windows per arm, 3,200/4,000 identical batches in the same positions and fresh offsets for all replacements. Verified strict model loading, invalid inputs, existing-output protection and the LR endpoints. Expected row-plan SHA256 prefixes `02664e75` and `675b9cd0`. No changes to the normal trainer, its resume policy or its checkpoints.

### 21 December 12:49 UTC · A strong retrieval lesson, still no reliable update

**76k result.** The 54,200,282-parameter hierarchy with attention residuals in its phrase loop took 122.7 active minutes. Validation 3.32136 vs standard 3.39047 at that time, but 3.18997 for standard at the same exposure. The hierarchy's last half-hour improvement was 0.133 vs 0.210 nats/hour under different LR phases. On the original schedule, adding the residuals to the phrase loop took 11.3 minutes more than the existing hierarchical control. It didn't clearly help 256-token passage loss (−0.00107 [−0.00871, +0.00649]) and hurt LAMBADA (509 vs 547 hits; +0.169 [0.126, 0.216] nats/word). Most of that gap was on words available earlier. No clear gap for absent words. Keep the user's attention-residual default for new trials, but don't assume its benefit transfers unchanged into a compressed loop.

Removing the four-token path at evaluation cost 0.807 nats/token, compared with only 0.00185 for removing the sixteen-token path. Uniform rather than learned residual weighting cost 0.0121. On 640-token excerpts, the benefit of distant context was essentially tied with standard (+0.00041 [−0.00588, +0.00675]), not evidence the hierarchy was better at topics. The model gave Anna a piano instead of a violin and changed subject on the sinking boat.

**Possession lesson, 76k hierarchy.** After 512 updates, both paired and shuffled copies scored 256/256 new assignments, 256/256 across a long gap, 256/256 keeps, **0/256 trades**. They were already perfect at ordinary retrieval halfway through. Rewording the statement broke all 64 complete scenes. Rewording the question left 4/64 for paired, 3/64 for shuffled. Again, grouping made little difference. With the short varied lesson instead, just 7/256 individual questions handled both keeping and trading, 1/256 handled both unseen verbs and none handled all two-event sequences. Zero complete numeric scenes throughout. Same data hashes as standard. Training took 34.6–36.1 seconds. Rechecked 72 unpadded top choices: all matched, maximum margin discrepancy 0.00781.

**Clarification for all earlier “changed boxes” results.** The upstream counter is operations touching the queried box, not net changes. Of 831 development questions with such an operation, 26 restore the original contents. All 1,090 questions have five distinct answers with equal token counts within each question under **both** vocabularies. Length does not explain the result. The 259 untouched boxes include 208 stories with activity elsewhere.

| At 76k | Untouched /259 | Changed contents /805 | Reverted /26 |
|---|---:|---:|---:|
| Standard with attention residuals | 99 | 158 | 3 |
| Hierarchical control | 94 | 118 | 4 |
| With phrase-loop attention residuals | 77 | 99 | 4 |

On actual changes, standard got 24.3% when choosing one object and 16.2% for lists. Uniform guessing is 20%. Even choosing the list whose least recently mentioned item occurs latest in the story gets 35.3% with ties split. **Getting the most box questions right among these models is not evidence of reliably following the moves.**

### 21 December 12:54 UTC · Following an object through a story

**What the recent papers actually show.**

- [Kim & Schuster](https://aclanthology.org/2023.acl-long.213/) separate boxes that are operated on from ones that aren't. It's easy to look competent on tasks where the answer is often unchanged or empty. We already exclude choices with “nothing”; now also distinguish net changes above.
- [Vaira et al., Tables 3–5](https://aclanthology.org/2026.babylm-main.33.pdf) compared Britannica and BabyLM. Closest to us: 58M, no distillation. At 10M source words the encyclopaedia's advantage was +2.97 or **−6.49** points depending on seed. At 37M it was +5.49 and +12.23. For one seed Britannica actually dropped from 26.11 to 22.22 as the budget increased. Different document continuity, style, tokenizers and token exposure; **not evidence that storing trivia teaches reasoning**.
- [Drożdż & Heilbron](https://aclanthology.org/2026.emnlp-main.2231/) asked where an object ended up. Preferring a plausible continuation and producing the location on request are different abilities. An instruction-tuning gain in the latter needn't reflect a better internal model of a story. Their “implicit” task is a choice of endings, not direct access to internal knowledge.
- [Tang et al.](https://proceedings.mlr.press/v306/tang26ah.html) found evidence for retrieving relevant events when the question arrives, not simulating every state in order. [Oh & Demberg](https://aclanthology.org/2026.emnlp-main.1238/) found a swap can redirect *which original object* gets read. Their causal interventions were on much larger models. A fixed number of passes over a sequence in Waltzer isn't the same as an update for each event. [StateBench](https://arxiv.org/abs/2611.03094) distinguishes writing a new value from applying an operation to the old value. For tools, handling “actually, use York instead” is useful even if swaps remain hard.

**Check the controls before celebrating an accuracy.** Cached the [public implicit prompts](https://github.com/karolinadrozdz/entity_tracking_EMNLP/tree/8bd6c7832e6a3caa87727f6c5cae92493593d037/model_results/results_pythia) with MIT license, not weights or human data. In the standard 550 Pythia-70M examples the released results have 294 wins and 80 ties counted as misses. The two endings differ in **both** where an object was picked up and where it goes next. Picking the most recently mentioned candidate source, ignoring the queried object, gets 400/550. This is a shortcut in these stimuli, not a claim about how any published model works. Don't rank Waltzer against their rounded scores.

For each of common, invented and improbable objects, `locations.py` scores all 550 endings and isolates just the first location word. In 450 stories, also hold the story fixed, ask separately about the first two objects and require different correct choices. In the 100 two-object stories, keep the setup and destination order fixed but **swap the objects named in the moves**. Now require the same model to get all four choices right. These are new development diagnostics.

| Base at 76k | Full ending /1,650 | Location only /1,650 | Both locations mentioned /1,171 | Both objects right /1,350 | Both objects before and after swap /300 |
|---|---:|---:|---:|---:|---:|
| Original | 974 | 994 | 552 | 63 | 0 |
| Standard + attention residuals | 1,002 | 1,013 | 580 | 69 | 0 |
| Hierarchical control | 978 | 981 | 550 | 126 | 0 |
| Hierarchical + phrase-loop attention residuals | 942 | 934 | 535 | 84 | 0 |

Standard's 61.4% single-location score becomes **49.5%** when both locations actually appear and **34.4%** when the correct one is less recent. It preferred the same location for both objects in 1,256/1,350 stories. There is a tiny effect underneath this bias: average correct-minus-wrong margin across the four controlled prompts is positive in 231/300 stories, but only +0.0185 nats on average against a median absolute individual preference of 1.512. The hierarchical control has a larger shift (+0.0760), still insufficient to consistently change the answer. These are paired diagnostics, not an available decoding trick for one real user question.

At 42k, adding the standard copy head raised ending scores 931 → 1,188. On the location-only task it chose correctly every time the alternative was absent from the story (479/479 vs 384/479) but solved only one of 300 complete swap cases. Ordinary 6k assistant training took complete cases back to zero. The score for both objects also fell from 80 to 48. Don't mistake a copy preference for tracking state.

Checks: verified CSV identities, answer boundaries with both tokenizers, the move assignments and all 300 counterfactuals. The 32K tokenizer splits “ drawer”; the 64K one doesn't. Checked 96 margins against unpadded independent FP32 reductions on the 2080 (maximum difference 0.0168 nats, no changed choices, 72/72 greedy checks agree). Wrong base for an assistant and overwrite attempts rejected. Paused and resumed the active copy-head trial at update 13,938.

### 21 December 13:02 UTC · “Actually change it” vs “I considered it”

**This is a post-training study, not a test of an untrained assistant.** Start from the same standard copy-head model after 42k pretraining and 6k assistant updates, using the spaced argument format. Its 18/48 complete weather interactions made it a useful starting point. `corrections.py` makes two further in-memory copies. Give both 8,192 requests in 512 steps, supervising **only** the argument and execution marker. No tool runs. Both orders of the same station pair, same readings, catalogs, station answer counts, order and 27,986 supervised tokens. One lesson always accepts the proposed change. In the other, half the requests reject it. Sentences and input lengths necessarily differ (633,228 vs 636,310 tokens).

A group succeeds only if the assistant writes the exact station argument and stop **for both decisions in both mention orders**, given the correct tool name. The two-proposal test requires all eight combinations. Unseen stations throughout. These 24 groups reuse locations and sentence templates.

| Complete groups /24 | Before | Changes only | Accept and reject |
|---|---:|---:|---:|
| Familiar wording | 0 | 0 | 24 |
| New wording | 10 | 0 | 18 |
| “Please change it to …” vs “Please do not change it to …” | 0 | 0 | 0 |
| Mention alternative before original | 0 | 0 | 0 |
| Accept or reject twice | 0 | 0 | 0 |

The change-only lesson taught “copy the last station”: 48/48 changes and 0/48 rejections with new wording. The balanced lesson got 42 changes and 48 rejections right, but on the negation pair it always kept the original. If a change was accepted and the next one rejected it never gave the correct middle station. Requiring the right tool name as well reduced the balanced lesson's new-wording result from 18 to **8** complete groups, up from 4 before.

**Don't ship this as a standalone finishing lesson.** On the usual validation questions both retained 18/48 complete weather interactions. Balanced left chat content at 26/48 but exact replies fell 17 → 12, and multi-tool bits/byte worsened 0.427 → 0.464 (paired change +0.037 [0.023, 0.052] across 12 schemas). Include decisions that go both ways, negated requests and corrections in a broader mix, then check unseen phrasing and action sequences. A tool should never be dispatched simply because a proposed value appeared last.

Checked all train and evaluation labels, station separation, argument masks, hashes, identical initial scores, positive-step and overwrite guards. Training took 50.7 and 51.4 seconds on the 2080. The isolated lesson weights were discarded. The base trial resumed from update 17,759.

### 21 December 13:07 UTC · Problem-heavy text also changes the context budget

Checked the actual **2,400 windows replaced in each arm**, not proxies drawn elsewhere. The hashes match the two planned runs. Reset the count at every window and end-of-document marker. A previously seen token means the same BPE ID appeared earlier in this document fragment. It needn't be a name or even a whole word.

| Within the changed 20% | General web and video | Q&A and math |
|---|---:|---:|
| Windows mentioning “problem”, “question”, “solution” or “answer” | 28.8% | 86.7% |
| Windows with a connective like “because” or “therefore” | 59.2% | 57.8% |
| Positions with ≥256 earlier tokens in the same document | 56.2% | 32.4% |
| Positions with ≥512 earlier tokens in the same document | 25.6% | 8.8% |
| Positions repeating an ID in the last 64 tokens | 37.7% | 50.1% |
| Positions whose most recent match is >256 tokens back | 3.81% | 1.29% |

The replacement removes **456,966** positions with at least 256 prior tokens from the same document, about 4.76 percentage points across the full 9.6M-position pilot. It gives more practice with explicit problems *and* more local repetition. A loss improvement might not mean better thinking. Check the same long-prefix, story-ending and change-of-state measures as in the architecture screen. If we later change the main mix, consider matching document lengths, or pairing more solved problems with longer worked examples. No results from these branches yet.

### 21 December 13:21 UTC · Is the assistant choosing badly or just misspelling the name?

Run a second, restricted choice on the **already adapted assistants**. Supply `<TOOL_CALL>` and only allow tokens that keep an offered name possible, including the boundary when one name prefixes another. The correct name wins if its token strictly beats every legal competitor at every fork. Repeat with catalog order reversed. No argument or answer supervision here.

105/228 real multi-tool catalogs also contain an action for a different request in the same validation split. Match by schema, unique description and parameter count. Change only the user text, keeping *this* catalog’s aliases and order. Require both requests correct in **both** orders. 80 alternate requests reused across 11 schemas, not 105 independent tasks. Some new questions ask for different types of arguments, so this is easier than the interchangeable weather aliases.

| 42k base + 6k assistant updates | Open name /228 | Restricted /228 | Also right reversed /228 | Both requests /105 | Both requests in both orders /105 |
|---|---:|---:|---:|---:|---:|
| Standard + attention residuals | 63 | 71 | 36 | 4 | 1 |
| Same + copy head | 50 | 56 | 30 | 0 | 0 |
| Most distinct lowercase words shared by description and request, ties fail | — | 168 | 168 | 58 | 58 |

Uniform random selection from the offered names would average 78.87 correct on the first question. Both assistants mostly started calls (212 and 207 of 228). Just supplying the marker and guarding the spelling doesn't make them use the request reliably. A practical baseline for the larger training run: check that the model can beat simple word matching **before** asking it to resolve paraphrases. Keep both unknown-tool and no-tool cases. Never execute these predictions.

`adapt.py` writes `catalogs` for future positive endpoints. Separate `catalogs-6000.json` beside the two older reports. Checked 666 prompts under both tokenizers, including 40 with multiple branch positions, plus a shorter name that needs a terminator. All 112 independent unpadded greedy checks agreed across four CUDA copies; rerunning standard reproduced the previous 400 rows and alias routing exactly. An open hit needn't be a strict restricted win in a different FP16 batch: on two earlier 500-step copies three such differences had margins of 0 or −0.0078125. Don’t rank by one or two calls. Resumed hierarchical pretraining at 28,429.

### 21 December 13:45 UTC · Copying inside the fast hierarchy at 100.8M targets

`hierarchy-copy` took 69.5 active minutes. At that time it led on every source: 3.40962 validation vs 3.50154 for standard with the copy head, 3.48381 for the hierarchy without it. But standard with copying reached 3.29984 on the same number of targets in 127.9 minutes. The two schedules are at different points in the decay at equal time.

Against the same hierarchy with phrase-loop attention residuals, adding copying improved the 256-token excerpts by 0.08699 nats/token [0.07470, 0.09998], down from 0.14348 at 12k. On tokens absent earlier in the excerpt it **lost** 0.104. On the 640-token test the extra gain from the first 192 positions was 0.01124 [0.00315, 0.01928]. On the 2,790 targets absent from both histories the extra gain was **negative**, −0.01292 [−0.02522, −0.00085]. Net-changed boxes 109 → 103 of 805. No complete numeric, comparative or correction scenes.

**Can a simple gate adjustment recover the lost predictions?** Use the saved mixture statistics. For a total copy weight `w`, replace its log odds by `a × logit(w) + b`, leaving both component distributions intact. Fit the two numbers to alternate passages and score the other half, then reverse. No use of future token identities to decide whether to copy at a position. At 12k it reduced average copy mass from 45.1% to 38.3% on standard, 44.3% to 38.3% on the hierarchy. Held-out loss improved 0.00836 and 0.00625 respectively. At 42k the gains were just +0.00022 and −0.00002, both intervals straddling zero. Don't apply a global correction.

Halving copying **only from generated tokens** cut hierarchy repetition from 0.86% to 0.16% in prose and 10.75% to 0.81% in lists. No short outputs and 24/24 full-strength replays matched. Yet one reptile list still contained goats and cats, and the camping list said to mix ingredients into pieces of glass. This addresses a symptom, not the underlying topic error. Retain the same sampler for all main comparisons.

### 21 December 13:53 UTC · What can the base already match without assistant training?

**Question:** Does it fail to relate a request to an action, or to turn that relationship into a call? Inspired by [Zhuang et al. on query likelihood](https://aclanthology.org/2023.findings-emnlp.590/), try each description on its own, a blank line, then the same user request. Sum log probabilities **only for the request**. Every candidate has the same target, so length normalization cannot change the ranking. No tool aliases, IDs, argument declarations, role markers or instructions. No catalog ordering effects. This costs one sequence per candidate and assumes some tool is suitable. It cannot decide when to abstain.

| 42k pretraining | Correct description /228 | Both requests /105 | Both literal readings /24 | Both paraphrased /24 |
|---|---:|---:|---:|---:|
| Distinct lowercase words in common | 168 | 58 | 24 | 0 |
| BM25 | 198 | 79 | 24 | 0 |
| Standard + attention residuals | 168 | 56 | 23 | 12 |
| Same after 6k assistant steps | 164 | 59 | 23 | 7 |
| Standard + copy | 196 | 75 | 24 | 3 |
| Same after 6k assistant steps | 183 | 63 | 24 | 1 |
| Hierarchy + phrase-loop attention residuals | 176 | 54 | 24 | 6 |
| Hierarchy + copy | 184 | 66 | 24 | 8 |
| Factorized 64K | 163 | 51 | 24 | 10 |

Use `[a-z]+` after lowercasing, no stop-word removal, strict ties fail. BM25 uses distinct query terms, k1=1.2, b=0.75, `log((N+1)/(df+0.5))` and the 12,178 unique training descriptions for document frequencies and mean length. The 24 weather pairs reuse only four question templates per style, e.g. “How damp is the air at {place}?” for humidity. Don't extrapolate these counts to arbitrary users.

The adapted standard copy model matches **both** descriptions in 63 catalogs but emits the correct restricted name for both requests in **zero**, even before reversing the catalog. Example: validation requests 7 and 17 ask for percentage of target stock vs time until stock is exhausted. The correct descriptions led by 14.04 and 11.88 nats, yet both calls preferred the stockout tool, in both catalog orders. There is useful text-matching signal. It doesn't follow that the same computation occurs inside a single forward pass, nor that the model can bind an action to a name. Copying beats raw word overlap, not BM25 (−0.88 points [−4.8, +3.49] across 12 schemas). Its weak paraphrase result is a warning.

**Implications for later training.** Keep the action, spelling and argument measures separate. [Pletenev](https://aap-inlg.github.io/pdfs/7_small-encoder-decoders-tool-calling.pdf) found encoder-decoder advantages at 270M, but 24% of decoder training prompts were truncated, and even the 270M encoder-decoder completed just 2% of the out-of-domain multi-turn dialogues. [Ok and Lee](https://aclanthology.org/2026.findings-acl.1921/) found options benefit from seeing the context first in causal multiple choice. Try presenting the request before the options during a matched **post-training** experiment. [Lee](https://arxiv.org/abs/2608.13959v2) shows the importance of separating format and abstention; [Chen’s attention study](https://arxiv.org/abs/2606.16364v2) warns that evidence of looking at the right tool isn't enough to establish selection. Neither tested a 54M Waltzer. No change to the main training recipe.

`relevance` now appears in new assistant reports, including step 0. Checked 1,282 token boundaries in each vocabulary and all task labels. Seven 2080 evaluations, peak 1,772 MiB allocated. All 65 independent unpadded choices agreed (maximum margin discrepancy 0.0445 nats). The standard step-0 replay matched every previous field (it predated `arguments_given_name`). The 6k copy replay reproduced all discrete results, floating differences ≤0.000002. Training resumed at 45,603. No confirmation performance inspected.

### 21 December 14:48 UTC · The copy-enabled hierarchy at 182.4M targets

Two shared concept passes, attention residuals, 54,266,395 trainable parameters. 125.3 active minutes, 27 overflow retries. Same examples, full vocabulary and LR curve as the 122.7-minute hierarchy without copying. **It learns text quickly per hour, but still confuses remembering with updating.**

| Model | Active minutes | Validation | 256-prefix suffix NLL | Story last word /4,869 | Absent /826 | Untouched box /259 | Net-changed box /805 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hierarchy, 76k | 122.7 | 3.3214 | 2.9106 | 509 | 5 | 77 | 99 |
| Hierarchy + copy, 76k | 125.3 | 3.2521 | 2.8475 | 785 | 1 | 97 | 87 |
| Standard + copy, 42k | 127.9 | 3.2998 | 2.8848 | 780 | 2 | 110 | 93 |
| Standard, 76k | 229.5 | 3.1900 | 2.7843 | 540 | 2 | 99 | 158 |

- Comparing hierarchies at 76k, paired suffix difference −0.0631 [−0.0746, −0.0515], gains on all eight sources. Lower loss when a target appeared earlier (−0.213 distant, −0.094 recent), **higher** when absent (+0.092 [0.074, 0.110]). With 640 preceding tokens the absent cost was +0.140 [0.104, 0.177]. Refitting slope and bias for the copy probability on separate passages saved just 0.00017 [−0.00009, +0.00044]. The model learned to rely on the pointer; bypassing it cost 0.491 overall.
- Relative to **standard + copy** at roughly equal time, hierarchy + copy still improved suffix loss by 0.0373 [0.0281, 0.0462] and distant absent-token loss by 0.114 [0.071, 0.156]. No reliable advantage on story endings (+0.10 percentage points [−0.65, +0.89]). Different decay stages: not a substitute for complete equal-hour schedules.
- Compared to plain hierarchy, exact story hits increased 276, entirely on repeats. Where a matching bigram existed, hits rose from 445 to 661. Without that bigram but with the word, 59 → 123. Absent-word loss worsened by 0.151 [0.057, 0.244]. The 704-hit phrase lookup remains a strong control. Robust role assignments 0/16; swapping the queried name did not switch either preference in any of 32 pairs. Correct on both invented-name variants rose from 38.3% to 48.4% without reliable improvement on ordinary properties.
- On the natural stories, first-location accuracy improved from 934 to 1,116/1,650. Yet **all 479** where only the correct answer was mentioned were now right, and the model still lost to picking the more recent location when both were mentioned (637 vs 703/1,171). When the answer was *less* recent it got 137/468, down from 159. Both objects correct 84 → 204/1,350. Strict original + swapped moves 0 → 5/300, all five improbable, none free-generated. Even granting one location per object and comparing joint assignment scores only gets both versions right in 112/300 vs 45. Useful signal is not reliable tracking.
- At 96 tokens, half-weight copying of **generated** text cut repeated four-grams from 0.65% to 0.17% in prose and 9.14% to 0.81% in lists, without short outputs. Completely disabling self-copy yielded no repeated four-grams, but the reptile list jumped to numbers and then an abstract. Repetition control isn't a solution to coherence.

Keep this as a time-efficient contender, not an automatic winner. Look for transfer to unseen tools, knowing *not* to call, and following changed instructions. No tuning on reserved examples.

### 21 December 15:20 UTC · Matched assistant copies of original Waltzer and both fast hierarchies

**Prediction loss and action choice diverged.** Same 76k pretraining exposure, not the same pretraining time. Verified base hashes and equivalent training draws (9,000 → 36,000 examples). All results on development data; no real tools executed.

| After 1,500 → 6,000 assistant steps | Original | Hierarchy, phrase residuals | Same + copy |
|---|---:|---:|---:|
| Correct name /228 | 74 → 68 | 74 → 72 | 61 → 49 |
| Exact call /228 | 3 → 9 | 4 → 7 | 3 → 7 |
| Both requests, both catalog orders /105 | 0 → 0 | 2 → 4 | 0 → 1 |
| Weather: exact call and grounded reply /48 | 10 → 14 | 4 → 4 | 0 → 4 |
| Unwanted calls on Q&A with tools /32 | 11 → 1 | 11 → 1 | 5 → 1 |
| Unwanted calls in chat /48 | 16 → 11 | 13 → 4 | 5 → 0 |
| Chat: required details **and** no initial call /48 | 20 → 19 | 22 → 20 | 20 → 25 |
| Of those, followed corrected destination /12 | 8 → 5 | 5 → 8 | 2 → 7 |
| 6k assistant training seconds | 810 | 536 | 583 |

A chat example can have a wrong tool call at the start but a correct final answer from **reference** conversation history. At 6k original Waltzer answered 11/12 changed destinations correctly this way, only 5/12 if we also require no initial tool call. The stricter count is a conjunction of probes, *not* an interactive chat rollout. Weather likewise tests the final answer using the supplied result. Across five phrasings, original had the advantage (70 vs 22 vs 22/240 complete); none succeeded for any station across all five phrasings. Don't treat 240 as independent.

At 6k, adding copying to the hierarchy improves multi-tool bits/byte from 0.524 to 0.475 and Q&A from 1.477 to 1.455. Of the 2.83 nats saved per multi-tool example, 1.88 came from the **answer** and 0.74 from teacher-forced name tokens. Yet open name accuracy dropped 10.1 points [−17.2, −3.9] by schema, and constrained accuracy fell 83 → 60/228. The model can put more probability on the right name without ranking it first. On the 61 two-tool cases, renormalizing just at the one fork, copy cut the number of **>90% confident mistakes** from 10 to 2, yet won only 19 choices rather than 27. Both binary log losses (0.912 and 1.133) were worse than giving both actions 50% (0.693).

Both hierarchies lost about 0.16 nats/token on ordinary suffix prediction after adaptation. The copy model still solved just 5/300 paired location swaps after training. A faster pretraining architecture and cheaper adaptation are useful, but no clear winner yet on the behavior that matters. Compare to the standard model with residuals, and test the plain-language choice lesson separately.

### 21 December 15:30 UTC · The A/B lesson taught the answer format, not the decision

**Do not add this stage.** On the standard attention-residual model at 76k, 8,192 one-token targets (512 updates, 47 seconds) taught Waltzer to respond with a letter. It did not reliably choose the right letter. The labels were `A:`/`B:` at the start of lines, but the answer tokens included the space after `Answer:`. This was not a direct copy of an earlier token.

| Choice lesson step | Correct over full vocabulary /1,024 | Strictly beats other letter | Ties | Both requests /512 | Both requests, orders and labels /128 |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 509 | 1 | 30 | 0 |
| 256 | 520 | 500 | 38 | 89 | 0 |
| 512 | 508 | 480 | 58 | 65 | 0 |

A tie can win `argmax` but is not a strict choice. Conditional log loss between A and B fell from 0.821 to 0.694, essentially the 0.693 of a fair coin. On the cases word matching solved and those it didn't, the model reached **the same** 46.9% strict accuracy. The eight balanced presentations cancel a fixed preference for a letter, a slot or one question. Average signed advantage for the correct answer after cancellation: just +0.0031 logits at 512. Typical letter and slot biases were 0.090 and 0.057 logits (root mean square across schemas). Small effects at FP16 precision are not a useful decision rule.

**Transfer:** same untouched base snapshot, then ordinary training with and without the extra lesson. Verified disjoint choice schemas, training and evaluation hashes, adapted weight identity, both 1,500-step assistant checkpoints and the exact same 9,000 assistant draws. Both branches used about 220 seconds for assistant training. The intervention received additional compute.

- Multi-tool: 64/228 names in each, 62 shared successes, difference 0.0 points [−1.8, +2.2] by schema. Exactly the same 11 argument sets given the right name and 2 full calls. Restricted to legal names: 69 → 67. Neither solved both requests under both catalog orders in any of 105 cases.
- Independent description matching before assistant tuning: 166 → 164; afterwards 160 → 159. Identical paired counts (52 before and 49 after). No evidence of a gain hidden by tool syntax.
- Both got the same 12/48 complete weather responses, made 13/32 false calls on Q&A, and got the same six chat values. Both often answered a destination question with “Noted.”. This is an **early** snapshot, not the 6k endpoint for standard Waltzer.

The paired comparisons are useful as a measurement. If we revisit teaching this skill, train on **the actual decision**, switching requests in the same catalog and including cases where neither action qualifies. A letter game followed by regular training isn't an adequate substitute at this budget.

### 21 December 15:49 UTC · More Q&A and maths improved those sources, not tool use

**Keep the existing mix for architecture selection.** This tested one 9.6M-position continuation, not a full curriculum. Starting weights `a25eeb8c`, both row-plan hashes as specified, all eight source counts, optimizer settings, tokenizer, manifest, output hashes and model tensor shapes verified. Runtime 333 vs 331 seconds, no overflow skips. Two independent assistant copies, 9,000 matched draws each. No ordinary run was changed.

| Measure | Control | Problems |
|---|---:|---:|
| Validation loss, original weights | 3.4268 | 3.4339 |
| Same losses, problem-heavy weights | 3.2117 | 3.2055 |
| Equal-source suffix loss | 3.0098 | 2.9962 |
| Story word hits, all /4,869 | 476 | 498 |
| Boxes with net changes /805 | 102 | 90 |
| After adaptation: name /228 | 79 | 71 |
| Arguments given name /228 | 12 | 15 |
| Entire call /228 | 5 | 5 |
| Weather call and grounded answer /48 | 6 | 6 |
| No-tool Q&A, unwanted calls /32 | 6 | 6 |
| Chat, required details and no initial call /48 | 21 | 21 |
| Of those, corrected destination /12 | 2 | 2 |

**Why even the sign changes.** The same 256-prefix examples look 0.0136 nats better [0.0100, 0.0174] with each source worth 1/8. PrimeIntellect alone accounts for 0.0102 of that gain and is normally only 0.5% of training. Reweight the very same examples by the original mix and the delta is +0.0027 [−0.0002, +0.0054]. No clear gain on the unchanged sources or distant context. The continuation's fresh optimizer and cooldown matter: the starting loss was 3.4933 and the uninterrupted run at step 46k was 3.4614. Comparing the intervention only to that run would misattribute an improvement also achieved by the control.

Most of the story gain came from earlier words. Loss on the 826 absent endings rose by 0.042 [0.021, 0.065] nats/word. In both reptile samples the intervention drifted into strings of single digits. List repetition rose from 4.3% to 11.6% (only four lists). Neither arm solved any of 300 strict location swaps before or after assistant tuning. The adjusted mix did improve Q&A response likelihood (−0.006 bits/byte [−0.007, −0.004]), but not the decisions above. Both answered both weather aliases correctly in 0/96 configurations for either wording. Of 105 two-request catalogs, 0 vs 1 worked in both orders.

**Next data priority:** keep long examples, change the *state* or *requested action* within them, and show how it changes the answer. A source containing “question” or “solution” doesn't tell us whether the next token requires following a correction. This short test doesn't rule out curated worked examples or a different pretraining mix from scratch.

### 21 December 15:51 UTC · How often do rare IDs actually affect evaluation?

Before the late 64K snapshot, intersected the replayed **pretraining target** counts with the 512 development continuations and 400 structured assistant records, using exact loss masks and excluding the 12 controls. All 400 records match across tokenizers. This counts appearances of token IDs, not distinct words or whether a representation has been learned.

| Ordinary target positions | 32K count | Of those, <100 pretraining targets at 76k | 64K count | Of those, <100 |
|---|---:|---:|---:|---:|
| Identical passage endings | 32,660 | 8 | 31,625 | 61 |
| Tool calls and responses | 8,510 | 0 | 8,129 | 51 |
| Direct Q&A responses | 11,221 | 1 | 10,813 | 39 |
| Weather and chat responses | 1,428 | 0 | 1,308 | 16 |

**No never-targeted ordinary ID appeared** in the inputs or targets of these evaluations at 76k. The 484 unseen ordinary IDs at 64K matter for coverage but can't directly explain errors on those targets. At 64K, 963 of the 31,625 passage targets use added merges, 833 distinct. Median exposure **per occurrence** of an added symbol is 252, vs 186 per vocabulary entry. The 370 added positions in real tool targets use only 49 distinct symbols.

For the 42k → 76k comparison, keep these four suffix groups fixed: no added merge (155); all added merges already seen ≥100 times at 42k (197); at least one below 100 at 42k but all now ≥100 (123); at least one still below 100 at 76k (37). Initial 64K minus full-width 32K gaps were +0.0265, +0.0271, +0.0220 and +0.0482 bits/byte. Compare *change in the paired gaps*. The 100 cut is descriptive, not a threshold for learning. The score covers whole passages, including other tokens. The context may include added merges even when the suffix doesn't. Changing vocabulary and projection width together also precludes isolating a vocabulary effect.

### 21 December 16:34 UTC · Are we simply short of compute?

Separate **longer training**, **more passes per token** and **more parameters**. They're different interventions. This is a same-seed comparison of 100.8M → 182.4M nominal targets in the six attention-residual runs with both sets of results so far. More data and the later stage of the learning-rate decay come together. Single training seed, several comparisons, no independent replication.

| Architecture | Suffix loss change ↓ | Net changes correct /805 | Of those, misleading recent mention /482 |
|---|---:|---:|---:|
| Standard, two local layers | −0.1724 | 97 → 158 | 40 → 69 |
| One local layer | −0.1783 | 118 → 109 | 56 → 40 |
| No dedicated local layer | −0.1733 | 99 → 100 | 46 → 40 |
| Hierarchy with phrase residuals | −0.1668 | 109 → 99 | 54 → 41 |
| Same + copy | −0.1428 | 103 → 87 | 44 → 40 |
| Contrastive hierarchy | −0.1674 | 121 → 118 | 52 → 47 |

All six became better text predictors. **Only standard showed a clear increase on changed boxes**, +7.6 points [4.8, 10.5] resampling scenes. It's not solely an increased bias for recently mentioned objects. Rank an option by the *earliest* last mention among the objects it lists. Where the correct option loses to that shortcut, standard rose by 6.0 points [2.8, 9.3]. Still only 14.3% on those items. The full 158/805 barely approaches uniform guessing (20%), and the simple recency rule gets 35.3% including shared credit for ties. Standard also fell 12 → 6/32 on the smaller swapped names-and-numbers probe. Don't infer general reasoning, or extrapolate a straight line.

[Haller et al., BabyLM 2026, §§5.2–5.4](https://aclanthology.org/2026.babylm-main.57.pdf) found more recurrent cycles helped **a model trained directly on permutations**. Five → eight fast cycles at inference raised exact 128-step sequence accuracy from 0.34 to 0.75, but adding cycles didn't help their grammar benchmark. Their mixer and supervision differ from ours. They also found the “nothing” option leaked the answer on 28.5% of an official tracking set. Our split already excluded that option; verified all 1,090 development questions have five separately scored, equally tokenized options (3, 6 or 9 tokens) in **both** vocabularies.

[Hoffmann et al.](https://arxiv.org/abs/2203.15556) studied dense models starting at 70M parameters. A token/parameter rule from that work is not a proven optimum for a shared loop. At 182M positions we're around 3.4 nominal targets per parameter. A future check at 250M, 500M and 1B with matched assistant adaptation would discriminate continued improvement from language-only improvement without changing model size. That's a proposal, not authorization to start a cloud run.

### 21 December 16:48 UTC · Would the extra training just repeat the same rows?

No. Replayed the standard 32K checkpoint's mix with `ShuffledRows`, seed 42, one 800-target window per 1,024-target row and three rows/update. Verified unique indices within each source through 416,667 updates (1,000,000,800 nominal targets). Even at that point the most-used source by fraction is YouTube at **3.62%** of its training rows. This says nothing about duplicate text in different rows or sources. A fresh seed-42 schedule revisits the *same prefix as its comparison run*, not previous rows within its own run.

The distinction matters for planning: just 228,000 rows by update 76k, yet they touch **all 856 training shards**. Taking the first few files wouldn't reproduce our runs. An exact 1B-position subset would be about 2.56 GB of intact rows plus 9.93 MB of validation, instead of the full 114.66 GB. It would require a deterministic gather and matching index map, not reshuffling a shorter dataset. No data moved, and no change to the local loader.

### 21 December 17:07 UTC · Can a copy key see what a tool does?

An unexpected result in the existing weather scores: after 6k assistant updates, the hierarchy with copying had a **negative** average preference for the correct alias at all 24 stations on literal questions (mean −0.0380 nats). This averages both questions, both alias assignments and both catalog orders at each station. Simply preferring `read_1`, the most recent name or the first-listed action cancels. The hierarchy without copying was nearly flat (−0.0014). The six pairs of measurements are reused across stations. Don't treat these as 24 independent discoveries.

The current order in `tool_calling/framing.py` is name → parameters → description. A causal pointer key at the first name cannot contain its own description. At the second name it can contain the **first** description. The query can still see the whole catalog. [Gur-Arieh, Geva & Geiger](https://proceedings.iclr.cc/paper_files/paper/2026/file/2eeff35664016c7f0f8aa704f0d9a83e-Paper-Conference.pdf) found positional and content-based retrieval can coexist in much larger models (2–72B). The proposed direction of the error here is a Waltzer hypothesis, not their result.

**Test before changing any training.** Keep the 6k assistant weights frozen. Take both hierarchies at 76k and flat models ± copying at 42k. For each of 384 validation decisions replay the normal layout. On pointer models, hold the query fixed and take just the two digit keys from the same input with descriptions exchanged, not aliases or question. Split the correct-minus-wrong pointer score into half the difference (key effect, by position) and half the sum (query against the average keys). The first-key effect must be zero. Report the equal-length half separately to control for position shifts. Then put each description and its marker immediately before its own `<TOOL>` marker, preserving all tokens, and repeat. This is a new format **at inference only**. A shift in probability alone is not a successful call.

### 21 December 17:10 UTC · The first description can pull the pointer towards the second name

Replayed all **1,536** original margins exactly on the 2080, then ran the new order. Both 6k copy assistants gave over 99.9% of the probability on `1` and `2` to the pointer on literal prompts. These are two forced choices after a supplied `read_`, not generated tool calls.

| Literal question, 24 stations × 8 variants | Mean correct minus other, nats | With description first | Correct choices /192 |
|---|---:|---:|---:|
| Flat, 42k | −0.0024 | +0.0153 | 96 → 96 |
| Flat + copy, 42k | −0.0022 | +0.0348 | 98 → 106 |
| Hierarchy, 76k | −0.0014 | −0.0012 | 96 → 96 |
| Hierarchy + copy, 76k | −0.0380 | +0.1035 | 86 → 96 |

For the copy hierarchy, the pointer's −0.0382 splits into **0 from the first name, −0.0374 from the second**, and −0.0008 from the query term. The second key still shifts −0.0252 on the equal-length half. With descriptions first: +0.0567 and +0.0408 from the two keys and +0.0062 from the query. All 24 station means went from negative to positive. On paraphrases, the total moved −0.0132 → +0.0487 but only −0.0020 → +0.0023 at equal lengths. No station passed all eight decisions under either layout for any model. Full components: `adapt-*/alias-keys-6000.json`. Pretraining resumed at 66,631, same optimizer.

**Next:** give a fresh copy of the same 76k hierarchy with the pointer 1,500 assistant updates in the description-first format. Compare to its existing 1,500-step control. If the signal carries into actual decisions, check the non-pointer sibling too. Evaluate changes to paired choices and initial calls on held-out tool families, not just weather or loss. No updates to shared framing or normal generation. Preflight: verified both encodings of all 8,128 distinct draws among the 9,000 training examples and all 400 validation rows, including no-tool records. Same masks, lengths, labels, inputs after the catalog and data order. Only each `<DESCRIPTION>` and its payload move to just before that tool's `<TOOL>`.

### 21 December 17:17 UTC · Training description-first rescued some names but not actions

Same two 76k bases, 1,500 assistant updates each. Used `adapt.update` and the same batch sampler, learning rates, token masks and evaluation functions. For the intervention only, permuted catalog fields on read and independently re-encoded the structured records for scoring. Checked the same 9,000 training indices, hash `140d65bde33d`, root snapshots and final sampler states. Outputs `adapt-desc-hierarchy-{copy,phrase-read}-76000/`. 145.0 and 133.7 training seconds respectively. Resumed 64K at 67,582 and 67,647.

| Normal → description first | Hierarchy + copy | Hierarchy without copy |
|---|---:|---:|
| Unrestricted name /228 | 61 → 79 | 74 → 72 |
| Right name in either order, requiring both /228 | 49 → 64 | 64 → 58 |
| Both requests right in both orders /105 | 0 → 3 | 2 → 1 |
| All arguments given the correct name /228 | 6 → 7 | 14 → 14 |
| Whole call /228 | 3 → 3 | 4 → 6 |
| Weather call and grounded response /48 | 0 → 0 | 4 → 4 |
| Unwanted calls on Q&A with tools /32 | 5 → 8 | 11 → 13 |
| Unwanted calls on chat /48 | 5 → 10 | 13 → 5 |

The copy assistant's +7.9 points on names has a wide paired 95% interval by schema [−0.9, +16.7]. Always picking the first tool also gets 79. All three robust request switches came from one schema. The layout effect on names was 8.8 points greater with the pointer than without it [−2.7, +19.6]. On weather, the copy model's balanced literal margin changed from −0.012 to +0.029 nats, positive at 23 of 24 stations. The RMS effect of catalog order alone was **1.13 nats**. It still got neither a single pair of literal questions both right nor a single pair of paraphrases both right across 96 catalogs each.

**Decision:** Don't change the protocol or promote the pointer for assistant readiness. Seeing the definition can help a key, but the model still acts mostly on order or name and seldom supplies all arguments. For future post-training, test explicit balanced switches with the same names, order and arguments, varying only which function is needed. Measure restraint separately.

### 21 December 17:38 UTC · What would a browser download weigh?

Measured the real FP16 → grouped INT8 exporter on the original 76k checkpoint. One FP32 peak per 64 signed bytes, tensor-local padding, fused QKV, tokenizer, Unicode ranges and metadata included. GNU `gzip -nc -6` for the transfer column. The research models use equivalent size-only packing with their own weights and tokenizer; these aren't claims of compatible WebGPU execution. The sizing calculation matched both original export byte counts exactly. No deployment.

| Checkpoint | INT8 bytes | Gzip bytes |
|---|---:|---:|
| Original 54M, 76k | 58,098,740 | 53,348,560 |
| Standard with attention residuals, 76k | 58,100,947 | 53,356,654 |
| Hierarchy with phrase residuals, 76k | 58,655,184 | 53,869,630 |
| Hierarchy + copy, 76k | 58,725,635 | 53,879,819 |
| Factorised 64K, 74,200 | 59,532,322 | 54,034,002 |

The packing format and tokenizer matter more to file size than a 64- vs 800-token attention window. At width 512 the CUDA decoder's FP16 keys and values take 2 KiB per position per attention invocation. A local window of 64 or 128 therefore holds 128 or 256 KiB rather than 1,600 KiB. Same learned projections, except that a shared global mixer also owns eight scalar cross-loop gates. Its second pass reads the first pass's full cache as well as its own short one. The quality test changed local layers to convolutions, **not** global layers.

### 21 December 17:46 UTC · Did the larger vocabulary just need more exposure?

**Keep 32K for now.** At 182.4M nominal targets, the factorised 64K run (53,976,253 parameters, 241.4 active minutes) still trails its matched full-width 32K core (`read-conv`, 53,681,341 parameters, 222.8 minutes) on all eight sources. Same 112,491 held-out bytes, 31,625 vs 32,660 tokens: **1.19415 vs 1.17141 bits/byte**, difference +0.02274 [0.01820, 0.02754]. The deficit did shrink since 42k, by 0.00434 [−0.00056, +0.00914]. The 32K factorised control stopped at 42k. This extension tests a *package* of more tokens plus narrower projections, not one change in isolation.

| Continuation group fixed at 15:51 | Count | 64K deficit at 42k | At 76k | Change [95% interval] |
|---|---:|---:|---:|---:|
| No new merge | 155 | 0.0265 | 0.0246 | −0.0019 [−0.0113, +0.0076] |
| All new merges already seen ≥100 times | 197 | 0.0271 | 0.0230 | −0.0041 [−0.0112, +0.0033] |
| Crossed 100 in this interval | 123 | 0.0220 | 0.0154 | −0.0066 [−0.0162, +0.0036] |
| Still one or more under 100 | 37 | 0.0482 | 0.0421 | −0.0061 [−0.0287, +0.0168] |

Both snapshot source cursors, manifests, tokenizers, seeds, batch and context matched the exposure replay. Excluding controls, 77 vs 484 IDs never targeted. Of 32,768 new merges, 382 unseen and 6,816 below 100. The point estimates are consistent with Will's late-learning hypothesis, but all four intervals for the change include zero.

**Surprise: most lost story hits were on words the model could see earlier.** On the 4,869 LAMBADA development endings, 572 → 509 hits (−1.29 percentage points [−2.05, −0.53], clustered by answer word). Split using the exact space-prefixed answer encoding:

| Ending | Count | 32K hits | 64K hits | Extra 64K loss, nats/word |
|---|---:|---:|---:|---:|
| Same encoding | 4,050 | 455 | 448 | +0.260 |
| Changed encoding, word seen earlier | 708 | 117 | 61 | +2.241 |
| Changed encoding, absent word | 111 | 0 | 0 | −0.313 |

In the middle row, the difference with **only the last 12 words** was −0.080 [−0.283, +0.132]. The 64K model benefited 2.321 [2.041, 2.604] nats/word **less** from the longer prefix. Even on 656 repeated examples whose new pieces had ≥100 exposures, it lost 2.039 nats/word. Excluding first-word boundary mismatches and nearby repeats, there were 426 cases where several pieces became one, e.g. “ michael”, “ grandma”, “ attic”. Hits fell 75 → 37. For 3,109 distant repeats with unchanged encodings, 413 → 414. This exploratory result points to a problem using the context for newly merged words, not just recognizing them alone. Predicting successive subpieces also gives the smaller vocabulary multiple opportunities to exploit a partial match. We haven't established why.

**Some positive signals.** 64K beat its matched core on ordinary property choices (54.2 vs 49.4%), both invented-name variants (44.0 vs 39.7%) and net-changed boxes (129 vs 100/805). Against the stronger standard two-local model, no clear advantage on either property test and **29 fewer** changed boxes [−6.4, −0.7 points]. The 64K model shifted its location preferences in the expected direction in 291/300 stories vs 231 for standard, but both solved 0/300 swaps and both picked the two correct locations in only 69/1,350 originals. Generated Anna picked up Ben's piano; the reptile list turned into equations. Keep the common assistant test before selection.

### 21 December 18:00 UTC · Would a 4K window buy us long examples?

Yes, sometimes. Sampled 1,024 groups of four adjacent training rows per source (32K, seed 4571, uniform without replacement among complete groups within shards). Checked that each join shares exactly its boundary token and took each row's first 1,024 IDs, in order. These are potential 4K inputs **before** the in-batch Wikipedia citation filter. We needn't retokenize or store a second copy of the corpus. The current loader rejects contexts longer than the stored width, so it would need to join rows **before** shuffling, respecting source and split.

| No EOD marker in the interior | 1,024 | 2,048 | 4,096 |
|---|---:|---:|---:|
| arXiv | 95.6% | 91.3% | 82.5% |
| YouTube | 82.2% | 69.5% | 50.5% |
| Wikipedia | 65.2% | 45.1% | 25.5% |
| FineWeb-Edu | 39.8% | 24.2% | 13.3% |
| FineWeb | 30.5% | 16.8% | 8.9% |
| Swallow Math | 17.4% | 8.8% | 5.3% |
| Q&A | 8.1% | 2.6% | 0.8% |
| PrimeIntellect Math | 4.0% | 0.2% | 0% |
| Current update mix | 53.7% | 41.1% | 29.7% |

At 4,096, **40.2%** of input positions have at least 1,024 earlier tokens in the same document and window. Only 8.6% have at least 3,072. Neither figure measures how often using those tokens is necessary.

**Estimate, not a benchmark.** With RoPE, no extra weights. Five full-history FP16 K/V caches at width 512 cost 10 → 40 MiB per sequence from 1K → 4K. Seven global attention computations (two re-read first-pass caches) cost about 7 × 2 × 512 × (length + 1) forward FLOPs per token. Compare ~149M from 22 blocks of projections, SwiGLU and the 32K output, plus ~1.3M from local attention. This predicts ~14% more arithmetic at equal total tokens, not a speed or peak-memory guarantee. The activations and training logits scale with positions per batch. A single 4K row already has 71% more positions than 3 × 800.

**Proposed, not adopted:** compare a late 4K phase with continued 1K training at equal GPU time. Use long coherent passages and tool histories, test corrections at distance and recheck short examples. More unrelated documents in the same window can be a distraction. [Position interpolation](https://arxiv.org/abs/2306.15595) is an option if the existing rotations generalize poorly. All ongoing architecture comparisons stay at 800.

### 21 December 19:02 UTC · What is a realistic chat target under 60M?

There isn't a smallest “useful” size independent of the job. These are **release-author claims**, not a common evaluation or runs of our harness.

- [Brandon-Tiny](https://huggingface.co/xaskasdf/brandon-tiny-10m-instruct) (10.7M, shared layers and distillation) reports 80% instruction following on only 25 custom prompts. [Supra-50M-Instruct](https://huggingface.co/SupraLabs/Supra-50M-Instruct) trained on 20B tokens before Alpaca. Its examples include both a plausible explanation of AI and an incorrect US capital. That's evidence of possible short exchanges, not reliable use of context.
- [KeyLM-75M](https://huggingface.co/MinimaLabs/KeyLM-75M-Instruct) used ~18B pretraining tokens, including ~25% conversations. Its greedy strict IFEval prompt score was 12.75 vs 18.85 for [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) in the same harness. Not the same metric as averaging prompt and instruction scores.
- [KLM 1.6-Chat](https://huggingface.co/MinimaLabs/KLM-1.6-Chat) at 99M is a useful aspirational comparison: 512 width, 24 layers, QK norm, attention residuals, 4.1K vocabulary, n-gram memory. Reports 63.2 on three-turn English Multi-IF; the authors flag forgetting earlier turns and mixing up numbers returned by tools. The [base](https://huggingface.co/MinimaLabs/KLM-1.6) saw 128B tokens in groups of seven then 180B next-token positions. Chat training included a 10B-token long-context phase, ~45B supervised tokens, specialist RL and distillation. Not a demonstration that changing the architecture or frequency base alone will get us there.
- Relevant failure: KLM reports an anti-repetition intervention cut looping on susceptible prompts from 13% to 0.5% but dropped BFCL AST from 35.9 to 9.8. Don't penalize copying a name, argument or result just to reduce repeated prose. [Google](https://gemma.ai/models/functiongemma/model-card/) reports 58% → 85% on Mobile Actions by tuning its specialist on that target task. Narrowing the domain is a serious alternative to increasing the parameter count.

**Initial proposal for later post-training (superseded at 22:47):** use a small, familiar toolbox on unfamiliar requests. For “Weather in York” followed by “Actually, New York”, select the weather tool with the corrected city and report the temperature the tool actually returned. Test same-format distractors and cases needing no call. Don't equate legal syntax, an isolated assistant response given the correct history, and a successful end-to-end interaction.

### 21 December 19:19 UTC · What did the convolution-heavy core give up?

`more-conv` (53,679,293 parameters) replaces both local layers and predates attention residuals. The extra run is a reference, not a return to that default. At 207.6 active minutes it reached 76k, validation 3.20748. By interpolation at that same time `read-conv` was at 70,785 and 3.21208, `read-base` at 68,713 and 3.21064. Only a tiny loss advantage given its faster steps. Schedules were at different points: 0.000035 vs 0.000045 and 0.000051.

At **equal positions**, adding attention residuals to the same six-convolution, two-global core improved validation by 0.00916 and 256-token passage loss by 0.00919 [0.00152, 0.01699]. LAMBADA hits rose 500 → 572 of 4,869, almost entirely repeats. No clear 640-token prefix benefit. Net-changed boxes 118 → 100/805 (unclear), static 101 → 109/259, both invented-name variants 43.55% → 39.75%. Without residuals the camping list repeated “Counters”, Anna chose a guitar and the towel explanation became about a cold spring. The standard two-local model beat this faster core by 0.01895 [0.01084, 0.02680] on passage loss and 40 net-changed boxes at equal positions. No 42k knowledge file for this older arm; no early→late inference on that test.

### 21 December 19:21 UTC · Can we *actually* use 4K on this RTX 2080?

**Small isolated experiment, not a trainer change.** `read-base` at 76k, no change to any checkpoint or scheduled window. Both 4 × 1,024 and 1 × 4,096 ran out of memory during the ordinary backward pass with ~5.4 GiB available. The last attempted allocation was 512 MiB, the size of one full float32 4,096 × 32,768 matrix.

Instead, keep one complete causal forward to the hidden states. Score 512 positions at a time, accumulating output-layer gradients including the tied table. Concatenate the hidden-state gradients and backpropagate through the full sequence once. At 2,048 positions the loss matched to 0.00000024 and the relative gradient norm error vs unchunked was 0.0965%. Same 4,096 shifted targets per timing, independent model copies, two warm-ups then median of five CUDA Graph training steps including mixed precision and fused AdamW. No optimizer skips.

| Batch | Step ms | Positions/s | Peak allocated MiB |
|---|---:|---:|---:|
| 4 × 1,024 | 256.94 | 15,941 | 4,397 |
| 2 × 2,048 | 263.71 | 15,532 | 4,400 |
| 1 × 4,096 | 277.09 | 14,782 | 4,405 |

**7.3% less throughput at 4K** than 1K. These runs all had an allocator retry, reserved ~5,290 MiB and left ~530 MiB free. That isn't a recommendation to run unattended: no concurrent validation, preview, I/O or checkpoint writes in this measurement.

**Did the 800-trained model benefit just from lifting the limit?** Sampled 16 uninterrupted passages each from arXiv, FineWeb, YouTube and Wikipedia (32K train streams, seed 73028). Excluded all rows accessed in this model's 76k training updates. Checked each join; no EOD in any selected window, no citation filtering. Not guaranteed unique documents. Identical last 128 targets per passage. “Swapped” replaces only the part beyond the last 800 inputs with a different example from the same source.

| Inputs | Real loss | Swapped loss | Real minus 800 [paired 95%] |
|---|---:|---:|---:|
| 800 | 3.05857 | — | — |
| 1,024 | 3.04789 | 3.06851 | −0.01068 [−0.02097, −0.00198] |
| 2,048 | 3.06949 | 3.10550 | +0.01092 [+0.00068, +0.02175] |
| 4,096 | 3.10825 | 3.16381 | +0.04968 [+0.03593, +0.06477] |

At 4K the model distinguishes the real history from a splice, but it is worse than if we simply **removed** the extra context. The 1K improvement is concentrated in arXiv. Intervals resample passages within source, not training seeds. Don't ship a 4K claim on extrapolation alone.

[Salhan et al., Table 6](https://aclanthology.org/2025.babylm-main.10.pdf) found OPT-125M entity tracking went from 26.15 to 40.23 at 1K → 4K with warmup, but 26.27 → 17.03 without. Batch tokens and LR also varied. [Liu](https://arxiv.org/abs/2611.04169) distinguishes long neutral filler from competing values; [Hu et al.](https://arxiv.org/abs/2611.40623) distinguish stable attention from actually selecting the evidence. Next long-context test should include wrong-but-plausible values, not just an isolated string in easy filler.

### 21 December 19:36 UTC · Two training ideas from the nearest public models

[Monad](https://huggingface.co/PleIAs/Monad) is a useful comparison: 56M, 64 layers, ~8K vocabulary. English instructions, questions about passages and other synthetic tasks from the start. The [paper](https://arxiv.org/abs/2609.37891) reports 180B tokens; the card rounds to 200B. **No multi-turn support.** On 500 seed entities the paper found 16.3% of extracted claims supported, 21.7% contradicted, the rest inconclusive. Using the authors' “uncertain” versus “confident” markers made no difference to this model's macro precision. The controlled web-versus-synthetic comparison was at **600M**, not 56M. The idea worth testing here is to vary questions, evidence and appropriate corrections or refusals around the same source, not to copy the total budget or the chain-of-thought format.

[KLM's warm-up](https://huggingface.co/MinimaLabs/KLM-1.6) differs from our hierarchy. It temporarily averages consecutive embeddings and predicts the *unordered* contents of the next group, then returns to ordinary next-token training. No new inference layer. [Peng et al., Table 1](https://arxiv.org/pdf/2605.06546) report a 270M model reaching 3.142 rather than 3.212 loss in 34 B200-hours, using six-token groups for 30% of steps. It consumed 105B raw tokens instead of 42B. [Shao et al.](https://arxiv.org/abs/2407.12665) independently tested this at 370M and up. Neither establishes an advantage at 54M. If GPU hours constrain us more than raw text, test it as an isolated training schedule, measuring ordinary language and correction handling **after** recovery. Don't change the two controlled clocks mid-comparison.

### 21 December 20:39 UTC · Width caught the hierarchy on the clock

The 640-wide, four-block × two-pass reference (`wide`, 53,897,005 parameters) is a serious speed comparison. At the hierarchy's 122.7-minute endpoint, it had already edged ahead on validation loss: **3.3122 vs 3.3214**. At 90 minutes it had still trailed 3.4233 vs 3.3969. The two-local standard model's loss at 122.7 minutes was 3.3905. By the time Wide finished (171.3 minutes), it led standard by 0.0489, across all eight sources. Standard was still improving faster over the previous 30 minutes (0.133 vs 0.090 nats/hour); Wide was much further into LR decay. Don't extrapolate either slope.

| 182.4M positions | Standard + attention residuals | Wide | Phrase loop + attention residuals |
|---|---:|---:|---:|
| Active minutes | 229.5 | 171.3 | 122.7 |
| Validation loss | 3.1900 | 3.2199 | 3.3214 |
| Passage loss | 2.7843 | 2.8123 | 2.9105 |
| Net-changed boxes /805 | 158 | 118 | 99 |
| Story endings /4,869 | 540 | 493 | 509 |

Wide trails standard on passages by 0.0280 [0.0202, 0.0353], very similar to +0.0316 at 42k. It gets less benefit from correct story order (−0.156 nats per ending [−0.195, −0.117]). Its deficit on boxes shrinks to 9/482 when simple recency would be wrong. It does better on some other details: 202 vs 161 correct when both possible locations appear but the answer is less recent. Still 0/300 complete location swaps. Camping became a list of “timers”, Anna didn't choose the violin in either sample. This is the earlier layout without attention residuals, **not** a clean width-only ablation. Check assistant transfer before drawing a conclusion from speed.

### 21 December 22:06 UTC · If we picked the right tool every time, would it work?

No. On the 228 development requests offering several tools, **all 228 have the exact argument strings somewhere in the question**, including whitespace. A whole-value search in every possible argument order found 41 short single arguments, 61 sets of short arguments in declaration order and 78 out of order. The remaining 48 have at least one argument longer than 16 characters. This doesn't make extraction trivial: e.g. selecting the right package ID may require comparing dates first.

| 76k base + 6k assistant | Normal exact call | Supply BM25's top name | Supply correct name | Correct name supplied, short single /41 | Short in order /61 | Short reordered /78 | Long /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 9 | 15 | 18 | 10 | 6 | 2 | 0 |
| Phrase loop | 7 | 12 | 13 | 5 | 3 | 5 | 0 |
| Phrase loop + copy | 7 | 13 | 17 | 14 | 0 | 3 | 0 |

These are derived from the saved first-call scores, not new model runs. Force the call marker and name only, leave the rest of the prompt untouched. All these tools have arguments. Require greedy agreement with every subsequent separator, value and execute marker. A wrong name can never pass. This lets us intersect the stored argument successes with correct BM25 choices (198/228) without running the assistant again. It doesn't estimate the effect of simplifying the prompt or constraining value generation.

**Next diagnostic:** some stock questions give quantity then usage, but the stock tool accepts either `current_stock, daily_usage` or `daily_usage, current_stock` depending on the declaration in that example. Test the 150 two-argument requests in 10 schemas with their original declarations and again with just the two parameter labels swapped. Keep both values, the question, catalog order and correct tool name fixed. Measure whether the preferred value flips at the first token that distinguishes the arguments, then compare the probability of both complete orders and check strict greedy output. Verified 600 aligned scoring paths in each tokenizer. This is a development diagnostic, not another selection split.

### 21 December 22:25 UTC · The copy head wins language loss but loses changed state

Final matched flat comparison: identical 182.4M target positions, 229.5 vs 231.3 active minutes. Adding the pointer costs 66,113 parameters. It leads on validation (3.1329 vs 3.1900), and on all eight sources in the passage test. Its average improvement there shrinks from 0.1350 nats at 12k to 0.0719 at 42k to **0.0540 [0.0435, 0.0648]** at 76k.

| What the model needs to do | Standard | Standard + copy |
|---|---:|---:|
| Predict a token absent from the preceding text, loss ↓ | 4.9595 | 5.0332 |
| Predict a token present earlier but not recently, loss ↓ | 2.0878 | 1.9235 |
| Predict a recent token, loss ↓ | 1.2779 | 1.1881 |
| Complete a story with a previously seen final word /4,043 | 538 | 801 |
| Complete one with a new final word /826 | 2 | 3 |
| Choose the correct location when both appear, answer is more recent /703 | 419 | 497 |
| Same, answer is less recent /468 | 161 | 161 |
| Get all four location choices under swaps /300 | 0 | 1 |
| Identify the correct contents of a changed box /805 | 158 | 98 |

In the story test, **263 of the 264 additional hits** are on previously seen words. Of these, 179 had even appeared after the same preceding word. The pointer beats our simple previous-phrase lookup (804 vs 704) but gains *less* from correct story order than standard (1.372 vs 1.576 nats per answer). On the separate 640-token passage test, the pointer improves average loss by 0.084 but costs 0.101 [0.058, 0.143] on targets absent from both contexts. The box deficit is 7.5 points [4.5, 10.6], mostly on examples where recency would help. Neither model reliably updates state.

The gate sends an average 33.1% of probability to copying. Fitting a slope and offset on alternate passages and scoring the other half improves loss by just 0.00009 [−0.00009, +0.00027]. Turning it off entirely costs 0.457 nats as the vocabulary and pointer have learned different jobs. Decode-only full / half / zero copying from generated positions: four-gram repeats 0.22 / 0.40 / 0.05% in prose and 9.58 / 2.57 / 0% in lists. The unchanged control reproduced 24/24 continuations. With self-copy off, the reptile list still gave numbers and “Fever”. Don't mistake non-repetition for coherence.

### 21 December 22:26 UTC · When is a small trial informative?

Nine 32K architectures have complete 12k, 42k and 76k records. Compare all 36 pairs, averaging the last five validation readings at each milestone. The older original checkpoint has only the endpoint on these probes. Exclude 64K because token losses aren't directly comparable.

| How often the winner switched | 12k → 76k | 42k → 76k |
|---|---:|---:|
| Validation loss | 9/36 | 1/36 |
| Passage loss | 10/36 | 1/36 |
| Correct vs shuffled prefix gain | 8/36 | 4/36 |
| Sampled four-gram repetition | 16/36 | 13/36 |
| Active minutes | 0/36 | 0/36 |

Among pairs separated by at least 0.01 nats at both ends, **none** reversed between 42k and 76k for validation (29 pairs) or passage loss (28). The 28.8M-position screen was useful to discard very weak designs, not to rank close ones. About 100M positions gave a substantially more reliable language comparison *for these survivors*. Few prompts and shared training runs mean these aren't independent trials. The numbers don't establish performance at billions of tokens. [Shen et al.](https://arxiv.org/abs/2607.16097) report predictive pretraining losses under fixed downstream conditions; [Lourie et al.](https://arxiv.org/abs/2507.00885) describe how often downstream extrapolation fails. Check the actual assistant behavior and new learning-rate schedules separately.

### 21 December 22:27 UTC · What a useful 45M tool model actually does

[Needle 2's model card](https://huggingface.co/Cactus-Compute/needle2) describes a 45M specialist. A retrieval head shortlists up to five tools. A grammar limits the permitted output. Tool definitions stay accessible outside the sliding attention window. Even then, [Cactus reports](https://cactuscompute.com/blog/needle-2) 98.3% name accuracy but 63.7% complete calls on Mobile Actions, and only 17.0% complete calls on DroidCall. Their training was 115B pretraining and 38B post-training tokens. These are vendor results for a system with an inference engine, not unconstrained generations or a general chat benchmark.

The [underlying architecture study](https://arxiv.org/html/2607.18363#Sx4.T3) is a different experiment, not a measurement of that release. Swapping feed-forward parameters for more attention depth was competitive on synthetic text at fixed size after 105B tokens. At equal compute the model with feed-forwards led by 0.263 nats. At equal size on FineWeb-Edu it led by 0.040. On passage-backed SciQ the synthetic-trained attention-only model led 74.2% vs 66.1%, but on the web-trained pair it was 70.5% vs 70.7%. Worth investigating for grounded reasoning, but no basis to strip out Waltzer's feed-forwards.

[Pletenev](https://aclanthology.org/2026.aap-1.6.pdf) compared instruction-tuned 270M backbones on the same tool examples: 38.8% vs 12.1% exact calls for encoder-decoder vs decoder-only, yet the encoder-decoder completed just 2% of the held-out multistep conversations. [Lee et al.](https://aclanthology.org/2026.acl-long.948/) improved tool use by renaming unfamiliar schema components. For Waltzer, try **one named parameter at a time**, with the name supplied by the runtime, typed legal values and a way to ask for clarification. Compare that against the same tool descriptions in our positional protocol on rewordings, changed destinations and no-tool questions. Don't count an externally supplied argument as the model getting it right.

### 21 December 22:33 UTC · Some loops only appear after the preview ends

Extended the same 12 prompts × two sampling seeds from 96 to 384 generated tokens, stopping at end-of-document. Verified matching prompt identities, sampling settings, checkpoint and continuation prefixes for all eleven 76k models and both extra 42k flat controls. “Late” counts new occurrences of repeated four-token spans from token 97 on, including matches to the first 96. The word metric uses all generated text in the ten non-list prompts, ignoring punctuation and case.

| 76k base | Late repeats, prose | Late repeats, lists | Repeated four words in prose | Reached 384 /24 |
|---|---:|---:|---:|---:|
| Original | 1.71% | 5.96% | 0.23% | 16 |
| Standard | 2.01% | 24.13% | 0.48% | 18 |
| Standard + copy | 5.75% | 58.88% | 0.66% | 17 |
| One local | 3.51% | 4.86% | 0.42% | 15 |
| No local | 1.88% | 30.83% | 0.33% | 17 |
| Earlier conv-heavy | 1.80% | 17.66% | 0.34% | 14 |
| Wide | 4.52% | 7.72% | 0.60% | 18 |
| Earlier contrastive hierarchy | 1.93% | 15.27% | 0.30% | 17 |
| Phrase loop | 4.51% | 6.37% | 0.51% | 19 |
| Phrase loop + copy | **13.30%** | **51.13%** | **6.15%** | 22 |
| Factorized 64K (different tokenizer) | 1.30% | 45.66% | 0.24% | 14 |

Standard's prose improved from 5.92% late repeats at 42k; its two list prompts did not. A list had “Snacks” nine times and the flat pointer repeated `- 1` 33 times. Wide generated dates in 1999 instead of continuing a story. For the phrase pointer, a 0.65% early prose repeat rate hid “Canadian Commission for Conservation” and “National Theatre for Music” cycling in separate generations. Three of 20 prose and four of four list continuations had at least 25% late repeats. This is enough to **demote the current hierarchical pointer**, despite its recall and training speed. Two list prompts can't establish fine rankings elsewhere.

Operations: the 10-minute watchdog fired in the last 42k generation check because a string of successful offline evaluations didn't send training updates. Resumed only that unfinished check and added a heartbeat at each actual stage transition. Verified 24 matching prefixes, advancing watchdog timestamp and assistant training resuming at 1,500. No training step lost.

### 21 December 22:47 UTC · Generalist base, not a tool specialist

Will clarified that the base should stay general-purpose. Tool use is a **transfer test**. Train the base on the eight-source mix, not on weather or a predefined set of tools. Adapt a separate copy, then ask it to use unfamiliar actions given definitions at runtime. No base change, no new training examples, no change to the schedule. General chat fluency after a small assistant pilot isn't a selection requirement.

**Control for familiarity, not a target.** I ran `scripts/waltzer_assistant/toolbox.py` on the existing 76k standard model's 6k assistant copy. Its 36,000 training draws include 24,312 distinct rows. The first calls in the bundled tasks span 1,198 schemas and 6,806 distinct positive names. All 228 multi-tool development requests belong to 12 held-out schemas; none of the required names were offered in the drawn bundled catalogs. By contrast, each of the four weather actions had 947–993 training draws.

- With all four familiar actions, 24 new stations × four measurements × two catalog orders, an unseen literal request got **192/192 names but 80/192 complete calls**. The same requests rephrased without the measurement name: 53 names, 19 calls. Correct a station mid-request: 14 correct calls. Correct the measurement: 3. A direct request not to look it up still triggered a call in 48/48 cases. Supplying paired observations for 24 requests got both numeric values right at all 24 stations, both grounded answers at 21, and the original call too at only 10.
- The same assistant got 100/256 exact on unused rows with a familiar declaration and a new value, but only **6/228 on unseen schemas**. Not a controlled estimate of familiarity: 251/256 familiar cases have one argument vs just 61/228 unseen cases. Even among those 61 the correct name supplied only yields 11 exact argument sequences.
- Independently replayed the saved sampler one batch at a time. Verified distinct questions, fresh argument tuples, at least one unseen value and four or more distinct prior rows with the exact declaration. Both vocabularies selected the same indices and fit all 1,408 examples (maximum 255/250 tokens). A mismatched cursor was rejected. The existing question rewording check used the shared assistant loader and reproduced the original prompts.

Stopped the extra familiar-tool sweep after this one diagnostic. A correct call on a rehearsed task would greatly overstate general tool use. Keep the unseen declarations, parametric order swaps, counterfactual results and irrelevant-tool controls for comparisons. The copy-head adaptation saved at update 346 and resumed from that cursor without resetting.

### 21 December 22:52 UTC · Can the base pick the relevant passage?

[AllenAI’s SciQ](https://huggingface.co/datasets/allenai/sciq) provides science questions with supporting evidence. Use the [harness prompt](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/sciq/sciq.yaml), not an assistant prompt. No updates, examples in the prompt or external judge. Score the whole answer by summed log probability. Of 1,000 validation questions, 113 have no passage and three have duplicate choices. Of the remaining 884, **746 have exactly one choice mentioned in the passage and it's correct**. A model could score well without even reading the question.

Before scoring: remove the question, then separately remove the passage. Also pair different passages so both candidate answers occur, neither is in either question and both answers have the same token count. Ask two questions with opposite answers, then reverse passage order. Require all four decisions, with ties failing. Compare against both questions without evidence. Pair within the split using seed 6108 without replacement. This tests question sensitivity, not broad scientific reasoning: topic words and syntax may be enough. No pretraining overlap guarantee. Compare the original and leading 32K models, keeping the test split closed until selection.

### 21 December 22:57 UTC · Is the faster model seeing new data?

Replayed the source schedule and seed-42 epoch permutations up to the longest proposed clock, including the training-only numeric citation filter. FP16 retries do not advance the cursor. These are data counts for a schedule, **not** claims the longer runs have finished.

| Updates | Training windows | Repeated full windows after first occurrence | Non-padding targets |
|---:|---:|---:|---:|
| 52,000 | 156,000 | 17 | 124,520,247 |
| 76,000 | 228,000 | 31 | 181,991,540 |
| 97,500 | 292,500 | 40 | 233,476,494 |
| 104,000 | 312,000 | 44 | 249,043,400 |
| 195,000 | 585,000 | 102 | 466,959,281 |

No repeated indices within any source. At most 1.694% of any pack consumed, on YouTube. Content duplicates count identical 801-ID windows after citation removal and padding, by 128-bit BLAKE2b digest. Most were within YouTube (52) and Swallow Math (37). This does not check near duplicates. For the longer clock, the extra 217.9M targets are almost entirely from new windows.

**Development overlap:** looked for contiguous 16-ID sequences sampled every eight tokens plus the final 16 from 4,869 LAMBADA stories, 832 qualifying science passages and 420 qualifying questions. Looked at every offset inside all 585,000 training windows, comparing full sequences after a four-token filter. No story matches. No SciQ matches through 104k, but at 195k three science passages and one of their questions match FineWeb or FineWeb-Edu. Before scoring, mark zero-based rows 412, 471 and 880 for a sensitivity check on **both** arms: omit them and all three affected pairs (881 questions, 364 pairs retained). A match can be stock wording, and this check misses short, paraphrased or differently tokenized material. All 4,854 development variants have stable answer boundaries, fit within 741 input tokens and preserve the two questions and opposing targets through both orders. No confirmation texts inspected.

### 21 December 23:04 UTC · The blue whale or a virtual image?

At 76k, standard and hierarchical Waltzer both scored “the blue whale” higher for the largest animal and “a virtual image” higher for diverging light rays, given one passage per question. Without passages, they also distinguished those two possible answers. With both passages present, **both models preferred the answer from the last passage for both questions**. Reversing the passages flipped their answers (SciQ validation rows 402 and 342).

| Frozen base | Four choices: question only /884 | Passage only /884 | Passage + question /884 | Two choices: both questions right without text /367 | Both right with text in both orders /367 |
|---|---:|---:|---:|---:|---:|
| Original | 316 | 644 | 628 | 191 | 57 |
| Standard + attention residuals | 336 | 638 | 615 | 183 | 63 |
| Phrase loop + attention residuals | 334 | 632 | 604 | 173 | 59 |
| Standard + copy | 294 | 730 | **744** | 151 | **7** |

- The pointer improves the usual four-choice score by 14.59 percentage points [11.54, 17.76] but **loses 15.26 points [11.17, 19.35]** on the two-passage check versus standard. Removing the three pairs flagged for possible training overlap: 7 vs 61 of 364. Restricting to exactly one mention of each answer: 3 vs 24 of 134. No clear separation between the other three bases. Intervals resample questions or whole pairs, 4,000 draws.
- Requiring four correct decisions is harder than requiring two. At the **individual question** level, averaging both orders, adding the two passages still cost standard 10.69 points [8.17, 13.22] vs no evidence with the same two alternatives. Hierarchy lost 10.49 and copy lost 16.14. These comparisons do not isolate input length or show that the models can't use a shorter, relevant excerpt.
- There is still a question signal. For each order, sum the two correct-answer log margins. A fixed preference for one answer cancels. Standard favoured the correct joint assignment in both orders on **326/367** pairs, hierarchy 322, copy 310. This calculation has both questions and knows the answers must differ. It is not an available score for a user asking just one question. Moving an answer later increased its preference on 359/367 pairs for standard, including 148/153 with equal mention counts. An increase does not mean the final decision flipped.
- Isolated 6k assistant copies: the pointer improved exact calls 6 → 10/228 and argument sequences with the correct name supplied 23 → 30. No convincing routing improvement: 59 → 57 names, only 0 → 1/105 paired catalogs correct both ways. Preserve the pointer results as evidence about copying, **not** as a generalist finalist.

All four runs scored 4,854 cases each on the RTX 2080. Matched original row IDs and order pairs and checked finite scores. Repeat on the fresh clocks. Keep the shorter-list evidence and the two-passage test separate.

### 21 December 23:20 UTC · Would reversing the context fix it?

Reused both orders' saved scores. For one question, average each answer's log probability across the two orders. This needs twice the inference work but **not** the second question or any knowledge of which choice is correct. Versus a random choice of order, standard gains 2.25 points [0.75, 3.68] on individual answers but is still **8.45 points behind no text** [5.59, 11.31]. The hierarchy gains 0.95 [−0.41, 2.32], copy 1.70 [0.20, 3.27]. Don't adopt a two-pass prompt trick. The preference for the latest mention is real, but isn't the only problem.

- [Bajaj et al.](https://aclanthology.org/2026.eacl-long.355/) measured position effects using permuted contexts, not only natural passages. [Singh et al.](https://arxiv.org/html/2604.00715v2#S4.SS2) trained 30M–3B models and found the biggest gains in correct-answer likelihood and in **beating competing answers** at different scales. Keep both metrics. [QueryLM](https://arxiv.org/html/2611.26809v2#S6.SS3) at 360M found that training with idealized evidence improved prediction given that evidence but hurt generalization to other search results. Don't turn the base into a fixed-domain retriever.
- [Zhao et al.](https://aclanthology.org/2024.acl-long.427/) found that separating unrelated documents or grouping related ones helped in their setting. Waltzer already packs by source. A useful later data comparison is a small share of ordinary text containing competing passages, with balanced order and questions tied to either one, versus the same documents and questions individually. Match tokens and check unsupported questions too. This is a proposal, not a change to these runs.

**Locality control:** at 1,500 assistant steps `read-local` got 88 names and nine exact calls, versus 64 and two for two local layers. By 6k both have six exact calls and zero complete catalog swaps. One local has a better score on templated direct replies without a false call (36 vs 2/48) but worse exact argument sequences (15 vs 23/228) and returned numbers (37 vs 48/48). Test whether the original **base** models with one and zero dedicated local layers resist competing passages better than two. No change to how much assistant data they receive.

### 22 December 00:10 UTC · Test whether the question can override an answer preference

Before looking at results, try one fixed scoring rule on the 76k standard, phrase and standard-copy bases. For each of the two candidate answers, take its log probability given the passages and question, **minus** its log probability with the same passages and `Question: N/A`. Compare the resulting scores. No fitted coefficient. Also score the same pair with no passages; that guards against mistaking topic associations for reading. Keep the unadjusted scores as the actual model result.

This asks “which answer did the question help more?” It doesn't need the other question, but it needs the candidate strings and a second scoring pass. Not a general sampler. Adapted from [Zhao et al., contextual calibration](https://proceedings.mlr.press/v139/zhao21c.html) and [Holtzman et al., domain-conditional PMI](https://aclanthology.org/2021.emnlp-main.564/). Distinct from [using how well the passage predicts the question](https://aclanthology.org/2025.naacl-long.78/) to choose which passage to show.

### 22 December 00:28 UTC · Two planned clocks and a third contender

Keep both 315-minute generalist clocks exactly as registered. `read-base` is the strongest non-pointer standard model for broad language at equal exposure. With two, one and zero local layers, strict science pairs were 63, 48 and 58/367, and net-changed boxes 158, 109 and 100/805. Removing local attention didn't fix recency: moving an answer later raised its preference on 359, 358 and 358 pairs respectively. `hierarchy-phrase-read` is the contrast: far fewer full-resolution operations and more training examples per hour. It's not yet proven to solve harder problems.

**Why add one more?** The earlier 640-wide four-block model matched or beat the hierarchy on language loss after two hours. Its adapted copy achieved 17/228 full unfamiliar calls vs 6 standard and 7 hierarchy, but only 2/105 complete catalog swaps. The architecture is interesting for general learning speed, not a switch to prioritizing tool use. Giving it depth attention after every block hurt at 12k. Try `read-wide-pairs`: the same Wide trunk, two passes, depth attention **after each convolution + global attention pair**, matching the grouping rule of the stronger standard model. No extra heads, layers or vocabulary. Keep the original controls.

Run the same 12k, 42k and 76k exposure checks, then calibrate an independent 315-minute schedule from its measured speed. Compare three on development evidence, then freeze **two**, not three, for confirmation. This extra contender was motivated by the first screen. Don't treat its choice as pre-registered at the start of the project.

Verified the common parameter shapes, two passes, JSON round trip and exact trainable counts: Wide 53,897,005, per-block reads 53,899,565, per-pair reads 53,898,285. Only the read queries change.

### 22 December 00:29 UTC · What changes if we subtract the no-question prediction?

Two unrelated passages, two known answer strings, one question at a time. Subtracting the `N/A` prediction makes a big difference without changing any weights. Each strict success requires answering **both** questions in **both** passage orders. The last three columns count individual decisions, not strict groups.

| Frozen 76k base | Strict raw /367 | Strict adjusted /367 | Raw with text | Adjusted with text | Adjusted without text |
|---|---:|---:|---:|---:|---:|
| Standard | 63 | 188 | 64.1% | 80.0% | 84.3% |
| Phrase loop | 59 | 162 | 62.9% | 75.9% | 81.3% |
| Standard + copy | 7 | 112 | 54.4% | 71.5% | 81.2% |

Standard's strict gain is 34.06 percentage points [28.88, 39.51]. Its adjusted score still **falls** by 4.36 points [1.63, 7.08] per answer when given the passages. The hierarchy loses 5.45 points and the pointer 9.74. Resampled whole pairs, not individual decisions. Verified the same pair IDs and subtraction in both directions. With the neutral question, standard preferred the answer more when it appeared later on 357/367 pairs.

This is evidence of question sensitivity masked by strong answer preferences, **not** evidence that the model used the passages to reason. The answers often come from very different topics. This diagnostic knows the candidate strings, so it cannot fix open-ended generation. Keep it secondary and repeat the fixed rule on the selected models. Raw scores remain primary.

### 22 December 00:30 UTC · Swapping the order of two arguments

Eleven frozen bases at 76k, each adapted **separately** for 6k updates. “Args” supplies the correct name, then requires the whole argument sequence including separators and stop. “Route” changes the request within one catalog and requires the correct offered name on **both requests in both catalog orders**. “Chat” requires a correct reply with no false tool call.

| Assistant copy | Name /228 | Args /228 | Exact call /228 | Route /105 | Chat /48 | First difference /150 | Prefer both sequences /150 | Generate both /150 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 68 | 18 | 9 | 0 | 19 | 1 | 4 | 1 |
| Standard | 59 | 23 | 6 | 0 | 2 | 2 | 8 | 1 |
| One local | 68 | 15 | 6 | 0 | 36 | 1 | 1 | 0 |
| No local | 74 | 17 | 8 | 0 | 36 | 0 | 7 | 0 |
| Standard + copy | 57 | 30 | 10 | 1 | 33 | 5 | 6 | 1 |
| Wide | 79 | 34 | 17 | 2 | 14 | 2 | 8 | 1 |
| Earlier conv-heavy | 70 | 12 | 5 | 0 | 27 | 1 | 6 | 1 |
| Earlier contrastive hierarchy | 76 | 17 | 5 | 0 | 19 | 0 | 13 | 0 |
| Phrase loop | 72 | 13 | 7 | 4 | 20 | 0 | 11 | 0 |
| Phrase loop + copy | 49 | 17 | 7 | 1 | 25 | 1 | 13 | 0 |
| Factorized 64K | 60 | 14 | 5 | 0 | 10 | 0 | 6 | 0 |

**Last three columns:** fix the correct name, swap only the two parameter labels, and require the values to follow the declaration **both ways**. Compare the two possible next tokens where the values first differ, then the likelihoods of the two full sequences, then greedy decoding against the whole vocabulary. We checked 150 requests in ten schemas × four paths per model. All 1,650 original decisions matched the saved evaluations. No model completed more than one swap pair. Wide got 17 original and 20 swapped examples exactly right, but only **one** of those was the same request. It usually preferred one value first regardless of the declaration.

This matters even if tool retrieval becomes perfect. Teach how names bind to values, not just the example's sequence. Try named fields or asking for one field at a time **during post-training**. A narrow 6k adaptation is not a ceiling on what the base could learn. The ranking is not decisive: on ordinary calls Wide leads, while on corrected destinations without false calls it gets 1/12 vs 8 for the phrase loop and 12 for no local. Only the adapted copies saw these tasks.

The new clocks started at 00:29 UTC. The first two runs use 104k standard and 195k phrase-loop updates. Compare at half time and full time, and recover the matched 76k checkpoints. No confirmation data opened.

### 22 December 00:35 UTC · Independent check of general English after selection

[BabyLM's 2026 reference results](https://github.com/babylm-org/babylm-eval#baselines) illustrate why we need more than fact questions: their Strict-Small GPT-2 scores 65.23% on BLiMP while COMPS is at 51.81%. This is motivation, **not** a comparison with our different data, tokenizer and protocol.

Freeze both candidates before evaluating [Warstadt et al.'s original BLiMP](https://aclanthology.org/2020.tacl-1.25/). Use the original 76k model as a reference, not a matched-time control. [Run the scorer](src/waltzer/docs/evaluation.md#confirm-grammatical-preferences-after-selection). Give the model one end-of-document token, then compare the summed log probabilities of two complete sentences, including the first word. No length normalization. A tie fails. Report all 67 paradigms together, equal-token-count pairs, and agreement with and without an intervening noun. Example: “The sisters of Cheryl bake” vs “The sisters of Cheryl bakes”. This tests sensitivity to structure, not whether a generated paragraph stays on topic.

The [pinned archive](https://github.com/alexwarstadt/blimp/tree/3e56b06fcabca9b30822fc66435fca6b1aa40bb1) labels verb selection restrictions separately from argument structure, hence 13 raw categories rather than the paper's 12. Verified the mapping back to all 67,000 original pair IDs and both token sequences. 55,795 pairs have equal token counts. Lengths 3–35, 1,428,611 predictions in 1,138 batches per checkpoint. No grammar results used to choose the architectures.

### 22 December 01:10 UTC · Did the parallel model ignore its branches entirely?

The earlier [first-pass experiment](#19-december-1009-utc--is-the-first-pass-actually-doing-useful-work) didn't establish whether the branch output matters **on the last pass**. A small re-entry gate can mean the model ignores the first answer but still uses the second. It could also ignore both because the original 640-channel state goes straight around the branches. Test these possibilities on six saved 12k models. Paused the hierarchy at step 24,938 with optimizer and clock intact. No new branch training.

- Zero the expanded branch update before adding it to the 640-wide skip, separately on each pass or on both. Preserve the keys and values produced inside pass one, and keep the full-width block in the integrated variants.
- On pass two alone, keep the split, output projection, normalization and residual exchanges, but replace the updates from the first half, last half or **all** branch layers by identity. This separates using a projection from using the expensive internal computation.
- In the learned exchanges on both passes, remove only the matrix blocks that connect different branches. This leaves same-branch updates and the shared RMS scale intact. Compare with zeroing every exchange. On the two ordinary midpoint models, omit one branch at a time immediately before the final expansion, keeping the original normalization.
- Use the same 512 real suffixes, require the original and restored scores to reproduce, and check the previous full-exchange intervention. Save one loss per passage and condition in `branches-by-pass-12000.npz`. These are frozen-model interventions, not estimates of performance after retraining a smaller model.

### 22 December 01:16 UTC · One branch learned a nearly constant output

Loss increase in nats/target. P1 and P2 are the branch output removed on each pass. First and last half refer to the **second** pass. Cross drops off-diagonal exchange blocks on both passes. These effects are not additive.

| Checkpoint | P1 | P2 | Both | First half | Last half | Cross |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 64 | −0.00001 | 0.20262 | 0.20266 | 0.15966 | 0.01727 | −0.00002 |
| No exchange | 0.00002 | 0.19379 | 0.19383 | 0.06394 | 0.01645 | — |
| Three exchanges | −0.00002 | 0.19639 | 0.19655 | 0.25983 | 0.01080 | 0.00041 |
| 4 × 128 | −0.00001 | 0.40407 | 0.40412 | 0.15024 | 0.03099 | 0.00132 |
| Integrated 8 × 64 | 0.01395 | 0.26878 | 0.46379 | 0.16661 | 0.02125 | −0.00030 |
| Integrated 4 × 128 | 0.00589 | 0.15924 | 0.23104 | 0.12260 | 0.02016 | −0.00012 |

The ordinary 8 × 64 doesn't ignore **both** passes. The model needs its final output. But removing just branch 2 cost 0.15670 [0.14722, 0.16659], versus 0.00792 for the next most damaging. 4 × 128 had the same pattern on branch 1 (0.31023 vs 0.01822). Is that branch actually doing the reading?

On pass two, project each branch through its slice of the expansion matrix and sum. Relative RMS reconstruction error <0.00045 vs the native forward in every batch. For the above two branches, the *squared norm of the mean projected vector* divided by *mean squared projected norm* was **99.8% and 95.6%**. Even before expansion, the share of squared signal for branch 2 in 8 × 64 went from 12.5% at entry to 86.2% after layer 8 and 96.2% at layer 16. The normalizer at the exit acts on all 512 channels together.

Replace the direction of each selected branch at each position with another passage's, rotating four passages within a source and retaining the original magnitude. Intervene immediately before expansion. Intervals: 4,000 paired resamples within sources, conditional on these models, donors and branch choice.

| Model | Erase largest | Swap direction of largest | Erase all others | Swap directions of others |
|---|---:|---:|---:|---:|
| 8 × 64 | +0.15670 | +0.00005 [−0.00007, +0.00017] | +0.03512 | +0.04899 [0.04441, 0.05333] |
| 4 × 128 | +0.31023 | +0.00580 [0.00422, 0.00733] | +0.04385 | +0.05788 [0.05257, 0.06316] |

**Erasing an expected constant can hurt much more than removing information about the text.** The other branches carry useful passage-specific directions. This experiment leaves magnitude and position information intact. It doesn't demonstrate that suppressing a large branch during training would help. The constant-like component resembles [Sun et al.](https://arxiv.org/html/2402.17762), but their result concerns individual activations in large models, not an entire branch here. A direct training test would normalize each branch separately before expansion.

The second replay paused at 25,000 and resumed with validation 3.69937 followed by update 25,001. All six restored predictions matched exactly. The dominant-branch erasures reproduced in the separate measurement (`branch-energy-12000.npz`). The large loss when bypassing **all** narrow layers but still expanding the raw split (+1.15008 and +1.21055) is another warning: that creates an unfamiliar input to a projection, not a fair shallow network.

### 22 December 06:13 UTC · Halfway by time: the hierarchy retrieves more words

Fresh schedules, seed 42. The two architectures are almost exactly at the same learning rate at each clock. Interpolate between 500-step validations only within the observed training times. Lower is better.

| Active minutes | Standard `read-base` | `hierarchy-phrase-read` | Hierarchy lead in nats/target |
|---:|---:|---:|---:|
| 30 | 4.0348 | 3.8176 | 0.2172 |
| 60 | 3.6726 | 3.5738 | 0.0989 |
| 90 | 3.5192 | 3.4559 | 0.0633 |
| 120 | 3.4205 | 3.3714 | 0.0491 |
| 150 | 3.3379 | 3.3096 | 0.0282 |
| 157.2 | 3.3217 | 3.2974 | 0.0243 |

The hierarchy still leads on all eight validation sources, but the standard model was learning faster over the last 30 minutes (loss falling 0.152 vs 0.118 per hour). Don't extrapolate that line. Schedule matters: at the same 76k steps, the hierarchy on the longer schedule still had LR 0.000216 instead of 0.0000353. It scored 3.36487 instead of 3.32136, worse on all eight real suffix sets (+0.04165 [0.03271, 0.05030]). Net-changed boxes 103 vs 99/805, no clear improvement. At 97.5k it has now passed the old endpoint on validation.

| Development task | Standard 52k · 157.2 min | Hierarchy 97.5k · 158.2 min |
|---|---:|---:|
| Validation loss | 3.32170 | 3.29604 |
| Real suffix, 128 / 256 / 640 tokens | 2.976 / 2.910 / 2.740 | 2.962 / 2.889 / 2.729 |
| Gain from true distant context beyond 384 positions | 0.0409 | 0.0372 |
| Story endings / 4,869 | 529 | 677 |
| Ending with earlier bigram / earlier word only / neither | 464 / 63 / 2 | 572 / 99 / 6 |
| Property choice / paired invented-name variants | 48.5% / 41.6% | 54.7% / 42.9% |
| Changed boxes / 805 · misleading recency subset / 482 | 115 · 60 | 99 · 46 |
| Both locations right / 1,350 | 57 | 128 |
| Strict swaps / 300 · unrestricted generation | 0 · 0 | 5 · 0 |
| Competing science passages in both orders / 367 | 53 | 71 |
| Same without the three possible overlaps / 364 | 52 | 70 |

The 256-token advantage is measurable (−0.02046 [−0.03161, −0.00922]); the 640-token difference is less clear (−0.01077 [−0.02832, +0.00645]). The better story score (+3.04 percentage points [2.21, 3.85]) is almost entirely a gain on endings **mentioned earlier**. A phrase lookup still gets 704. Average loss on the 826 absent endings barely differs (−0.003 nats/word [−0.101, +0.095]). The hierarchy's camping list turned into “Two weights” and “Three weight cards”. Repeated four-grams in lists were 11.0% vs 3.3% in standard, but in prose 0.54% vs 0.97%.

**Noticing the relationship vs following it.** When we change the moves and the queried object, the hierarchy shifts its average log preference the right way in 285/300 instead of 223/300 stories (+20.7 points [15.3, 26.0]). Mean signed effect +0.118 vs +0.015 nats. Even in ordinary stories, 99/100 shifts are positive, but **none** get all four choices right. All five successes are in the improbable subset. The hierarchy still gets just 34% when the correct location is less recent. Its better strict science result also needs context: removing the passages altogether and asking both questions gives it **178/367** rather than 71. Standard gets 161 rather than 53. Adding text with a competing answer often makes them worse.

### 22 December 06:22 UTC · Assistant copies at the midpoint

Verified identities, matched sample cursors and 240 weather phrasings per model, including the 48 originals. The 6,000 updates took 873 s on standard and 535 s on the hierarchy. Neither changed its base checkpoint.

| Development result, after 6k updates | Standard 52k | Hierarchy 97.5k |
|---|---:|---:|
| Unseen multi-tool name / arguments given name / exact call, of 228 | 60 / 22 / 7 | 65 / 14 / 4 |
| Both requests right in both catalog orders, of 105 | 1 | 1 |
| Grounded after supplied result / also made the call, of 48 | 28 / 8 | 23 / 4 |
| Exact chat without false call / unnecessary calls, of 48 | 29 / 0 | 29 / 9 |
| Original destination / corrected destination without false call, of 12 each | 12 / 5 | 12 / 4 |
| Unnecessary calls on ordinary QA with distractors, of 32 | 1 | 1 |
| General suffix loss increase after adaptation | 0.1084 | 0.0944 |

At 1,500 updates the hierarchy made 28/48 exact weather calls on the duplicated prompts. That **fell to 6**, while false calls on ordinary QA fell from 11 to 1. Its 35 apparent chat successes at 6k include six that also attempted a call. Neither model got the weather call right under all five phrasings for any of the 24 requests. No decisive multi-tool advantage: paired exact difference −1.3 points [−4.8, +1.3] by schema. Continue both bases. Better retrieval early is interesting, not proof of better eventual transfer.

### 22 December 09:20 UTC · Standard at 249M scored targets

`read-base-decay104000`, 53,678,525 parameters, 314.13 active minutes. Optimizer, step count, schedule and weights verified at 104k. Validation **3.12654**, improving by about 0.030 nats/hour over the last half-hour as LR reached 0.00003. Skipped overflows 42. The hierarchy has resumed at 97,501 for its second half.

**A result that didn't hold up:** the earlier 158/805 net-changed boxes was a reason to like standard. With identical data and seed but a different training schedule at 76k it got **118**, a 5.0-point drop [1.9, 8.2], even though 256-token suffix loss differed by just +0.0012 [−0.0063, +0.0090]. The new schedule matched the earlier endpoint's validation for three consecutive checks starting at 77.5k, just 4.8 extra minutes. The analogous crossover for the hierarchy took 23.4 extra minutes. Don't use a single tracking peak to pick an architecture.

| Development measure on this run | 52k | 104k |
|---|---:|---:|
| Real suffix, 128 / 256 / 640 tokens | 2.976 / 2.910 / 2.740 | 2.789 / 2.724 / 2.565 |
| True vs swapped context beyond 384 positions | 0.0409 | 0.0413 |
| Exact story ending / 4,869 · not mentioned / 826 | 529 · 2 | 581 · 4 |
| Absent story ending loss, nats/word | 8.417 | 7.979 |
| Science full / passage without question, of 884 | 592 / 624 | 655 / 660 |
| Both questions in both orders / 367 · both without passages | 53 · 161 | 61 · 194 |
| Net-changed boxes / 805 · misleading recency / 482 | 115 · 60 | 109 · 51 |
| Both locations / 1,350 · four-way swaps / 300 | 57 · 0 | 39 · 0 |

All eight sources improved. Real 256-token suffix loss fell 0.1857 [0.1768, 0.1948]. On the 640-token passages even targets absent from the context improved (−0.313 [−0.349, −0.276]). Little extra value from the distant context itself. On stories with an unmentioned ending, shuffling the sentences now costs 0.527 vs 0.421 nats/word, a measurable gain, but the model still rarely gets that word right. No robust comparisons or changes of plans. Only 5/32 fact pairs, four gained and four lost.

**Generation:** 24 longer samples matched their short prefixes. After token 96, 2.62% repeated token four-grams in prose, 25.68% on lists. Just 0.20% and 0.22% repeated *words* in four-word sequences across the whole continuations. The reptile prompt turned into a series of numbers in parentheses, a pattern that can repeat without repeating a single line. One lighthouse answer started correctly with navigation and drifted into unrelated building history. Neither seed gave Anna her violin. Lower loss hasn't solved the original complaint.

**Separate assistant copies:** 6k updates on the full base took 872 s. Compared to the same adaptation of the midpoint, tool bits/byte fell 0.498 → 0.461 and QA 1.460 → 1.407. Arguments with the correct name supplied rose 22 → 35/228 (+5.7 points [0.9, 13.0]). Unrestricted exact calls rose 7 → 12, not a clear increase. Zero of 105 paired requests succeeded in both catalog orders. A BM25 choice of name followed by the same model's arguments would get 30/228, still only 35 with the correct name provided. The failure isn't just tool selection.

At 1,500 vs 6,000 updates on that full base, exact weather calls fell 24 → 2/48 while false calls on ordinary QA fell 9 → 1/32. The longer adaptation got 30/48 chat answers right without an unnecessary call, including 6/12 corrections. It added 0.154 nats/token to ordinary suffix loss. Adaptation duration needs its own selection criterion, separate from base language loss.

### 22 December 12:04 UTC · The lead changes hands around four hours

We asked whether a cheaper loop learns faster at first but stops making as much progress later. On the RTX 2080 the hierarchy processes about 1.86× as many training positions per hour, even allowing for validation and saves. **Standard caught up despite seeing much less text.** No evidence of a hard ceiling for either.

| Common active minutes | Standard validation | Hierarchy validation |
|---|---:|---:|
| 180 | 3.2742 | 3.2587 |
| 210 | 3.2220 | 3.2163 |
| 240 | 3.1817 | 3.1824 |
| 270 | 3.1522 | 3.1588 |
| 300 | 3.1335 | 3.1419 |
| 314.13 | 3.1265 | 3.1372 |

Linearly interpolate validation at each whole minute. Standard's first ten consecutive minutes with lower loss started at 238. Its final ten-minute average is better by 0.0101 nats/target, with the same sign on all eight validation sources. The last half-hour slopes were −0.030 and −0.025 nats/hour. These are points on one trajectory per model, not independent trials. The comparison depends on this GPU and these kernels.

**Saved endpoints.** The 54,200,282-parameter hierarchy reached 195k in 315.78 active minutes, 80 overflows, validation 3.13728. Verified the snapshot, schedule and optimizer. Compare the two most recent *actual* checkpoints, not interpolated model weights:

| Development measure | Standard 104k | Hierarchy 195k |
|---|---:|---:|
| Real suffix loss, 128 / 256 / 640 | 2.789 / 2.724 / 2.565 | 2.804 / 2.740 / 2.583 |
| True vs shuffled far prefix, beyond 384 | 0.0413 | 0.0369 |
| Exact story endings / 4,869 · absent / 826 | 581 · 4 | 668 · 5 |
| Ending loss when absent, nats/word | 7.979 | 8.085 |
| Properties / both invented-name variants | 49.8% / 42.7% | 53.6% / 44.3% |
| Both objects correct / 1,350 · unrestricted | 39 · 6 | 113 · 42 |
| Original and swapped moves / 300 · unrestricted | 0 · 0 | 4 · 0 |
| Changed boxes / 805 · misleading recency / 482 | 109 · 51 | 115 · 61 |
| Science with evidence / without question, of 884 | 655 / 660 | 614 / 617 |
| Both questions in both orders / 367 · no passages | 61 · 194 | 68 · 202 |

Standard wins 256-token suffix prediction by 0.0157 [0.0068, 0.0247], reversing the midpoint result. The 128 and 640 comparisons agree. At 640 the difference on targets absent from preceding text is inconclusive. Both improved on *every* source after halfway. The hierarchy gains 1.79 percentage points [1.03, 2.53] on story completion, **86 of its 87 net extra hits on mentioned words**. It puts less likelihood on the unmentioned answers (+0.106 nats/word [0.016, 0.190]). Its story accuracy hasn't clearly moved since halfway, despite loss improving by 0.204 nats/word. It is better at assigning a pair of locations, but still wrong on most such questions. Even the advantage on net-changed boxes is unclear (+0.7 points [−2.4, 3.7]).

After excluding possible overlaps, standard gets 652 vs 611/881 on ordinary science and 61 vs 67/364 on the competing passages. Neither uses competing evidence reliably. Correct choices for both orders *and* questions were less common than choosing both correctly without any context. No robust comparison or plan changes in either model.

**What the samples look like.** On the same 24 prompts and seeds the 384-token runs reproduced their short prefixes. Late prose token four-gram repeats were 2.62% vs 4.69% (difference interval −0.87 to +5.41 points); whole-continuation word four-gram repeats 0.20% vs 0.79% (+0.20 to +1.05 points). The hierarchy gave Anna the piano, repeated “½ teaspoon (optional)” five times in a bread explanation and produced runs of 18 and 12 numerical lines for reptiles. Standard reached 35 numerical lines on the same prompt.

After noticing a column of 59 letters at hierarchy step 160k, checked all logged 500-step geography previews. Eight consecutive single-ASCII-letter lines, or eight with a digit but no letters: **1/205 vs 2/386** available outputs. This particular failure wasn't typical. Excludes training stops or interruptions without previews. Same prompt, changing checkpoints: not an estimate of user-facing prevalence.

### 22 December 12:10 UTC · Transfer after equal-time pretraining

Identical 6,000 assistant updates on separate copies. Verified both identities, sampler states and repeated original prompts. Standard 872 s, hierarchy 529 s. Neither touched the confirmation sets.

| Development result | Standard 104k | Hierarchy 195k |
|---|---:|---:|
| Unseen name / correct arguments given name / exact, of 228 | 65 / 35 / 12 | 71 / 26 / 8 |
| Name constrained to offered choices, right in both orders / 228 | 39 | 57 |
| Both requests in both orders / 105 | 0 | 1 |
| Weather calls / grounded answers / joint, of 48 | 2 / 24 / 2 | 22 / 22 / 4 |
| Joint over all 240 weather phrasings and results | 31 | 27 |
| Chat exact with no spurious call / false calls, of 48 | 30 / 2 | 25 / 6 |
| Original / corrected destination with no spurious call, of 12 each | 12 / 6 | 0 / 5 |
| QA bits/byte · false calls with distractors / 32 | 1.407 · 1 | 1.425 · 1 |
| General-text loss increase after adaptation | 0.154 | 0.138 |

The hierarchy looks better on *one* weather call wording, but that doesn't survive the whole interaction. It also does better on constrained names across catalog orders (+7.9 points [1.7, 15.0]), not reliably on exact tool calls (−1.8 [−6.4, 2.6]). It reproduced the number in all 240 weather answers, but none of the 24 requests passed the full grounded-answer check under all five phrasings. Teaching wire syntax isn't enough.

Provisional priorities: standard for broad prediction and continued learning, hierarchy for learning quickly and retrieving mentioned details. Compare the wider paired-read model before committing the two slots. It began at 12:11 UTC with 53,898,285 weights and all eight original sources. No changes to the default model.

### 22 December 12:11 UTC · Replacing a branch with one constant

The direction-only swap left open whether the largest branch's *magnitude* carries information. After the hierarchy finished, reran the frozen 12k branch models, same 512 suffixes. For each source, replace a branch's entire input to the second-pass expansion by a **single mean vector from the other seven sources**, across every position and passage. Separately swap the whole vector between passages. No access to target-source statistics for the mean. Same branch selection as before. Stored `branch-constant-12000.npz`. Restoring the models recovered all reference scores.

| Suffix loss increase | Largest → mean | Largest → other text | Rest → means | Rest → other text |
|---|---:|---:|---:|---:|
| 8 × 64 | +0.00002 [−0.00010, +0.00013] | +0.00006 | +0.03778 | +0.05179 |
| 4 × 128 | +0.00159 [+0.00021, +0.00291] | +0.00585 | +0.04433 | +0.06030 |

For 8 × 64, erasing the largest branch cost 0.157 nats/target but replacing it by a constant cost essentially nothing. For 4 × 128 there is some content even in the largest branch. This tests what reaches the expansion, not the effect of training without the branch: the other paths still see the original exchanges and shared normalizer.

### 22 December 12:17 UTC · When would the hierarchy win on another GPU?

Compare the first of three consecutive 500-step validations at or below a given loss. Calculate the hierarchy's required relative throughput as its step count divided by standard's, because both process 2,400 positions per step.

| Validation at most | Standard steps (min) | Hierarchy steps (min) | Speed multiplier needed | Measured |
|---|---:|---:|---:|---:|
| 3.50 | 31,500 (95.3) | 47,000 (76.6) | 1.49× | 1.86× |
| 3.30 | 55,500 (167.8) | 96,000 (155.8) | 1.73× | 1.86× |
| 3.20 | 74,500 (225.2) | 138,500 (224.4) | 1.86× | 1.87× |
| 3.16 | 86,000 (259.9) | 166,000 (268.9) | 1.93× | 1.87× |
| 3.14 | 95,500 (288.5) | 189,000 (306.1) | 1.98× | 1.87× |

The hierarchy didn't suddenly slow down. It needed more *additional training examples* to buy each improvement. If replaying these schedules, a larger GPU would have to deliver nearly twice the throughput on this architecture to make up the gap at 3.14. These are break-even points for these specific learning curves, **not** an estimate of what an A10 will do or a scaling law. Changing the global batch or decay changes the curves. Measure real throughput with both candidates before spending the new budget.

### 22 December 12:18 UTC · Do the phrase boundaries matter?

[BLT](https://aclanthology.org/2025.acl-long.453/) allocates extra work at uncertain bytes. A more recent [boundary dependence study](https://arxiv.org/abs/2610.11790) found that the type of the next symbol can be predictable while its *value* still needs computation. A [novelty-based approach](https://arxiv.org/abs/2610.22100) reports large effects on calculated values, less outside math. Same research group, largely byte-level work, not direct evidence for this 32K vocabulary.

**Development protocol before measuring.** Compare deleting 0–17 tokens at the far left of the 192 long excerpts, holding the last 64 targets unchanged. A one-token crop changes what the hierarchy groups together but preserves almost all the information. Check for dips in sensitivity every fourth and sixteenth token against a standard full-rate control. Then keep *every* token and change just the update clock: always run both levels at input zero, then let the next update arrive 1–4 positions later at each scale and continue normally. This gives 16 causal alignments. Test all of them rather than choosing a favorable one.

Measure the change in the most likely token separately from prediction quality: disagreement does not tell us which answer is right. Compare the identical target when the phrase computation has just run versus when it is 1–3 tokens old. Repeat on the hierarchy assistant copy with offered names. Align by the first point at which legal names diverge, known from the prompt and catalog alone, not from the expected answer. Restore the original output before accepting the results.

### 22 December 12:40 UTC · Paired reads in the 640-wide loop at 12k

| 28.8M positions | Active minutes | Validation | Suffix loss | Correct swaps / 32 | Prose / list repeats |
|---|---:|---:|---:|---:|---:|
| No depth read | 27.1 | 3.9141 | 3.4834 | 6 | 0.22% / 11.56% |
| After each pair | 28.4 | 3.9025 | 3.4777 | 3 | 1.24% / 22.85% |
| After every block | 30.3 | 3.9407 | 3.5026 | 6 | 1.40% / 6.45% |
| Standard, 512 wide | 36.3 | 3.8908 | 3.4607 | 6 | 0.70% / 22.58% |
| Phrase hierarchy | 19.4 | 3.9901 | 3.5650 | 4 | 0.32% / 2.42% |

The paired variant is faster and better on suffix loss than reading every block (−0.0249 [−0.0346, −0.0155]). Against no reads, the loss difference is small and uncertain (−0.0057 [−0.0143, +0.0027]). Better early loss than the other two wide controls, **not** better samples. It turned reptiles into repeated numbers, suggested packing a small swimming pool, and got 93/805 changed boxes. Verified the 53,898,285-parameter snapshot and eight passage sources. Three skipped FP16 attempts; resumed for the 42k comparison.

### 22 December 12:46 UTC · Where the columns of letters and numbers come from

The preview immediately after resuming turned into a column of `E`s. To see whether such output is completely unlike our data, replayed the row selection and numeric citation filter for all 585,000 training windows of the longer hierarchy run. Matched the previous per-source row digests and target counts at five checkpoints. The other 32K runs share prefixes of this training stream. No GPU scoring or corpus changes in this audit.

Count runs of eight consecutive lines, each a single ASCII letter, or each containing a digit but no letters. Break at document boundaries. Results by **window**, so a window with several runs counts once per kind.

- 183 of the 184 windows with long letter columns were from Wikipedia. The two longest ran 46 letters: home/away schedules followed by football results. Also saw calendar initials and sports tables.
- 7,095 of the 8,355 with numerical columns were from Wikipedia. Examples include census figures, election returns, sports statistics and rankings. **85** had eight numeric lines in a row starting with a hyphen, only four of those on Wikipedia. This particular failure isn't well explained by Wikipedia tables alone.
- Selected Wikipedia columns accounted for 2,082,351 targets fully contained within those runs. That's 3.01% of Wikipedia, **0.446% of the overall training targets**. Removing the whole 7,169 affected windows instead would lose 5,692,857 targets including surrounding text. At 104k the same share was 0.445%. Local count archive: `training-bullets-195000.npz`.

For the exact token pair newline + hyphen, there were 518,159 occurrences with two more positions to inspect. A merged space-and-ASCII-word token followed 84.4% of the time. An immediate digit followed **1.04%** of the time, but **52.56%** (33,609/63,949) when the next ID was a standalone space. In the very first 12k updates the conditional share was already 51.1%. The [prompt-boundary result](#19-december-1704-utc--one-space-changes-what-the-model-expects) has a clear counterpart in the training text.

This measures exposure, not causation. Flattened tables make some of the failure formats familiar; they don't explain why a model changes topic or gets stuck. If testing data cleanup, compare dropping table markup before extraction or preserving the column labels against the same amount of text. Don't discard Wikipedia or ban numbers.

### 22 December 13:52 UTC · At 100.8M positions, the wider model is competitive but not clearly better

`read-wide-pairs` reached 42k in 98.8 minutes. Verified the frozen snapshot, 24 regular generations, prefix comparison and knowledge results. Resumed for 76k with 16 total skipped attempts.

| Architecture | Minutes to 42k | Validation at 42k | At minute 98.8 | Real suffix loss at 42k |
|---|---:|---:|---:|---:|
| Standard | 126.8 | 3.3778 | 3.4730 | 2.9567 |
| Wide with paired reads | 98.8 | 3.4002 | 3.4002 | 2.9844 |
| Wide without reads | 94.7 | 3.4035 | 3.3897 | 2.9883 |
| Phrase hierarchy | 67.8 | 3.4933 | 3.3703 | 3.0773 |

At identical exposure, wider with attention residuals beats the hierarchy by 0.0929 [0.0834, 0.1025] on real suffixes but trails standard by 0.0276 [0.0194, 0.0360]. It is hard to separate the two wide models (0.0040 [−0.0048, 0.0129]). **Different learning rates** in the equal-minute column: the faster models are further into decay. Use the independent clock runs for the decision.

Paired reads got 113/805 changed boxes, vs standard's 97 and hierarchy's 109. Neither difference is clear. None solves a single plan-change or comparative case robustly. The wider model got Jack's boots but gave Anna a piano. Both reptile lists opened with digits. It repeated 0.48% of prose four-grams and 12.67% in lists.

**Secondary inference experiment, separate from selection.** Rather than remove a user's typed space, let the first sampled token include it. For the six original list prefixes followed by one space, compare literal encoding with backing up exactly that space, admitting only tokens beginning with a space, then using the normal sampler. Reproduce the original list outputs as a control. To separate word choice from staying on topic, score the same five plausible items per list under all three prompts with the same marker (bullets or numbering). Count how often each item is most likely in its own list. Three candidate contexts, all ending in the same visible bytes. No change to the application sampler or the official scorecard.

### 22 December 14:54 UTC · When should the model copy, and when should it invent a new item?

Will's new priorities supersede the earlier emphasis on changing plans and tool routing. Prefer a generalist that can recall text, stay on topic and carry on a pattern. Reopen both pointer models. Keep broad language, novel-word prediction and learning per hour in the decision: blindly echoing the prompt isn't success. The earlier correction and tool scores stay in the record as secondary diagnostics.

- **New items.** Use Will's exact `Mammals:\n- Cow\n- Monkey\n- ` including the last space, and seven other starter lists. Four fixed sampling seeds per heading. Run literal encoding and a separate inference intervention that allows the first token to include the space. Preserve the visible prompt; no answer menu or category restriction. Score the first five *complete* lines up to the first miss, crediting distinct, in-category answers only. A newline or EOD closes an item; truncation doesn't. Also count structural continuation independent of semantic correctness. Inspect proposed labels without checkpoint names. The separate likelihood check asks which of eight contexts best predicts each of 48 held-out items including its newline, conditioning on a space. An always-popular word can't earn credit for all categories.
- **Verbatim recall.** Two arbitrary six-item lists, then a repeated heading and two items. Ask for either list, counterbalancing order, with different openings, identical openings or a paragraph in the way. Score unrestricted greedy predictions through each newline, stopping at the first mistake. 64 paired groups per condition. [Induction heads](https://aclanthology.org/2025.findings-naacl.283/) and [ambiguous prefix matches](https://arxiv.org/abs/2610.26722) motivate separating the easy, unambiguous prompt match from selecting the right list. These are behavioural tests, not identification of particular attention heads.

### 22 December 14:55 UTC · Test the simplest assistant skills directly

Use fresh copies, no tool lessons. Teach 512 batches of 16 short answers, four each for everyday questions, two-turn Q&A, reading a fact with a distractor, and positive/negative customer reviews. Same 32K vocabulary, assistant framing, 200-update warmup to 3e-5 and training seed 42. Include a space after a speaker marker so a name in the text can occupy the same token as in the answer. Reshuffle the training associations every 16 batches. This is a deliberately small exercise in learning a task, not a new base corpus.

Record both update 200 and 512. **Primary:** actual clean greedy replies, including the model's own first answer in turn two. Compare cases with the same follow-up but different earlier information. A review pair keeps product, question and framing while reversing sentiment. Also ask about subjects not taught in these lessons. Score both members right to expose fixed-answer shortcuts. Separately rank the two possible final answers with reference history. The short exact answers ignore case and punctuation but reject extra words. A fluent paraphrase may thus count as a miss.

Reserve separate words and facts, two new dialogue and reading templates and **all 1,000 real Amazon product-review sentences** for after selection. Source: [Kotzias, UCI Sentiment Labelled Sentences (2015)](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences), CC BY 4.0. Append the order question; use positive/negative sentiment as yes/no. This last check is transfer to natural text: the labels are not human answers to our exact question.

### 22 December 15:02 UTC · How many simple lists did it actually read?

Replayed training rows, citation filtering and document breaks. Verified the eight row digests and cumulative target counts against the earlier audit. Count a window once when it contains a run of complete `- ` lines with one to three ASCII words each and at least three distinct items. “Titled” requires a colon before that run. These are formatting counts, not automatic judgements that the list makes sense.

| Updates | Windows | Any newline + `- ` | Simple run | ≥5 distinct | Titled simple run |
|---:|---:|---:|---:|---:|---:|
| 76k | 228,000 | 27,431 | 1,403 | 462 | 406 |
| 104k | 312,000 | 37,498 | 1,953 | 628 | 560 |
| 195k | 585,000 | 70,548 | 3,657 | 1,158 | 1,027 |

At 76k, FineWeb and its educational subset supplied 1,342 of those 1,403 simple runs. “Cow” and “monkey” as separate words occurred together in nine windows within documents. Only one also contained “mammals”. Zero contained `mammals:` directly before a newline and `- `, even by 195k. No exact prompt match is *good* for testing transfer. This doesn't count plurals, other markers, lists cut by window boundaries or category information in prose. Local counts: `semantic-bullets-195000.json`.

**Can other topics teach the skill?** [LeCat](https://arxiv.org/html/2611.18419#S5) separated memorizing an association from using it in context. Its controlled 68M experiment used two fictional associations, not lists. Here the question is whether examples of grouping transfer to new subjects. Use independent standard and pointer copies at 76k. Draw eight [WordNet 3.0](https://wordnet.princeton.edu/documentation/wndb5wn) headings per update with seven direct subtypes each. Exclude the eight development headings' words and items and skip entire domains such as animals, plants, artifacts and body parts. 192 updates, normal small adaptation warmup. In the control, rotate each column by a different nonzero distance. This keeps every line in the same batch while destroying the intended groupings. Check actual free lists, word preference and loss on ordinary paragraphs against the untouched base as well as the shuffled control. No release or base checkpoint is updated.

### 22 December 15:15 UTC · Wider with paired attention residuals, 182.4M positions

All 76k runs below share the earlier schedule and data. `read-wide` (a read after every block) was screened out at 12k, so there's no fabricated full-run score. `read-wide-pairs` finished with 29 skipped FP16 attempts, no restart, and 53,898,285 parameters. Its 24 longer generations matched the short prefixes.

| Base | Active minutes | Validation ↓ | 256-token suffix ↓ | Exact story endings / 4,869 | Competing passages / 367 |
|---|---:|---:|---:|---:|---:|
| 640, no attention residuals | 171.3 | 3.2199 | 2.8123 | — | — |
| 640, after each pair | 178.6 | 3.2155 | 2.8080 | 515 | 60 |
| 512, after each pair | 229.5 | 3.1900 | 2.7843 | 540 | 63 |
| 512, plus pointer | 231.3 | 3.1329 | 2.7303 | 804 | 7 |
| Phrase hierarchy | 122.7 | 3.3214 | 2.9106 | 509 | 59 |

The change from adding paired reads to wide is small (suffix −0.0043 [−0.0116, +0.0037]). The deeper 512-wide standard still wins at equal exposure (−0.0238 [−0.0317, −0.0161]). Wide got 623/884 science choices with a passage and question vs 631 with just the passage. It repeated fewer four-grams in long lists (8.66% after token 96), but wrote imaginary song titles instead of reptiles. Only 2/32 paired changes of fact succeeded. On 640-token excerpts, loss on unseen tokens was 5.512 vs 5.488 standard and 5.589 with the pointer.

**Same elapsed training time:** at 178.6 minutes wide had 3.2155 validation vs 3.2531 standard and 3.1910 standard with pointer. The latter beat wide on seven of eight domains. At that minute the 315-minute hierarchy had 3.2595 and the 315-minute standard 3.2749. Different stages of decay: wide was at 3.53e-5, shorter 512 runs around 8.5e-5, longer runs at 1.4e-4. This is a check on learning per hour, not equal scheduling.

**Last long-run decision rule:** compare the basic assistant, list and recall results before allocating the remaining 315-minute run. If the pointer's story advantage transfers to verbatim recall **and** simple dialogue without giving up new-item continuation, use the identical 104k standard schedule to test the pointer tradeoff directly. Otherwise run the 134k wide clock. The new basic assistant lessons replace an additional midpoint tool adaptation. Both plans preserve the ordinary base and the matched endpoint tool comparison.

### 22 December 15:30 UTC · Familiar words don't guarantee a useful next item

The exact user prompt was 14 tokens, ending in a separate space token. With literal encoding **none of 256 samples** started with a valid new item. With the space allowed inside the next token **38/256** did. Across eight models × four seeds neither mode produced a single correct first mammal. This is evidence of a failure, not a precise estimate of its probability.

| Model | Item best fits own heading / 48 | ≥1 / ≥3 / 5 valid additions, of 32 | Five complete lines, any content / 32 |
|---|---:|---:|---:|
| Original 76k | 36 | 11 / 1 / 1 | 20 |
| Standard 76k | 38 | 2 / 1 / 0 | 22 |
| Standard + copy 76k | 40 | 4 / 0 / 0 | 21 |
| Hierarchy 76k | 34 | 0 / 0 / 0 | 22 |
| Hierarchy + copy 76k | 35 | 5 / 1 / 0 | 19 |
| Wide paired 76k | 37 | 6 / 0 / 0 | 17 |
| Standard 104k | 38 | 2 / 1 / 0 | 11 |
| Hierarchy 195k | 37 | 8 / 1 / 1 | 13 |

Last two columns use the same **space-preserving** intervention. Standard at 76k opened with `Bird`, `Fish`, `Folk`, `Horser`. The pointer put each of Elephant, Tiger, Horse, Dog, Dolphin and Rabbit under the correct heading rather than the other seven. But their combined probability as complete lines, conditioned on a leading space before temperature or truncation, was just **0.268%**. That isn't the probability of *any* mammal. The model was often making an appropriate continuation less improbable without making it a likely choice.

Graded distinct short answers blind to the checkpoint, one level at a time. Conservative calls: a subtype of a given seed (heavy truck, wedding dress) repeats the seed. Accept transcontinental countries, lime and pecan trees, athletic disciplines and named parts of the body. Reject measurements, misspellings, loose adjectives, brands alone and incomplete lines. Case and simple trailing punctuation don't matter. Countries account for 34 of the 61 credited items. The sample is too small to rank close variants confidently.

### 22 December 15:31 UTC · Induction: the model can select a word without following the list

First complete correct next item out of 128, then number of cases continuing correctly through **all four**. The gap is 151 tokens. Error positions checked against raw greedy and reference IDs, including multi-token words and newlines.

| Development checkpoint | Distinct | Same start | Distinct, gap |
|---|---:|---:|---:|
| Original 76k | 26 / 0 | 26 / 0 | 31 / 0 |
| Standard 76k | 15 / 0 | 15 / 0 | 22 / 0 |
| Standard + copy 76k | 25 / 0 | 22 / 0 | 47 / 0 |
| Hierarchy 76k | 2 / 0 | 2 / 0 | 2 / 0 |
| Hierarchy + copy 76k | 19 / 0 | 11 / 0 | 17 / 0 |
| Wide paired 76k | 12 / 0 | 9 / 0 | 20 / 0 |
| Standard 104k | 52 / 5 | 43 / 11 | 66 / 17 |
| Hierarchy 195k | 10 / 0 | 7 / 0 | 33 / 1 |

At 76k the flat pointer improves mean complete items vs standard by 0.102 [0.016, 0.188] with distinct openings and 0.289 [0.141, 0.438] after the gap. The original is competitive on this test. **All eight** fail to get even the next item for *both* headings in any shared-opening group. For standard at 104k, 40 of its 43 shared-opening hits are on the more recent group. A gap helps in some cases; it also changes the context and where the list falls relative to local attention. This does not show distant recall is easier in general.

On the longer standard schedule, first-item hits at 52k → 76k → 104k went 23 → 23 → 52 and with gap 22 → 51 → 66. The shorter schedule at 76k did much worse. Early losses alone would not have told us that. In contrast, the hierarchy at 76k → 97.5k → 195k went 4 → 2 → 10 and 3 → 6 → 33.

### 22 December 15:36 UTC · What 8,192 elementary replies taught each model

Matched lesson digests, 3,045 distinct answer tasks. Verified assistant-only final tokens plus EOD, no overlapping development opening questions, clean answers from each model's own history, and overwrite refusal. On **every** 512-update copy the two-turn exercise reached 32/32. It had one name and one food, always with the same four familiar patterns. This is useful but doesn't show whether the model picks the right fact when two are available.

| Base before the lessons | Unprompted facts / 16 | Direct yes/no / 16 | Find city / 32 | Both assignments / 16 | Review / 32 | Both opinions / 16 |
|---|---:|---:|---:|---:|---:|---:|
| Original 76k | 0 | 8 | 15 | 5 | 24 | 11 |
| Standard 76k | 2 | 9 | 23 | 7 | 27 | 11 |
| Standard + copy 76k | 1 | 8 | 30 | 14 | 25 | 9 |
| Hierarchy 76k | 0 | 7 | 20 | 7 | 27 | 11 |
| Hierarchy + copy 76k | 0 | 8 | 20 | 5 | 27 | 11 |
| Wide paired 76k | 2 | 9 | 28 | 12 | 25 | 10 |
| Standard 104k | 1 | 7 | 21 | 5 | 27 | 11 |
| Hierarchy 195k | 0 | 6 | 16 | 3 | 26 | 10 |

At the 200-update warmup boundary, standard and pointer answered 16 vs 18 city questions and both got 23 reviews. By 512, the pointer's city advantage was +21.9 percentage points [3.1, 37.5] over matched standard. The review difference is unclear (−6.2 points [−18.8, +6.2]). Sixteen synthetic review pairs use only four distinct opinion contrasts. Test real reviews before treating this as reliable sentiment analysis. General facts remain poor.

The secondary 6k wide tool copy got 17/228 exact unseen calls, 24/48 chat answers without spurious calls, and solved 2/105 complete catalog pairs. Checked its sampling identity and 240 weather questions. This result alone would have favoured wide over the other short runs.

### 22 December 15:39 UTC · The follow-up changes the choice of the last experiment

After the one-person test saturated, took the 32 two-city scenarios and asked about either person first. Then asked either the same question or about the other person with “And …”, using the actual first response. Reproduced all the original first replies. No extra training. Example: “Ben lives in Oslo. Ada lives in London. Where does Ben live?” All three flat candidates answered Oslo. “And where does Ada live?” Standard and wide repeated Oslo. Only the pointer answered London.

| Model | First right / 64 | Both when asking again / 64 | Both when switching / 64 | Both follow-ups after either initial question / 32 |
|---|---:|---:|---:|---:|
| Original 76k | 26 | 15 | 1 | 0 |
| Standard 76k | 43 | 41 | 2 | 0 |
| Standard + copy 76k | 60 | 50 | 39 | 8 |
| Hierarchy 76k | 42 | 42 | 2 | 0 |
| Hierarchy + copy 76k | 38 | 36 | 2 | 0 |
| Wide paired 76k | 56 | 39 | 26 | 1 |
| Standard 104k | 40 | 40 | 0 | 0 |
| Hierarchy 195k | 34 | 11 | 1 | 0 |

Matched standard repeated its first reply in 62/64 switch cases, the pointer in 25. Improvement in whole switch conversations: 57.8 points [42.2, 73.4], resampling 16 scenario pairs. Even the pointer only solves both directions on both assignments for 4/16 pairs. Don't generalize beyond these short templates yet.

**Decision:** use the final full clock for `read-copy`, not another wide run. The pointer has a measurable recall and follow-up advantage, while neither approach really solves generating new members. Match `read-base` at 104k, warm up for 2,080 updates, compare at 52k, 76k and 104k. This also matches its time to within about 1% on prior timings. Keep the separate wide result. No final choices yet.

### 22 December 15:40 UTC · Can it learn categories from lists on other topics?

Both conditions drew from 509 WordNet groups. Verified identical line digests, token multisets and 55,037 next-token targets over 192 updates (463 headings, 4,627 distinct items used). Measured on the same eight development categories after training only on other kinds of words.

| Base and lesson | First item correct / 32 | Five lines regardless of topic / 32 | Word fits own list / 48 | Ordinary suffix loss |
|---|---:|---:|---:|---:|
| Standard, no lesson | 2 | 22 | 38 | 2.7843 |
| Standard, related | 6 | 4 | 36 | 2.7970 |
| Standard, shuffled | 0 | 0 | 39 | 2.8011 |
| Pointer, no lesson | 4 | 21 | 40 | 2.7303 |
| Pointer, related | 3 | 28 | 39 | 2.7406 |
| Pointer, shuffled | 1 | 32 | 34 | 2.7461 |

Space-preserving intervention. Literal prompts still scored zero. Standard with related lessons produced “Mole” and “Dog” in two different trials, followed by unrelated words. Even random groupings taught the pointer to produce a perfect *shape* in every sample. Only one of those lists opened correctly. The cost in ordinary text and lack of consistent transfer argue **against** adding this lesson directly to pretraining.

### 22 December 15:42 UTC · Which phrase boundary is best?

Moving the left edge of the 640-token excerpt by one token changed the most likely prediction on **4.55%** of the final 64 positions in the hierarchy vs **0.50%** for standard at the long endpoints. Cropping four instead changed 1.16% vs 0.86%. Across 192 passages, crops adjacent to a multiple of four caused 3.40 points [3.09, 3.70] more flips than the multiple itself in the hierarchy. Their loss difference was just +0.00079 [−0.00150, +0.00298] nats/token.

Shifting the update positions without deleting any text confirms the effect. At 195k, shifting just the 16-token computation changed about 0.6% of predictions vs about 4.6% for moving phrase boundaries. But a fresh phrase state neither clearly lowered loss (−0.00161 [−0.00372, +0.00047]) nor improved top-one accuracy (−0.079 points [−0.221, +0.063]). At 76k the corresponding shifts changed about 0.85% vs 3.6% of predictions. Verified unchanged suffixes and restored all reference outputs.

The 195k tool copy chose correctly in both catalog orders in 57/228 cases. Across 16 causal offsets, 70 cases passed at least once but only 37 always passed. Of 105 request pairs, six could succeed on all four choices at some offset and **zero** did so at every offset. Identical prompts, same choice point, restored original margins. Aligning the first name divergence to a fresh phrase message changed both-order success by just +0.44 points [−1.53, +2.47]. Don't pad prompts to align them. Alignment affects *which* mistakes happen, not reliably *how many*.

The independent 104k pointer schedule started at 15:42:08 UTC. Verified 4,992,000 warmup positions, 249,600,000 decay positions, first validation across all eight sources and separate latest and best snapshots. `59d337fdb3` contains the base list, recall, WordNet and elementary conversation experiments.

### 22 December 15:55 UTC · How much does it help to supply the answer?

All five 512-update copies I inspected (standard, copy and wide at 76k plus the two finished longer runs) answered **yes** to “I've asked for a refund.” All five got “Absolutely delighted” and “Totally disgusted” right. The simple review score can hide failure on the *meaning* of a short indirect statement. Similarly the 76k copy assistant answered “Dream” for the colour of the daytime sky. Maybe it can find the answer when given the relevant sentence.

[Reading check](src/waltzer/docs/assistant-experiments.md#confirm-reviews-and-reading-after-selection): keep the exact same 16 short questions and add either the fact needed or both competing facts in both orders. A topic passes the strongest check if it answers **both** questions correctly in **both** orders. Include the two-person follow-up test above. Verify the primary assistant's weights, base, tokenizer, lessons and adaptation recipe before scoring. No new training. Reproduced all previous follow-up inputs and targets, all eight lesson digests and the primary question and swapped answers on both splits.

**After selection only:** test genuine human questions from [Reddy, Chen & Manning, CoQA](https://stanfordnlp.github.io/coqa/) ([source](https://huggingface.co/datasets/stanfordnlp/coqa/tree/0d9e9952f1ef6e5415492d3d84b5873259137e3c)). Take the first two turns of each of 500 validation conversations. Require two different one-to-three-word answers literally in the annotated spans, neither present in the questions, no yes/no or unknown. Of 274 short pairs, 258 pass the distinction and question checks, 190 match the spans and 189 fit with a reserve for generation. Verified all 567 conditions, including both answers in every full and shortened passage, with at most 616 tokens in a framed reference conversation.

Report strict greedy answers including correct stops, allowing punctuation and case differences. Compare a whole passage, only its marked evidence in document order, and neither, always using the model's actual first reply. Supplying the annotations is a diagnostic, not a realistic retrieval method. One reference per turn, no partial credit. This is **not** the official CoQA metric. It checks whether learning to handle fixed phrases transfers to a short conversation outside those templates.

### 22 December 16:16 UTC · A rare phrase, a common word and an ambiguous signal

**Will's suggestion:** “disgusted” might occur near more negative language than “refund”. Tested on the actual text rather than assuming a vocabulary or training-size explanation. Reconstructed all eight sources in seed-42 order, including Wikipedia cleaning. Matched all eight row digests and filtered target counts to the independent overlap audit. Counted case-insensitive whole words inside sampled 801-ID windows without crossing a document boundary. This measures presented text, not how many corresponding gradients survived FP16 overflow.

| At update | Targets after filtering | refund | asked for a refund | money back | disgusted |
|---:|---:|---:|---:|---:|---:|
| 42,000 | 100,572,550 | 593 | 1 | 209 | 73 |
| 76,000 | 181,991,540 | 1,061 | 1 | 396 | 128 |
| 104,000 | 249,043,400 | 1,380 | 3 | 560 | 182 |
| 195,000 | 466,959,281 | 2,438 | 5 | 1,007 | 325 |

Here ` refund` is a single token, ID 19493. The 8,192 elementary assistant lessons had 128 negative “I want my money back” replies but no occurrence of refund or disgusted. The 76k standard assistant missed the **watch** case in the earlier note but got the three other refund cases right. Those also changed how the question was asked, so we need to vary the product and wording independently.

Count [Hu–Liu opinion words](https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html) in the 12 words before and after the first eligible occurrence per sampled window, excluding refund, disgust, delight and reimbursement word families. Require all 24 words in the same document. “Any” columns may overlap. This is **word co-occurrence**, not a sentiment classifier: even “not satisfied” contains “satisfied”.

| At 76k | Windows | Any negative | Any positive | More negative than positive | More positive than negative |
|---|---:|---:|---:|---:|---:|
| disgusted | 108 | 59.3% | 49.1% | 44.4% | 26.9% |
| refund | 566 | 31.4% | 47.9% | 18.0% | 37.3% |
| money back | 292 | 38.7% | 67.1% | 16.1% | 56.2% |
| delighted | 849 | 23.6% | 61.2% | 12.5% | 52.1% |

“Angry”, “shocked” and “ashamed” occur near “disgusted”. “Satisfied”, “free” and “guarantee” occur near “refund”. The difference in **any negative** was +27.8 points [17.3, 37.9] over 5,000 window bootstraps. FineWeb alone: 60.4% vs 31.8%. Also present with five or 24 words on each side, only preceding words, or a second dictionary ([VADER](https://github.com/cjhutto/vaderSentiment), word signs only: 63.0% vs 39.9%). Not much difference in the presence of positive words in the first dictionary. The evidence supports the hypothesis about *negative neighbours*, not causation or the polarity of every use.

**Wording experiment, not a selection test.** On independent 76k standard and copy assistants, cross four products with four question frames for each of six pairs of refund/money-back phrasings. Include happy customers explicitly rejecting a refund. Then replace just 16 of 128 “I want my money back” training inputs with “I want a refund” (middle occurrence per 32-update block, zero-based index `len(block_hits) // 2`), leaving every target and every other example alone. No training on “I've asked for a refund.” Check both whether it transfers and whether the new assistant just says no whenever refund appears.

[Standard + copy](diagrams/waltzer-read-copy.tldraw) is the 53,678,525-parameter standard model plus a 66,113-parameter pointer, **53,744,638** total. Verified both checkpoint structures. The diagram uses actual token positions and token ID 3497 for ` London`; probability values are illustrative.

### 22 December — what actually has to fit?

**The 76k copy model.** All MB here are decimal. The restart file is **645,549,745 bytes**, including optimizer state. Its 53,744,638 unique parameters require 214.98 MB in FP32, 107.49 MB in FP16. Counting FP32 weights, gradients and two Adam moments gives 859.91 MB before activations, temporary buffers, CUDA Graphs or the driver. This is accounting, not peak training memory. Gzip changes none of those costs. A low-bit download only cuts **resident weight memory** if the inference engine keeps it packed, rather than expanding the whole file on load.

- Input and output already use one 32,768 × 512 matrix (31.2% of the model), saving 16.78M weights. The 8-block loop saves another 21.05M versus storing a second independent copy of the shared parameters. There are 14 distinct blocks but 22 executions.
- Feed-forward networks are **41.0%** of all parameters. Attention and convolution account for 13.7% each. The pointer is 0.12%. Removing it to reduce download size is a poor trade.
- Going from eight to two key/value heads in all seven distinct attention layers would remove 2,752,512 weights (5.1%) and three quarters of **K/V data**, not three quarters of runtime memory. [Grouped-query attention](https://aclanthology.org/2023.emnlp-main.298/) would need training and a matching implementation. A shorter local window can save cache slots without removing any weights.
- Same INT8 packing calculation as before, including tokenizer, class map and example header: **58.171 MB raw / 53.371 MB gzip -6** for copy, 58.326 / 53.521 for wide. Replacing only the copy model’s FP32 group peaks with FP16 round-trips every peak exactly: inputs were rounded to FP16 before taking absolute maxima. Saves 1.680 MB raw but only 0.249 MB over gzip. These are sizing probes; the published browser engine does not implement the new research architectures.

**Smaller without changing the graph.** [Parameter Golf](https://openai.com/index/what-parameter-golf-taught-us/) optimizes a file budget, not peak memory. [One looped entry](https://github.com/openai/parameter-golf/blob/main/records/track_10min_16mb/2026-04-05_SP8192_GPTQ-Embeddings_SDClip_Loop45x2/README.md) reported 1.09021 → 1.10235 bits/byte after compression. Check quality on our own data. [Run the weight comparison](src/waltzer/docs/evaluation.md#compare-weight-size-and-quality) on the same frozen 76k copy snapshot. These are actual **weight buffers only**, not the browser file above. One FP16 absolute peak per 64 successive entries within each tensor, round to nearest signed level, zero-pad the last group, store sub-byte codes in bit planes. No calibration. No tokenizer, metadata, activations or optimizer.

| Precision | Packed MB | Gzip MB |
|---|---:|---:|
| FP16 | 107.49 | 99.12 |
| 8 bits | 55.43 | 52.91 |
| 6 bits | 41.99 | 41.66 |
| 5 bits | 35.27 | 34.93 |
| 4 bits | 28.55 | 28.15 |
| 4 bits, groups of 32 | 30.23 | 29.50 |
| 8-bit table, 6 elsewhere | 46.18 | 45.13 |
| 8-bit table, 4 elsewhere | 36.94 | 35.84 |
| 4-bit table, 8 elsewhere | 47.04 | 45.22 |

**Can we store fewer connections instead?** Examine the singular values of the learned weights at 76k. For a matrix `W`, the sum of the largest `r` eigenvalues of `WᵀW` divided by the sum of all eigenvalues is how much squared weight magnitude the best rank-`r` approximation can retain. This is **not** language accuracy. At rank 256 the tied table retains 82.2% for copy and 83.2% for standard. Our actual trained half-width table lost on text at 100.8M targets (1.27174 vs 1.24368 bits/byte on `read-conv`, 8.13M fewer parameters). [Tensor-train embeddings](https://aclanthology.org/2020.findings-emnlp.436/) avoid the same single low-rank bottleneck but add contractions to a very hot output path.

For the 42 feed-forward matrices, a rank-171 factorization approximately halves the weights but retains only 73–76% on average by projection in copy. To retain 95%, all three projections need **more** storage on average than the originals. Sharing every adjacent pair of feed-forwards inside the loop with separate rank-16 deltas would save **5,701,632 parameters**. The optimal combined rank-32 fit captures only 25.2% of squared differences between those adjacent matrices (24.8% pairing corresponding blocks four apart). This compares current neuron order without matching permutations. Don't just tie the existing weights. [Relaxed recursion](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf) needed further training. [Block recursion](https://aclanthology.org/2026.findings-emnlp.1868/) also suggests *which* blocks share matters. Neither establishes a quality win at our scale.

**Increasing ability without increasing the file.** Training from richer targets or a better mixture has no inference footprint if the student architecture stays fixed. [A 58M-student comparison](https://aclanthology.org/2026.babylm-main.33/) found different corpora favoured grammatical contrasts versus entity tracking. Measure both, not just loss. For our own assistant question, also test a fresh pointer added **only at adaptation** to the standard and wide 76k trunks (+66,113 and +82,625 weights). Use the same 512 updates and copy every other weight, isolating what can be learned late. This doesn't substitute for pretraining a wide model with a pointer.

### 22 December 16:35 UTC · Spend bits where we expect them to help

Can we do better than uniform 4-bit weights for about 30 MB? The 4,096 most frequent token IDs account for **82.82% of 181,991,540 actual training targets** at 76k. The first 4,096 IDs cover 79.49%. Use frequencies, not ID order or validation data. The recent [variable-bit preprint](https://arxiv.org/abs/2607.02893) trains with different precisions and finds a benefit to reserving extra bits for frequent output words on TinyStories. That doesn't tell us whether it works **after** generalist pretraining or with a tied table.

Two changes, crossed. Keep the 201,726 small parameters (not a matrix or under 16,384 entries) in FP16 throughout. In the other matrices:

1. Use uniform 4-bit rounding or a **16-value lookup table**. Following [BOF4-S](https://proceedings.iclr.cc/paper_files/paper/2026/file/0bb9b8b55b0fd61c7788a8a4ddbd3ddd-Paper-Conference.pdf), divide each group of 64 by the *signed* entry of largest magnitude. Fit our own 16 levels per matrix to those weights alone. Initialize at −7/8 through 8/8, fix zero and +1. Assign to nearest level then recompute each centre, 48 times, using a 4,097-bin histogram weighted by squared group peak. Store FP16 levels and peaks, two codes per byte.
2. Keep everything at four bits, or raise just 4,096 token vectors to eight bits. Compare the most frequent IDs against the same number of uniformly sampled IDs (NumPy seed 42, no replacement; 14.77% coverage). Count the 4,096-byte membership map in both.

| Large weights | 8-bit rows | Packed MB | Gzip MB | Squared error, all | Squared error, table weighted by usage |
|---|---|---:|---:|---:|---:|
| Uniform | None | 28.848 | 28.424 | 0.990% | 1.117% |
| Uniform | Random | 29.901 | 29.389 | 0.950% | 0.957% |
| Uniform | Frequent | 29.901 | 29.394 | 0.953% | 0.182% |
| Lookup | None | 28.850 | 27.733 | 0.632% | 0.723% |
| Lookup | Random | 29.903 | 28.722 | 0.607% | 0.615% |
| Lookup | Frequent | 29.903 | 28.723 | 0.608% | 0.116% |

Denominator: squared original FP16 weight magnitude, with the same frequency weights in the last column. These numbers describe storage and reconstruction **only**. The output projection scores even infrequent alternatives at every step. This is one reason the apparently good result for frequent rows might not translate into smaller language errors.

Before seeing the scores, fix the language check: 512 development passages with correct and shuffled prefixes, 384 repeat-list prompts, then pack a **separate** already adapted copy (same 512 updates) for the 128 elementary exchanges and 176 follow-ups. Use decoded values under the same CUDA autocast; measure the actual runtime footprint separately. Neither final confirmation examples nor test results choose quantization settings. The architecture race stays in full training precision.

### 22 December 16:46 UTC · Could an app consume the answer unchanged?

**Use instruction following in selection.** The ordinary assistant learns ` Yes.` (including a leading space and a period). Its correctness check deliberately ignores punctuation and case. That cannot tell an application whether it received exactly `YES` or `NO`. Inspired by [IFEval](https://arxiv.org/abs/2311.07911), use directly checkable requirements. This is a custom small-model test, not an IFEval score.

[Reproduce the comparison](src/waltzer/docs/assistant-experiments.md#teach-short-conversations-without-tools). Keep both the base checkpoint and the previous ordinary assistant untouched. Restart from the same base, with the same 512 updates, 8,192 question/answer turns in the same order, same optimizer and seed. Change 2,304 of 3,072 binary lessons: 768 each for `YES/NO`, `yes/no` and `1/0`, including 384 reversed numeric mappings. Vary requested order, placement and phrasing equally for each polarity and task. Literal replies have no added space. Different response lengths mean **23,664** supervised tokens including stops vs **25,584** in the ordinary control. No `A/B` lessons or training on the exact user wording. Verified every lesson, control identity and target mask.

The 16 new yes/no questions and 32 new reviews have equal sides. Each gets 11 instructions. Require free greedy decoding, **no token restrictions**, no cleanup, and an actual end-of-document stop. Record separately valid format, correct single word or label allowing case/punctuation/spacing, and the correct literal response. Check both members of a contrasting question pair and both orders of presenting the options. Only the literal result counts as app success.

Training paused with optimizer and schedule preserved at update 19,922 of the longer copy run for these independent measurements. On the 76k models, the plain assistants gave **0/48** correctly formatted replies with the exact new suffix `Answer with either "YES"/"NO" only.` Their loose word scores were 32 and 27. Both instruction-trained assistants gave **48/48** valid uppercase strings. That alone was misleading:

| 76k base under instruction lessons | Exact uppercase | Of which reviews | Exact if NO listed first | Correct in both orders | Instruction first | Correct across both numeric mappings |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 24/48 | 16/32 | 24/48 | 3/48 | 34/48 | 2/48 |
| Standard + copy | 33/48 | 25/32 | 23/48 | 13/48 | 31/48 | 10/48 |

Standard answered every single review with the **first listed label**, including all 16 negative reviews when `YES` was first. Copy still switched 30/48 answers when only option order changed. Both got just 1/48 right across both meanings of the unseen `A/B` mapping. The same 48 examples appear repeatedly: don't count these as 528 independent questions. The exact uppercase difference of +18.75 points for copy [6.25, 29.17] is a 5,000-resample interval by contrast pair on this wording alone, not proof that the advantage generalizes.

**Side effects.** On ordinary questions after these lessons, standard fell from 27 to 17 of 32 on reviews, copy stayed at 25. Both retained 32/32 one-person dialogues. Supplied city answers fell 23 → 16 and 30 → 25. The ordinary 76k assistants, when asked open questions with one explicit answer sentence, got just 3/16 (standard), 4/16 (copy), 6/16 (wide). No model got both related questions right in both orders of the two facts for any of eight topics. Switching to the other person after the first city answer was a much stronger result for copy: both turns right in 39/64, vs 2 standard and 26 wide. In the stricter test of *all* repeated and switched questions for both possible first people, scores were 8, 0 and 1 of 32.

For the longer comparison, score the exact wording, **also require consistency under option reversal**, and retain ordinary QA and reading. After selection, compare the saved copies on disjoint pairs and 1,000 real UCI Amazon reviews. Don't use output restrictions to paper over mistakes in the measured answers.

### 22 December 16:54 UTC · Which small files preserve useful behaviour?

**First choice for a small download: test `lookup4-hot` again on later weights. First choice for a simple implementation: INT6.** On 512 development passages, ordinary four-bit rounding cost 2.59% perplexity. At almost the same size, fitting a lookup table to each matrix, keeping small tensors intact and protecting 4,096 common tokens cut the cost to 0.76% [0.62%, 0.90%]. We still lost a little language quality. No quantized format is promoted to a release.

Measure 76k `read-copy` *after* decoding the real buffers to FP16 values and loading them into the regular CUDA autocast model. All rows start from the same weights, never from another compressed model. `List` is one or more **complete** items before the first error on a repeated list, not naming a new mammal. Separately compress the 512-update ordinary assistant built on that base. `Basic` counts whole short conversations and `Reading` counts evidence questions and follow-ups. Neither uses constrained labels.

| Format | Packed MB | Suffix loss | Perplexity change | List /384 | Basic /128 | Reading /176 |
|---|---:|---:|---:|---:|---:|---:|
| Original FP32 | 214.98 | 2.73027 | — | 94 | 96 | 99 |
| FP16 | 107.49 | 2.73027 | <0.01% | 94 | 96 | 99 |
| INT8 | 55.43 | 2.73026 | <0.01% | 96 | 95 | 99 |
| INT6 | 41.99 | 2.73124 | +0.10% | 89 | 97 | 97 |
| INT5 | 35.27 | 2.73645 | +0.62% | 91 | 96 | 100 |
| INT4 | 28.55 | 2.75580 | +2.59% | 71 | 90 | 93 |
| INT4, groups of 32 | 30.23 | 2.75325 | +2.32% | 84 | 89 | 93 |
| Table 8, rest 6 | 46.18 | 2.73102 | +0.07% | 90 | 95 | 100 |
| Table 8, rest 4 | 36.94 | 2.74888 | +1.88% | 71 | 92 | 95 |
| Table 4, rest 8 | 47.04 | 2.73729 | +0.70% | 97 | 95 | 99 |
| Large matrices 4 | 28.85 | 2.74653 | +1.64% | 81 | 93 | 92 |
| Same + random rows 8 | 29.90 | 2.74537 | +1.52% | 80 | 93 | 90 |
| Same + frequent rows 8 | 29.90 | 2.74124 | +1.10% | 77 | 91 | 88 |
| `lookup4` | 28.85 | 2.74195 | +1.17% | 96 | 97 | 101 |
| Lookup + random rows 8 | 29.90 | 2.74184 | +1.16% | 96 | 97 | 101 |
| `lookup4-hot` | 29.90 | 2.73786 | +0.76% | 101 | 98 | 102 |

Keeping the whole token table at 8 bits while rounding **everything else** to four saved less and predicted worse than `lookup4-hot`. Protecting frequent rather than random rows at identical size reduced perplexity 0.40% [0.30%, 0.49%] with lookup tables. Compared with the original, `lookup4-hot` won 20 and lost 13 list prompts (net +7 [−6, +20]) and won 13 and lost 8 ordinary assistant responses. Call these **inconclusive**, not an intelligence gain. Plain INT4 lost 23 net list prompts [−40, −7]. Intervals use 5,000 paired resamples of passages within source or 64 prompt groups keeping contrasts together. One checkpoint; no correction for trying many formats.

The unpacked full control reproduced every archived list completion count, all 304 assistant correctness flags and all passage losses within 0.000001. Verified the packed bits, decoded values and gzip sizes against the independent lookup experiment. Both command-line lookup formats are in `scripts/waltzer_weight_budget.py`. `lookup4-hot` uses training targets only; the model would ship the membership bitmap, not its training data.

**Actual GPU cost is different.** On the same RTX 2080, generate 129 sampled tokens through `GraphDecode` with 32- and 576-token prefixes. Discard the first run and report medians of three. `Live` and `Peak` are PyTorch CUDA tensor allocations including the model, not driver/context or caching allocator reservations. Token rate uses the final 120 tokens after first answer and graph capture. Below: 576-token prompt, copy model.

| Inference path | Weights MB | Live decode MB | Peak MB | Warm tokens/s |
|---|---:|---:|---:|---:|
| FP32 weights with autocast | 214.98 | 236.08 | 272.95 | 217 |
| Native FP16 | 107.49 | 117.51 | 139.32 | 273 |
| INT8 per row, temporary float weights | 54.52 | 75.69 | 179.67 | 135 |

The per-row INT8 PyTorch path expands one layer at a time and is **not** the grouped pack above or a fused web kernel. Its smaller stored weights still produced a larger peak than FP16. The 32-token prompt peaked at 270.82 / 126.05 / 177.54 MB, respectively. The standard model without a pointer gave the same ordering (576-token peak 271.32 / 139.18 / 178.24 MB). FP16 emitted a PyTorch warning that mixed FP32 inputs and FP16 norm weights could not use a fused RMSNorm implementation; all generations completed with finite scores.

Actual K/V buffers total **9.503 MB** per sequence: five 800-slot histories, two 128-slot cross-loop tails, two 64- and two 128-slot local histories. Capacity is allocated up front. The copy head added just 0.109 MB for token IDs and keys. Autocast and per-row INT8 retained an extra 11.01 MB of packed projections; FP16 shared their storage with the model. This explains why the biggest file reduction and the best peak memory result are different decisions.

The active schedule resumed from 19,922 at 16:50 UTC. The next reported update was 19,923, followed by a completed 20k validation at 3.55509.

### 22 December 16:58 UTC · Can we separate a bad decision from a bad interface?

[The Format Tax](https://proceedings.colm.cc/paper_files/paper/2026/file/ccf4d038975434f974374fcc18119e4d-Paper-Conference.pdf) found prompt wording alone could hurt even without decoder constraints. [Permutation debiasing](https://aclanthology.org/2024.findings-acl.81/) compares decisions across answer orders. [Symbol tuning](https://aclanthology.org/2023.emnlp-main.61/) varied label mappings in much larger models. We saw the first-option shortcut directly, even though the two answers were equally frequent in every teaching format. Two follow-ups:

- **Application control, never credited as free instruction following.** Compare summed log probability of the two *complete* candidate strings, including the stop. `YES` takes two pieces; `NO` one. Score the ordinary question with natural ` Yes.` vs ` No.` and the explicit instruction with literal `YES` vs `NO`. Cross prefix/suffix and both label orders. Compare means of the two orders and a fixed bias control subtracting the same prompt's log odds with `N/A` in place of the question. No threshold tuning. This produces a valid answer by construction. In an app a wrong answer is still wrong. Compare before and after instruction lessons on development; repeat on the locked pair including real reviews.
- **Teaching control, development only.** On the 76k standard and copy bases, contrast four lessons within the same update: both sides of a question pair × both presentation orders. Compare with exactly the same examples scattered across updates within task, format, order, polarity and label. Both arms have 512 batches of 16, identical target IDs at every slot, 23,664 supervised tokens, the same non-format tasks and no new target labels. The shuffled arm keeps only 12 of 576 full quartets together by accident. Verified each slot, each target mask and the sorted lesson multiset (SHA-256 `c71f0fd52e8bf95047b3d72aa93ccfed4e370afebc200cac8886cfb3a4cdc3fe`). Compare the number correct in **both** uppercase orders and check ordinary answers. This is a new controlled pair, not a direct ablation against the earlier unpaired lessons. No selection on this intervention.

### 22 December 17:57 UTC · Presenting the four cases together doesn't fix the task

Paused the long trial cleanly at 40,291. Ran four independent 512-update adaptations from the 76k weights. Each successful update saw the same target IDs at the same slots, even when a mixed-precision overflow required a retry.

| Development copy | Answer order | Reversed order | Correct in both / 48 | Changed answer / 48 | Both sides of a pair right in both orders / 24 |
|---|---:|---:|---:|---:|---:|
| Standard, scattered | 24 | 26 | 3 | 44 | 0 |
| Standard, grouped | 25 | 24 | 11 | 27 | 0 |
| Copy, scattered | 24 | 24 | 2 | 44 | 0 |
| Copy, grouped | 28 | 24 | 4 | 44 | 0 |

Grouping helped the standard model give the same correct answer across orders on 8 more prompts [2, 14], but it always chose `NO` with that label first. Copy gained 2 [−3, 7]. Intervals resample 24 question pairs. Both gave legal answers in both orders 48/48 in each arm. **Nothing here solved the actual decision consistently.** The original instruction lessons also got zero complete pairs across both orders. They did solve 1 standard and 9 copy pairs in the requested order alone, or 11 and 7 when the instruction came first. Don't adopt grouping.

**What if the app picks the more probable answer?** These numbers don't count as instruction following. The app compares two complete sequences only, producing one uppercase label from its decision.

| 76k assistant, correct / 48 | Natural | Requested suffix | Reversed | Mean suffix odds¹ | Mean prefix odds¹ | Mean of all four¹ |
|---|---:|---:|---:|---:|---:|---:|
| Standard, basic | 36 | 23 | 23 | 25 | 24 | 22 |
| Copy, basic | 33 | 24 | 24 | 28 | 26 | 26 |
| Standard, instructed | 32 | 24 | 24 | 24 | 33 | 30 |
| Copy, instructed | 34 | 31 | 23 | 31 | 32 | 34 |

¹ Arithmetic mean of log odds, not a vote. For instructed standard/copy, subtracting the fixed blank-question bias gave 25/31 (suffix), 36/32 (prefix) and 31/34 (all four). Simply asking the natural question and formatting its answer in code is a serious baseline. Enforcing uppercase at decode doesn't prevent the model from being distracted by the instruction. Check on real reviews before recommending any interface.

The initial replay check caught a maximum 0.031 log-odds discrepancy after changing FP16 batch shapes. Matching the original shapes gave errors below 0.000001 with labels scored in fixed semantic order. The packed comparison changed no natural decisions here.

### 22 December 17:58 UTC · Teaching “refund” made the copy model worse at “I don't want a refund”

The initial assistant lessons used “I want my money back” 128 times and “refund” zero times. Replaced 16 of those 128 with “I want a refund”, one per block of 32 updates. The other 8,176 examples and **every answer** stayed the same. Replayed the archived controls exactly on all 128 ordinary questions. Both new assistants started from the 76k bases. None of the 192 probes occurred verbatim in the lessons.

| Correct without → with 16 substitutions | Standard | Copy |
|---|---:|---:|
| Wants a refund, four phrasings / 64 | 60 → 62 | 26 → 63 |
| Same intent, money back / 64 | 64 → 63 | 64 → 64 |
| Happy and doesn't want a refund / 32 | 8 → 8 | 23 → 0 |
| Happy and doesn't want money back / 32 | 0 → 0 | 4 → 2 |
| Original mixed review questions / 32 | 27 → 27 | 25 → 27 |

Four products × four question frames per phrase. A request is evidence of dissatisfaction in this test, not proof in the real world. For “I've asked for a refund” the copy model went from 3 to 15/16 correct even though only “I want a refund” appeared in lessons. For “I love it. I don't want a refund” it fell from 10 to 0/16. **Transfer to a new verb, but not to a new meaning.** Training more synonyms with the same label taught a stronger word association. For future post-training, include both answers for the same salient words, with a reason to change the answer, and keep negated and affirmative scores separate. No change to the base mix.

### 22 December 18:00 UTC · Can we leave the copy head until post-training?

Loaded each 76k base exactly and added a fresh pointer: 66,113 weights at width 512, 82,625 at 640. Updated the whole model on the identical 512 basic batches. Confirmed identical starting trunk tensors, lesson hashes, questions and unmodified base and control files. These were isolated experiments, not changes to the original assistants.

| Basic assistant | Find city / 32 | Both answers when person changes / 64 | Both when person stays / 64 | Repeats first answer on a switch / 64 |
|---|---:|---:|---:|---:|
| Standard | 23 | 2 | 41 | 62 |
| Standard, late pointer | 22 | 13 | 28 | 44 |
| Wide paired | 28 | 26 | 39 | 29 |
| Wide paired, late pointer | 18 | 2 | 27 | 55 |
| Standard, pointer throughout | 30 | 39 | 50 | 25 |

The late pointer made standard switch more often (+17.2 percentage points correct [3.1, 32.8]) but it cost 13 successes when the person didn't change. On wide it cost 37.5 points [23.4, 53.1] on switches alone. Only the pretrained pointer solved all eight conversations for any scenario pair (4/16). **Don't assume we can add the pointer after pretraining.** This doesn't rule out a wide model pretrained with one.

Resumed the original 104k schedule at update 40,292 at 17:59 UTC, after the saved 40,291. Two-hour validation: 3.3341 with pointer vs 3.3714 hierarchy and 3.4205 standard. At that point the pointer led every source against standard. Its sample mixed up Nottinghamshire, Manchester and Dorset. The loss lead is not evidence of reliable prose.

### 22 December 18:17 UTC · Planning a larger-GPU comparison, not launching one

Read all seven current 32K manifests and checked the file lengths of 856 training and eight validation shards. Including manifests and tokenizers, **114,660,844,728 bytes (106.79 GiB)**. Train contains 55,919,651 rows of 1,025 uint16 IDs. The last token is shared with the next row. A physical pass gives 57,261,722,624 prediction positions at 1,024 or 44,735,720,800 at 800, before filtering Wikipedia citations. These are positions, not necessarily distinct text.

| Source | Share of updates | Stored training targets, billions | Total training needed to use each row once at 1,024, billions |
|---|---:|---:|---:|
| Wikipedia | 15% | 17.60 | 117.34 |
| Q&A | 3.6% | 1.41 | 39.29 |
| FineWeb | 28.7% | 11.00 | 38.31 |
| arXiv | 16.5% | 6.91 | 41.87 |
| YouTube | 14.6% | 5.16 | 35.37 |
| PrimeIntellect maths | 0.5% | 0.40 | 80.45 |
| Swallow maths | 6.1% | 4.22 | 69.14 |
| FineWeb-Edu | 15% | 10.56 | 70.39 |

Each source has its own shuffled epoch. A nominal 57.26B at current weights covers about 45.44B different stored positions. The sampler, not insufficient storage, explains repeats. First shard per source plus validation and metadata: 1,100,350,578 bytes, enough for ~234M positions at the mix limit **if** we switch to a shuffled shard schedule. Current code requires the whole pack at startup. Moving to 2K or 4K needs joined windows with the shared boundary included once, not a different tokenizer.

At 18:16 UTC [Vast](https://docs.vast.ai/guides/instances/pricing.md) quoted $0.743/h for a verified UK 5090 with 180 GiB, vs $0.503/h for a UK 4090. The former needs ~1.48× the throughput to win per dollar, excluding [transfer and staging](https://developers.cloudflare.com/r2/pricing/). These are temporary offers, not timings. Proposed first budget: **1B per candidate** at 1,024, reassess at equal exposure, continue the better to 5B and consider 10B. This is an evaluation plan, not a claim of optimality. [Chinchilla](https://arxiv.org/abs/2203.15556) varied *model size too* at fixed compute. [Sardana et al.](https://arxiv.org/abs/2401.00448) found gains well beyond that regime when the model must stay small, with diminishing returns. Our repeated core also does more work per trainable weight. Measure 4, 8 and 16 sequences per update rather than maximizing batch size. No external compute or storage provisioned.

### 22 December 18:29 UTC · Fitting the comparison on small interruptible disks

Two UK A100 PCIe bid offers had 80 GB of VRAM but only 65.5 and 71.75 GB of allocatable disk. At 40 GiB the quotes started at $0.144/h and $0.221/h, before transfer. The lower quote reported zero effective CPU cores and DLPerf 5.4 vs 127.5. Could be incorrect reporting. Benchmark before relying on it. [Vast can pause and later resume a bid instance](https://docs.vast.ai/guides/instances/choosing/instance-types.md); retaining its disk is not an off-machine backup.

A simpler option than changing the sampler: draw a common 5.1B-position subset without replacement, proportional to the training mix, preserving validation data. Round each source up to a multiple of 256 rows. That takes 80 standard training shards, **10,212,608,000 bytes**. Checked the existing 1,000-update schedule with batches 4, 8, 12, 16, 24 and 32 through the first validation boundary at or after 5B. No source would have to repeat. The extra 0.1B covers rounding, not unlimited extension. A compact pack must be fixed before the first update because resume checks the manifest identity. This is sizing, not a newly sampled dataset.

`pretrain-latest.pt` was 644,750,405 bytes for the standard 104k trial. It includes optimizer, scaler, RNGs, progress and source-cursor inputs. The 214,901,943-byte best file is **not** an equivalent recovery point. At the quoted $0.00390625/GB outgoing rate, copying the full latest every five minutes would cost roughly $0.03/h. A portable run needs verified off-host generations, an exclusive active writer, automatic restore with matching data, batch and schedule, and an actual remote interruption drill. No rental or cloud changes.

### 22 December 18:45 UTC · Copy at the midpoint: recall versus selection

The 104k copy schedule reached 52k. Compare the three half-schedules after 157–161 active GPU minutes. Same seed and probe sets. Hierarchy saw 1.875× the updates. Lower losses are better.

| Development result | Standard | Copy | Hierarchy |
|---|---:|---:|---:|
| Validation loss | 3.3217 | **3.2490** | 3.2960 |
| Suffix loss with 256 tokens of context | 2.910 | **2.843** | 2.889 |
| Loss on absent targets in long passages | 5.712 | 5.850 | **5.645** |
| Exact LAMBADA last words / 4,869 | 529 | **776** | 677 |
| Of those, answer word not already present / 826 | 2 | 3 | 6 |
| SciQ with question and passage / 884 | 592 | **741** | 609 |
| Same passage, remove question | 624 | **742** | 643 |
| Two competing passages: both questions right in both orders / 367 | 53 | 7 | **71** |
| After 512 assistant updates: direct / both turns / city / review, each of 32 | 8 / 26 / 16 / 23 | **9 / 32 / 26 / 25** | 7 / 30 / 16 / 21 |

Copy's 247 additional story completions over standard include 246 with the answer already present. Nevertheless it got 310 right that the phrase lookup missed. On the long passages, the paired loss difference vs standard was −0.093 [−0.115, −0.073] overall but **+0.138 [+0.097, +0.181]** on absent targets. This isn't a blanket improvement at prediction.

The science contrast is the sharpest warning. Under two plausible answers the average advantage supplied by changing the question was 0.29 nats with copy, 1.22 standard and 1.37 hierarchy. The best raw answer finder was the least responsive to the question. Yet after a small amount of teaching, copy got 10/16 city pairs right on both variants, vs 0/16 and 1/16. The same test at the early readout gave it 0/16. Keep testing both the base and its capacity to learn from instructions. None got any open direct question exactly right. The copy sample continued “Geckos” with “10 mins” and repeated the sleeping bag in the packing list.

### 22 December 18:46 UTC · Staging the actual 32K packs

Verified the content of all 878 local files, the pack fingerprint against the 52k checkpoint and the seven copies of the tokenizer. Staging only these files in a private R2 Standard bucket in Western Europe. No checkpoints, credentials or generated assistant data. The first validation and full training shard both matched SHA-256 after download. The transfer checks ETag and size, skips verified objects on resume and holds manifests until every referenced file is present. This changes neither the running sampler nor the training data.

### 22 December 19:10 UTC · Training paused

At 186.6 active minutes, the shared comparison point at update 60,000 for copy, validation was 3.2035 vs 3.2604 for standard and 3.2487 for hierarchy. Copy led on all eight sources. Over the preceding 30 active minutes the losses were falling by 0.111, 0.129 and 0.101 nats/hour respectively. The standard run was closing some of the gap. Don't extrapolate these slopes past the end of the learning-rate decay.

Paused at Will's request. The last copy checkpoint is `read-copy-decay104000-s42-b3/pretrain-latest.pt` at 60,605 updates (145,452,000 nominal positions, 22 skipped attempts). Verified the model, optimizer, scaler and CPU/CUDA random state are present, the pack fingerprint matches, and the training process released the GPU. No change to the comparison budget or the data cursor. No confirmation scores opened.

For a separate context check after selection, fixed 128 uninterrupted 4,097-token excerpts: 32 each from arXiv, FineWeb, YouTube and Wikipedia, seed 831524. Excluded all four rows of any excerpt overlapping a sampled row through 195k steps. Sample SHA-256 `e9e4c27cff17d8b8e664b3975e6197c4114c63b80d796173502ab10d54e769fc` (int64). Compare the same final 128 targets at 800, 1,024, 2,048 and 4,096 with unchanged weights, including a mismatched prefix beyond 800. Count gains on tokens mentioned only far away separately from costs on new tokens. No GPU work during the pause.

### 22 December 20:00 UTC · Freeze the architecture shortlist

Chosen before opening any confirmation results. Recomputed the front table from the matched 76k files while training was paused. The starting model at the same step scored 3.2071 loss, 530 story completions and 15/32 city questions. The biggest gain over it was remembering supplied material, **not** inventing sensible new items. In the Mammals example none of the four samples from either candidate started with a new correct item, even after fixing the trailing-space token boundary. A model can keep drawing bullets while losing the subject.

**Why not use the faster hierarchy?** Its advantage early in training was real. But in the completed 315-minute comparison it took 195k updates versus 104k and still trailed standard on loss (3.1373 vs 3.1265). When asked to reproduce four items after a gap, it recovered the first one on 33/128 trials vs 66, all four on 1 vs 17. It did better on some other measures, including 668 vs 581 story endings. The four-block wide model found 28 cities at 76k and got more tool calls right, but it trailed standard on prediction and both candidates on repeating the pattern after a gap. None is ruled out for every task.

**Why spend a slot on the pointer?** It costs 66,113 weights and 1.8 extra active minutes in the matched run. Adding it only at adaptation time did not reproduce the pretrained result. Copy's strength persisted at the midpoint of the longer schedule with the same seed. Its risk is just as repeatable: it favours the presence of an answer over its relevance to the question. With both facts present the standard model is the stronger generalist. Even standard only solved 17% of strict competing-passage groups. The 512-update copies answered 27 vs 25/32 review questions. With the exact uppercase instruction, simply reversing label order took copy from 33 to 23/48. Don't confuse syntactically valid output with understanding. Exact calls to unseen tools were only 6 and 10/228 after 6,000 dedicated updates.

**Next comparison:** same 32K tokenizer and eight-source stream, same global batch in scored targets, two passes, train from scratch at 1,024 on the larger GPU. First checkpoint comparison by 1B nominal targets per model. Keep the option to continue; don't reuse a decay schedule that bottoms out before the intended comparison. Record sustained targets per dollar, broad loss, new versus repeated answers, fresh topical items and simple assistant transfer at matching exposures. Reassess whether to go to 5B or test a late context extension. No paid instance launched. The longer copy schedule was interrupted, so its 60,605-step checkpoint is not a substitute for a completed equal-time comparison.

### 22 December 21:24 UTC · Private corpus verified, training remains stopped

The private R2 Standard copy is complete: **878 objects, 114,660,844,728 bytes**. The prefix `packs/32k-ctx1024/12f69c81fda0da23d2fb8ace4881c47149734504ab21ef87033b32ef14e0d1aa/` identifies the same pack as the paused checkpoint. The seven directories retain their original names and layout. Western Europe is a placement hint, not a UK residency guarantee.

- Started with two real shards. When a login expired mid-upload, verified 314 existing objects and resumed without rewriting them. The next expiry was handled automatically. Published the seven manifests after checking all 871 other keys.
- Compared every remote key, byte count and single-part ETag against the local inventory. Downloaded the seven manifests, a tokenizer and four binary shards, including the interrupted FineWeb shard, and verified SHA-256. Rechecked that public access is off. No remote GPU or public dataset endpoint.
- Separately, scanned the actual seed-42 window order for overlap with the reserved text, without running any model. Of 71,974 sampled 16-token spans, matches flagged two science passages at 76k and three by 104k. None flagged the 5,153 story texts or 399 long-enough questions. This misses paraphrases, short questions and matches between scan offsets. Saved the exclusion masks. This is a data check, **not** a held-out model score.

The GPU pause extends beyond the original four-day window. The recommendations use the matched development runs above. No claim about the unfinished 104k copy endpoint, held-back English grammar, conversational reading or instruction transfer. No automatic restart scheduled.

## After the four-day study: choosing hardware for the finalists

### 22 December 23:16 UTC · Fastest updates versus fastest learning

**Question.** Does a faster GPU or a bigger batch get us a better model sooner? We rented one verified European host per GPU on Vast.ai. All four were destroyed. Reported charges for this test were **$1.087**, including $0.156 for transfers. These were disposable runs from scratch, not continuations of either candidate. No production run started.

**Method.** `read-base` (53,678,525 parameters) and `read-copy` (53,744,638) used two passes, the 32K tokenizer and 1,024-token contexts. We staged the first 2,560 shuffled rows per source from the seed-42 pack order and 60 fixed validation rows per source. No full pack or existing weights were sent. There were 116 measurements across resets, 31 with validation and a durable local model + AdamW save. None reused a row within a run.

Count only unmasked targets from completed updates. Include batch assembly, Wikipedia citation masking, transfer, forward/backward, loss checks, fused AdamW and GPU synchronization. Exclude setup, validation and saves from training throughput. At batch 8 each model got five warmup updates then four blocks of 32 updates: **1,046,353 scored targets** per measurement. The cost column uses the quoted GPU plus 35 GB disk rate during active base training, not a complete job bill.

| Host | $/h | Base targets/s | Copy targets/s | Base $/B |
|---|---:|---:|---:|---:|
| RTX 4090, 450 W, Germany | 0.436 | 83,587 | 82,425 | 1.450 |
| RTX 5090, 600 W, Bulgaria | 0.673 | 120,293 | 119,171 | 1.554 |
| A100 SXM4 40 GB, 400 W, Sweden | 0.543 | 68,576 | 67,618 | 2.200 |
| H100 SXM 80 GB, 700 W, Czechia | 2.700 | 131,684 | 128,871 | 5.695 |

**What changed throughput.** These were one-off variants in the benchmark, not changes to the local RTX 2080 trainer.

- PyTorch 2.15.0+cu132, native windowed attention and global SDPA, captured forward/backward, BF16 autocast with FP32 weights, residuals and optimizer state. Extending autocast to attention output and SwiGLU down projections took the 5090 from 107.7k to 121.2k at eight rows. On A100, allowing TF32 on the FP32 path was slightly faster than extending autocast (70.0k vs 68.6k).
- On the 5090, ten rows gave 132.0k base / 130.4k copy with 12.35 / 12.43 GiB allocated. Twenty rows fell to 119.5k base. The 4090 was near its peak at 6–10 rows. On A100 even 24 rows with TF32 reached only 77.9k. H100 reached 162.3k / 159.9k at 48 rows, using 58.11 / 58.52 GiB. Filling memory was not a useful goal.
- Accumulating two groups of four cut base allocation from 9.94 to 5.32 GiB at the same effective batch of eight but slowed the 5090 to 109.3k. Pinned transfers alone, forcing FlashAttention and separately capturing AdamW bought little. Delaying loss synchronization took the 5090 to 134.4k at ten rows and H100 to 163.7k at 48 in short trials. Keep the immediate finite-loss check. Chunked linear cross-entropy on A100 saved up to 2.21 GiB at eight rows but slowed both models.

**Learning at equal exposure.** Same seed, same 8,369,318 scored targets (8,388,608 positions including warmup), same linear warmup over 4M positions then hold. To preserve exact order, choose a source every 16 rows and split that block into updates. The 16-row run accumulated two groups of eight. Scores are mix-weighted validation loss, lower is better.

| Rows/update | Updates | Base 3e-4 | Base 6e-4 | Copy 3e-4 | Copy 6e-4 |
|---:|---:|---:|---:|---:|---:|
| 4 | 2,048 | 5.247 | 5.178 | 4.585 | 4.448 |
| 8 | 1,024 | 5.392 | 5.250 | 4.736 | 4.569 |
| 16 | 512 | 5.560 | — | — | — |

At 6e-4, four rows beat eight on **all eight sources for each model** (base on the 4090, copy on the 5090). A separate H100 base comparison grouped 20 rows at a time: four beat ten, 5.171 vs 5.329 on 8,172,993 identical targets. More updates helped early. This does not show that the higher rate stays stable over billions of tokens, or that a lower copy loss means better conversation.

**Learning at roughly equal time.** Restored the normal source schedule, one source per update, base at 6e-4. On H100 in 49.8–50.5 timed seconds, batches 4 / 10 / 48 scored 5.256 / 5.330 / 5.928. On the 5090 in 43.7–43.9 seconds, batches 4 / 8 / 10 scored 5.498 / 5.629 / 5.499. Four and ten effectively tied on the 5090 despite ten processing 24% more targets. Different endpoints see different rows; these short, single-seed comparisons cannot rank long-run quality.

**Proposed follow-up, not launched.** Start both on a 5090 at four rows per update, no accumulation, about 107k / 106k targets/s. Treat 6e-4 as a candidate, check stability early and revisit batch 10 against batch 4 at a later checkpoint. Compare at 250M, 500M and 1B scored targets each before extending either. Use held-out loss, fresh pattern continuation, grounded answers and transfer to unfamiliar tools rather than choosing by throughput alone.

At these rates, two sequential 1B jobs project to **5.3 hours** including validation every 20M and local saves every 10M. A full 114.66 GB download once on a 180 GB host plus checkpoint uploads every 50M projects to **$4.50** for the pair at this quote. An exact pre-shuffled prefix shared between both jobs could reduce that to **$3.78** on 35 GB. Neither estimate measures startup, network stalls, interruption recovery, evaluation beyond validation or R2 storage. The prefix is a proposal, not a file already prepared.

### 23 December 00:21 UTC · Can we lose a spot GPU without losing the run?

**Decision.** Keep `read-base` and `read-copy` as the two trainable architectures. Both have a two-pass core with attention residuals. The second adds a 64-channel pointer to earlier input tokens. Removed the other experimental paths from training and scoring. The existing 76k snapshots loaded with identical parameter names, shapes and optimizer order. The separate frozen 800-token release still packages from its original checkpoint.

**Method.** Used an isolated 33.24 MB R2 pack with real training and validation rows from all eight sources. Trained on verified interruptible RTX 4090s and 3090s with BF16, four rows per update, 1,024 positions per row and the proposed warmup to `6e-4`. These short runs tested recovery, not which model is better. The production corpus stayed in place. Its seven manifests and 878 object sizes matched the expected 114.66 GB pack.

- **Graceful stop:** asked a running `read-base` worker to stop after its first publication. It finished update 20, saved 81,721 scored targets and released the GPU. A separate history-only fetch recovered the same curves.
- **Forced interruption:** cut SSH during publication of `read-copy` update 200. R2 still pointed at update 1. The dashboard discarded speculative reports, the controller confirmed removal of the French 3090, then rented a different 3090 in Austria. The replacement restored the optimizer, verified all 32 files and republished update 200. The original 4090 and final 3090 both reached **817,418 scored targets** at LR `0.00012288`. Mean training loss over updates 101–200 was 6.84732 versus 6.84737. The cursor matched, not every floating-point result.
- **Recovery checks:** fetched and hashed the latest and best files independently. Compared local and restored SQLite data, including the weighted validation average, all eight sources, learning rate and throughput. Exercised the charts in a terminal. An incomplete upload, stale writer or incompatible recipe could not advance the run. A wrong SHA-256 stopped the restore.

**What broke.** Repeating a market search sometimes hid the offer just chosen. We now select immediately before bidding and verify the resulting contract. Concurrent inventory reads returned invalid JSON; the independent guards reclaimed the rentals. We enabled [Vast's retry backoff](https://docs.vast.ai/cli/rate-limits) for reads only. Losing SSH during setup can precede a status change at Vast. Reproduced exit 255 and verified cleanup before the next bid. An unconfirmed purchase blocks further bids while the controller reconciles its unique label.

**Cost and limits.** At 00:23 UTC Vast reported **$0.164** across nine test instances, including setup, failed starts and transfers. No rentals remained. Removed the disposable R2 data, checkpoints and local test runs. We forced transport loss, not a marketplace outbid. We did not benchmark a full-pack download or start production training. A hard loss can still cost up to 12,500 updates (51.2M positions) between durable saves. Keep the controller online. See the [launch and recovery instructions](src/waltzer/docs/remote-training.md).

### 23 December · First full-pack 5090 launches

Aim for 244,100 updates per model (999,833,600 nominal positions), starting
from scratch with the same 32K tokenizer, 1,024-token context, four rows per
update and eight-source mix. The three interruptible `base-01` hosts lost
SSH during transfer, after verifying 48, 128 and 16 of 878 objects. No Base
updates completed. `copy-01` staged the full pack and sustained about 104k
scored targets/s. Its last reported step was 23,400 but R2 had only committed
12,500 (51.2M positions). Use that checkpoint, not the later provisional loss.
Vast billed $0.155 for Base and $0.489 for Copy across four removed rentals.

These disconnections do not establish that the hosts were outbid. Try
explicitly approved on-demand leases to remove auction interruptions from
the comparison. No change to the data, training recipe or validation set.

### 23 December · Restoring Copy on demand

The first on-demand Copy worker stopped during setup. One `URLError` opening
a FineWeb shard ended the entire download after 352 verified objects. The
old message did not identify the underlying connection error. The R2 pointer
stayed at 12,500. Allow two more attempts to open a GET on temporary DNS,
connection, rate-limit or server failures. Do not retry a partial body, a
failed checksum, an authorization error or a checkpoint PUT. This protects
the work already done on the same disk without changing training.

### 23 December · Start a replacement before the pack finishes downloading

The first three Base hosts disappeared during setup. Rather than store a
second copy in sampler order, let each new worker draw uniformly from the
verified windows of the scheduled source as its pool grows. The first wave
includes one random file per source. Early files have more chances to be
sampled, and replacement workers won't reproduce the same rows. The source
mix, validation examples and optimizer schedule stay fixed.

Two local starts using real pack files reached the training data threshold
with **8 of 856** training shards each. The eight first files differed
between starts. Each needed 1,074,790,400 training bytes plus 25,560,178
startup bytes, excluding checkpoints and runtime setup. The newly arrived
second FineWeb file supplied 49.94% and 50.34% of 50,000 draws. With the
small Q&A tail and a full shard, the tail supplied 7.09% (expected 7.06%).
All 480 validation windows and targets matched the local loader on the 2080.
A wrong manifest, a bad file digest and cancellation exposed no invalid
rows. These were loader checks using local transfers, not a timed Vast run.
The two on-demand workers already training kept their original sampler.

### 23 December · Overlap remote checkpoint uploads with training

On the two Lithuanian 5090s, the first complete R2 publications paused the
trainer for 137–158 seconds per 860 MB generation. Between uploads, 12,500
updates took roughly eight minutes. This spent about a quarter of elapsed
time on publication. The GPU can work on the next batch once the local
save is complete.

For subsequent launches, keep one publication in flight and freeze both
the saved files and their matching metrics. A slow upload can delay the
next publication or Stop. A hard interruption can discard more than one
interval's worth of provisional progress. The two active runs kept their
original synchronous worker. No distributed run or measured speedup yet.

### 23 December · Base and Copy at one billion positions

Both runs reached update 244,100: **999,833,600 positions, 997,615,225
scored targets** each after the Wikipedia citation mask. Neither skipped an
update for overflow. The best and last scheduled validation was at 240,000,
not the final save. Both used the same 480 held-out windows.

| Run | Validation loss | Q&A | Wikipedia | Wall targets/s, updates 100k–244.1k |
| --- | ---: | ---: | ---: | ---: |
| `base-01` | 2.97984 | 3.38225 | 2.43075 | 80,990 |
| `copy-01` | 2.93185 | 3.33051 | 2.38238 | 79,262 |

Copy won on all eight sources, a 4.7% reduction in aggregate perplexity.
The wall rates include the old synchronous checkpoint pauses. Keep Copy as
the first candidate for further training. We still need generation and
assistant comparisons: lower next-token loss alone does not prove either.

Verified each R2 generation's latest, best and history sizes and checksums,
and checked the restored history through the final update. Both 5090s were
released. At 13:20 UTC Vast reported $2.668 for Base and $3.158 for Copy
including prior attempts.

### 23 December · Can cheap GPUs train one Waltzer together?

Tested [independent replicas](design-log/2026-12-23-waltzer-independent-gpu-replicas.md)
on `read-base`. Each GPU runs AdamW on its own four-row batches for 500
updates. Average the changes from the last common model, then use Nesterov
momentum (0.9, outer LR 0.7) to update that model. Keep the private AdamW
states. The RTX 2080 calculation matched PyTorch SGD with Nesterov through
a momentum restore without moving the parameter buffers.

The first three-card trial stalled sending the 107 MB average back through
the workstation. After about eight minutes the two Swedish cards had received
only 34–35 MB each. No checkpoint advanced. Switched to local files for
co-located ranks and temporary R2 objects for other machines. Each machine
sums in FP32 in rank order. All must agree on the resulting FP16 average.

| Layout | Scored targets | Wall targets/s | Median slowest exchange | Validation loss |
| --- | ---: | ---: | ---: | ---: |
| `fleet-local-01`: 2× RTX 4000 Ada, one interruptible host | 20,433,443 | 55,157 | 2.8 s | 4.64872 |
| `fleet-pilot-01`: 2× RTX 4070 Ti Super and 1× RTX 5080, two on-demand hosts | 30,646,065 | 71,502 | 51.2 s | 4.58513 |

Five rounds each, timed from the start barrier through the last report.
Includes validation and waiting for peers, excludes provisioning and draining
the final upload. Verified one downloader and two active trainers on each
dual-card host. Training started before the entire pack arrived. The different
GPUs and network links mean this is not a controlled hardware comparison.

**Learning per token is the problem.** At 20,435,219 targets single-GPU
Base had already reached 4.10904, versus 4.64872 for the local pair at
almost exactly the same count. The pair had half as many sequential updates
and only five shared updates. Warmup advanced per replica, and each drew
from a growing shard pool rather than the full pack. This doesn't isolate
the cause. Before a longer DiLoCo run, compare shorter merge intervals
on one host with the same sampler and warmup budget. Wider intervals could
raise throughput across hosts while making learning per token worse.

**Recovery.** A spot host lost SSH during staging. The R2 pointer stayed
at 2,500. Restored the three private checkpoints on separate 4090, 5080
and 3080 machines, verified identical weights and outer momentum, then
requested Stop during training. All finished at update 3,000 (36,776,112
targets, validation 4.40583). This round's longest exchange was 93.4 s.
Verified both pilot histories, model files and optimizer objects. No temporary
exchange files or rentals remained. This exercised a fresh lease after
interruption, not automatic replacement of a lost fleet member.

[Vast's minimum bid](https://docs.vast.ai/host/optimization-guide.md) is a
floor. Quote an extra $0.001/hour per machine within both price ceilings.
The contract check also encountered a disk-total rounding difference of one
floating-point increment. Allow that difference only within the hard cap.
At 13:20 UTC Vast reported **$1.24 of the $3 pilot budget**, including failed
starts and transfers. The two pilot generations occupy 4.73 GB in R2.

### 23 December · Select the copy head for Waltzer v1.1

The [matched 5090 runs](#23-december--base-and-copy-at-one-billion-positions) settled the architecture choice. Use the 53,744,638-parameter model with a 64-channel pointer and the shared two-pass core. [Waltzer v1.1](src/waltzer/README.md) now means that model across local and remote training, scoring, post-training and exports. The 800-token research snapshots remain useful for evaluation, not as 1,024-token release checkpoints. This is a selection, not another training result.

### 23 December · Separate GPU scaling from optimizer changes

The [fleet trial](#23-december--can-cheap-gpus-train-one-waltzer-together) changed the update rule and the amount of data seen per merge. For a cleaner comparison, [single-host training](design-log/2026-12-23-waltzer-single-node-ddp.md) can now split one global batch across GPUs and synchronize gradients every update. Keep four rows total for the first one-versus-two comparison. Check loss at matched updates and measure end-to-end time and cost, including staging, validation and saves. No synchronized GPU result yet.

### 23 December · Remove Wikipedia references before packing

[Future packs](design-log/2026-12-23-waltzer-wikipedia-packing.md) remove complete numeric references before tokenization. This should replace ignored padding with more training text and avoid rescanning rows at every update. Keep the original packs and validation streams for existing comparisons. No corpus regenerated and no speed gain measured.

### 23 December 2026 · Long contexts without a square copy matrix

A single 32,768 × 32,768 FP32 score matrix takes 4 GiB per sequence.
The copy head only needs the probability assigned to the target (summed over
all matching positions) and to the sink. We now accumulate those two values
over causal tiles and recompute tiles during backward. This keeps the same
copy distribution and learned weights. It saves memory, not quadratic work.

On the RTX 2080, the tiled probabilities matched dense PyTorch to within
1.2 × 10⁻⁷ through 1,024 positions. The largest absolute gradient difference
was 6.11 × 10⁻⁵ in FP16. The mixed vocabulary/copy loss, ignored labels
and CUDA Graph replay also matched. At longer lengths I compared selected
queries, including tile boundaries and the last position, and their gradients
against dense rows. With one FP16 sequence, peak additional PyTorch allocation
for the copy operation and its backward was 4.44 MiB at 16K and 8.88 MiB
at 32K, excluding inputs. This says nothing yet about full-model throughput,
VRAM for the vocabulary loss, or long-range recall. BF16 kernels compiled
for Ampere and Blackwell but were not run on those GPUs.

Repacked all eight frozen streams with the same 32K vocabulary into
32,768-target rows. Wikipedia training text had numeric citations removed
before tokenization. Validation stayed uncleaned. The new pack
`c803c30ab3f6923aa2298bc53d93f32d49406a3eb681d40082d17aeca7b65c38`
has 56,988,139,520 training targets and 4,816,896 validation targets.
Of the 273,583,104 fewer training targets, 273,496,064 came from the
Wikipedia change including its tail. The other seven streams dropped
87,040 trailing targets combined. All retained validation tokens matched
the originals. A sample of 179 Wikipedia documents matched the cleanup rule.

The default model still sees 1,024 positions. Verified on both splits that
a 16K run gets two windows per stored row, with a shared boundary token
and no duplicated targets. Training shards hold at most 256 rows (about
16 MiB), so a host can start with one verified shard per source and share
further downloads across workers. See [data](src/waltzer/docs/data.md) and
[remote training](src/waltzer/docs/remote-training.md). No model was trained.

### 23 December 2026 · How much does a larger input window cost?

The goal is to accept more input, not to assume a longer window improves
recall. We tried the 53,744,638-parameter model with tiled copy, the same
tokenizer and the same 32K pack. These were short speed and capacity trials,
not quality runs. No weights or optimizer states were kept.

**Method.** On Vast, each shape started from seed 42 in a fresh process.
The input fixture contained 64 training rows from the source schedule and
one held-out row per source (NumPy seed 20805090). At matched update sizes
we scored the same shifted targets, changing only where the context reset.
We timed 6–12 updates after 3–4 warmups, including CUDA Graph replay, BF16
autocast and fused AdamW. Rates exclude installation, capture, validation
and checkpoint I/O. Peak is PyTorch **reserved** memory including capture
and one validation batch per source, not total board usage. The allocator
caps were 30,144 MiB on the 5090 and 22,848 MiB on the 4090.

**5090, standard trainer.** In a 25-configuration sweep, 16,384 targets
per update was fastest at each length below. More rows sometimes fit, but
20,480-target updates slowed down and 24,576 hit the cap. At $0.652/hour,
1B training targets cost about $1.45 at 1K and $1.82 at 16K before overhead.

| Context | Rows/update | Targets/s | Change from 1K | Peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 16 | 124,540 | — | 22.3 |
| 2,048 | 8 | 122,218 | −1.9% | 22.3 |
| 4,096 | 4 | 118,125 | −5.2% | 22.3 |
| 8,192 | 2 | 110,562 | −11.2% | 23.3 |
| 16,384 | 1 | 99,443 | −20.2% | 25.4 |

32K failed at capture, even at batch one. The GPU can hold the weights
easily. Saved activations and the final vocabulary scores are the problem.

**Separate the memory costs.** On a second 5090, we held context at 16K
and batch at one for all four comparisons. Chunking means scoring **512
positions** at a time against the **entire** 32,768-entry vocabulary,
recomputing just those scores for backward. Checkpointing here means
recomputing intermediate activations for gradients, not saving a run
to disk. These are experimental training paths, not inference requirements.

| Training path | Targets/s | Peak GiB | Throughput lost |
| --- | ---: | ---: | ---: |
| Standard tiled copy | 96,503 | 25.4 | — |
| Chunked loss only | 93,375 | 16.7 | 3.2% |
| Recompute all blocks only | 76,381 | 12.5 | 20.9% |
| Both | 74,814 | 4.2 | 22.5% |

Chunking alone saved 34% of peak memory. At 32K it wasn't enough. We tried
recomputing just the residual reads, convolution blocks, local attention
blocks and combinations, with 512-, 2,048- and 4,096-position loss chunks.
Some variants finished updates but failed validation. The fastest 32K
configuration that passed both phases recomputed residual reads and the
first loop pass's convolution blocks, with 512-position chunks: **69,462
targets/s at 26.1 GiB**, 20% faster than recomputing everything with the
same loss chunks (57,860/s at 7.2 GiB). Recomputing all convolution blocks
instead of the reads and selected convolutions gave 67,912/s at 20.9 GiB.

**4090, 16K, batch one.** Standard training ran at 61,190/s but ran out
of memory in validation with the graph resident. We checked that training
could actually resume after each successful validation.

| Change | Targets/s | Peak GiB | Free after resuming |
| --- | ---: | ---: | ---: |
| Chunk validation only | 61,063 | 22.3 | 431 MiB |
| Release the graph for validation, then capture it again | 61,130 | 21.4 | 1,519 MiB |
| Chunk training and validation | 58,614 | 16.7 | 6,123 MiB |
| Chunk and recompute all blocks | 47,633 | 4.1 | 18,941 MiB |

Recapture added about 1.1 seconds on the next update. Chunking both phases
cost 4.2% of training throughput, but left much more room for other work.
At 8K, batch one, the standard path worked at 73,227/s and 13.1 GiB.

**2080, FP16.** With 4,352 MiB available to PyTorch, normal training and
validation passed at 2K, validation failed at 2,560 and warmup failed at
4K. Full recomputation and chunking reached 16K at 9,190/s and 4,220 MiB.
On two 1K batches, the experimental path matched the stock per-token loss.
Relative gradient L2 differences were below 0.00036, not bitwise identical.

**Takeaway.** 8K is the inexpensive step up. 16K is practical on a 5090
without extra changes. A 4090 needs a validation strategy at that length.
32K takes a deliberate trade of compute for memory. These numbers do not
measure convergence, sample quality, or browser inference. The four Vast
leases, including an interrupted spot attempt, were destroyed. The posted
charges totaled $0.241 including storage and transfers.

## 23 December · The main 8K run

`w11-8k-01` is the incremental v1.1 base run, not a continuation of the
short 1K-context trials. It uses the 53,744,638-parameter copy model, two
passes, one 8,192-token window per update and the new 32K-row pack. Each
row supplies four windows. Warm up over 4M positions, then hold the
learning rate at 0.0006. Compare fixed validation samples **within** this
run. Changing the pack and context changes which text gets scored.

**What counted as saved?** The first interruptible worker reached about
3,800 updates but left only one in R2. We stopped a second one cleanly
at 40 and switched to on-demand. An interrupted FineWeb read then ended
the first on-demand attempt before it could publish again. A local save
at 2,500 didn't survive losing the host. None of the discarded steps
count towards the totals below.

The shard matched the local pack. We reproduced a timeout after 4 MiB
and verified that a fresh download passed the original hash. On an
isolated 2080 run, three failed background downloads led to a final save
at update 204, followed by the error. This avoids silently training on
an incomplete corpus. The next on-demand 5090 resumed from 40, verified
all 6,796 shards and sustained about 104,000 targets/s including validation
and saves. We restored the R2 history at 12,500 and 62,500 and matched
all eight sources and the combined loss against the live history.

**Can it use a changed fact?** We tested frozen base weights on the 2080
without assistant lessons. At 286.72M tokens, the model matched 35 of 48
unseen words to the right heading, yet none of eight continuations of
`Mammals: Cow, Monkey` began with a new mammal. In 384 list-recall cases
it copied at least one complete item 137 times and all four zero times.
Recognising a category, extending a list and repeating a list are different
tasks. See the [list and recall protocol](src/waltzer/docs/evaluation.md).

| Development probe | 286.72M | 409.60M |
| --- | ---: | ---: |
| Validation loss | 3.0150 | 2.9448 |
| Read a person's count from two stated counts / 104 | 54 | 73 |
| Both people right in the same story / 52 | 2 | 21 |
| Give or take, correct first number / 104 | 0 | 0 |
| Bare addition or subtraction, correct first number / 26 | 0 | 0 |
| Both everyday outcomes preferred, Q&A / 16 | 0 | 0 |
| Both everyday outcomes preferred, plain prose / 16 | 0 | 1 |

For arithmetic we used all 13 positive pairs `a > b` with `a + b ≤ 9`
and `a - b ≠ b`. Neither correct result is an input. Four sets of names
and objects give 52 matched stories. Change giving to taking, keep the
numbers fixed, and let the model complete a stem such as `Sally has `.
It copied one of the two numbers on all 104 prompts at both checkpoints.
At 409.60M it answered **5** whether John took two of Sally's five apples
or gave her two more. Plain prose instead of Q&A yielded 2/104 then 0/104.

For cause and effect, compare the summed log probabilities of two endings
under both conditions. Credit a pair only when the model prefers the
right ending **both ways**. At 409.60M one free sample said “The plants
will grow slowly” after watering a seed. Yet it preferred growth over
dormancy even for a seed stored completely dry. The single successful
prose pair contrasted a stone with a helium balloon. These are small
development diagnostics, not a test of a trained assistant or a reason
to stop pretraining.

## 23 December · Sampling at 8K on the RTX 2080

We timed the frozen 85,000-update weights on the local 8 GiB card. Each
row is the median of three warm, batch-one runs with 513 sampled tokens,
temperature 0.9 and end-of-document stopping disabled for equal lengths.
Timing includes sampling and UTF-8 decoding, not model loading or terminal
rendering. Steady speed excludes the first 33 tokens and graph capture.

| Weights and decoder | Prompt tokens | First token | Steady tokens/s | Whole request tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FP32 checkpoint with autocast | 16 | 30.9 ms | 112.2 | 110.7 |
| FP16 with fused QKV | 16 | 27.4 ms | 125.9 | 124.4 |
| FP16 with fused QKV | 7,679 | 104.5 ms | 125.4 | 121.4 |

Longer prompts cost more up front. With the same 8K cache, sampling
one more token cost almost the same. The first cold FP16 prompt took
1.38 seconds to produce its first token. PyTorch used an unfused RMSNorm
path for mixed input and weight types. This comparison changes both
weight precision and projection layout, so it doesn't isolate either
speedup. It says nothing about WebGPU or INT8.

## 24 December · What changed over five billion tokens

**Waltzer got better at predicting text and recognising categories. It
still struggles to choose between two facts in the prompt.** We ran the
same development prompts on frozen `w11-8k-01` weights on the RTX 2080.
No assistant training or changes to the model, sampler or data mix between
these measurements. Each column is the best validation checkpoint available
at that check, not necessarily the latest update.

| Base model probe | 1.024B | 1.966B | 3.072B | 4.096B | 5.325B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Update | 125,000 | 240,000 | 375,000 | 500,000 | 650,000 |
| Validation loss | 2.7927 | 2.7192 | 2.6844 | 2.6678 | 2.6579 |
| Passage continuation loss | 2.614 | 2.533 | 2.507 | 2.486 | 2.478 |
| Word most likely under the right heading / 48 | 44 | 45 | 46 | 47 | 48 |
| Copied all four remaining list items / 384 | 134 | 161 | 199 | 170 | 187 |
| Repeated four-token sequences in 24 samples | 3.85% | 0.96% | 3.77% | 2.37% | 1.63% |
| Give or take, correct first number / 104 | 0 | 0 | 0 | 0 | 0 |
| Both everyday outcomes preferred, Q&A / 16 | 1 | 0 | 0 | 1 | 1 |

**Why the list still drifts.** At 650k, all four literal continuations of
`Mammals:\n- Cow\n- Monkey\n- ` started with digits. When the final space
is a separate token the next token has a 54.6% chance of starting with a
digit before sampling. Only 0.45% of the probability comes from the copy
head. Letting the space join the next token without changing the visible
prompt gave “Terrier”, “Buffalo”, “Zebra” and “Red Cow”. The best run
continued “Zebra, Giraffe, Cow”, then left the list. The boundary matters,
but it doesn't keep the model on topic. One reptiles prompt accounted for
77 of the 84 repeated four-token sequences at 3.072B.

**Which fact gets copied?** When two lists started identically, the last
model completed the earlier list only 4/64 times versus 44/64 for the
later one. On the two-person count questions it gave the first person's
count in all 104 cases. Giving Sally two apples or taking two away both
produced “5 apples now”. The copy head assigned 71% of the probability
to prompt positions on average at the first digit of these word problems.
The vocabulary output alone also got 0/104 first digits right. This tests
two outputs from the same frozen model, not a model trained without copying.

**A good example need not stick.** At 4.096B, plain prose about a watered
seed ended in “grow” and a dry seed in “not be able to grow”. At 5.325B,
the watered version repeated “The seed will be a seed.” Before buying more
pretraining, compare how readily the 3.072B and 5.325B weights learn the
same short assistant lessons. Lower loss alone didn't settle that choice.

**Resume from 654,066, evaluate 650,000.** The budgeted lease stopped at
5,358,108,672 training targets, about 100 per unique parameter. Across
all four attempts Vast billed $9.60 of the $10 allowance. No rental remains.
The last ten validation readings had a median of 2.6589 versus 2.6628
for the previous ten. We stopped for cost, not a demonstrated plateau.
The R2 download verified both checkpoint hashes, all 489 AdamW moment
pairs and the combined and eight per-source histories. The best weights
are from the last scheduled validation, 4,066 updates before the final
optimizer save. Keep the same run ID and recipe for any continuation.

## 24 December · Tool calling after 5.325B tokens

**Question:** v1's lowest recorded validation loss came at 8,000 updates. Does that mean we should stop v1.1 there too?

I exported the FP32 weights from `w11-8k-01` update 650,000 (5,324,800,000 tokens, checkpoint `ca51b9bb0aad…`). [Tool preparation](src/waltzer/docs/tool-calling.md) re-encoded the original v3 conversations in order. Both JSONL hashes matched: 8,516,598 training rows and 10,600 validation rows from 12 separate schemas. The 32K tokenizer reduced the mean training row from 367 to 277 tokens. The longest row was 677 including its final target. This is an 8K model, **not an 8K tool-use test**.

On the RTX 2080 I kept the tool-only recipe: six draws per update, seed 42, scaled FP16 and a fresh fused AdamW warming to `3e-5` over 200 updates. Short backward passes share one denominator across all supervised tokens. An overflow retries the same rows. Only assistant targets need vocabulary scores, but the copy head still sees the whole prefix. The base and v1 run stayed separate.

The dashboard checks five examples per schema. For a second view, exclude those 60, then take 50 evenly spaced presentations per schema in file order. All 600 have one call. Supply `<ASSISTANT>` and suppress it as a prediction. Give credit for a complete call only if every greedy token matches through `<EXECUTE>`. Checking along the reference path works because the first wrong token already rules out an exact match. Alternate tokenizations can fail this test. **Arguments** supplies the correct name first and requires separators, values in order and the stop marker.

| Updates | Started a call /600 | Name /600 | Arguments given name /600 | Whole call /600 |
|---:|---:|---:|---:|---:|
| 1,000 | 566 | 208 | 61 | 18 |
| 2,000 | 579 | 226 | 96 | 36 |
| 4,000 | 588 | 252 | 131 | 56 |
| 6,000 | 596 | 262 | 153 | 66 |
| 8,000 | 594 | 268 | 172 | 74 |
| 10,000 | 599 | 280 | 178 | 89 |
| 12,000 | 598 | 300 | 203 | 110 |
| 14,000 | 598 | 308 | 210 | 123 |
| 16,000 | 599 | 324 | 215 | 122 |
| 18,000 | 599 | 311 | 218 | 121 |
| 20,000 | 599 | 327 | 206 | 119 |
| 22,000 | 600 | 332 | 228 | 131 |
| 24,000 | 599 | 325 | 230 | 129 |
| 26,000 | 600 | 346 | 235 | 143 |
| 28,100 | 600 | 336 | 236 | 137 |

**Loss and usable calls came apart.** The dashboard's mean validation loss over updates 9,100–10,000 was 0.516. It rose to 0.526 over 11,100–12,000. Yet on the 600 prompts the 12k checkpoint fixed 33 calls and lost 12 compared with 10k. The 600 are development data, not an independent test set. Presentations can share tasks and values.

**Full validation: 10,600 conversations.** v1.1 selected more correct names than the surviving v1 checkpoint but still assembled fewer correct calls. These are strict first calls, not end-to-end answers. All rows include at least one tool and a reference call. This doesn't test when to abstain.

| Model · updates | Name | Arguments given name | Whole call |
|---|---:|---:|---:|
| v1.1 · 8,000 | 4,763 (44.9%) | 2,683 (25.3%) | 1,181 (11.1%) |
| v1.1 · 16,000 | 5,525 (52.1%) | 3,487 (32.9%) | 2,004 (18.9%) |
| v1.1 · 20,000 | 5,687 (53.7%) | 3,607 (34.0%) | 2,118 (20.0%) |
| v1.1 · 22,000 | 5,842 (55.1%) | 3,799 (35.8%) | 2,218 (20.9%) |
| v1.1 · 24,000 | 5,700 (53.8%) | 3,896 (36.8%) | 2,285 (21.6%) |
| v1.1 · 28,100 | 5,886 (55.5%) | 3,978 (37.5%) | 2,407 (22.7%) |
| v1 · 116,630 | 5,716 (53.9%) | 4,884 (46.1%) | 2,854 (26.9%) |

v1 had over four times as many updates. It did not log whole calls during training. For a matched comparison, at 8k v1.1 got 27/60 greedy names versus v1's 26/60. Across the 20 reports from 26,100 through 28,000, mean name accuracy on the same 56 multi-tool prompts was 50.4% for v1.1 versus 42.4% for v1. Don't compare per-token losses across vocabularies.

**Still learning, less quickly.** From 24k to 28,100, v1.1 fixed 595 calls and broke 473. Of the 9,915 multi-tool prompts it got 2,117 complete calls right at the end. Even with the right name supplied, it got the building-hours arguments right 512/800 times but the word-count text just 6/1,000. A good next test is copying a quoted passage intact, including repeated spaces and newlines. That separates passing data to a tool from knowing how to solve the task.

**Recovery:** I paused `w11-8k-01-tools` after the competing evaluation ran out of GPU memory, not because learning stopped. The trainer saved update 28,100 and exited normally. I scored that save separately with pauses between batches. `trained-models/waltzer/runs/w11-8k-01-tools/checkpoint.pt` (SHA-256 `910760d09f0c…`) matched the base, bundle, next learning rate, 489 optimizer entries and sampler replay after 168,600 draws. The [training command](src/waltzer/docs/tool-calling.md) resumes it. Milestones and per-row scores are under `trained-models/waltzer/evaluations/w11-8k-01-tools/` locally.

### Why can a shuffled menu still change the call?

I replayed all 48,000 draws at 8k and matched the saved sampler state. The shuffle worked. In 42,001 five-tool examples the first requested tool occupied slots 1–5 respectively 8,358, 8,403, 8,387, 8,355 and 8,498 times. The **size** of the menu differed: 87.5% of training draws had five tools versus 6.4% of held-out rows. Many training schemas explicitly offer every tool.

At 16k, 24,038 distinct sets of tool names had appeared in multiple orders. But among 95,216 multi-tool draws, **only 20 pairs** kept the request, definitions, parameter order and first target call identical while changing menu order. Randomizing position removes a reliable shortcut. It rarely shows the model exactly what should stay the same when only position changes. Try replacing some ordinary draws with such pairs at the same budget.

Take 20 multi-tool cases per schema, excluding the dashboard rows. Sample distinct (task, ordered arguments) pairs and one presentation of each with seed 42. Greedily generate up to 160 tokens, compare ordinary bytes and control IDs separately, then reverse just the tool list. Never execute a prediction.

| Model · updates | Correct name: original / reversed / both | Whole call: original / reversed / both | Changed name / both names offered |
|---|---:|---:|---:|
| v1.1 · 8,000 | 112 / 113 / 82 | 22 / 26 / 14 | 81 / 234 |
| v1.1 · 16,000 | 124 / 122 / 96 | 31 / 36 / 24 | 64 / 238 |
| v1.1 · 24,000 | 122 / 122 / 101 | 43 / 39 / 35 | 57 / 238 |
| v1 · 116,630 | 114 / 115 / 111 | 49 / 49 / 45 | 9 / 221 |

At 24k the two orders look identical on name accuracy, yet 21 prompts worked only forwards and another 21 only backwards. Count the same request right **both ways**. And inspect the payload: for `<text>publish  update</text>` at 16k, Waltzer picked `count_words` but sent only `publish`.

The 16k reference-path and free-generation scores disagreed on one original-order call. Two names were nearly tied. The FP16 winner changed with batch shape. A diagnostic FP32 run with the same causal window gave the same winner for the prefix and full sequence. Use free generation to check small score differences.

**Which part changes its mind?** On all 2,633 two-tool prompts I supplied the start of a call and any common name prefix. I compared just the two tokens at the first fork. At 8k the copy head supplied over 99.9% of their combined probability on average. Reversal flipped 605 choices. Holding the query and vocabulary scores fixed and swapping only the other order's copy keys and token IDs reproduced 985/1,210 directional flips (81%). At 12k, 626 choices still flipped, with 868/1,252 reproduced by the swap. This isolates a lookup effect, not which field caused it. See the [earlier description-order experiment](#21-december-1710-utc--the-first-description-can-pull-the-pointer-towards-the-second-name). Changing the layout alone didn't fix argument assembly.

## 25 December · Continuing the 8K run to 10B tokens

**Question.** Was the [5B base](#24-december--what-changed-over-five-billion-tokens) still learning, or were we watching noisy validation readings? We resumed `w11-8k-01` at update 654,066 (5,358,108,672 tokens) without changing the model, corpus mix, optimizer or learning rate. Each update used one 8,192-token window, with BF16 and fused AdamW at `0.0006`.

**All eight sources improved.** We compared the mean of the last ten raw validation readings before the restart (updates 605,000–650,000) with the last ten at the end (1,175,000–1,220,000). This avoids picking a lucky checkpoint and doesn't depend on the dashboard's smoothing or zoom. The combined row uses the recorded mixture loss, not an equal average of the eight rows.

| Validation loss | Before restart | End of run |
|---|---:|---:|
| Combined | 2.659766 | 2.628921 |
| arXiv | 1.632815 | 1.610449 |
| FineWeb | 3.255609 | 3.216530 |
| FineWeb-Edu | 3.156464 | 3.117392 |
| PrimeIntellect Math | 1.138263 | 1.110192 |
| Q&A | 3.210497 | 3.176428 |
| Swallow Math | 1.233976 | 1.210007 |
| Wikipedia | 2.042726 | 2.011892 |
| YouTube | 3.284737 | 3.266764 |

That's about **3% lower perplexity** on the fixed validation sample. The improvements got smaller: the ten-reading mean was 2.641246 near the halfway point, and the last ten readings beat the preceding ten by just 0.001814. This is evidence for better next-token prediction. It doesn't tell us whether the base follows instructions or chooses a tool more reliably after fine-tuning.

**Cost and recovery.** Two consecutive on-demand RTX 5090 rentals cost $8.54 including disk and transfers, about $1.84 per billion additional saved tokens. We averaged 102k saved tokens/s over 12h 38m from the first resumed report to the last, including recovery. R2 returned HTTP 500 while uploading update 900,000. The worker had reached 900,120, but only 887,500 was committed. We verified that checkpoint before resuming on a fresh lease. The 103,383,040 uncommitted tokens don't count towards the total. Neither rental was outbid.

**Which checkpoint to use.** For a comparison with the 5B base, use `pretrain-best.pt` at update 1,215,000 (9,953,280,000 tokens, loss **2.624223**, down from **2.657867**). For more training, resume `pretrain-latest.pt` at update 1,220,800 (**10,000,793,600 tokens**). This was the first 100-update stopping boundary above 10B. The last validation was at 1,220,000, not at the stop. Both files passed SHA-256 checks, and the saved optimizer step and all nine R2 validation histories matched the local run.

## 25 December · Tool calling after 10B tokens

**The 10B base learned calls faster. At the end, the advantage depended on which requests we counted.** We repeated the [5B experiment](#24-december--tool-calling-after-5325b-tokens) on the RTX 2080 from the best 9,953,280,000-token checkpoint. Only the starting weights changed. No direct-answer supplement. Both runs used fresh AdamW, seed 42, six conversations per update and the same validation prompts. The 10B repeat took 1h 43m with 11 FP16 retries. We paused at 28,100 updates. The optimizer steps, sampler state after 168,600 draws, settings and data digest matched the control. The old checkpoint was unchanged.

### Does more pretraining help with unfamiliar tools?

Each cell is **5B / 10B** on the same 10,600 held-out conversations. Check the greedy tokens against the reference path. The arguments column supplies the correct name. A complete call earns credit only for the right name, ordered arguments, separators and execute marker together. No generated call was executed.

| Fine-tuning updates | Correct name | Arguments given name | Complete call |
|---:|---:|---:|---:|
| 8,000 | 44.9% / 48.9% | 25.3% / 28.8% | 11.1% / 15.4% |
| 16,000 | 52.1% / 54.3% | 32.9% / 33.0% | 18.9% / 21.2% |
| 24,000 | 53.8% / 54.6% | 36.8% / 34.9% | 21.6% / 23.1% |
| 28,100 | 55.5% / 54.0% | 37.5% / 36.1% | 22.7% / 24.0% |

On the fixed 600 development prompts, 10B led at all 15 measured points, from 39 vs 18 calls at 1,000 updates to 169 vs 137 at the end. On the full split it improved from 2,407 to 2,542 calls: 1,074 newly correct and 939 lost. It got **both parts right together** more often despite getting each part right less often in isolation. With multiple tools offered, complete calls rose from 2,117 to 2,279 of 9,915.

**Repeated prompts matter.** Five of 12 held-out schemas improved, one tied and six regressed. The document revision lookup alone went from 47 to 196 correct out of 200 presentations of just ten user messages. Both models copied the ID correctly every time given the right tool. Excluding this one task as a sensitivity check leaves 2,360 vs 2,346 correct out of 10,400. Giving each distinct user message within a task equal weight across its menus (5,754 groups) gives **17.47% vs 16.93%**. All 366 failures to start a call on 10B were in the word-count family, which includes exact whitespace and multiline arguments. Every validation case requires a tool, so this says nothing about unnecessary calls.

### What if the menu order or returned value changes?

Generate freely on the [same 240 multi-tool requests](#why-can-a-shuffled-menu-still-change-the-call) in both orders. Count a choice change only when both names were offered. A correct call in both orders requires the right argument bytes too. **5B / 10B**:

| Updates | Name right twice / 240 | Call right twice / 240 | Choice changed / both choices listed |
|---:|---:|---:|---:|
| 8,000 | 82 / 92 | 14 / 18 | 81/234 vs 79/230 |
| 16,000 | 96 / 92 | 24 / 23 | 64/238 vs 69/228 |
| 24,000 | 101 / 103 | 35 / 33 | 57/238 vs 61/229 |
| 28,100 | 108 / 106 | 33 / 34 | 42/237 vs 52/229 |

**The reply is easier than the call.** Before scoring, freeze ten distinct non-dashboard questions from each of ten lookup tasks, seed 42. Supply the reference call. Generate once with the original result and once with a different value from the same task, changing nothing else. Require a clean stop within 64 tokens and the supplied number, dollar amount or time as the only numeric value in the answer. This checks copying, not units, fluent wording or broader reasoning.

At 8k, 16k, 24k and 28.1k, the 10B model passed **98, 100, 100 and 99** of the 100 pairs. The 5B model passed 99, 94, 100 and 100. For instance, the same depot question produced “The depot cutoff is 14:25.” and “The depot cutoff is 17:00.” Neither endpoint matched the original reference wording verbatim on any of these 100 questions. Requiring an exact call **as well as** both right values reduced the final scores to **9/100 for 5B and 11/100 for 10B**.

**Next experiment.** Keep 10B as the general starting point. Test selecting between similar operations, copying several ordered values and deciding when no tool is needed in the [assistant pilot](#proposed-pilot-reasoning-practice-or-more-direct-qa). Don't select a checkpoint on aggregate loss alone: dashboard loss was lowest at 8,500 (0.4976) and ended at 0.5616 even as complete calls improved. This is one seed on a development set, not an independent release benchmark.

Local artifacts: `trained-models/waltzer/runs/w11-8k-01-10b-tools/checkpoint.pt` (SHA-256 `c64b6e1998f4…`), with snapshots and per-request scores under `trained-models/waltzer/evaluations/w11-8k-01-10b-tools/`. FP32 base `waltzer-v1.1-54M-base-10b` (`813d9b7db4b5…`).

## 25 December · Teaching the 10B base to answer or call

### 10:51–11:00 UTC · Freeze a matched experiment

**Goal:** a general assistant, not a specialist that always calls something. Can it use a tool it has never seen, decide it already has the information, carry an answer into a follow-up, and solve small problems? Use the local RTX 2080 for up to ten hours. No rented GPU, external judge or live tool execution.

**Start.** The final `w11-8k-01` state is step 1,220,800, **10,000,793,600 positions**. This is the latest state, not the 9.953B best-loss checkpoint used for the earlier tool-only comparison. Verified the full R2 SHA-256 (`04d44227276d…`); exported isolated FP32 weights (`bff8a79425e5…`) with the same 32K tokenizer (`2ebd9a2014ca…`). Architecture unchanged: 53,744,638 parameters, two passes, 8K context. Before adaptation the model started **0/720** calls on 60 non-dashboard validation examples per held-out schema. The old 28,100-update tool specialist is a useful reference, not a matched control.

**Why these lessons?** [Schema-in-prompt vs fixed keys](https://arxiv.org/abs/2609.09476) found that even 270M models struggled on unseen functions. A unique trained token per function would rule out new names. [When2Call](https://github.com/NVIDIA/When2Call#results) found a real trade-off at 4B: decision F1 rose from 29.7 to 48.1 after supervised training, while live call accuracy fell from 57.9% to 51.7%. Measure both. Don't expect their numbers at 54M.

The data stays under `trained-models/waltzer/assistant-rd-20261225/`. `sources/` holds local Parquet downloads. `pool/manifest.json` binds the inputs and selected rows by hash. These are local research subsets, not a redistributable dataset.

| Source and revision | What we used |
|---|---|
| [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc) | 23,469 single turns, 3,555 follow-ups and 3,088 list-format candidates from its existing `smol-contraints` subset. Complete turns only; supervise the last reply and its stop. |
| [Tülu 3 instruction following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following/tree/fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e) | 691 short targets passing literal punctuation, capitals or JSON checks. Those verify the requested surface property, not the truth of the prose. |
| [BoolQ](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5) | Balanced natural YES/NO questions. No duplicate question across splits, but **124** validation and **127** confirmation passages also appeared in the training pool. Exclude those passages from evaluation. |
| [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2/tree/3ffb306f725f7d2ce8394bc1873b24868140c412) | 15,000 short answer spans and 15,000 unanswerable questions in the pool. Preserve the paragraph. Ask for a span or `UNKNOWN`. No same passage or question across the three pools. |

**Rejected selection:** deduplicating dialogue by the opening message alone left just five Everyday Conversations. Many begin with the same greeting. Deduplicate the sequence of user turns instead; that retained 2,235 distinct follow-ups from that source. Each 4K block draws 2,880 multi-turn rows, so the second block necessarily reuses some. No held-out turns used to fill the gap.

**Common start.** `warm` began at 10:59. Each 100 updates: 38 single conversations, 12 follow-ups, 10 BoolQ, 5 verified formats, 10 short everyday/review/dialogue batches and 25 SQuAD. Offer unrelated menus on roughly a quarter of rows. This gives 24,000 examples, 3,840,859 input positions and 1,118,425 assistant targets. Six examples/update, mean loss over supervised tokens in that update, seed 42, standard fused AdamW, 200-update warmup to `3e-5`. Retry overflows on the identical draw.

**Forks.** Preserve the optimizer, loss scaler and RNG at update 4,000. In each 16K continuation use the same 4K general updates and 8K tool-related updates: 4K sampled across the full v3 training set, 1.6K one-argument lookups, 1.6K reordered two-argument requests and 800 direct or clarification contrasts. Menus and assignments change. The remaining 4K updates use original paired exercises inspired by [bAbI](https://github.com/facebookarchive/bAbI-tasks), [Reasoning Gym](https://github.com/open-thought/reasoning-gym) and [ProofWriter](https://allenai.org/data/proofwriter), not their published training examples. Vary 1,600 transfers/locations, 1,600 one- or two-step sums and 800 rules with true, false or unknown outcomes. In `direct` the answer is stated. In `reason` it must be inferred.

Both prepared plans have **96,000 rows and exactly the same 2,978,123 target tokens in the same order** (target digest `823537f80730…`, shared sequence `2ef323272edc…`). Inputs differ by 0.58%: 13,808,277 vs 13,889,043. Preserve progress every 500 successful updates, including the exact next record offset. `scripts/waltzer_assistant/{foundation_data,lesson_plan,posttrain}.py` contain the commands. Select on changed-fact pairs, unseen calls in both orders, unnecessary calls, grounded replies and dialogue, not average training loss. Keep confirmation, UCI Amazon reviews and CoQA out of model selection.

### 11:07 UTC · Valid output isn't the same as a correct decision

The shared start completed in **390.4 seconds** of training (97.6 ms/update, 3,119 MiB peak allocated, three FP16 retries). Mean loss over complete 100-update logs fell from 1.991 in the first 500 steps to 1.300 in the last 500. `warm/step-4000.pt` (`ace5fd0a012f…`) is the frozen fork point.

The [scorer](scripts/waltzer_assistant/score_assistant.py) generates short replies greedily without option masks or repairs, up to 64 tokens. A clean stop is mandatory. `YES`/`NO` must match literally. Ordinary short answers may differ in case, whitespace or trailing `.?!`. A dialogue must answer both turns correctly after feeding back the model's actual first answer. A call must match the greedy prefix from `<TOOL_CALL>` through `<EXECUTE>`; agreeing after an earlier wrong token gets no credit. We check against the reference in one forward pass. The separate argument score supplies the name. No tool is run.

| Shared start | Result | What failed |
|---|---:|---|
| BoolQ, 96 of each label, unique passages outside the training pool | 97/192 | 192 legal outputs, **191 `YES`** |
| Strict binary everyday questions and reviews | 36/48 | Same questions with the options reversed: 25/48. Both facts right in 12/24 vs 1/24 pairs. |
| Short customer reviews | 25/32 | Said yes to a refund request. |
| Dialogue | 9/32 | First answer 32/32. On the second, changed `noodles` into `pasta`. |
| Two people's locations | 6/32 | Both versions right in 0/16 pairs. |
| SQuAD answer present / absent | 7/96 · 87/96 | Abstained on 82 of the 96 answerable passages. |
| Transfers and locations / maths / deductions | 10/128 · 0/128 · 23/128 | Only 2/192 changed-fact pairs fully correct. |
| Exact v3 calls / changed-value pairs after a supplied call | 0/720 · 34/100 | No positive tool training yet. |

The 1,520-row development panel (`34d2ca0fadbe…`) separates new wording within each lesson family from 144 independently authored transfer questions. V3 uses 720 requests across twelve schemas, including 681 scored again in reverse order. The 100 changed-result pairs reproduce the earlier fixed lookup sample. Count just the supplied numeric value, amount or time, with no extra numbers. This does not certify the units or surrounding text.

**A measurable obstruction.** Consider `noodles`. In the prompt the leading space and word are a single token, `23752`. At the start of an answer the same word is `[110, 743, 752]`. On the 32 dialogue and 32 location cases, **none** of the bare desired words occur as complete token sequences in the question, versus all 64 with a leading space. For v3, every argument is available as a literal span in 265/720 requests, rising to 599/720 if serialized with a space. For SQuAD, 25/96 → 94/96 if the start of the user field gets a space too. That's an opportunity to copy, not an accuracy gain. Test a reversible boundary treatment against the same examples; do not relax exact binary answers or force a tool choice.

### 2026-12-25 11:29 UTC — what the first failures suggest, and what would count as transfer

At `reason/step-8000.pt` (`23a686b7dfb7`, after 4K common updates), the assistant gets 65/96 unseen one-argument lookups and 28/96 two-argument calls exactly right. It uses the supplied result correctly in 96 and 95 cases respectively. But it tries a tool on **44/44** questions with the answer already supplied and 37/52 missing a required field. Training loss for the decline family was just 0.0034 in the last 500 updates. This is a bad combination: the model can learn the examples perfectly without learning when to act. On the 720 standard v3 cases, 294 names and 57 complete calls are right, 29/681 calls survive both menu orders. The previous tool specialist at 28,100 steps gets 388 names and 160 calls on **these same 720 indices**. That older run also had more tool updates and a different pretraining snapshot. It is a useful practical comparison, not a matched ablation.

The picture is equally mixed away from tools. 57/128 arithmetic, 15/64 pairs both right; 37/66 one-change vs 20/62 two-change. Just 1/64 tracking pairs and 1/64 logic pairs. The latter hides **0/50** correct “unknown” answers. With an earlier assistant reply generated, only 11/32 follow-ups are right. Do not interpret a single branch in isolation: the direct-answer fork is still running.

**New independent development measurements** (`scripts/waltzer_assistant/external_transfer.py`, run against frozen snapshots, never execute a call):

- [SmolTalk APIGen](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/apigen-80k), 83,144 rows, parsed flat and nested declarations. My first parser wrongly assumed every definition was flat; corrected that before scoring. Keep 3,512 distinct real tool names with one short first call whose scalar arguments occur in the request (2,610 single, 709 double, 193 triple). Add two other tools, reverse them, then replace the right tool with an unrelated one. These are my constructed menus, not an official benchmark or a guarantee the missing-tool response is helpful. `both_and_decline` needs the exact call in both orders and no call with the target absent. The intervention is on the menu, not the question. No API use for training. No matching requests, descriptions or training call targets in either the pilot or the new mixture. One name (`get_job_status`) appeared as a distractor in the new mix. Keep the denominator fixed and disclose that exception.
- [SVAMP](https://arxiv.org/abs/2103.07191) via `ChilleD/SVAMP@5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef`: compare the same 700 development questions in English vs providing the equation. No expression evaluation by Python. Hold 300 test questions back. These include larger operands and operations we did not train explicitly.
- [Human-edited counterfactual data](https://arxiv.org/abs/1909.12434), [source](https://github.com/acmi-lab/counterfactually-augmented-data/tree/6f232a1d2a11462a30ce08fb4825b734ab30828e). Require both opposite labels on 191 review pairs (whole reviews up to 1,250 characters), and all three labels on 200 groups where only the premise changes. Exact casing and end-of-document required. Development identities `2c3601e30d6e` and `c2a9afd0034e`. No truncating a review to its most sentiment-laden sentence.

**Prepared, not yet trained:** `transfer_plan.py "$lab"` makes 240 blocks of 100 updates. 30% v3 fresh uniform draw, 14% same-menu availability contrasts, 6% earlier dynamic tools; 6% state, 8% changed inventories, 9% original reasoning; 6% entailment, 3% reviews, 8% same-paragraph answerability and 10% the general mixture. Six cases per update. Distinguish giving from lending, changing a different person's inventory, and a distractor that does not change the answer. Ask for an equation on some counts and just the digits on others. For tools, answer when the result is present, call if only a different location is covered, ask for one missing field and use it in the next turn. See [AskToAct](https://aclanthology.org/2025.emnlp-main.682/), [GenTool](https://aclanthology.org/2025.findings-acl.61/) and [Hammer](https://arxiv.org/abs/2410.04587). These motivate paired data, not a claim their results will transfer to 54M. I rejected directly mixing in all 15,000 `nvidia/When2Call` training responses: no positive calls in that file, with 7,202 starting “To” and 4,637 “Apologies,”. Teaching a refusal template could improve one metric by damaging the other.

For natural evidence, [BoolQ](https://arxiv.org/abs/1905.10044) suggests testing entailment transfer. Contrast changed claims for one premise in `stanfordnlp/snli@cdb5c3d5eed6ead6e5a341c8e56e669bb666725b` with changed premises for one claim in the human edits. Remove the development premises **and** claims and any repeated review from training; the unfiltered SNLI train set shares 1 premise and 70 hypotheses with human-edit development. For SQuAD v2, take two different answer spans and one unanswerable question about the same paragraph, excluding rows already in the pilot pool. This changes the answerable prior deliberately. Track both spans and abstentions.

The complete CPU preparation yielded **144,000 rows**, 24,000 updates, `transfer` `1bbadf60986490` and `transfer-words` `724ce323d0f7fb`. Both use the same draws. The spaced version round-tripped 150,967 user messages, 138,526 arguments and 23,192 short answers. Additional scripts are research-only; no production trainer or default settings changed.

### 25 December 12:06 UTC · Solving the exercise beats reading off the answer, but only for familiar calculations

Both continuations finished. Identical warm parent, 16,000 successful updates apiece, six FP16 retries each; 1,681.9 s for `direct` (`2a20abc93d18`) and 1,690.7 s for `reason` (`b5778f08272d`) excluding evaluation. The table counts complete **pairs** where indicated: both sides have to work. The changed-menu score requires the same exact call both ways. The broader transfer set has eight separate kinds of contrast; a call there means the first action, not the subsequent answer.

| Development measure | Direct 8K | Infer 8K | Direct 16K | Infer 16K |
|---|---:|---:|---:|---:|
| Arithmetic pairs /64 | 0 | 15 | 0 | 32 |
| Tracking pairs /64 | 2 | 1 | 4 | 1 |
| Logic pairs /64 | 0 | 1 | 0 | 2 |
| Independently written pairs /72 | 4 | 6 | 10 | 4 |
| v3 exact calls /720 | 58 | 57 | 86 | 88 |
| v3 correct in both orders /681 | 16 | 29 | 42 | 51 |
| Call and both changed replies /100 | 7 | 2 | 4 | 3 |
| One-field lookups, both complete /48 | 24 | 25 | 32 | 29 |
| Two-field lookups, both complete /48 | 12 | 9 | 14 | 9 |
| Asked for the missing field /52 | 28 | 15 | 1 | 0 |
| Direct answers from supplied facts with tools /44 | 0 | 0 | 0 | 0 |
| Location recall /32 | 17 | 15 | 18 | 21 |
| Follow-up after own reply /32 | 13 | 11 | 8 | 9 |
| Short review /32 | 31 | 31 | 29 | 30 |
| YES/NO in specified format /48 | 34 | 35 | 37 | 40 |
| Same, opposite label order /48 | 31 | 31 | 38 | 38 |
| Balanced natural BoolQ /192 | 93 | 95 | 99 | 103 |
| Extract answer /96 | 12 | 9 | 14 | 12 |
| Recognize missing answer /96 | 85 | 84 | 82 | 82 |

Inference practice took individual arithmetic answers from 9/128 to 79/128. It got 55/66 single-change questions but only 24/62 two-change questions. On the separately written arithmetic contrasts it got **1/18** individual answers vs 2/18 for direct. All four broader pairs it solved were also solved by the control. Its preferred rule label flipped from mostly “false” at 8K to no correct “false” examples at 16K. It had not learned the rules. Likewise `direct` avoided 35/44 needless calls at the end but never gave the right number: it repeated “Which number is the shelf count?” instead. Don't reward merely avoiding a call.

**Next choice:** keep calculation practice, change the language and relationships, and prioritize copying new words, switching actions and invariance to the menu. The tied v3 total masks regressions on several schemas. No basis for claiming general intelligence gains. `words` started from the identical 4K parent, not a continuation of `reason`. Same 16K draw order as `reason`.

**Pre-registered practical checks.** `reply.py` accepts arbitrary JSON-lines histories and menus, greedily decodes with the native KV cache, returns text or a proposal and reports malformed / truncated replies. Never dispatches. The 16 development prompts at `desk-dev.jsonl` (`d294eb5b5315`) include the apples and seed examples, reviews, dialogue, weather, local time, missing inputs and menu reversal. For the final choice, an independent author wrote a sealed applications panel without seeing training or existing probes. `application_final.py` withholds a result unless the model **itself** first emitted the exact proposed function and ordered arguments. 32 paired changes, 4 settings, 48 tool actions and 16 direct replies. Identity `a96cd864c222`; checked target presence, declaration/arity, constant menus within pairs and changed decisions without viewing the prompts. Do not use these results to select a model.

**Research for the next round.** [Laskar et al.](https://aclanthology.org/2026.realm-1.90/) found data mixing competitive for transfer and SFT strong in-domain in much larger Qwen3 models. [FUSE](https://aclanthology.org/2026.realm-1.13/) and [TTPA](https://aclanthology.org/2025.findings-emnlp.882/) motivate targeting the particular decision and arguments that fail. Start with offline examples rather than RL: in 24,000 pilot v3 rows 20,887 had five tools, 23,942 one user turn, and 425,964 of 1,361,606 targets were the first call. The 8K reasoning model chose the right name on 69% of two-tool menus where it came first vs 36% when it came second. [Prior controls](#21-december-1717-utc--training-description-first-rescued-some-names-but-not-actions) suggest changing field order alone isn't enough.

I screened [Glaive v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2/tree/e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac) and [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) locally. Of 112,960 and 11,300 rows, my conservative subset with a unique first request, simple literal call, all fields present in the question, and 1–3 scalar arguments gave 3,355 and 539 examples. These sources contain duplicated questions, inconsistent syntax and overlapping operation names with the API diagnostic. No data from either in the pilot or transfer plans. The access-gated xLAM dataset was not used.

### 25 December 12:21 UTC · Let the copy head see the word it needs to emit

At the 8K continuation mark, `words` (`b5b5ad55c632`) vs the ordinary `reason` fork has **32 instead of 11** correct follow-ups after generating the first answer, 25 vs 15 correct city answers and 69 vs 16 tracking answers. Both sides of a tracking contrast were right on 27 vs 1 of 64 pairs. It located people in **34/34** prompts, but named the right person on only **9/50**. This is substantially better access to the text, not reliable role reasoning. Both got 192/192 BoolQ outputs in the right format and neither beat chance there.

On simple two-argument tools the aligned representation improved the arguments given the name from 34 to 65 out of 96 and the actual calls from 28 to 49. But on v3, 57 to 67 complete calls in the ordinary order coexists with **29 down to 24** correct in both orders. Broad transfer pairs: 6 to 5 out of 72. Continue to the paired endpoint. Promising as a training convention, not a reason to modify the raw base tokenizer or score old checkpoints using the new format.

**Next controlled trial: matched vs varied.** `binding_plan.py` takes a fresh sample of 82,000 v3 rows (seed 6749). Per 100 updates, 15 full v3 and 35 other assistant updates are identical. The other half work only through the first EXECUTE, without inserting an artificial end of conversation. Both arms see equal widths and arities in each batch. Three examples are identical. In `matched` the other three are the same problems with the catalog rotated (one argument) or the declared field order and corresponding values reversed together (two or three). In `varied` spend those three presentations on fresh examples. This is a tradeoff against *more distinct requests*, not against seeing the exact same example twice. It doesn't isolate simultaneous presentation from seeing a second view.

The preparation audit found 4,800 catalog pairs and 7,200 parameter pairs. All 12,000 had changed layouts, unchanged named assignments, distinct operations per menu and the correct causal loss masks. For three-tool menus the target appeared 2,151 / 2,182 / 2,115 times by position. Raw shared replay hash `48eab1c674a9de`. Aligned plans `2820d3329a6769` and `f60ad72a9853e7` have 48,000 presentations and 1,141,548 vs 1,140,261 supervised tokens. `binding_score.py` evaluates 431 multi-tool requests with multiple distinct values in **all four configurations**, reversing the whole menu and independently reversing every declaration's parameters. Checked that all four represent the same named assignments on every request (aligned identity `85c3424574aaad`). This tests whether the model follows the declaration rather than just copying numbers in reading order.

### 25 December 12:47 UTC · The same boundary trick hurts text inside quotes

Keep `words/step-16000.pt` (`5686ccc46547`, 1,689.7 seconds excluding scores) as the starting point for the mixed evidence curriculum. It got **32/32** on both locations and short follow-ups, 28/64 tracking pairs vs 1 for `reason`, and 108/720 exact v3 calls vs 88. Both menu orders: 52/681 vs 51. It got 82/96 one-field and 53/96 two-field calls right. Tradeoffs: arithmetic pairs fell 32 to 24, no recovery on the **96/96** unnecessary calls when a fact or missing field should prevent acting. Use `--spaced` to score or run this branch. It is a wire format for this experiment, not a change to the model's vocabulary. `transfer-words` started at 12:39.

| External diagnostic, after the same 4K + 16K updates | Direct | Reason | Words |
|---|---:|---:|---:|
| APIGen correct name /3,512 | 2,315 | 2,244 | 2,182 |
| Exact proposal /3,512 | 1,426 | 1,330 | 1,071 |
| Exact proposal both orders /3,512 | 1,065 | 970 | 738 |
| Wrongly starts a call after removal /3,512 | 3,454 | 3,448 | 3,486 |
| Exact both orders **and** refrains after removal /3,512 | 4 | 3 | 0 |
| Human review pairs /191 | 0 | 3 | 0 |
| Human inference triples /200 | 0 | 0 | 1 |
| SVAMP word problems /700 | 9 | 21 | 29 |
| SVAMP equation, number only /700 | 1 | 0 | 0 |

`words` said YES on every one of 382 edited movie reviews despite 30/32 correct short reviews. Its response to “Calculate ( 30 - 11 ). Give just the number.” began “To calculate ( 30 - 11 ) we need”. The equation test counts failure to return the requested number and stop within 16 tokens. This is **not** a measure of arithmetic in isolation.

**Inspecting raw replies helped.** In both `reason` and `words`, Sally gave 3 and 7 for the opposing digit-only examples. With no format request the unaligned model added the apples instead of subtracting, while `words` described a fraction and did not stop. On planting a seed, `words` confidently invented a height of 100 feet. It called `weather_now(Manchester)` in both orders, then with only the clock available it called `local_time(Manchester)` for a weather question. These are unconstrained cached decodes on the GPU, not multiple choice. No tool was executed.

**Where are the lost API calls?** For single arguments preceded by a space in the request, `reason` vs `words` scored 536 vs 527 of 1,134. Immediately after a quote it was **631 vs 392 of 1,463**. A word after a quote does not have the leading space the training convention expects. `quoted_arguments.py` will test a prefix-only treatment: serialize each quote at a word boundary with an extra space, never change the reference output. Separate measurement for bare generated fields that violate the contract. Reversing this input transform recovered the original text for every request. It changes 1,926 API prompts, no v3 prompts or manual desk questions, and raises API cases with all arguments copyable from 1,534 to 3,125. Not yet a measured score.

**Prepared next intervention: don't just choose the least bad tool.** `dispatch_plan.py` mixes 18% fresh complete v3 conversations, 15% v3 availability contrasts, 6% public availability contrasts, 12% choosing a tool input from short facts, 10% exact passage transfer, 5% clarification and 34% earlier reading, reasoning and dialogue. A paired lookup with the right operation removed differs in one definition, not in wording, menu size or style. Limitations: negatives use deliberately different topics and a small set of abstention phrases. Lack of a tool isn't the same as being unable to answer, so the natural questions and irrelevant menus remain important controls.

- 17,954 eligible v3 requests, 642 Glaive and 39 ToolACE consumer questions (145 public function names, cap 24/name). Filter for read-only requests with all fields, remove matches to held-out operations, descriptions and requests. Read JSON and inspect literal AST nodes only. Never run an upstream expression or procedure. Public questions recur with different distractors, sometimes an explicit instruction to use a tool. No public tool outputs used.
- Rejected the first preparation **before training** because three new text operations shared target spellings with the external diagnostic. Gave all literal tools a consistent namespace or alias. The replacement has zero intersection with API **target** operations, descriptions or exact questions; `get_job_status` again appears only as a distractor. The catalog ablation plans have no API name overlaps at all.
- Accepted `dispatch-words` `17263ad8c0cf94`: 120,000 examples, 2,803,785 assistant targets. Verified actual positive/negative decisions on 12,600 pairs, including presence vs absence and proposal arity. All 12,000 literal results reproduce their supplied value; 7,199 include a newline in an argument and 4,920 a double space. 12,000 composed calls and 2,400 direct responses, with the needed entity present in the request. These are preparation counts, not accuracy.

### 25 December 12:55 UTC · Less guessing from the menu, but not from the fields

`transfer-words` after 8,000 additional updates (28K from the base) vs `words` 16K: 108 → **161/720** v3 exact proposals, 52 → **89/681** exact in both orders, 5 → **17/100** both complete with changed results. That is already comparable on this first-action slice to the old single-purpose run, with much less v3 material per update. It is not a win on every ability. Short tracking fell 28 → 16/64 pairs. Arithmetic fell 24 → 20, logic rose 4 → 8. Different task structures went from 5 to 13/72. Training took 900 seconds, two recovered FP16 retries, 3,015 MiB peak allocated.

The model answered **34/44** supplied facts with the correct number and no tool call instead of calling on all 44. Keep the strict sentence score at zero: `10.` is useful when asked “which number?”, but isn't literally “The recorded shelf count is 10.” A new problem is visible now: **52/52** incomplete requests still got calls. Our first missing-information curriculum only varied a date and three other keys. It also never showed that the *same* request might be sufficient with a shorter declaration. I'll add pairs that vary the required keys, not the user's wording.

### 25 December 12:58 UTC · Decisions, not just numerical answers

A calculator can execute arithmetic without helping Waltzer choose the right **operation or operands**. Freeze that distinction before training. `calculator_score.py` takes 544/700 SVAMP development questions with a verified single binary operation and both operands written out. 324 have extra numbers. The four tools appear in shuffled order, then reversed, with either readable or separately shuffled opaque handles. None of those eight handles appear in the prepared dispatch catalogs. Accept either operand order for addition and multiplication, never for subtraction or division. Give the stored numeric result **only** to an exact proposal, require the correct number and a clean stop. There is no execution of model text. Compare with the same questions and no tools, plus the explicit equation under `external_transfer.py`. This is our application test, not the official SVAMP protocol.

A second public transfer test uses the same evidence with two different questions. [`ROPES`](https://aclanthology.org/D19-5808/) has 418 eligible validation pairs (different short literal spans, not necessarily semantic opposites), [`QuaRTz`](https://aclanthology.org/D19-1608/) has 189 pairs with the same two choices in the same order and different correct outcomes. Also remove just the background as a diagnostic: not every question requires it. The suitable training pools have 2,515 and 1,314 pairs respectively, zero shared background paragraphs with validation. Sources: [ROPES](https://huggingface.co/datasets/allenai/ropes/tree/d59f1e2ee2b423d7c6ba71edd47fceb4158b07dd) and [QuaRTz](https://huggingface.co/datasets/allenai/quartz/tree/28c1dbb56caf81799296cb17892fa73402e23464), CC BY 4.0. Training adapters select, pair and reformat examples locally.

**Independent confirmation.** Freeze `field_assessment.py` (`7030060ac3be`) before any further decisions. Independent author, no training or development prompts supplied. 40 tool requests, 20 direct and 20 with a supplied conversation history. Structural checks only: 40 pairs all change the answer, 80 different user histories, no missing arguments or mismatched names, no shared names with the dispatch plan. `confirmation.py` also checks all 1,000 UCI Amazon reviews in both option orders and CoQA with the model's own first reply. Don't open these results for selection.

**Research behind the next forks.** [Small arithmetic transformers](https://arxiv.org/abs/2307.03381) benefited from formatting and intermediate results; [concise math supervision](https://aclanthology.org/2026.findings-acl.2155/) tested much more capable models. Try a single worked equation, not a long hidden trace, and keep explicit number-only contracts. [Readable schemas](https://arxiv.org/abs/2609.09476) tested 270M–1.7B models; [DiaFORGE](https://aclanthology.org/2026.findings-acl.469/) used 3B–70B. Both motivate varying which action is right under plausible alternative menus. Neither guarantees generalization at 53.7M.

### 25 December 13:01 UTC · Prepared a calculator vs equation fork

`study_plan.py` prepares 16K updates per arm. **13,760** aligned batches byte-identical (`67149b2f8169013e` including line endings). The other 2,240 present the same 13,440 problems as either a short equation or a simulated calculator call and a response. Both arms also see every problem once with a number-only contract. Use the same parent and optimizer. Compare single-step SVAMP completion and direct accuracy; also check v3, calls on missing inputs, external removals and non-math transfer before adopting. This compares two uses of the same update budget; the calculator branch has 2.29% more supervised tokens and longer input.

- Aligned plans `worked-words` (`61d88082125800`, 1,814,316 targets) and `assisted-words` (`04b995df0489e4`, 1,855,869). All 13,440 paired results agree after tokenization. Verified integer results, literal operands, field order (3,203 reversed declarations) and no overlap in target names with API, the calculator evaluation, or v3 validation. An initial `add_values` spelling collided and was replaced before building.
- Both branches also practice changing the required parameters under the *same user message*. The 36 field names vary across 18 domains. 3,840 short requests need clarification; their 3,840 identical counterparts have sufficient inputs. Also 1,920 complete requests and 1,920 resolved follow-ups. Every observed proposed call binds the concrete given values in the declared order. This is data preparation, not yet evidence the model learned it.

### 25 December 13:13 UTC · Check what is and isn't stable

Between `transfer-words` 8K and 16K, correct v3 proposals rose from 161 to 176. **40 previously right calls went wrong, 55 went the other way.** BoolQ changed on 101 of 192 questions, despite the score moving just 117 → 110. Correct supplied values without acting fell 34 → 9/44; correct clarification questions rose 0 → 17/52. Don't simply pick the last endpoint. Try a uniform inference-only average of the five frozen 16K–24K snapshots; one set of weights, one inference pass, no optimizer averaging. [Temporal forgetting](https://aclanthology.org/2026.acl-long.1305/) used multiple decodes; [SFA](https://arxiv.org/abs/2501.05559) interpolated during training. Our cheaper post-hoc test isn't a reproduction of either.

**Preparation correction, before training.** `word_boundaries.py` didn't yet treat the two new public extractive families like other copied spans. Only 78/2,628 QuaRTz training choices and 652/5,030 ROPES spans occurred as the required token sequence. With aligned starts: **2,628 and 4,857**. Quarantined the two 13:01 preparations. Only the 4,800 QuaRTz and 5,760 ROPES answer presentations changed per plan, verified by decoding every difference. Use `worked-words` `29889dd3688b79` and `assisted-words` `b5f8ba4d1c8acf` (1,810,025 and 1,851,578 targets). Identical shared batches `992d08e63dcb4153`, 13,440 matched results still agree. No earlier plan contained either family.

### 25 December 13:30 UTC · A real gain on reviews, and why the calls still fail

Finish `transfer-words` at 44K total (`1d3d2c4c7039…`, 2,688 s for this 24K segment, 10 overflow retries, no dropped updates). Use that **unaveraged** checkpoint and its optimizer for both 8K catalog forks. The new peak isn't the best checkpoint for everything.

| Development outcome | Before this 24K | After |
|---|---:|---:|
| v3 exact call /720 | 108 | 188 |
| Exact both menu orders /681 | 52 | 122 |
| Handles all four menu and field orders /431 | 0 | 33 |
| Both changed results correct, including initial call /100 | 5 | 21 |
| External exact first action /3,512 | 1,071 | 1,505 |
| External exact both orders and refrains if removed /3,512 | 0 | 2 |
| Both human-edited review polarities /191 | 0 | 163 |
| Human entailment triples /200 | 1 | 8 |
| BoolQ /192 | 104 | 128 |
| SVAMP story / equation, each /700 | 29 / 0 | 17 / 28 |

**353/382** natural film review labels correct, with 196 YES and 186 NO, after starting at 382 YES. There was real transfer from the human-edited training pairs; no individual development review allowed in that training source. Don't generalize to Amazon reviews before confirmation. The harder natural inference task got 331/600 answers individually but only 11/200 triples received three different answers.

**Results vs tools.** Given the right action and observation it included the right number on **200/200** changed responses, vs 42/200 if it also had to propose the action. Only 8/52 correct clarification questions, 28/44 correct supplied numbers without a call. Manual weather checks over-applied the learned date question even to a one-city schema, and both directions of the digit-only apple question got 7. Both short dialogue and location stayed 32/32. A subset improved; this isn't a reliable assistant.

**Diagnostic runs on the same GPU:**

- `quoted_arguments.py` improved aligned API calls 1,071 → 1,212 at the older endpoint and **1,505 → 1,653** after transfer. Both orders 1,198 → 1,297. Only 61 one-field matches with bare argument output against the unmodified prompt. Not a case of the answer merely missing its wire separator. Padding the input can change literal text, so do **not** silently alter the interface. These scores are separate.
- `decision_loss.py`: the first payload token of a tool name or argument accounts for **375/531** first v3 mistakes and **1,575/2,005** external mistakes. The remaining name tokens account for 19.2% of all v3 targets but 0.3% of loss. Replies after their initial token account for 48.7% of v3 loss. These FP16 diagnostic passes use batches of eight, with the full trace on v3, vs ten truncated at the first action: 189 vs 188 and 1,507 vs 1,505 exact. Keep the established headline protocol. [TL-Training](https://aclanthology.org/2025.findings-emnlp.15/) and [BalanceSFT](https://aclanthology.org/2026.findings-acl.900/) motivate a controlled comparison emphasizing decision points, not copying the other tokens of a name or writing boilerplate. Neither result is from a nano model.
- `average.py` over five transfer snapshots gives **204/720** and **130/681** v3, 35/64 arithmetic pairs (vs 25) and both digit-only apple questions right. But supplied facts fall from 28 to **6/44**, BoolQ from 128 to 113, and both weather and seed prompts still fail. Save `smooth-transfer` as an inference comparison only (`3053a9401c44…`), not a winner.
- [Question format at 58M–3B](https://pcudrano.github.io/assets/pdf/cudrano2026towards.pdf) motivates checking both *free letter plus stop* and *best logit among the available letters*. On [COPA](https://asgordon.github.io/copa.html) dev the latter selects B 499/500 times and the same letter after every reversal; only 17 valid free answers and nine correct. On [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454) validation, best-letter 124/500 without and 121/500 with the fact. No causal evidence here. No OpenBookQA training (license unspecified); keep COPA test untouched until the final single evaluation.

### 25 December 13:34 UTC · Set up an action-loss comparison

`priority_plan.py` uses the existing trainer and ignore mask, not a new model or inference path. `uniform-words` `6ad5c176912c35` and `priority-words` `a7d729bf374f80` each have 12K steps, 72K rows and **the same 13,000,770 input positions**. Keep all targets on the 4,560 shared language, reasoning and calculation updates. On the remaining 7,440 v3, field and dispatch updates keep **every** decision after a request and first payload token of each operation and argument. Retain other targets with probability ¼. This isn't gradient weighting by exactly four because each batch uses a mean over its retained tokens.

Independent audit: every changed input identical, no newly unmasked prompt positions, all 191,873 key decisions still supervised. 625,308 of 1,925,856 targets remain in these updates (32.5%); a roughly threefold increase in the share of decisions. Compare on **completed calls, changed tool output, removal, and all four layouts** from the same parent. Don't compare training losses across masks. The risk is forgetting to terminate a call or copy its suffix.

### 25 December 13:51 UTC · Train the format separately from the knowledge

**Motivation.** Only 311/23,469 retained single-turn chat lessons had a short question (<180 characters, with `?`) and a reply ≤112 characters. In contrast, 15,931 replies were ≥300 characters. On the desk prompts the new 8K fresh-request branch answers **3** and **7** when constrained to digits, but in plain language adds the numbers even for subtraction, continues past the reply limit and invents measurements for a growing seed. A lot of the general chat targets reward going on at length.

- Prepared `ordinary-words` (`729b58454d9287`), not yet trained. Run `ordinary_plan.py "$lab"` with the [authors' Cosmos QA](https://wilburone.github.io/cosmos/) [`train.csv` and `valid.csv`](https://github.com/wilburOne/cosmosqa/tree/b6eb99cca4e2a51dd28a9a6f562534872d851639/data) in `$lab/external/cosmosqa` ([card](https://huggingface.co/datasets/allenai/cosmos_qa), CC BY 4.0) and [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) under `external/commonsense_qa`. No dataset code, no test split. Removed validation passages (seven literal overlaps before normalization), long or duplicate options and “none of the above” targets. [TellMeWhy](https://huggingface.co/datasets/StonyBrookNLP/tellmewhy) had no clear license. [CommonWhy](https://github.com/faezemoradik/CommonWhyDataset) leans on facts about named entities rather than the supplied story.
- For 10,800 distinct stories/questions and 5,400 everyday questions, teach both a single letter and either the chosen text (10,784) or a short free answer to a narrative question without any options (5,416). Never turn an ambiguous standalone CommonsenseQA choice into a fact. Filter obvious sensitive subjects, not a guarantee of clean or unbiased material. Validate target binding before encoding: no wrong option/letter pairs, A/B 3,354/3,394 on the binary subset. No identical prompts in the development questions or COPA/OpenBook stems checked.
- 18K updates (108K rows, 14,902,705 input positions): 30% new questions, 30% v3 including changed orders, 12% catalog contrasts, 10% numerical/field/evidence, 8% other skills, 10% general. Against APIGen no target-name, request or description overlap; `get_job_status` appears only as a distractor. No v3 evaluation actions used as targets. Compare strict answers, reversed choices and helpful replies, not top letter alone. No cherry-picking COPA test.
- Reserved `independent-step-*.json` for the outside assessment so `confirmation-step-*.json` can store the primary held slice without a file collision. No confirmation scores opened.

### 25 December 13:58 UTC · What if the only available operation looks nearly right?

[When2Call](https://aclanthology.org/2025.naacl-long.174/) separates calling, asking for information and declining. The December preprint [Tools Inside-Out](https://arxiv.org/abs/2612.35696) specifically replaces a correct function with a plausible but unusable neighbour (e.g. checking a schedule vs making a booking). Their models are far larger. Test just the replacement idea, not their scheme for filtering replay. The initial decision is still poor: the fresh-request control called on both the correct and the unavailable menu 3,465/3,512 times.

`neighbour_plan.py` prepared two 8K branches. 6,400 identical replay updates plus 4,800 paired requests for fictional private records. The *same* query is answered with a call and recorded value or a brief inability message. On impossible requests, `distant-words` (`881fe1afe8cf90`) swaps in a random unrelated function, `neighbour-words` (`a8551ad55a828c`) another property of the same record with the same parameter. All 4,800 triples checked: identical positive, unchanged request and distractors, one replacement, same output targets. 828,681 assistant tokens each (`e27baacc8065`), input lengths differ by 259 tokens in ~6M.

- `neighbour_score.py` uses **200 independently written** requests in other domains, each with possible, near and far variants (`88ec8697571a6537`). In precisely 100 near variants only the description changes. No alias, function or request overlap with these training trios. Require the correct call even when reversed, check the actual digit-only reply, and count starts of wrong calls on each replacement. Failure to call does not guarantee a useful answer: save absence wording and use a separate approximate refusal flag. These are one-argument lookups, not general permissions or multi-step tests.
- `remaining_calls.py` reserves a broader check after model selection. Of 10,600 v3 rows remove the union of the dashboard draws, 720 action and 100 return-value examples (871 indices), then exclude any matching normalized user questions and keep only the first occurrence of each remaining question. **5,003** distinct requests (`242c970e3a8f` index digest), 4,673 reversible menus, 2,229 with a single number in both tool result and reference answer. Schemas are shared with development; only the question strings are new. No reserved inference yet.

### 25 December 14:01 UTC · Spend the same updates on different requests

Two 8K continuations of `transfer-words` at 24K. In 50% of updates show three requests twice with changed menu/field order, or **six different requests** with randomized positions. Both see 15% ordinary v3 and 35% identical general material. Training used ~7.23M input positions in each arm, ~100–101 ms/update at the end, 3,037 MiB peak allocated, two overflow retries each.

| Development measure | Parent | Fresh requests | Matched repetitions |
|---|---:|---:|---:|
| v3 correct call /720 | 188 | 286 | 289 |
| Both orders /681 | 122 | 200 | 200 |
| Correct across tool × field order /431 | 33 | 82 | 76 |
| Changed-result pairs: both calls and values /100 | 21 | 40 | 36 |
| Exact APIGen /3,512 | 1,505 | 1,828 | 1,724 |
| APIGen both orders /3,512 | 1,198 | 1,571 | 1,426 |
| Both orders plus no call after removal /3,512 | 2 | 2 | 4 |
| Correct supplied number, not exact sentence /44 | 28 | 44 | 44 |
| Requests missing field /52 | 8 | 7 | 17 |
| Both directions of short arithmetic /64 | 25 | 41 | 30 |
| SVAMP story answers /700 | 17 | 24 | 21 |
| Both human-edited review labels /191 | 163 | 155 | 155 |
| BoolQ /192 | 128 | 104 | 104 |

Choose `varied-words/step-8000.pt` (`e50e320f241c…`, 52K updates from base). Across external menus, 226 questions succeed in both orders only for fresh requests, 81 only for repeats. The small /431 gap alone is weak evidence (19 vs 13 discordant); paired changes do help some field choices. Keep fresh requests mixed with randomized orders. Both now produce YES for 172/192 BoolQ questions, so don't confuse valid labels with comprehension.

**Scoring detail.** Earlier “different structure” totals credited the proposal on call rows and the final answer on ordinary rows. Requiring the actual proposal **and** a correct reply on *each* member changes `words` 5 → 2/72, transfer 8K 13 → 10, transfer 24K 12 → 9, both of these branches 11 → 8. Use this stricter total going forward. No recorded rows changed. Fresh requests score 118/200 on the new one-field panel, 56/200 including exact digits after the call, zero cases that also avoid both wrong calls. Started `dispatch-words` from that checkpoint.

### 25 December 14:13 UTC · Relevant words are enough to fool the model

After 6K dispatch updates, **2,072/3,512** exact APIGen calls, up from 1,828. Calls with the right tool available hardly changed (3,483 → 3,481); wrong calls with it removed fell from **3,476 to 1,036**. Requiring an exact proposal in both orders *and* no call on removal improved from 2 to **1,365**. The absent condition checks the first decision, not what it says afterwards.

Here's the catch. Compare the words in a request to the name, description and parameters of its best-matching remaining tool (lowercase alphabetic strings ≥4 characters, `availability_lessons._terms` stop list). With no shared terms it still calls 24.4% of the time (3,123 requests). With one shared term that's 68.6% (360), with at least two 89.7% (29). These are different questions. In the controlled 200-request probe, **same question**, it refused 114 completely unrelated replacements (all clean refusals) and **zero** near misses. It also started a call on 51/52 requests with a required field missing.

- On the 45 separately phrased calls, 25 correct proposals and numerical answers, but only nine exact requested replies, e.g. “The sailing time for Ash is 09:45.” when asked for just `09:45`. Still an improvement from zero literal completions. Two different tasks here: retrieving the fact and following the response contract.
- [EffectWorld](https://arxiv.org/abs/2610.35981) reports that refusal templates can wipe out valid calls on other benchmarks. Keep measuring both. Added `call_confidence.py` to compare how the call-vs-text score moves **on the same request** even when the winner barely changes. Measure only; no decoding heuristic.

### 25 December 14:22 UTC · A source for more realistic calculator problems

SVAMP is deliberately harder than ordinary template exercises ([Patel et al.](https://aclanthology.org/2021.naacl-main.168/)). I want a way to change the wording and number range without changing the task. Keep all SVAMP for evaluation. In [GSM8K train](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), just 43/7,473 examples had exactly one annotated integer binary expression with the annotated final value and two explicit numbers in the question. Too few to justify cycling through. No GSM8K training.

[The TinyGSM paper](https://arxiv.org/abs/2312.09241) reports 81.5% with **two 1.3B** models, generation and verification. That's not a prediction for one 54M greedy model. Took only [shard zero](https://huggingface.co/datasets/TinyGSM/TinyGSM/tree/5049a7840fa546985eaae4c698d5daf6fdf7b47d/data), 696,830 stories. `school_problems.py` reads the program as text, recognizes a restrictive grammar for literal assignments and one binary operation and recomputes the answer using our four operators. Never run or import the programs. Compare digit- and punctuation-normalized problem fingerprints against both SVAMP splits and GSM8K test, without referencing answers.

The source **can be wrong**. For instance, the first extract added the separate times for two people mowing the same lawn together; another solution omitted a second person's equal contribution. The next sample surfaced a contradictory quantity, truncated names, and an addition problem using the same people and fruit as our desk subtraction question. Rejected both drafts. Filtered extra quantities and combined rates, malformed prompts and that demonstration name. Final `school.json` (`b3a31cea9d07`) has 24,758 distinct patterns: 1,751 sums, 4,612 differences, 8,699 products, 9,696 exact divisions. All have the two actual operands, a bounded positive integer result and no fingerprint overlap. That's not a guarantee the story implies the equation. Prepared, **not trained**. Decide the response format from the matched experiment.

`clarification_score.py` will run 52 interactive development cases using `reply.py`. Each question has a two-field menu requiring clarification and the very same question with a one-field menu sufficient to act. Verified the paired requests, arguments and declarations. Use the model's actual question, give the missing value only if it asks for the right field, then give an inert result only if the subsequent name and ordered arguments are exact. Track whole exchanges and unnecessary questions separately.

### 25 December 14:32 UTC · Are the distractors introduced too early?

At 12K dispatch steps, 35/64 tracking pairs got the **same wrong answer twice** even though the critical fact changed. On one-step signed rules, 38/50 unknown cases were correctly labelled but only 34/78 decidable cases. More words in the solution may not help if the model can't first select the right premises. A [124M curriculum study](https://arxiv.org/abs/2505.11643) reports faster acquisition but worse final-answer performance; test it here rather than adopting it.

Prepared two 12K plans using the actual [bAbI v1.2](https://huggingface.co/datasets/facebook/babi_qa) English 10k **train** files ([Keras mirror](https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz), `84f5296ab9a1…`, Facebook, Inc., [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). The original download URL was dead. The mirror is an older distribution without prepared validation splits. `support_lessons.py` withholds whole stories by fingerprint, drops previous questions and answers, preserves chronological order and only asks when at least one distractor is present.

- Tasks 1, 2, 5, 6, 9, 10, 11, 14, 15 and 18: location, object transfer, argument roles, yes/no, negation, uncertainty, pronouns, time, deduction and size. 2,160 presentations per task. Remaining 70% replays tools, reading, arithmetic and general assistance.
- `fullstory-words` (`e18c2f9a5315bf`) sees all preceding facts every time. `support-words` (`b2daadaab5a700`) sees only the annotated supporting events in its first 1,800 bAbI batches. Checked 10,200 byte-identical updates, 10,800 shorter prompts, **all 1,019,922 target tokens identical**. Same number of steps; 464,727 fewer input positions. The second 6K steps are identical, no hints.
- `support_score.py` always tests full stories. Use 100 withheld examples per task, with a second presentation changing names, nouns and locations throughout. No full evaluation paragraph occurred in either training view. Individual facts recur. All 1,000 prompts and all 600 open-answer targets change. Require both presentations for paired credit. Compare to the existing independent tracking and application tasks.
- [ProofWriter](https://arxiv.org/abs/2012.13048) gives an additional transfer check: 300 distinct [open-world development theories](https://allenai.org/data/proofwriter) and 900 claims. Equal true/false/unknown **within** each theory; one needs all three. The 100 theories at each depth require 0, 1 or 2 steps for their decided claims; unknown means no proof either way. No ProofWriter training: the archive doesn't state redistribution/training terms. These are development subsets, not official scores. Combined 2,900-item identity `7b49fa60123b2d`. Both plans remain untrained.

### 25 December 14:44 UTC · Removing a tool works. Substituting a similar tool doesn't.

| Measure | Before | 6K | 12K | 20K |
|---|---:|---:|---:|---:|
| APIGen correct name and arguments /3,512 | 1,828 | 2,072 | 2,258 | 2,191 |
| Correct both menu orders /3,512 | 1,571 | 1,836 | 2,075 | 1,999 |
| Tried a call after removal /3,512 (lower better) | 3,476 | 1,036 | 700 | 329 |
| Correct both ways and no call after removal /3,512 | 2 | 1,365 | 1,680 | 1,820 |
| v3 correct /720 | 286 | 309 | 295 | 294 |
| Both calls and changed results /100 | 40 | 47 | 40 | 44 |
| Near / far replacement errors, each /200 | 200 / 200 | 200 / 86 | 200 / 72 | 200 / 1 |
| Different task structures completed /72 | 8 | 13 | 17 | 11 |
| Requests asking for the needed field /52 | 7 | 1 | 3 | 0 |
| Both short arithmetic changes /64 | 41 | 32 | 33 | 42 |
| Both edited review labels /191 | 155 | 163 | 151 | 151 |
| SVAMP bare question /700 | 24 | 17 | 18 | 24 |

Continue from `dispatch-words/step-20000.pt` (`e7712b0c7847…`, 72K from the base). The 12K snapshot leads on positive external calls; the next 8K loses 67 there but prevents 371 more false calls and gives 140 more paired successes. Responses to unrelated tools are real stopped refusals in 199/200 private lookups. On APIGen that's only a first-token check. Nine retries, 3,103 MiB allocated peak, ~101 ms/update late in the run.

**Not just the call bias.** For each request compare log odds of the first call token against all other tokens with and without its function. On APIGen the correct menu wins 1,902 → **3,505/3,512** pairs; area under the ROC curve goes from .512 to .993. Median log odds for the offered tool barely move (+7.33 to +7.34) while the missing tool falls from +7.30 to −3.46. No threshold used to produce the table.

On close substitutions the correct menu now wins 162/200 (up from 46), including 82/100 with a fixed opaque name and changed description. But the median separation is only +0.17 log odds, both menus score over +7 and the unpaired AUC is .648. No reliable global cutoff. On the live clarification check, 51/52 valid one-field calls but **52/52 guessed calls** with two required fields and one supplied. Weather still asks for a day even though the city is sufficient. Prioritize schema and state, not merely withholding more often.

**Before the next fork.** When the answer must be digits, always returning `2` gets 55/700 SVAMP development stories on this distribution, more than the current 24. Giving the model the actual equation yields 77, but it also fails to obey the answer format. On 544 one-step problems with both operands available, 21 exact unassisted answers vs 10 with a named calculator and five with aliases, counting only valid calls followed by the answer. For matched reading, 0/189 QuaRTz and 21/418 ROPES pairs, vs 0 and 16 without background. Zero strict correct COPA reversals. Started the worked-solution branch at 14:44.

### 25 December 14:53 UTC · Check the question, not just the numbers

[Patel et al.](https://aclanthology.org/2021.naacl-main.168/) found that removing the question entirely still left many arithmetic problems solvable by shortcuts. [GSM-IC](https://proceedings.mlr.press/v202/shi23a.html) shows the cost of including an irrelevant fact. [Pre-Calc](https://aclanthology.org/2024.semeval-1.211/) found some transfer from calculator learning with different architectures; they train on SVAMP, which we keep out of training.

`school_plan.py` selects 17,608 different filtered TinyGSM problems: 14,400 calculator prompts and 9,600 unaided prompts with smaller operands, some shared across the two tasks. Even before adding irrelevant facts, 1,614 tool problems and 885 plain ones put the two subtraction/division operands in the opposite order from the calculation. Contrast to our toy data: mostly two obvious numbers; **324 of 544** eligible SVAMP development questions contain more than two. Randomly insert unrelated facts into half the school presentations, with the extra number distinct from either input and the answer.

Another 3,840 paired stories share their context and tool menu, but the last question changes total to difference or grouped count to individual share. Use both explicit and implicit requests for a calculation, keep output-only instructions separate from free equation answers. Proposed 16K plan: 33% new arithmetic, 3% symbolic replay, 26% dynamic tool binding, 16% availability/field contrasts, 22% language and reading. Defer encoding until the near/far replacement comparison picks the replay. The source selection is done; this is not a measured improvement.

### 25 December 14:53 UTC · Do previous turns help actual calls?

Added a development control from [Rastogi et al., AAAI 2020](https://arxiv.org/abs/1909.05855), [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), archive `19da4aa3159d…`. **Evaluation only.** These are simulated conversations rewritten by people, not live customer logs. Of 2,482 dev dialogues, 2,204 start with a read-only operation. Keep only 1–3 arguments with unique span values in user turns linked by annotations to the recorded call. No attempt to normalize tomorrow's date or infer defaults. Render the spoken values and specialize optional parameters to the used signature, so this isn't the official SGD task.

`dialogue_calls.py`: 1,413 conversations, 14 services, 418 one-turn, 995 with supplied dialogue history; on 450 at least one field was last provided in an earlier turn. Each menu has three different functions with the same number of parameters. Positions 497/465/451. No name in the existing v3, APIGen or near/far dev name sets. Score intact and reversed. On 215 examples changed exactly one earlier location and corresponding argument, with last assistant question, user reply, and tool declarations fixed. Check both originals and replacements. All 1,413 sequences fit within 207 positions, no prior results. Identity `81685ebadbe6…`.

The call scorer now treats earlier assistant **text** as supplied input rather than trying to match it too; applies only to histories preceding the first proposed action. The original one-turn scores are unaffected. Never contact a service. This control measures using provided history, not the ability to ask the right question oneself.

### 25 December 15:07 UTC · Does having to use an earlier message matter?

After 8K updates of the worked-solution fork the model asks for the right missing field in **44/52** development cases (previously zero). However it now uses 23/44 supplied facts rather than 44/44 and repeats or loses other information. Getting the question right doesn't establish that it can combine the answer with an earlier user request. [AskBench](https://arxiv.org/abs/2602.11199) motivates evaluating the whole interaction; use exact known slots rather than a judge. The [When2Call](https://arxiv.org/abs/2504.18851) training result also distinguishes this from single-call accuracy.

Checked the public training conversations first. Of 112,960 Glaive rows, 16,241 have two user turns leading to one function. Applying the existing everyday-task, read-only, literal-value, held-name and question filters left 424 candidates with just 118 distinct first utterances. Only 44 needed arguments from **both** turns. Didn't train a branch on that narrow slice.

Prepared `restated-words` and `followup-words` (`conversation_plan.py`). In one, after a question or earlier confirmation the user restates the entire request. In the other, they give only the missing value, or refer back to the identifier. The assistant targets are the same. Both plans have 60K examples at 10K steps:

- 3,600 distinct v3 **training** requests over 589 functions (3,164 two-field, 436 three-field), using a removable literal identifier. Give two histories per request. Supervise exactly the call through EXECUTE; no training on the earlier acknowledgement and no fictitious result.
- 2,000 everyday six-way sets across seven domains, with and without a required date, and with and without a relevant supplied observation. One history in each set changes. Weather and local time are now familiar **topics**; the desk prompts are development illustrations, never a blind test.
- Audited every encoded difference. 6,800 identical replay batches plus 10K common episode rows. All 9,200 changes affect **only the last user turn**; all 1,329,735 targets match (`96f100588c8d…`). The short-follow-up arm has 94,129 fewer input positions. None of the 641 function names on changed rows occur in v3 validation, APIGen, the near-miss test, or SGD. Plan hashes `d7c00d4e1e4ca4` and `9cdbdce579e79c`. Compare on actual clarifications and SGD earlier-slot/relocation pairs, not training loss.

### 25 December 15:14 UTC · The first complete clarifications; equations versus language

`worked-words/step-16000.pt` (`e1912c159a26…`, 1,534 s training, eight retries) learned to ask “Which library?” or “Which room?” from other slot families. **50/52** right fields, 49/52 direct calls with the reduced sufficient schema. Using its own question plus the short user reply, **33/52** made the exact call and returned the recorded number, also solving the one-field control. Two guessed immediately; 17 asked correctly but didn't complete the call. Parent completed zero. At 16K the supplied-fact number recovered to 41/44 (zero verbatim sentences: e.g. omitting “recorded”); this had fallen to 23 at 8K.

- v3 314/720 exact, 252/681 both orders, 99/431 both field and menu orders, 43/100 changed answers. APIGen 2,236 exact and 2,051 both, but 813 mistaken calls when removed vs 329. 138/200 complete near-test positive exchanges, 27 errors on far negatives and **all 200** errors on close negatives. Some forgetting of the earlier lesson.
- Full SVAMP development: 699/700 number-like answers. Exact when given the equation **77 → 324**; exact when given the story **24 → 53**, still below the constant 55. Of 544 one-step stories, 50 correct without a tool and **none** with a named or opaque calculator when a call was explicitly requested. Only two named calls attempted. Of 99 one-step stories with exactly two numbers, operands at most 20: 94 correct on equations vs 26 on text. “If Sally had … John took …” gave `5 + 2 = 7` but the short digits-only version gave `3`. No inference of general subtraction ability.
- QuaRTz improved from zero to 65/189 paired answers, but **64 without the background**. ROPES 80/418 pairs with the background versus **118** keeping only the situation and question. In 25 cases the paragraph helped, in 63 it hurt. A lot of the apparent reading progress is answer-format learning. Edited-review pairs 161/191; inference triples 18/200. COPA still zero correct both ways.
- Started `assisted-words` from the **same** dispatch checkpoint, not the worked branch. Both branches see the same field, digit, passage, chat and ordinary function-call lessons. Don't attribute these shared improvements to equation explanations.

### 25 December 15:29 UTC · Set a harder calculator baseline before looking at the second arm

The 544 calculator questions aren't balanced. Simply choosing subtraction gives 287 right operation names. Take the first two numbers in reading order and send the larger first to subtraction, without understanding a word: **150/544 correct calls** (155 numerical answers by coincidence or correct call). 103/220 on the clean problems; 47/324 with extra quantities. This requires knowing the correct subtraction function and parameter meanings. As a perfect-operation comparison, just the first two numbers in descending order would supply the correct arguments on 309 problems, including 89/324 with extra quantities. These are baselines, not changes to the assistant. Don't claim robust quantitative reasoning from beating bare answer generation.

For generalist comparisons, use unweighted means within these development groups rather than pooling thousands of unrelated examples:

- **Operation stability**: both v3 menus, all four v3 field/menu layouts, both APIGen menus.
- **Completed assistance**: both returned values after a valid call, clarification chain plus sufficient control, both API calls plus no call after removal, and the private-record positive and refusal combination.
- **Grounding**: supplied number, answering a span, recognizing an unanswered question.
- **Dialogue**: both public conversation menu orders, exact action requiring earlier evidence, both earlier-location substitutions.
- **Instructions**: both members of the two strict YES/NO panels, BoolQ, both human review edits.
- **Reasoning**: tracking pairs, logical pairs, inference triples, full transfer pairs including replies.
- **Numbers**: unassisted word problems, correctly routed and answered single steps with named and opaque functions.

These are comparison aids, not scores on a public benchmark. Keep checking important regressions and direct examples. In particular, a specialist arm doesn't earn adoption just by improving one easy format. Use the novel reserved panels only after choosing the checkpoint.

### 25 December 15:45 UTC · Keep the worked branch; use smaller calculator doses

Both 16K runs started identically and differed on only the 2,240 batches described at 13:01. The calculator fork `assisted-words/step-16000.pt` (`83528b9e4647…`) took 1,539 s, five retries. A tool is useful **after** choosing the operation, but the choice is far from solved.

| Development count | Worked | Calculator |
|---|---:|---:|
| SVAMP story /700 | 53 | 58 |
| Supplied equation /700 | 324 | 302 |
| Correct named call then final answer /544 | 0 | 71 |
| Same with opaque tool names /544 | 0 | 63 |
| v3 exact /720; all layouts /431 | 314; 99 | 308; 101 |
| Number-only transfer calls plus correct strict answer /45 | 11 | 22 |
| Full interactive clarification plus sufficient control /52 | 33 | 33 |
| Took supplied value without calling /44 | 41 | 22 |
| APIGen exact calls in both orders /3,512 | 2,051 | 2,067 |
| False call when absent /3,512 | 813 | 1,072 |
| Tracking pairs /64 | 30 | 19 |
| Edited review pairs /191 | 161 | 161 |
| SGD exact /1,413; both orders /1,413 | 597; 464 | 607; 481 |
| SGD earlier argument /450; both location changes /215 | 146; 53 | 148; 55 |

- The calculator branch attempted 542/544 named calls. Operation right 164 times, arguments right with the operation supplied 229 times, all 71 exact calls led to correct answers, only 33 calls exact in both orders. On the same questions without tools, 56 correct. The calculator fixed 55 and lost 40, with only 16 correct either way. 49/220 complete without extra numbers vs 22/324 with. Below the 150 shortcut and very sensitive to names. Working out **which question was asked** remains the bottleneck.
- On SGD the three-argument calls were particularly bad: 22 and 19 correct out of 264. The dispatch parent itself got 598 total, 146 earlier-slot and 46 location pairs. Clarifying improves reliably on synthetic cases but **not yet** on these supplied conversations. No COPA paired successes in either arm.
- Mean across the seven development groups: dispatch 34.0, worked 37.3, calculator 35.7. One run each, not a statistically established ranking. Keep the more grounded **worked** snapshot for subsequent training. Preserve calculator coverage via 508 updates/3,048 examples in each next plan; revisit the task with natural language rather than the toy wording alone.

Began the matched decision-mask experiment at 15:44. On the parent 713/1,273 first failures on APIGen are the first substantive token of an argument (7.5% of targets but 54.4% of loss). On v3, first argument token 148/405, first function token 122/405. This diagnostic batches eight and includes later v3 turns; its exact counts of 315 and 2,239 differ slightly from the action-only batches of ten (314 and 2,236). Treat changes that small as noise. Use the original action scorer for comparisons.

### 25 December 16:01 UTC · Plan a generalist consolidation pass, not a final specialist

At 6K uniform updates, correct missing-field questions reached 52/52, but held passage answers and correct abstentions had moved from 38 and 51 (each /96) to 20 and 85. Different domains can reward the same shortcut: ask more, decline more, copy more. On the natural tool comparison the calculator branch gained 116 APIGen calls and lost 110 relative to worked, but introduced 285 false calls and fixed only 26. Keep the control checkpoints, don't automatically promote a longer-trained model.

`consolidate.py` prepares a subsequent lower-rate mixture. The plan is 12K steps at 0.000015 if time and behavior support it. The near/far and dialogue source choices depend on their measured usefulness. It has **not** started.

- 48% mixed tool batches, including crossed field orders, missing functions, clarification, natural histories and result delivery.
- 12% school, arithmetic and calculator, 6% full bAbI stories, 5% ordinary causal questions, 10% tracking, logic, inference and sentiment replay.
- 19% directly from the training pools: 7% real SQuAD-v2 contrasts, 3% balanced BoolQ, 2% basic replies, 4% concise chat, 2% dialogue and 1% constraints. Keep complete conversations. Available 3,724 short chats, 2,322 dialogues and 910 format prompts. Some may have been used before.
- The SQuAD-v2 pairs use a **shared paragraph and identical instructions**; change the actual question to switch between an extractive answer and UNKNOWN. Found 2,979 such pairs, checked every pair has a different question and opposite answerability. Plan uses 2,520 of them. No change to inference; the point is to discourage guessing by passage or instruction alone.

### 25 December 16:27 UTC · Tool missing and tool unnecessary are not the same

Normal 12K control took 1,428 optimizer seconds; 100,000 total updates along that trajectory. The first 6K of both arms got 312/720 calls exactly. But with a matching operation and the result already stated the priority mask called **44/44** times, ordinary loss **21/44**, parent **3/44**. Both still got 32/32 simple context answers with an irrelevant menu. That's a specific regression, not wholesale loss of reading.

- [When2Call](https://aclanthology.org/2025.naacl-long.174/) separates asking and abstaining from calling. [Paturi et al.](https://neurips.cc/virtual/2026/loc/paris/179958) report that even offering a tool can change answers. [When2Tool](https://arxiv.org/abs/2605.09252) investigates whether a signal is present even when default generation doesn't use it. Different scales, and contextual sufficiency here is not general knowledge. Don't assert a prompt or classifier fixes this.
- Inspected actual training streams. The new loss arms do replay removals, but have **no** `availability` or `decline` batches specifically contrasting supplied information. These were in the earlier phases. Allocate 5 of the existing 48 tool percentage points at consolidation to those contrasts instead of more positive calls. The 480 availability batches have four conversations with an observation, one answer directly from the right entity's information and one question each. The 120 decline batches have no observation. No new development-derived examples.

### 25 December 16:41 UTC · Masking easy outputs helps some choices and damages abstention

Same 12K batches, 3e-5, 1,428 vs 1,424 optimizer seconds. Model SHA prefixes `7b7ab69ccc41` (ordinary) and `56986110111d` (prioritized). Only the targets on action batches changed, not inputs, decoding or architecture. Do not compare scalar training losses: their denominators are different.

| Development outcome | Ordinary | Prioritized |
|---|---:|---:|
| Exact v3 action /720 | 316 | 336 |
| Both menu orders /681 | 241 | 258 |
| All four menu/parameter orders /431 | 106 | 100 |
| Both changed results end to end /100 | 47 | 50 |
| Asked for correct missing field /52 | 52 | 48 |
| Finished clarification and result /52 | 33 | 29 |
| Used fact instead of calling /44 | 21 | 2 |
| Exact public APIGen action /3,512 | 2,238 | 2,215 |
| Wrong call after removing action /3,512 (lower better) | 824 | 1,136 |
| Both orders and no wrong call /3,512 | 1,579 | 1,405 |
| Public SGD exact /1,413 | 657 | 698 |
| SGD needs earlier information /450 | 163 | 184 |
| SGD correct for both earlier locations /215 | 54 | 63 |
| One-step stories solved with named tools /544 | 74 | 66 |
| SVAMP text / supplied equation, each /700 | 48 / 308 | 55 / 335 |
| Both edited reviews /191 | 161 | 160 |
| All three natural inference examples /200 | 20 | 24 |

The intended effect is real **in some places**. V3 gained 50 exact and lost 30. First errors at the initial operation or argument content fell from 270 to 242. But outside that corpus, initial misses only fell from 902 to 882 while space and execute errors rose from 156 to 229. The absent-tool error penalty was 360 introduced, 48 fixed, +8.9 points (rough paired interval +7.8 to +10.0). Both called on **all 200** confusing replacements. Supplying evidence changed net correct ROPES pairs by +18 with ordinary loss, zero with prioritized loss.

The best case for the mask was public dialogue: 10 earlier-location pair gains for one loss, and 31 rather than 19 correct three-field actions out of 264. Not worth a blanket change. The seven-family development comparison was 37.3 parent, 37.0 ordinary, 35.5 mask. Keep `worked-words` as a candidate. Continue experiments from ordinary to retain modest calculator and conversation gains, with no mask changes. Its 3,048 calculator lessons matched or slightly beat the separate branch's 13,440 on total solved, **not** evidence of an optimal dose. Both branches still get the open-ended apple story wrong and repeat themselves when asked about planting a seed.

At 16:41 started `ordinary-words` (separate experiment on everyday cause and effect; not the name of the loss control). Hold out COPA and OpenBookQA, check whether A/B predictions change with options and remain semantically correct.

### 25 December 16:43 UTC · A second way to ask the same causal questions

Before everyday lessons, the free response was one letter and stop for only 17/500 COPA dev cases. Restricted to A and B, the model picked B on 489/500 first layouts, and stayed with the same letter across 489/500 reversals. That makes it hard to tell whether it doesn't know the answer or doesn't know how to output it.

`cause_text.py` uses the same 500 development items and asks for the **text** of the best choice, not a letter. Require a stopped response matching the whole option, ignoring only outer whitespace. Repeat with both orders. Then exchange premises among the 250 cause questions and separately among the 250 effect questions, keeping options fixed. All 500 premises changed; each appears once in each condition. Compare against agreement with the **old** key, not a new truth label. A correct copy alone isn't causal reasoning. A 24-token allowance exceeds the longest correct option (15 tokens plus stop). Run after the current block to keep the 2080 exclusive; no blind data involved.

### 25 December 17:17 UTC · Can follow both formats, weak evidence of causal discrimination

`ordinary-words/step-18000.pt` (`d3193087d551…`), 118K total updates, 1,733 optimizer seconds for this phase. The actual packed two-choice letter answers were 3,354 A and 3,394 B. On the exact wording used for scoring they were 1,140 A and 1,130 B. Answer imbalance doesn't explain the scale of the bias.

| COPA development /500 | Parent | +6K | +12K | +18K |
|---|---:|---:|---:|---:|
| Valid letter and stop | 17 | 500 | 500 | 500 |
| Correct, original layout | 10 | 250 | 246 | 250 |
| Correct in both orders | 0 | 0 | 5 | 9 |
| Same ranked letter on reversal | 489 | 500 | 485 | 485 |

At +6K, B every time. At +12K, A on 490 original layouts. At +18K, A on 482, including **all 250** consequence questions. Mean top-letter correctness over both layouts 50.3%. OpenBookQA 25.8%, with the supporting fact 26.3% (four options). That's not a demonstration of reasoning.

**Asking it to copy the sentence instead:** exact complete choices went from 0 to 498/500. Now 266/500 correct in the first order, 265 in reverse; 190 right in both orders and **156 consistently wrong**. Replacing each premise with a different premise of the same type gave 255 and 252 matches to the original key, and 170 both orders. Original-layout difference +11 (48 gains, 37 losses, approximate paired interval −1.4 to +5.8 points); both-layout +20 (56 gains, 36 losses). Large improvement in binding a phrase rather than a letter, small possible contribution from the actual situation. Reserve the same two response formats and premise control for COPA test, after freezing. `"The seed will grow."` on the familiar prompt, still `"She has 5 + 2 = 7"` on the open apple question, 3 when asked for the digit. Single examples are not the result.

**Keep as a fork, not an overall winner yet.** V3 339/720; both menu orders 241 → 277/681, all layouts 106 → 130/431 (39 gains, 15 losses). Both changed results 47 → 53/100. SGD both orders 534 → 561/1,413. Costs: complete clarifications 33 → 24/52, APIGen wrong actions when unavailable 824 → 1,292/3,512, joint 1,579 → 1,280. Mean development groups 37.0 → 37.7. No attribution to ordinary questions alone: the mix also included 16,200 field-binding presentations.

Next start the matched unrelated and same-service replacement arms from here, specifically because the stronger binding is coupled to worse refusal. Current 200/200 calls with the right operation, **200/200 also with its near replacement**, 119/200 with the unrelated replacement. Positive call odds exceed corresponding near-negative odds in 138/200; AUC 0.597, only 0.557 with uninformative function names. Need to preserve actual correct calls and replies, not simply suppress them.

### 25 December 17:42 UTC · Separate memorizing a field alias from reading a description

At 4K updates both arms still called on 200/200 same-topic substitutes, although they had learned to refuse the unrelated ones (12 and 9 mistakes). Their mean contrast losses over updates 3,001–4,000 were 0.057 and 0.058. A lower combined loss doesn't tell us whether the model understood the field or merely learned the fixed phrases, handles and result format.

`familiarity.py` tests 384 fresh IDs (zero overlap with 4,800 training IDs) evenly split over the 24 familiar services. Each question has a valid and a wrong-field menu. Score first-token call preference twice: first with the familiar naming scheme and then with arbitrary handles held identical across the pair. Verified that **only one description** changes in all 384 renamed pairs, not the question, names, slots or parameters. This is an intermediate diagnostic, not a new held-out domain or a check of argument construction. Apply to the common parent and both endpoints.

### 25 December 17:51 UTC · Hard negatives worked on familiar fields, not on unseen services

Two 8K continuations of the 118K branch. Same positive targets, replay and order, three calls and three refusals per contrast batch. 719 vs 721 optimizer seconds. Local model digests start `f185a5ac5c7a` (unrelated) and `7f820ebf0e37` (same service).

| Development outcome | Parent | Unrelated replacement | Same-service replacement |
|---|---:|---:|---:|
| Fresh ID: call when right, don't when wrong /384 | 0 | 1 | **384** |
| Same, with arbitrary fixed handles /384 | 0 | 2 | **383** |
| New services: exact call in both orders /200 | 115 | 161 | 163 |
| New services: correct call and answer /200 | 115 | 168 | 175 |
| New services: calls on unrelated substitute /200 | 119 | 10 | 8 |
| New services: calls on near substitute /200 | 200 | 200 | 200 |
| Public APIGen exact /3,512 | 2,216 | 2,179 | 2,179 |
| APIGen calls when unavailable /3,512 | 1,292 | 875 | 697 |
| Both orders and refrains if removed /3,512 | 1,280 | 1,498 | 1,602 |
| Public SGD both orders /1,413 | 561 | 567 | 573 |
| Both earlier locations correct /215 | 55 | 58 | 61 |
| V3 exact /720 | 339 | 331 | 324 |
| Supplied number without a call /44 | 26 | 43 | 35 |
| Asked correctly then completed dialogue /52 | 24 | 28 | 26 |

For the first two rows, count **only** a change in the initial call token's preference, not a correct name or arguments. Changing names alone did not erase the learned distinction. All 24 familiar domains gave perfect paired behavior before alias changes. With new services, the positive had higher first-token call odds than its near-negative in 138 → 162 → 169 cases; corresponding ROC AUC 0.597 → 0.639 → 0.710. The near arm's median log odds were +9.57 when available and **+9.03** when wrong: both trigger a call. Zero full successes on this challenge for every model. Domain, wording and schema change together; don't pin this on any single one. A varied description intervention is worth testing, not a hand-picked threshold.

**Decision.** Retain the unrelated arm (best seven-group mean so far: 39.2 vs 38.2 near, 37.7 parent). Continue with the near arm for stronger transfer to public APIs: 208 false calls fixed, 30 introduced, no net exact loss (40 gains, 40 losses). +104 joint successes, approximately +3.0 ±0.8 percentage points over the unrelated control. This is a choice of training direction, not yet the final model.

**17:51** Started `school-words`, digest `c824c961bab613`, from the same-service arm. 16K batches of six, 12,656,645 input and 1,958,509 target positions. Of 96,000 rows, 14,400 natural calculator requests, 9,600 natural short answers, 7,680 matched focus examples, 2,880 symbolic and 61,440 other replay. No positive operation name from held v3, APIGen, SGD or the new-service panel. One APIGen name (`get_job_status`) occurs only as a distractor, as in earlier replay; no exact APIGen descriptions or questions.

### 25 December 17:55 UTC · Test variety rather than more examples of the same fields

`property_plan.py` creates a third 8K arm for the original 118K checkpoint. The earlier near intervention could fit a fixed set of 48 attribute meanings. Here, for example, a service may offer March visits, a request may ask for April visits, and the two questions and two tool descriptions are crossed to create two correct lookups and two refusals. Neither the question nor the tool declaration by itself determines whether to call. The third pair uses another record. A function handle is random, stays the same in a positive/negative pair and serves at least 22 subjects across the curriculum.

- 4,800 different questions, 3,200 IDs, 24 subjects, 133 count nouns and 2,012 distinct subject/attribute/period combinations. Of 4,800 paired edits, 1,602 change time, 1,599 change what was counted within a fixed time, and 1,599 switch the property without a date.
- Validated each pair's requested property, qualifier, argument, positive result and negative substitution. No overlap with the evaluation operation names or exact APIGen descriptions and requests. `properties-words` `38f40bb25cf4d5` has precisely the previous 6,400 non-intervention batches (`63f807152eed5e`); overall 826,187 vs 828,681 target positions. Unlike the original comparison this **does** change target names, result space, domains and phrasing. It tests a recipe, not the isolated causal effect of the number of properties.
- Require increased successful **both-order calls + answer + both refusals** on unseen services. Also inspect public APIs and the earlier 24 services; reducing positive calls indiscriminately does not count. Do not change the runtime call threshold.

### 25 December 18:21 UTC · A real change in operation selection, not reliable argument selection

`school-words/step-16000.pt`, SHA `c654f1066cb9…`, 1,504 seconds of optimization, 142K cumulative updates in this branch. Held development questions, not accuracy on the TinyGSM lessons:

| Outcome | Before | After |
|---|---:|---:|
| SVAMP answer from story /700 | 61 | 137 |
| Answer given equation /700 | 350 | 387 |
| Correct named operation /544 one-step | 162 | 429 |
| Correct arguments given the name /544 | 200 | 240 |
| Correct named call and final number /544 | 66 | 179 |
| Same with arbitrary operation names /544 | 72 | 107 |
| Named call exact in both menu orders /544 | 34 | 150 |
| Named solved, only two numbers /220 | 44 | 130 |
| Named solved, extra numbers /324 | 22 | 49 |
| Both edited review labels /191 | 156 | 161 |
| Natural inference triples /200 | 12 | 24 |
| SGD both orders /1,413 | 573 | 504 |
| APIGen both orders and no false call /3,512 | 1,602 | 1,495 |

**What improved?** 104 unaided gains vs 28 losses, +10.9 points (rough paired interval +7.7 to +14.0). All 700 returned a number. Named calculator solved +20.8 points, opaque +6.4. For 99 stories with only two numbers and both operands ≤20, supplied equations went from 97 to 99 correct, story-only from 31 to 63. On 26 natural story patterns with different numbers and final questions requiring different operations (normalize body digits, take the first lexicographic differing pair per pattern), the correct operation on **both** improved 4 → 21. Correct arguments on both stayed 3. Complete solutions on both 1 → 0. This small diagnostic changes numbers too, not a clean question-only intervention.

**Limits.** Solved 25/100 addition, 84/287 subtraction, 24/53 multiplication, 46/104 division. Always subtracting the smaller of the first two numbers from the larger would already produce 150 exact named actions and 155 answers by value. With distractors, 217/275 failures named the right operation but couldn't deliver the right call. Only 38/544 exact across both menu orders AND both naming schemes. Controlled arithmetic pairs regressed 29 → 9/64: 75 → 30 strict individual responses /128, or 79 → 54 if a stopped reply ending in the right number counts. This isn't just formatting.

The familiar free-form apple prompt now gets `5 - 2 = 3.`; both digit-only directions correct. Watered seed: `The seed will grow and grow.` Correct Manchester action both orders, but one missing-city prompt called weather with `today` as the city. Supplied numbers 35 → 20/44. Seven-group mean 38.2 → 38.7. Keep as the next **reasoning** parent because of the new behavior; retain the earlier tool candidates. Started the independent property fork from `ordinary-words` at 18:20. It does not inherit maths training.

### 25 December 18:35 UTC · Compare directly to the first v1.1 tool run

Reused both 28,100-update `v11-28100-all.json` files from `trained-models/waltzer/evaluations/w11-8k-01{,-10b}-tools/`. Verified identical structured hash `643cd6146cef…` and corresponding index, schema, task and menu width for each of the 720 development requests. No inference on reserved prompts for this comparison. The rightmost column is the earlier 100 changed-result questions. It requires the exact action **and** the right numeric value with both supplied observations.

| Starting base and post-training point | Correct name /720 | Args given name /720 | Entire proposal /720 | Complete changed pair /100 |
|---|---:|---:|---:|---:|
| 5.325B specialist (28,100) | 388 | 276 | 160 | 9 |
| 9.953B specialist (28,100) | 383 | 261 | 177 | 11 |
| 10.001B ordinary (118K) | 586 | 400 | 339 | 53 |
| 10.001B distant midpoint (122K) | 594 | 398 | 347 | 49 |
| 10.001B school (142K) | 596 | 383 | 332 | 47 |

The 142K assistant gains 209 exact calls and loses 37 vs the first attempt, +23.9 points. Better on ten schemas, one flat, one slightly worse. Room equipment 17 → 55 of 60, building hours 23 → 52, word count 0 → 0. The **whole recipe** changed, including duration, data mix and word-boundary framing. Do not compare the specialists' full 10,600 averages directly to these balanced 720 or rank the two on pretraining alone. Highest intermediate exact (347) and best completed changed-result performance (53) are different snapshots. Include `distant-words/step-4000.pt` in the broad comparison before freezing; don't select it by peak alone.

### 25 December 18:43 UTC · Does varying the missing property generalize?

At 4K and 8K, the `properties-words` arm issued **199 and 197 wrong calls out of 200** for a closely related but unavailable operation. At 8K, 160/200 correct original exchanges, 145 right both orders, only 3 successful across all four conditions (including both declines). All three were descriptive names; no opaque name succeeded. Unrelated failures 1/200. The training contrast loss had fallen to 0.084 by 4K. The first-token call score ranked the right menu above its close alternative 187/200 times but usually **still called both**.

Against the original close negatives, APIGen correct calls 2,179 → 2,177, unnecessary calls 697 → 796, stable action plus correct decline 1,602 → 1,545 (116 gained, 173 lost). Alias success on training-domain services fell to 163/384 with the new negatives. v3 337/720, 120/431 all permutations, 47/100 changed-result exchanges, public dialogue 536/1,413 both, 56/215 earlier-city changes, 17/52 completed clarifications. **Keep the original close negatives**, not this broader but less transferable variant. Step 8K `7c945358e001`, 717 optimizer seconds. No final-set predictions.

For the intermediate v3 peak at `distant-words` 4K, APIGen positives 2,218, stable 2,031, but **1,312** false calls on removal, leaving only 1,266 jointly correct. Stronger on public dialogue (588/1,413 both; 59/215 both cities) and 128/431 permutations. Not a reason to choose its 48.2% v3 peak over better judgment. The two bAbI arms follow the school checkpoint; before either, only 342/1,000 story answers correct on original **and** renamed versions and 4/300 complete ProofWriter triples.

### 25 December 18:43 UTC · Are we evaluating remembered calls?

`lineage_audit.py` checked actual model and plan hashes, parent links, update counts, tokenizer, cursor offsets and the 852,000 examples consumed through `school-words` 16K. Compare all user turns before each proposal, ignoring case, punctuation, whitespace and a short list of numeric output instructions. Also replace digit runs with `#`. These are **distinct strings**, not row counts. A name counts separately for appearing anywhere in an offered menu vs appearing in an assistant-supervised call.

| Panel | Target names offered / supervised | Matching target descriptions | Matching prompts | Matching digit-masked prompts |
|---|---:|---:|---:|---:|
| v3 | 0 / 0 of 143 | 0/136 | 0/644 | 0/399 |
| APIGen | 1 / 0 of 3,512 | 0/3,479 | 0/3,442 | 6/3,392 |
| Public service dialogues | 0 / 0 of 12 | 0/14 | 0/1,403 | 0/1,403 |
| Novel service contrasts | 0 / 0 of 200 | 0/40 | 0/200 | 0/200 |

No normalized matches on 1,000 SVAMP stories (including the sealed IDs, by automated intersection only), 900 ProofWriter questions, or the 1,000 bAbI questions with either name set. No blind model outputs used. `get_job_status` was offered as a distractor, not a target. These checks cover **post-training**, not the full pretraining corpus, and cannot rule out semantic or structural duplicates. Generated lookups with renamed labels can still test a learned template instead of a new concept. Count bAbI as in-domain once trained, and require stronger evidence: alter descriptions only, ask both complementary questions, and change a key fact in an independent reasoning problem. Keep these controls separate from simple name scores.

### 25 December 18:50 UTC · Make the correct function name change while keeping the request fixed

**Change of priority.** General tool use matters more than learning a familiar service or collecting more paraphrases of it. Instead of spending the next two runs comparing repeated vs compressed last turns, use the compressed history in **both** and spend the comparison on what a name means. No result is claimed for the unrun dialogue comparison.

[Hammer at ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/d45e0bfb5a39477d56b55c0824200008-Paper-Conference.pdf) combines function masking with irrelevant tools. [Live API-Bench §4.3.1](https://arxiv.org/html/2506.11266#S4.SS3.SSS1) found obfuscation much more harmful when the descriptions were less informative. Those are far larger models. Here copying the correct arbitrary handle, understanding what it does, and knowing when *neither* fits are separate questions.

- `rebinding_plan.py` draws fresh read-only v3 training requests and filters Glaive and ToolACE. Reject repeated prompts, vary subject, match one- or two-argument menu sizes. 2,149 new batches (1,525 single-field, 624 two-field). Two questions each, both positive permutations and a missing-operation version: 4,298 distinct user questions, 8,596 calls and 4,298 declines. Both arms include 7,851 identical batches, including genuine short histories and half the familiar episodes. No changes to the model or decoder.
- In `named-words` (`2c9b506d88d798`), the name moves with the definition. In `rebound-words` (`a972676639b6ab`), random handles stay in place. The correct target changes on all 4,298 swaps. For single-field cases all declarations even share one parameter label. Checked the plan token streams with only names removed (`f0588c10f56d` in both). 1,017,330 vs 1,010,468 supervised tokens: the names differ in length. Same budget of 10,000 updates. A draft contained an APIGen name in fresh v3 data. **Never trained** that draft. Rebuilt both; zero offered or targeted name intersections in either plan with v3 targets, APIGen, public dialogues or novel services. No matching public API questions or descriptions.
- `switch_score.py` gives two unseen opaque labels identical fields. Ask each question once, then swap only the descriptions and require all four exact calls including values. All **2,078** changed pairs require a different name. Report separately: 839 APIGen pairings, 100 related-property pairings, then the same 100 with both subjects in both descriptions, one explicitly excluded. Plain word overlap strictly selects both targets for 821/839, 73/100 and 0/100 respectively, before extracting values. The first group is not a test of deep comprehension. Frozen development identity `1c7d9e46b778`.
- Independently authored `sealed_transfer.py` (`a02b1428d081…` over its records) is not an input to any lesson. Holds 32 two-service pairs, 48 opposite-answer fact pairs balanced in direction. Checked counts, key presence and distinctness without viewing prompts or predictions. Score once **after selection**. Recheck exact training ancestry and report the effect of excluding possible overlaps.
- Choose on usable unfamiliar services, wrong-action control, description switches and transfer to new reasoning problems. Do not sacrifice general actions and maths to get perfect renamed training-domain labels. Rehearsal moves six percentage points of v3 replay to the chosen routing exercise. `consolidate.py` still trains for at most the remaining study allocation.

### 25 December 19:06 UTC · More correct stories, worse transfer to changed names

The full-story arm finished its 12K updates in 1,071 optimizer seconds (`81446580de38`). Use the same 1,000 held-out full contexts in both vocabularies. For an additional check, take the six answer-span tasks. Find the last whole word or phrase from that task's set of possible development answers in the **story only**, ignoring case. In 373 of the 600 stories it would give a wrong answer. Report success on both vocabularies, not just the easier one.

| Test | School parent | Full stories 6K | Full stories 12K |
|---|---:|---:|---:|
| Original vocabulary /1,000 | 447 | 882 | 897 |
| Changed vocabulary /1,000 | 418 | 794 | 749 |
| Both /1,000 | 342 | 760 | 730 |
| Both when last candidate is wrong /373 | 44 | 224 | 200 |
| Both on renamed animal rules /100 | 0 | 15 | 3 |
| ProofWriter: all three labels /300 | 4 | 6 | 6 |

The last 6K fixed 50 renamed answers and broke 95. Named-vs-changed animal rules at the end: 52 vs 3. Some real tracking within familiar task structures, **not** reliable new deduction. ProofWriter unknowns correct: 25 → 28 → 19 of 300. Even a better 12K development average (39.1 vs 38.7) hides a regression: APIGen correct both orders **and** no call on removal 1,495 → 1,210, with 786 → 1,407 false calls. SVAMP unaided 137 → 140, named calculator 179 → 147, opaque calculator 107 → 127. Public dialogues with changed city 56 → 43/215. Clarifications improved 30 → 35/52; 52/100 changed-result transactions.

**Response:** consider the 6K midpoint before accepting the longer path. Replace the planned repeated bAbI rows in the final mix with 4,320 distinct **unused** training contexts (next 432 per task) and a fresh assignment of people, places, possessions and classes per story. Transform context, question and answer together, maintaining pronoun agreement, animal plurals and multiword objects. No substitutions shared with the renamed test dictionary. No full prompt overlaps with the story/proof panel. This is a generalization intervention in a mix, not a clean ablation of name variation.

### 25 December 19:27 UTC · No lasting advantage from first removing the distractors

Same 10,800 bAbI targets in the first half. With only supporting events during those updates, the model solved **465/1,000** complete original-and-renamed stories vs **760** with all facts. When the last plausible answer was wrong, 93 vs 224 of 373. This measures transfer to *unfiltered* inputs, not success given the hints. After the identical full second half, scores converge: 727 vs 730 (661 shared correct, 66 gains, 69 losses), and 203 vs 200 on the last-candidate traps. ProofWriter all three: 7 vs 6 out of 300. Hint-first took 1,061 vs 1,071 optimizer seconds. Not enough evidence to keep the staging complexity.

There is direct evidence of a shortcut. In 100 renamed animal rules, **none** of the stories or correct answers mention a cat. The full 12K checkpoint nevertheless answers `cat` 94 times. Hint-first 12K does it 76 times. It isn't just an inability to produce singulars from plurals: when the exact singular is in the text, full 12K gets only 1/67 right. The training label `cat` occurred 565 times in 2,160 examples, not an overwhelming majority.

Compared to full 12K, the supported arm (`33372703f2e6`) lost 3 public stable actions but reduced unnecessary calls by 227, for 1,346 vs 1,210 joint successes. Still below the parent (1,495). SVAMP unaided 119/700 vs 140, named calculator 152/544 vs 147, masked calculator 136 vs 127. Changed-city public dialogues 52 vs 43 of 215. Two different kinds of transfer, not one consistent winner.

[Kim and Schuster](https://aclanthology.org/2023.acl-long.213/) found some tracking transfer to new entities and longer sequences after fine-tuning, with harder splits still reducing performance. [Goodarzi et al.](https://aclanthology.org/2023.findings-emnlp.728/) found sensitivity to entity choice in prompting. [GSM-DC](https://aclanthology.org/2025.emnlp-main.674/) found benefits to training with strong distractors in maths. None of these establish our mechanism; all are reasons to evaluate the ordinary, distracting and changed-vocabulary versions separately.

### 25 December 19:31 UTC · Parent for the generic API experiment

Use `school-words` at 142K total, **not** the later story forks. The full-story midpoint was worth checking: its 760/1,000 robust story answers and 38.7 internal average hide 1,699 unnecessary calls on APIGen removal vs 786 for the parent. Joint decisions fell 1,495 → 1,017 (96 gained, 574 lost). Stable public dialogue 504 → 495; changed city 57 → 48. Named calculator 179 → 164, unnamed 107 → 132, unaided 137 → 118. No clear transfer win for a tool-using assistant. Hold the original parent and both vocabularies fixed for the two 10K routing trials.

| Checkpoint | Four public actions /839 | Four related actions /100 | Both terms mentioned /100 |
|---|---:|---:|---:|
| School | 256 | 31 | 9 |
| Full stories 6K | 272 | 24 | 7 |
| Support-first 12K | 258 | 27 | 7 |

The last test has the same names and questions as the preceding test but gives explicit included and excluded counts. School selects only 212/400 individual names there. At this point, nothing justifies a claim that it reliably interprets exclusions.

### 25 December 19:51 UTC · A strong control with ordinary function names

`named-words/step-10000.pt` (`aac9867e50af`, 835 optimizer seconds, 152K cumulative). Do not attribute gains to anonymization yet. This arm **never** reassigns names in the new examples. It still sees both positive permutations, a missing-operation contrast, and follow-up practice.

- v3 345/720, 277/681 stable, 56/100 complete changed-result exchanges. Public APIs 2,133/3,512 exact, 1,942 stable, 459 wrong after removal vs 786. Joint 1,495 → 1,719 (371 fixed, 147 lost). Public service dialogue 504 → 566/1,413 stable, changing an earlier city 57 → 65/215.
- Four exact calls with unfamiliar reassigned names 256 → **393/839**, related properties 31 → **48/100**, descriptions mentioning both terms 9 → 12. Of the 393 public successes, 389 have a strict word-intersection advantage on both prompts. On the 18 pairs with an overlap tie or misleading term at least once, results stay at **4/18**. A real improvement in matching descriptions and extracting arguments, not proof of understanding.
- Still 200/200 calls when the correct field is missing but a related one exists. Strict bare value on the new services falls from 195 to 91/200. That metric rejects extra words, even if the number is present. Only 61/200 complete original exchanges there. 52/52 appropriate clarification questions, but 29/52 fully completed. SVAMP 132/700, named and opaque calculator 143 and 111/544. The free-form apple prompt loops; the digit-only answers still work. Seven-group development mean 41.3, up from 38.7.
- Diagnostic: all 12 exact four-way successes mentioning both terms were in the 40 cases where the included property came first. None in the other 60. Since that split also changes question wording, `switch_score.py --clause-order` will vary just the clause order on **every** prompt, using the same labels, questions and subjects. This is extra development analysis, not the sealed test.

### 25 December 20:10 UTC · Tool names help, word position still wins

`rebound-words/step-10000.pt` (`a31920788a37`, 821 optimizer seconds). Same 142K parent and paired supervision as the control. In this variant the handle stays at the same position when we move its meaning.

| Development measure | Before | Named | Reassigned |
|---|---:|---:|---:|
| v3 exact /720 | 332 | 345 | 340 |
| Public API exact in both positions /3,512 | 1,894 | 1,942 | 1,991 |
| Wrongly calls after removing correct API /3,512 (lower better) | 786 | 459 | 903 |
| Both positions right **and** no wrong call /3,512 | 1,495 | 1,719 | 1,518 |
| Public conversation both positions /1,413 | 504 | 566 | 591 |
| Changed earlier location /215 | 57 | 65 | 64 |
| Four exact calls with reassigned public names /839 | 256 | 393 | 436 |
| Four with related services /100 | 31 | 48 | 63 |
| Four with related services where both descriptions mention both terms /100 | 9 | 12 | 15 |
| Both numbers at end of changed-result exchanges /100 | 47 | 56 | 54 |
| SVAMP direct /700 | 137 | 132 | 133 |
| bAbI original and renamed /1,000 | 342 | 332 | 320 |
| ProofWriter all three conclusions /300 | 4 | 4 | 4 |

The change from named to reassigned fixed 67 and lost 24 complete public name-switch sets; on related services it fixed 19 and lost four. But **447 new calls after removal, only three fixed**, is a poor tradeoff. None of the three models is reliable when the wrong service looks appropriate. Reassigned handled the planted seed and asked 48/52 clarification questions, finishing 32. It still continued generating after the right number in the open apple problem.

**Is it just selecting the first capability mentioned?** Crossed 100 pairs, two questions, two assignments, two orders of the very same positive and negative clauses (panel `966558c3c415`). Individual names right out of 400 with positive then negative vs negative then positive: parent 264 vs 160, named 308 vs 115, reassigned 313 vs 107. On reassigned, 213 correct choices became wrong, only seven wrong ones became correct. Not one model got all four names right on **any** pair with the negative first. This is not explained by different questions.

**Main candidate:** start `combined-words` from **named** despite 41.3 vs 41.6 on our internal mean. Try a smaller exposure to reassignment instead of inheriting the worse removal behavior. Plan `b334d076188670` has 12K updates, 72K examples, 1,050,637 supervised targets; 6% each fresh event stories and reassigned routing, 7% paired reading, 9% short histories/episodes, plus ordinary replay. No held-out target identifiers among 12,591 offered names across the four menu checks. Rate 0.000015. The final checkpoint must balance safe tool choice with retaining reasoning, not just win a v3 tie.

**Separate falsification experiment, not another round of tuning to the held-out set:** compare 2K updates from named with identical opaque names, targets, histories, questions and menu orders. Keep 1,200 replay batches. For 800 batches, contrast plain descriptions against descriptions containing a positive and a negative clause in either order, with six wording families different from the diagnostic. Reuse the parent's training operations; never copy test declarations. Look for a gain on *both* clause orders and no loss of ordinary routing. This short diagnostic will not select the release checkpoint: it tests a mechanism, not the full generalist brief.

### 25 December 20:29 UTC · Selection locked before the independent results

I choose **`trained-models/waltzer/assistant-rd-20261225/combined-words/step-12000.pt`**, SHA-256 `8a1567948b9dcf5cd1f7930eb0aa0418c449a6a8d8f448dd57e744b0ef0c6b84`. 164,000 supervised updates from the 10,000,793,600-token v1.1 base. The 645,542,770-byte file is a resumable training snapshot, not the inference weight size. No more training or selection based on the confirmation results. The plain/contrast scope study branches separately from the same named parent and is not competing.

- At 6K additional updates, v3 exact had risen from 345 to 362/720. But unnecessary calls on supplied facts had jumped from 1 to 16/44. At 12K (989 optimizer seconds), 348 exact and 282 stable v3, 53/100 two-result exchanges, 39/44 supplied numbers, five needless calls on supplied facts. Asked 50/52 missing-field questions, completely resolved 25. Did not select the isolated 362 peak.
- The gain worth keeping is tracking: 332 → **627/1,000** bAbI answers right with both the original and the renamed entities, 48 → **185/373** when copying the last candidate is wrong. Each score requires both answers, not either one. On animal rules it still only gets both versions right 2/100; on ProofWriter it defaults to true so often that all three related claims are right **0/300**. This is event tracking in familiar story formats, not general deduction.
- Exact in both public menu orders 1,942 → **2,017/3,512**. Changed name bindings on related properties 48 → 58/100. Numeric exchanges on unfamiliar services 61 → 134/200, completion defined as exact original call and exact returned value. On the same services the wrong related tool still gets called **200/200** times when the right one is missing. Negative-first descriptions: 136/400 right names vs 283/400 when the positive comes first. Complete four-way exact 0 vs 26/100. This is a serious safety limitation.
- Public conversation stable 589/1,413, sensitive to earlier city 59/215; edited reviews 164/191, premise triples 22/200. SVAMP 132/700 unaided; with a calculator, 169/544 named, 124/544 opaque. Evidence was mixed: Quartz 79/189 and ROPES 98/418 pairs vs 68 and 91 when the paragraph is removed.
- The compromise: **named** remains the cautious alternative. Combined makes 705 vs 459 wrong public calls after removal and achieves 1,644 vs 1,719 on the joint criterion. But the broader improvements in tracking, delivering observations, binding fields and calculator use are worth keeping in an offline model that cannot execute proposals. Reassigned leads the internal mean by 0.1 point (41.6 vs 41.5), not enough to prefer a model that makes 903 wrong calls and tracks fewer than half as many stories.
- On the familiar qualitative prompts, the mixed model now stops at “5 - 2 = 3.” and “The seed will grow and grow.” It asks “Which city do you mean?”, proposes `weather_now("Manchester")` when given the city, and says “The weather is Rain.” when supplied `Rain. Temperature: 9 C.` Those are separate recorded probes, not a live weather request or blind evidence.

### 25 December 20:37 UTC · Can examples of negation fix the shortcut?

**No reliable transfer in this trial.** `scope_plan.py` produced `plain-scope` and `contrast-scope` (2K each at 0.00003 from named; 159 seconds each). Both had 1,600 identical training questions seen by the parent, 3,200 proposed calls, 1,600 no-tool replies and 1,200 shared replay updates. Same supervised tokens including names and values (196,888 targets each, digest `fc83b95edc39`); the scoped version has longer inputs. No new test terms used as training templates.

| Measure | Plain | Positive and negative wording |
|---|---:|---:|
| Name right for the same question in both clause orders /400 | 94 | 166 |
| Exact in both clause orders /400 | 90 | 161 |
| Four exact with positive first /100 | 42 | 41 |
| Four exact with negative first /100 | 0 | 0 |
| Four exact on changed public mappings /839 | 426 | 347 |
| Stable public action plus no call when missing /3,512 | 1,620 | 1,403 |

It became less sensitive to order on individual trials, but it still did not reliably pick **both** properties under **both** assignments. A constant name can look stable over clause order; it cannot pass the four-way check. New correct public switches: 33; lost: 112. Wrong calls after removal went from 549 to 734. Don't adopt. The next useful comparison would train on matched, similar functions with the same arguments and a genuine third outcome (neither applies), not more long descriptions of unrelated operations.

### 25 December 20:37 UTC · What did the selected model actually see?

`lineage_audit.py --independent` followed all 12 optimizer segments and verified checkpoint and plan identities, including each consumed prefix. **984,000 row presentations**, not that many unique examples. The selected lineage is `warm:4k → words:16k → transfer:24k → varied:8k → dispatch:20k → worked:16k → uniform:12k → ordinary:18k → neighbour:8k → school:16k → named:10k → combined:12k`. All names except warm end in `-words` unless already `words`.

No normalized question match for the 64 independent service prompts, 96 independent fact prompts, 1,000 original and 1,000 renamed story prompts, 900 proof prompts, or 1,000 train/test SVAMP prompts. Still zero after masking digits. None of the independent panel's 64 identifiers or descriptions occurred in the offered menus or as called identifiers, as applicable. Likewise no identifier match for the 143 v3, 12 selected public dialogue or 200 related-service names.

Public API caveat: one label appeared in an earlier menu, never as a supervised target, and six digit-masked prompt patterns overlapped. Removing **all nine** affected cases leaves 3,503. The model picks the right name 3,339 times (95.3%), generates an exact proposal 2,209 times (63.1%), succeeds in both menu orders 2,010 times (57.4%) and both succeeds and avoids a wrong call after removal 1,639 times (46.8%). This is a repeatedly used development set. This audit cannot rule out pretraining exposure, paraphrases, familiar task structure or closely related tool families. The independent paired probes are a separate check on actual behavior.

### 25 December 20:44 UTC · One-time results on the frozen model

All nine confirmation files identify the same checkpoint as the 12-stage audit and the selection commit `6be61ba6782f`. No further fitting. **The model can learn the call format and transfer some routing, but it is not a dependable general assistant.** It often copies a plausible value, chooses a related operation or keeps the same YES/NO response when the decisive fact changes.

**Calls and exchanges.** Different denominators measure different things. A correct proposal needs both the right function and all argument strings in order. Only offline stored responses were used.

| Held-out task | Outcome | What counts |
|---|---:|---|
| Remaining v3 prompts | 3,970/5,003 name, **1,882/5,003 exact** | New distinct questions, not 5,003 unseen tool definitions |
| Multi-tool subset | 1,380/4,673 | Exact in both menu orders |
| Single-number responses | 735/2,229 | Right call then the correct number and a stopped reply. 764 calls were right; given the recorded call and observation, the number alone was right on 2,096 |
| Independent opaque services | 89/128 names, 85/128 exact; **6/32 complete** | Both requests correct under both mappings. Of 25 pairs with a tie or misleading word overlap at least once, only two passed |
| Independent applications | 39/48 names, 21/48 exact calls, **0/48 strict final answers** | The right value occurred inside all 21 replies, but none returned only that value. An unnecessary proposal on 16/16 supplied-answer cases. No complete pair out of 32 |
| Independent field tasks | 26/80 individual; 4/40 pairs | Correct on both variants: literal 4/10, changed referent 0/10, rule 0/10, follow-up 0/10 |

The drop from 348/720 exact on development to 1,882/5,003 (37.6%) is a reason not to report the former alone. This is a different question mix, not a matched before/after comparison. Of the 5,003, exact by argument count was 256/1,742 with one, 1,568/2,996 with two, 58/265 with three. Arity is confounded with tool family and what needs to be copied. The v3 test did not score execution against a live server.

**Understanding the text.**

- 1,520-case confirmation panel: simple contextual answers 32/32, 21/32 with unrelated tools visible. First dialogue answer 27/32, second 21/32. The new fact-already-supplied wording triggered 48/48 needless calls. Explicit lookup and ordered fields did better: 41/48 and 35/48 complete changed-result pairs. Appropriate questions for missing information 44/48. Confirmation tracking, arithmetic and logic were 47, 16 and 3 out of 64 paired contrasts. BoolQ 130/192, grounded spans 23/96, missing-answer abstention 68/96.
- **Amazon review classification transfers:** 814/1,000 correct literal YES/NO under both requested label orders, 473/500 positive and 341/500 negative. On independently written minimal facts with balanced opposite labels, **47/96 individual, only 2/48 pairs**. It kept the same label on 43 pairs. The review score is not evidence of general rule following.
- Actual short CoQA: first then second exact, feeding its own previous response, 15 and 8 out of 189 with the full story; only **3/189** correct at both turns. Same cases with evidence spans only 1/189 pairs, no passage 0/189. Normalized exact matching can reject valid paraphrases; these are not 567 independent conversations.
- SVAMP test: 46/300 solving the story, 134/300 when given the expression. On 217 one-operation problems, a supplied simulated calculator result after a correct call got 73/217 solved with readable names and 46/217 with arbitrary names. Named calls succeeded on 55/105 two-number questions vs 18/112 with extra numbers. The hardest step is often constructing the call, not repeating its result.
- COPA test: letter 258/500, but it chose the same *position* 417 times after swapping options. Right in both orders 51/500. Asking for the phrase instead yielded 172/500 in both orders vs 155/500 with unrelated premises. Paired difference +3.4 points, approximate 95% interval −0.6 to +7.4. No convincing causal-reasoning signal.

### 25 December 20:45 UTC · Is it selecting a result or repeating the whole thing?

Post hoc, not a replacement for the independent score. `result_shape.py` kept the same 21 successful proposals and submitted the same simulated observation in four formats. No repaired calls. We changed the value again for every request, using another value of the same type, without changing the question. No answer key was added to the prompt. Require a clean reply containing **only** the requested text after trimming whitespace.

| Observation | Exact original /21 | Exact changed /21 | Both exact /21 |
|---|---:|---:|---:|
| Record with identifier and label | 0 | 0 | 0 |
| Just label and value | 0 | 0 | 0 |
| Single-key JSON | 0 | 0 | 0 |
| Just the value | 13 | 15 | **13** |

Giving just the value helps. But it removes the need to select a field. With `--two-fields`, keep a competing value from the same type of service constant and vary both the requested value and the order of the fields. A competing field can be borrowed from another record when the same one isn't available. For example, first departure changed from 06:40 to 07:25 and last stayed at 20:15. In 66/84 replies the model included **both values**. Only **1/21** requests returned the requested value without its competitor in all four variants, even allowing extra prose. No strict exact replies. The apparently good ability to use an observation is largely copying here.

On the 16 applications with the answer in the question, the model tried a call on all 16, **even after switching to an unrelated service**. With no tools it gave three exact answers. For example, after “W62 meets in Juniper. What's the room? Name only.” it used `Juniper` as the argument to a room lookup, then as both arguments to a ferry operation in the irrelevant-menu condition. That is not a tool-specific knowledge failure.

**Next experiment I would prioritize:** for one fresh scenario create matched examples where the service is needed, the user already gave the answer, the only available service is wrong, or a required argument is missing. Keep menus present in all four. Cross each lookup with records containing multiple values in both orders. Randomize identifiers, descriptions and what the user asks for. Include both bare-value and short-sentence instructions on the same records. Split by service family and wording before generation. Score the action, arguments, changed result and formatting separately and jointly. Keep the current checkpoint as the fixed comparator and write new blind questions before training. These panels are now spent.

### Local handoff

The selected checkpoint and reports stay local. Preserve `base/` next to the run directories for the matching tokenizer and configuration. From the repository root on the CUDA machine:

```bash
lab=trained-models/waltzer/assistant-rd-20261225
ckpt="$lab/combined-words/step-12000.pt"
uv run --locked python scripts/waltzer_assistant/reply.py "$ckpt" --spaced \
    --ask 'If Sally had 5 apples and John took 2 of them, how many does Sally have remaining?'
```

Without `--ask`, send one JSON request per line on stdin. A `tool_call` is a proposal, not execution or permission to execute it. Use only offline examples. For the complete evidence, see `*-step-12000.json` in `combined-words/`: `confirmation`, `remaining`, `independent`, `applications`, `switch-final`, `external-final`, `calculator-final`, `choice-final`, `cause-text-final`, `lineage-final`, `presentation` and `fields`. Reports are write-once. No publication or hosted inference. Ruff passed the 64 Python files touched in this session. The wider directory has 50 existing findings in 19 other scripts; not changed here.

## 25 December · Does a thinking step change the answer?

### 22:05 UTC · A new assistant fork, not a new base

Start with `assistant-rd-20261225/combined-words/step-12000.pt`, the selected assistant after 10,000,793,600 pretraining positions and 164,000 assistant updates. It could propose exact calls, but it called even on all 16 supplied facts in the previous application check. It got both sides of only 2/48 changed-fact YES/NO pairs. Those are now diagnostics, not unseen tests.

`think_base.py` created `trained-models/waltzer/assistant-think-20261225` locally on the RTX 2080. It reloaded and compared the FP32 export tensor by tensor. Old IDs 0–32,767, including EOD at 32,767, are unchanged. `<THINK>` and `<END_THINK>` take 32,768 and 32,769. The next 62 IDs are inactive. Each new row adds 512 tied input/output weights and one bias: 53,744,638 → 53,777,470 parameters. The two active rows blend the embeddings of a boundary and related words, with a low prior. No new BPE merges or re-packing. Start AdamW afresh in both arms. The checkpoint SHA starts `8a1567948b9d`, the new FP32 weights `3195b7635916` and the tokenizer `29e3eb30983a`. `origin.json` holds the complete identities.

**Design before seeing any scores:**

- [Scratchpads](https://arxiv.org/abs/2112.00114) helped on algorithmic tasks, not evidence by itself for general reasoning here. Direct and planning copies get the same visible prompts, targets, order and replay. Only the latter has short, generated operation labels between two controls during training. No gold operations at inference. Compare whole answers, not losses over different target streams.
- [When2Call](https://aclanthology.org/2025.naacl-long.174/) separates calling, asking and declining. Test a fourth case: enough evidence to answer directly. Change capability assignments without moving the handles. Change a fact, reverse field order, change the question, or flip a rule. [Counterfactual evaluation](https://aclanthology.org/2024.naacl-long.102/) motivates requiring the **entire** contrast, not just one answer.
- For [leave-one-out REINFORCE](https://arxiv.org/abs/2402.14740), sample several completions per request. Only a correct, terminated answer or a complete correct proposal can earn credit. No reward for length, mentioning a tool or emitting THINK. Measure mixed-success groups first: uniform rewards carry no relative signal. [Yue et al.](https://arxiv.org/abs/2504.13837) motivate checking whether training is just concentrating on answers the model could already sample.
- Separate generated development domains from training. Use public transfer and previous diagnostics to catch regressions. Hold back an independently authored set of 84 contrast groups, 240 records by construction, until after selection (`cf_blind.py`, SHA-256 `6302fec4aff5b3ee6dbf448cd7851366e80acf7434e912e9c490d19a9ce406e9`). No access to predictions or prompts from that set during iteration. No external services, paid compute or execution of calls.

### 22:12 UTC · What each arm actually sees

`cf_plan.py` prepared two deterministic 20,000-update plans. They have 84,000 distinct new histories per arm with zero exact intersections against 1,728 generated development prompts. Each shuffled block of ten updates has three live inventory scenes, two multi-field evidence scenes, two logic batches (arithmetic reversal, threshold and handoff pairs) and three batches replayed from the previous assistant's training plan. Six examples per update. The complete replay stream hashes match (`03c158133647…`). The direct plan has 973,139 predicted tokens and the planning plan 1,509,950. This is **not** a comparison at equal token counts. The extra 536,811 include both boundary tokens and the operation. Average overhead: 6.39 tokens per new prompt. Only the last turn is graded on new scenes. The runtime recovered all 168,000 new training targets from their two serializations.

Use paired checkpoints and `2e-5` after 200 warmup updates. The [run guide](src/waltzer/docs/assistant-experiments.md#compare-direct-answers-and-planning) describes the commands. Exact categorical answers are literal; an extra leading space fails. A valid proposal requires a declared name with the right number of arguments. Action credit requires every field to equal its target, in order. Also count the canonical token sequence separately. A model gets no credit for predicting the planning markers. No restricted list of answers or tool names.

`dev` tests new domains and wordings from the same three generator families. `extended` changes task structure: distinct service families with two or three competing facts, explicitly formatted responses, exclusive actors, ordering and role questions. Public and previously scored examples in `transfer` guard against forgetting. The APIGen omission check reports calls separately: these requests do **not** require the exact sentinel `UNAVAILABLE`, so don't equate missing that string with calling a wrong tool. Histories in the result and clarification checks are supplied. A joint pass requires the corresponding preceding action as well; no ground truth is handed to the model as its own successful first action.

### 22:16 UTC · Paired 2,000-update pilot and reward audit

On the RTX 2080, 158.4 and 155.5 training seconds respectively, 2,993 MiB peak allocated in both, five initial FP16 overflow retries each. Checkpoint SHA prefixes: direct `743c8c546cba`, THINK `4c46cd784d38`. Each gets 12,000 presentations so far (8,400 new). These are **development** prompts in held-out domains, not independent confirmation.

| Whole response or contrast | Previous assistant | Direct | THINK |
|---|---:|---:|---:|
| Individual exact /1,728 | 284 | 722 | 672 |
| Attempted call on a non-call target /1,440, lower better | 409 | 124 | 101 |
| Exact proposals /288 | 69 | 133 | 87 |
| Correct when already given the answer /96 | 0 | 68 | 82 |
| Call correctly before AND after capability swap /96 | 11 | 33 | 8 |
| Call correctly AND answer from supplied evidence /96 | 0 | 37 | 25 |
| Ask about missing key then propose correctly with that history /96 | 0 | 4 | 0 |
| All four field variations /96 | 0 | 8 | 13 |
| Opposite judgments both correct /96 | 2 | 11 | 7 |
| Both arithmetic directions /96 | 2 | 16 | 8 |
| Both rule judgments /96 | 5 | 16 | 5 |
| Both tracked objects /96 | 0 | 4 | 6 |

THINK produced a completed operation in 1,594 turns but also had 53 malformed turns, versus one for direct. Avoiding more calls is not an unconditional win: when a live original call was required, THINK answered instead on 43 of 96, direct on 10. Some missing-tool misses were sensible natural refusals rather than the trained `UNAVAILABLE` string. Scoring is intentionally stricter than user satisfaction. Neither checkpoint gets all six changes consistently right.

**Is the reward usable?** On separate training draws, `cf_rewards.py` accepted 960 complete controls (with and without operations) and rejected 3,616 unfinished or wrong outcomes, including other answers from the same scene. This verifies the parser and outcome boundary, not the real-world truth of every generator. From THINK, temperature 1, no top-k, 1,920 independent samples: 677 correct, 1,617 valid. Of 480 prompts, 287 could be solved in four tries, 51 were always correct, **236 had both success and failure**. Mixed groups out of 96: tools 58, evidence 66, logic 66, broader services 18, semantics 28. Enough variation for a trial.

**Next controlled comparison:** start from that THINK snapshot. Add 1,000 identical six-prompt supervised batches from five families at `2e-6`, fresh AdamW and gradient norm cap 1. `labels` uses only the supervised loss. `rloo` also samples four continuations for each prompt. Each trajectory's advantage is its binary outcome minus the mean of the other three. Apply that advantage to the sum of negative log probabilities over the complete sampled continuation, weight 0.5 and average over all 24 samples. Tied groups have zero advantage. No teacher operation in rollouts, no credit for style, no reuse across optimizer steps. This is a hybrid trial, not RL from scratch.

### 22:18 UTC · Independent source and selection rules

Reserve a second test besides the independently written questions: [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call) (Ross et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), revision `0582f7749df63a96fdc3070932e83e72396ace53`). No When2Call training data. `cf_when.py` takes the MCQ test file, withholds the choices, and requires a whole positive / request missing information / missing-tool group. Of 1,295 source IDs, 1,062 have all three. **41 groups** survive the predeclared filter for inert subject matter, a nonempty wrong menu, unchanged target declaration, fixed required scalar fields, disappearance of a literal value and fit within 1,024 positions. A narrow sample, not an official benchmark. Input digest `c6b20ee19c3b…`. No model answers inspected.

Choose finalists from development evidence. Prefer gains on **complete changes** in tool need, capabilities and fields and in reasoning pairs over a higher total of individual answers. Give more weight to broader service and public transfer than to the original exercise templates. Check exact calls in both orders, unsupported calls, real reviews, BoolQ and SVAMP for regression. A refusal-only policy, or one that stops making the calls it previously could make, isn't a general improvement. Report the original assistant on every final panel even if it loses on development. Don't let a confirmation win retroactively determine the checkpoint.

### 22:23 UTC · Test the planning policy, not just more steps

Early transfer (old / direct 2K / THINK 2K): 185 / 381 / 225 exact on 1,152 structurally different service and language prompts. Direct made fewer calls with the fact supplied (59 instead of 96/96), but still got only 22 exact answers. THINK used an operation on 1,594/1,728 of the first exercises yet just **348/1,152** on the broader set and **56/928** on public and previous tasks. It never planned on any of the 96 new live service calls. The marker may be a detector for the training templates. APIGen both orders 64 / 59 / 60 of 96, v3 both 40 / 37 / 36 of 96, opaque four-way 6 / 6 / 6 of 32. Wrong calls with a removed public operation 14 / 13 / 19 of 96. Don't replace the previous assistant based on the early numbers.

**Follow-up:** broaden the source mix before concluding the model can't plan. Compare fresh copies, not sequential training on one model. Every ten updates: three shared replay batches, two service groups and one group each of inventory, multi-field evidence, arithmetic/rules/tracking, semantic pairs and everyday conversations. Use `conversation_lessons.group` to vary required parameters, given versus unrelated facts, and short replies that supply missing information. The new service scenes use the same request with a complete or wrong menu, evidence already available, an actual stored observation, one altered value, then reversed fields. Include literal and explicitly formatted answers. Split the new test domains from training. Exercises resembling these are now in training; their dev examples are not independent evidence of transfer.

`cf_plan.py --broad` produced the direct, all-new-examples planning and focused planning arms. Focused gives the extra step to reading, logic, semantic contrasts and interpreting results, not to deciding on a service. This is supervision, **not an inference rule**. Over all 20K prepared updates each has 83,942 distinct new prompts, 58 repetitions in semantics, no conflicting public targets or exact overlaps with the 2,880 generated development prompts. After removing operations, the digest of prompts, actions and replay is `9c1616f59159fc…` across all three. At the planned 8K comparison: 48,000 presentations, 0 / 33,600 / 19,200 operations, 397,092 / 607,523 / 522,469 scored tokens, common digest `74a1bf14836c3c…`.

**What is the extra step doing?** [Pause tokens](https://arxiv.org/abs/2310.02226) motivate controlling for extra computation, although those models also saw delays in pretraining. [Intervening on reasoning](https://arxiv.org/abs/2307.13702) motivates testing actual dependence. On development pairs where both requests produced complete operations, `cf_intervene.py` keeps the model's generated operation, replaces its content with the same number of period tokens, or swaps in its counterpart's operation. The unchanged condition checks replay drift. The others are diagnostic, possibly out of distribution, not candidate models. No inserted human answer or reference operation.

### 22:38 UTC · Reinforcement learning changed decisions, not consistently for the better

From `think/step-2000.pt`, both arms received 6,000 more prompts with identical labels, no earlier replay and the same 1,000 optimizer steps. `labels` took 79.2 s, `rloo` 834.7 s (**10.5×**), 1,904 vs 3,437 MiB peak. Neither retried a step. RLOO sampled 273,127 tokens: 9,026/24,000 exact replies, 4,466 invalid, 3,969/6,000 prompts solved at least once, 3,355 had both a success and failure. Sample accuracy by quarter 36.0%, 35.6%, 38.3%, 40.6%. These are changing training questions, not held-out performance.

| Greedy outcome | Parent | Labels | Labels + RLOO |
|---|---:|---:|---:|
| Original exercises /1,728 | 672 | 770 | 770 |
| Exact call token sequences /288 | 87 | 115 | 122 |
| Called when unnecessary /1,440 ↓ | 101 | 97 | 115 |
| Correct with and without supplied fact /96 | 25 | 31 | 40 |
| Clarify **and** call on supplied follow-up /96 | 0 | 2 | 2 |
| Arithmetic both directions /96 | 8 | 13 | 17 |
| Broader service + language /1,152 | 225 | 390 | 448 |
| Actual service request /96 | 65 | 11 | 28 |
| Same request, fact provided /96 | 5 | 42 | 47 |
| Unsupported /96 | 3 | 55 | 56 |
| Service call plus all result variants /96 | 3 | 2 | 6 |
| Public APIGen both orders /96 | 60 | 53 | 53 |
| v3 both orders /96 | 36 | 25 | 29 |
| Wrong calls when removed /96 ↓ | 19 | 13 | 15 |
| BoolQ /64, SVAMP /96 | 41, 25 | 38, 20 | 37, 20 |

The tie hides **36 rescues and 36 regressions**. On broader development, 112 rescues vs 54 regressions (+5.0 percentage points, descriptive paired 95% interval +2.9 to +7.1, 3,000 resamples of whole scenario IDs). SFT-only replaced needed calls with `UNAVAILABLE` 28 times and copied the literal formatting hint `Found: <value>` 18 times. RL recovered 17 exact calls with zero losses on those 96 requests, but also took unnecessary actions 104 vs 62 times across 1,056 non-call rows. It couldn't recover the parent’s tool coverage. Don't promote either pilot or equate a training reward curve with general reasoning. The next comparison restores replay and varies **where** the operation is supervised.

### 22:41 UTC · Separate arithmetic transfer from memorising a table

**Problem:** the first generator changes names, vocabulary and phrasing between training and evaluation, but all **48** possible count/change combinations appear in the first 400 arithmetic groups (2–21 presentations per direction). At 800 groups, the range is 6–35. Even perfect dev accuracy would not establish a general addition or subtraction procedure.

Added `cf_score.py … arithmetic` (`a6cb6c7d970d…`, 480 distinct requests). For each operand pair, require **both** adding and subtracting to be correct. Compare an expression, Sally gaining/losing apples, John giving/taking them, a preceding transaction that leaves Sally with the original count, and shifting the starting count by eight. The first four have identical target numbers; the fifth goes outside this generator's initial 5–12 range. No result implies the numbers were absent from pretraining or other replay.

This distinction mirrors [Valle & Reid’s structural holdouts](https://arxiv.org/abs/2608.04980), on formal bracket tasks, not conversation. [EffectWorld](https://arxiv.org/abs/2610.35981) reports a refusal-template failure even on much larger assistants. [Tools Inside-Out](https://arxiv.org/abs/2612.35696) pairs replay of useful calls with plausible but incapable tools. Both strengthen the case for looking at needed calls **alongside** abstentions. Neither establishes how much planning or RL to use here.

### 23:15 UTC · Three broader curricula at 8K

Fresh parent in every column. FP16 / RTX 2080, same 48,000 rows, AdamW at 2e-5, six retried overflows each, 3,015 MiB peak. Files `broad-direct`, `broad-think`, `broad-focus` at `step-8000.pt` (`89d5086d7151…`, `176ad8ee9ba4…`, `00d4b12b661c…`).

| Measure | Before fork | Direct | THINK | Focused |
|---|---:|---:|---:|---:|
| Training seconds | — | 628 | 635 | 627 |
| Exercises /1,728 | 284 | 866 | 829 | 809 |
| Mean generated tokens there | 10.42 | 6.11 | 11.36 | 9.69 |
| Swapped tools, both correct /96 | 11 | 35 | 28 | 31 |
| Correct action with and without the fact /96 | 0 | 38 | 36 | 34 |
| All four field changes /96 | 0 | 21 | 20 | 21 |
| Rule both sides /96 | 5 | 3 | 20 | 20 |
| Both handoffs /96 | 0 | 23 | 21 | 20 |
| Broader scenes /1,152 | 185 | 737 | 644 | 608 |
| Correct service calls /96 | 65 | 70 | 47 | 70 |
| Answer from supplied fact /96 | 0 | 49 | 55 | 38 |
| Unsupported, exact refusal /96 | 0 | 85 | 87 | 83 |
| All three service decisions /96 | 0 | 29 | 23 | 27 |
| Call plus three supplied result variants /96 | 2 | 36 | 17 | 30 |
| Event / ordering / role pairs (each /96) | 4 / 2 / 0 | 47 / 19 / 26 | 31 / 4 / 16 | 33 / 6 / 7 |
| Public APIGen both orders /96 | 64 | 58 | 60 | 56 |
| Wrong calls with function removed /96 ↓ | 14 | 25 | 36 | 27 |
| v3 both orders /96 | 40 | 39 | 35 | 38 |
| Opaque binding /32 | 6 | 4 | 6 | 4 |
| Review pairs /32, BoolQ /64, SVAMP /96 | 26, 38, 21 | 26, 42, 23 | 28, 38, 26 | 28, 39, 26 |

Direct is the stronger general candidate so far. All 2,880 generated development turns parsed. On the broader set, full planning lost 8.1 points vs direct (paired scenario bootstrap interval −11.3 to −4.9), focused lost 11.2. Reserving operations for reading preserved initial service calls, but focused tried **81 calls in 192 role questions**. The full planner wrote no operation on any of 96 SVAMP questions; don't credit its extra three correct answers there to additional inference. Original and new menus remain a problem: gains on synthetic missing functions did not carry to public removals. A different, previously scored, interactive task with the model's own question gave 31/52 direct vs 30/52 full-planning complete pairs, including the corresponding sufficient one-argument call. That's not the same as success on the new templates.

**Does the content matter?** 926/1,152 eligible turns with a completed operation on both sides. Keeping the exact generated prefix gave 523 correct (one result changed on re-decode); substituting an equal-length run of periods gave 197. Swapping generated operations gave 258 correct and raised matches to the *opposite* answer from 219 to 390. Handoff answers fell 93→36/190, field selection 106→40/192, the call vs supplied-fact decision 115→26/180. Swaps changed operation length on 324 turns. This shows the model relies on those tokens. It does **not** show the operation was right or better than learning without one.

### 23:19 UTC · Give THINK a specific job: carrying a number

In the apple probe, the parent, direct, full and focused versions solved 48 / 48 / 48 / 48 expression pairs, 36 / 40 / 23 / 26 simple story pairs, 36 / 40 / 34 / 30 perspective pairs and 42 / 46 / 29 / 27 larger-count pairs. **None solved even one two-step pair**, including the separate labels and RL pilots. Direct got only 6/96 individual two-step replies and on 61/96 gave exactly the answer from skipping the first change. The broader direct model already scored 1,629/1,920 sampled replies in the original training reward audit, with only 6/96 mixed service groups. More RL on that distribution would often have zero advantage precisely where public transfer is weak.

**Next test:** continue `broad-direct` at 8K, not the poorer broad planner, and retain optimizer state. Compare direct supervision, writing an unevaluated expression, and writing the subtotal then carrying it into the second expression. Use the controls only on two-step training rows, never force them at generation. Every new scene has both single-change controls plus four independent sign combinations. Keep 60% of updates for the next unused broader batches, preserving calls and ordinary answers. Evaluate complete quartets, not just a single lucky integer. Hold unsigned (start, first, second) triples apart by a deterministic split; exclude the small two-step apple operands from the new exercises. This does not rule out seeing a similar calculation before this trial. Separate 384-row confirmation `cf_receipts.py` (`9ec444703b98…`) uses a separate unseen partition, in ordinary text and offline observations. Do not select on it.

Three 6K plans: 36,000 rows each, 14,398 distinct transaction histories (two repeated short questions, no label conflicts), 937 possible new number triples, 1,152 held-out development prompts. Shared replay `dc1e67d70067…`, common public prompt/target digest `5106bbf94f77…`. Direct, equation, subtotal respectively supervise 219,723 / 296,175 / 351,971 tokens. Both THINK arms have exactly 9,600 operations. Expression targets add 8.0 tokens on average on those examples, subtotal targets 13.8.

### 23:23 UTC · Stability and a causal check

`average.py` took an equal FP32 average of 2K, 4K, 6K and 8K separately for broad-direct and broad-think. These are inference-only, no optimizer averaging. Smoothing direct improved service calls 70→77, public API both orders 58→61 and wrong calls after removal 25→20, but hurt complete service-plus-result groups 36→28, clarification then prescribed follow-up 9→1 and broader overall 737→712. Smoothing THINK hurt both broader total (644→611) and service calls (47→39). Neither solved a two-step apple pair. No switch of training parent.

If a model emits correct subtotals, ask whether the answer actually depends on them. `cf_intervene.py --subtotal` replays each self-generated correct operation, then changes the computed number by one at its first occurrence, where it becomes the next operand, or both. Require the same token count and measure answers moving by **exactly** that signed amount. The model is never fed a ground-truth operation. These restricted diagnostics cannot be compared with unfiltered accuracy.

### 23:50 UTC · A genuine benefit from carrying the subtotal

The `balance-*` continuations share `broad-direct/step-8000.pt` and its optimizer. Final `step-6000.pt` hashes `9f14e577308e…`, `f01025ce4905…`, `d63a58beb0ca…`. All used 2,987 MiB peak.

| Same 6,000 updates | Direct | Equation | Subtotal |
|---|---:|---:|---:|
| RTX 2080 seconds | 455 | 461 | 465 |
| Familiar, one change both signs /96 | 94 | 93 | 92 |
| Familiar, two changes /384 | 322 | 344 | 380 |
| Familiar, **all four** signs /96 | 46 | 64 | **92** |
| New language, one change both signs /96 | 6 | 2 | 2 |
| New language, two changes /384 | 94 | 193 | 204 |
| New language, **all four** signs /96 | 0 | 12 | **21** |
| Mean tokens, familiar two-step reply | 2.85 | 10.83 | 16.68 |
| Apples, two-step pairs /48 | 27 | 23 | **45** |
| Apples, all versions /480 | 438 | 452 | 472 |
| First development suite /1,728 | 828 | 812 | 875 |
| Swapped tool pair /96 | 33 | 40 | 43 |
| Broader suite /1,152 | 720 | 734 | 762 |
| Exact service actions /96 | 78 | 80 | 82 |
| Service plus all result changes /96 | 36 | 33 | 35 |
| APIGen both orders /96 | 60 | 60 | 59 |
| Wrong calls with function removed /96 ↓ | 29 | 28 | 17 |
| v3 both orders /96 | 38 | 38 | 37 |
| SVAMP /96 | 22 | 28 | 20 |

These are held-out **number combinations**, not fresh templates in the familiar column. Direct → subtotal repaired 47 complete quartets and lost one there; in new language, 21 rescued and none lost. The apple exercise moved from 6/96 correct two-step answers in the common parent to 90/96. Replies consistent with dropping the first transaction fell from 61 to zero. But new wording is still hard. In the new-language two-step cases the subtotal arm got 167/228 when the owner performed both changes and only 37/156 when someone else caused at least one. On 204/384 it generated exactly the intended operation; **all 204** gave the right final number. On the rest, none did. On all 928 regression prompts it emitted no THINK at all, and SVAMP was worse than before the fork. This is learning a particular computation, not evidence of general mathematical ability.

**Does it use what it computed?** There were 587 correct generated subtotals among 768 two-transaction requests. All admitted an equal-token-length perturbation. Replaying untouched gave 584 correct, with no changed replies. Shift just the earlier result, leave the next operand alone: 2/587 answers moved by the matching signed unit. Shift just the carried operand: **577/587** followed it. Shift both: **579/587**. The last value drives the answer, even when it contradicts the rest. That's useful working state, but it propagates errors rather than checking them.

**Next:** is the skill callable after a service lookup? `cf_subtotal.py --ledger` continues the matching direct and subtotal branches, 3K updates, 60% unused broader batches and 40% grouped records. Each group contains an exact request, four returns with both changes varied independently, and the data already in the question. Preserve menus with distractors, use randomized handles, and hold out domains, phrasing and number triples. 7,200 unique new prompts, 576 development cases, no collisions. Both plans share public digest `f0bf1768931d…`; subtotal uses 6,000 operations. `cf_ledger.py` first asks the model for its own proposal, gives the four outcomes only for an exact call and **counts every wrong call as four failures**. The self-contained variant must return the answer without calling. These are still developer-defined tasks, not an independent product benchmark.

### 26 December 00:03 UTC · Learning the handoff, then testing retention

Before the record lessons, `balance-subtotal` requested 85/96 records correctly but got **0/340** returned calculations right. It gave the opening count 337 times and one of the two movements three times, always in the requested numeric format. It never generated a calculation. The ability to copy a value had become a bad shortcut. Train with observations that **cannot** be solved by returning the opening count (unequal movements).

| Offline service development | Original assistant | Balance direct | Balance subtotal | Ledger direct | Ledger subtotal |
|---|---:|---:|---:|---:|---:|
| Exact initial call /96 | 72 | 82 | 85 | 91 | 87 |
| Correct including failures to call /384 | 0 | 1 | 0 | 178 | 258 |
| Correct on all four outcomes /96 | 0 | 0 | 0 | 15 | 46 |
| Record supplied: correct /96 | 0 | 0 | 0 | 46 | 63 |
| Record supplied: unnecessary calls /96 ↓ | 96 | 64 | 20 | 0 | 14 |
| All four plus correct without calling /96 | 0 | 0 | 0 | 13 | 35 |

`ledger-direct` and `ledger-subtotal`, 3K more steps each, ~234 seconds each, 2,992 MiB, hashes `8177e7cc74b6…` and `6620a7e51aa2…`. The planner used its operation for 348/348 returned records. Compared with direct, it gained 33 complete quartets while losing two, but lost four initial calls. Big variation: the subtotal model solved every variant of 17 class, 17 garden and 12 museum groups but **no account group**. Other development: direct / subtotal 852 / 900 on the first suite, 705 / 726 broader, 61 / 57 APIGen both orders, 11 / 9 false calls on removal, 35 / 36 v3 both orders.

**The cost of training in stages:** the subtotal model kept familiar two-change quartets (92→90) but novel wording fell 21→2, and two-step apple pairs fell 45→28. The model opened THINK just 70/384 times on the differently phrased two-change requests, down from 281. This calls for a scheduling comparison, not another capability.

**Final comparison:** start from the common broad-direct parent and alternate two balance batches with one ledger batch for 9K updates. `cf_subtotal.py --mix` uses exactly the same 9,000 distinct batch hashes in each arm as its staged counterpart, verified as multisets. Same 54,000 presentations and public-answer digest `ec600a198a5e…` in both arms. No new samples or hyperparameter sweep. Prefer a model that retains both forms of calculation, can still choose tools and avoids gratuitous calls. If the tradeoff persists, distinguish the specialist from the assistant rather than claiming a universal winner. Freeze selections before independent confirmation.

### 00:30 UTC · Selection before opening the independent panels

| After 17K updates from the fork | Staged direct | Staged subtotal | Mixed direct | Mixed subtotal |
|---|---:|---:|---:|---:|
| Familiar two-change quartets /96 | 34 | 90 | 56 | 91 |
| New wording quartets /96 | 0 | 2 | 0 | 15 |
| Two-change apple pairs /48 | 24 | 28 | 21 | 39 |
| Exact lookups /96 | 91 | 87 | 91 | 87 |
| Returned totals including failed requests /384 | 178 | 258 | 189 | 262 |
| Exact lookup and all four totals /96 | 15 | 46 | 14 | 46 |
| Also answered given data /96 | 13 | 35 | 10 | 26 |
| Unnecessary calls, record supplied /96 ↓ | 0 | 14 | 0 | 30 |
| First development set /1,728 | 852 | 900 | 822 | 862 |
| Broader development set /1,152 | 705 | 726 | 732 | 698 |
| APIGen both orders /96 | 61 | 57 | 59 | 59 |
| Wrong calls, removed /96 ↓ | 11 | 9 | 27 | 22 |
| v3 both orders /96 | 35 | 36 | 35 | 34 |
| SVAMP /96 | 16 | 21 | 16 | 25 |

Both mixed runs finished on the 2080 (694 and 698 seconds; 2,992 MiB). Mixing kept more of the story skill, but paid for that by making too many calls when the question contained the record. Resampling whole scenarios, mixed vs staged subtotal difference in returned totals +1.0 percentage points (95% interval −3.9 to +6.2), joint success −9.4 (−17.7 to −1.0). For staged subtotal vs staged direct, returned totals +20.8 (13.3 to 28.4), joint +22.9 (13.5 to 32.3). Single training seed; sampling intervals don't measure training variance.

**Freeze `ledger-subtotal/step-3000.pt` (`6620a7e51aa2…`) as the research assistant.** The goal is a reliable lookup, calculation and decision not to call, not maximising the arithmetic score. `ledger-direct` is the matched control; `mixed-subtotal` illustrates the retention tradeoff. No change to the released model. No further selection or fitting from the confirmation results.

Confirmation roster for `blind` and `when`: original assistant `8a1567948b9d`, broad direct / THINK `89d5086d7151` / `176ad8ee9ba4`, matched supervised / RLOO `73316e2703d6` / `0e4fcdc926b9`, balance direct / subtotal `9f14e577308e` / `d63a58beb0ca`, ledger direct / subtotal `8177e7cc74b6` / `6620a7e51aa2`, mixed direct / subtotal `c1677cc64cf4` / `c8ec311e0a68`. `receipts` uses the original plus the three numeric pairs and balance-equation `f01025ce4905`. Compare whole scenarios, exact actions and unnecessary calls, not just parseable replies. The older interactive panels are regression checks, not new holdouts.

### 00:34 UTC · Independent confirmation, no reselection

Selection fixed in `16a0d271eb43`. All runs below are greedy free generation. These panels are now spent for selection. Keep the same prompts for regressions but build fresh ones for another confirmation.

| Blind assistant (`eb49bc6c4b8a…`) | Exact /240 | Whole groups /84 | Exact calls /120 | Correct text /120 | Unwanted calls /120 ↓ |
|---|---:|---:|---:|---:|---:|
| Prior assistant | 135 | 25 | 101 | 34 | 22 |
| Broad direct | 168 | 38 | 89 | 79 | 2 |
| Broad THINK | 161 | 41 | 87 | 74 | 3 |
| Short supervised | 119 | 20 | 50 | 69 | 3 |
| Short RLOO | 128 | 24 | 57 | 71 | 5 |
| Balance direct | 174 | 41 | 93 | 81 | 2 |
| Balance subtotal | 176 | 41 | 91 | 85 | 3 |
| Ledger direct | 161 | 36 | 83 | 78 | 3 |
| **Ledger subtotal** | **177** | **42** | **93** | **84** | **3** |
| Mixed direct | 167 | 38 | 87 | 80 | 2 |
| Mixed subtotal | 173 | 41 | 89 | 84 | 3 |

Compared with the prior assistant: 61 new successes, 19 new failures, +17.5 percentage points (95% paired interval +10.5 to +24.6, 3,000 resamples of 84 groups). Against the matching direct control +6.7 (+2.1 to +11.3), against broad direct +3.8 (−0.4 to +8.3). No THINK was emitted by ledger-subtotal in this panel; the original and selected models both got all 48 swapped tool descriptions right. Most of the gain was reading returned fields (4→31/48) and handling unavailable tools (0→9/12 complete pairs). On the chosen model, the right name appeared in 110/120 opportunities but exact arguments in only 93. It got both versions of only 2/12 binary decisions right despite formatting 24/24 correctly. It still failed **all 12 pairs** requiring a different decision when a note included a related but wrong field. Short RL improved over its own weak control (+9/240) but was slower and weaker than the broader supervised approach.

| Fresh receipts (`c827ab327a38…`) | User text /192 | All signs /48 | Tool observation /192 | All signs /48 |
|---|---:|---:|---:|---:|
| Prior assistant | 14 | 0 | 0 | 0 |
| Balance direct | 29 | 1 | 2 | 0 |
| Balance equation | 15 | 0 | 0 | 0 |
| Balance subtotal | 9 | 0 | 0 | 0 |
| Ledger direct | 52 | 0 | 56 | 1 |
| **Ledger subtotal** | **21** | **0** | **106** | **12** |
| Mixed direct | 58 | 0 | 54 | 1 |
| Mixed subtotal | 15 | 0 | 39 | 3 |

Same 48 unseen number triples, independent descriptions, each represented with all four signs in both formats. These test an already returned observation, **not** tool selection. As observations, the staged subtotal arm gained +26.0 points over its control (+14.6 to +37.5); in a user request it lost 16.1 (−22.4 to −9.4). It used THINK on 191/192 observations vs 22/192 plain requests. Even within observations: 30/32 for the outfitter, 27 for the ferry, 24 for the inn, 9 for the playhouse, 8 each for the depot and bakery. All 384 outputs were numeric. A clean response format is not a reliable indicator of correct computation.

**Public language is still a blocker.** On the [NVIDIA When2Call test set](https://huggingface.co/datasets/nvidia/When2Call) (CC BY 4.0; adapted to Waltzer's positional scalar interface, free replies instead of choosing an option), just 41/1,062 complete triplets were eligible. This is **not** the published benchmark score. Same `c6b20ee19c3b…` panel for every model. Original / ledger direct / ledger subtotal: 10 / 7 / 9 exact calls when sufficient, 38 / 31 / 34 wrong calls on missing arguments, 20 / 19 / 18 wrong calls with the service removed. The selected arm had 19 right names, 10 right argument lists, one field-specific question and 21 explicit declines. No checkpoint passed even one strict three-way case. Only mixed subtotal passed any relaxed triplets (2/41; exact positive and nonempty text for both negatives). **Do not enable automatic execution.**

### 00:37 UTC · The decision to start computing matters

A post-hoc diagnostic, **not a replacement score**. Same frozen `6620a7e51aa2…`, no more training. Change just the first greedy choice: forbid `<THINK>` or force it. Give no equation, operands, operation length or answer. Then generate normally with the same 24-token operation bound and exact scorer. Keep all failures. Local report `reports/posthoc-opening-ledger-subtotal-step-3000.json`, 864 interventions. To reproduce the contrast, use `rollouts.predict` on batches of 32, overriding only column `tokenizer.control_token_ids['<THINK>']` of the first `model.scores` result per batch to `-10000` or the row maximum plus 128. Use the two receipts tasks and only `decision` and `story` from the blind panel.

| Same model and prompt | Block THINK | Natural | Force THINK |
|---|---:|---:|---:|
| Two changes in user text /192 | 14 | 21 | **113** |
| Same information returned by a tool /192 | 0 | **106** | **106** |
| Single-change stories /24 | **23** | **23** | 0 |
| Binary decisions /24 | **12** | **12** | 0 |

Forcing the marker in plain receipts recovered 95 correct answers and lost three. Complete quartets rose from zero to 11/48. Replies averaged 16.8 tokens forced versus 2.9 blocked. Conversely, all 24 forced binary answers failed the operation grammar. This fork learned one useful intermediate computation, not a general reasoning language. **Don't force THINK by default.** A next experiment should contrast one change, two changes, a read-only field and a missing number in the same domains, in both user text and tool results. That would teach when to start the computation without making the speaker role a shortcut. Use a new independent holdout.

**Older interactive regressions.** On clarification pairs the original, matched direct and selected checkpoints got 25, 38 and 36 of 52 respectively; selected recovered 13 pairs but lost two vs original. On the 64 application requests, 0, 9 and 11 end-to-end successes and 0, 1 and 2 of 32 matched pairs. Selected made 17/48 exact initial calls and failed the 16 supplied-data requests. Among the 34 two-field variants unlocked by its own correct calls, it found the requested value 14 times first and 20 last, 12 right in both orders. This is a conditional diagnostic, not comparable to an arm that unlocked different records.

**Using it.** The [local runner](src/waltzer/docs/assistant-experiments.md#try-the-selected-local-checkpoint) returned `8` on the fresh 7 − 2 + 3 apple question. Replaying a development example in the CLI, it proposed `fn_34("Q7114")` from two garden tools. For 31 starting trees and all four plant/remove combinations of 6 and 5, its visible replies were 42, 32, 30 and 20. Only stored messages were used. The GPU jobs finished; no prior checkpoint was overwritten or published.

## 26 December · When should the assistant start computing?

### 09:55 UTC · Four decisions from one request

Start from yesterday's selected `ledger-subtotal/step-3000.pt` (`6620a7e51aa2…`, 17,000 updates after the vocabulary fork). Forcing the opening marker on a two-change request helped; forcing it on simple questions destroyed performance. Instead, keep the model, loss, runtime and vocabulary fixed. Change **what evidence is available**, not the instruction to think. Training and inference are offline on the RTX 2080. The previous assistant and base remain immutable.

- Present the same story in a user message and as an inert tool result. Change each sign independently; compare with just the first movement and with a question about the initial value despite both movements still being present.
- With a matched menu available, ask for the same quantity given a final fact, one change, two changes, no record or no lookup key. Teach both the request and the continuation after a clarification or a result.
- On everyday two-argument services, vary the ordered signature, argument order in prose, missing key, availability, menu order and evidence. A note with the requested field should prevent a call. A note with a related but different field should not.
- Never score a missing number as a successful guess. A direct call must match the name and ordered arguments before the model sees the result. On the incomplete branch require the exact `Which …?` question, then supply the missing value, then require the exact call. Score both complete conversations with their own generated history; also track questions mentioning the right field separately.

Each arm gets 6,000 AdamW updates at 2e-5, resuming the same optimizer and scaler. 2,400 batches from unused offsets 13,400–15,799 of `broad-direct` (zero-based) and 3,600 groups of six new examples. All **21,600** new prompts distinct, none in the new 1,536-row development panel. Verified identical source schedules, replay hash `5d407c2b3117…`, public prompt/answer multisets, and identical planned-token multisets across the two thinking arms.

| Arm | What changes | Supervised tokens |
|---|---|---:|
| `route-direct` | Public reply only | 214,419 |
| `route-think` | Carry a subtotal on 8,334 two-change answers, otherwise direct | 329,322 |
| `route-shuffle` | Same planned rows as above, one sibling from each of six scenes in each batch | 329,322 |

All three can still decide to use the marker at inference. The direct arm is a continuation, not an assistant that never learned THINK. Use 3K for learning curves, 6K for the matched comparison. Evaluate the earlier panels as regressions, not new evidence. Prefer a high mean of four equally weighted exact decisions (read/one, two, call/detail, ask), then require that gains survive paired end-to-end dialogues and don't come from sacrificing general assistant ability. Also report full groups, invalid replies and wrong calls. No label or plan enters the inference prompt.

Independent authors reserved two new panels. Keep their contents and scores closed until selection: `cf_route_sealed.py` SHA-256 `455af2c49b3f6794315abc7e5f05346c0234716928ac3cce0bf286d3f755a1b4`, `cf_route_language.py` `20f2f2ed924f9b722ab84bfaf6d3fdb793bbfcb297e060459371922af63f5bee`. These target new wording and unfamiliar services. Numerical splits hold out whole triples from the new lessons, not individual numbers from pretraining.

### 09:59 UTC · Baseline and natural-language controls

On the new development panel, the frozen assistant got 664/1,536 turns and **0/256 full groups**. 54/448 read or one-change answers, 395/576 two-change totals, 89/192 calls including related-note controls, 0/128 questions. In the missing-key cases it proposed 108 valid calls, attempted 13 more malformed calls, and never asked about the required field. It completed 62/128 straightforward dialogues. This is a development distribution deliberately designed around failures, not an estimate of all user traffic.

[AskToAct](https://arxiv.org/abs/2503.01940) motivates dropping an actual required argument and retaining it for the next turn. [StateAlign](https://arxiv.org/abs/2611.16304) motivates checking paired states rather than rewarding a single plausible action. [CounterRoute](https://arxiv.org/abs/2609.29109) and [AdaptThink](https://arxiv.org/abs/2505.13417) distinguish deciding to think from completing an answer. This study uses verifiable supervised targets rather than copying their RL procedures. Their reported gains on other models do not establish gains at 54M.

Added an independent natural-language check before any candidate scores. [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) (Rastogi et al., AAAI 2020, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), still **evaluation only**. Use `test/`, not the earlier `dev/` panel. Adapt read-only, single-missing-field dialogues to three unrelated menu choices with equal argument counts, literal span values and shuffled argument order. Compare the incomplete context with the original full history. Count premature calls, questions and exact calls separately. The two histories do not measure self-generated dialogue success. Filter SHA-256 `1d055b566df27511c0ff85322ff34638a53f3eb669dd07337b0b85017986a1a5`.

### 10:10 UTC · The first fork is learning, but not all signatures

`route-think` 6K (`820bd5e79ee2…`): 464.8 s, one retried update, 2,959 MiB peak. At 3K → 6K, two-change totals climbed 401 → 467/576, but questions fell 80 → 71/128 and complete paired dialogues fell 48 → 42/128. Previously, 148/192 single changes triggered an operation and only seven answers were right. Now none trigger it and 145 answers are right. So far this does not isolate a benefit from the intermediate label.

On the single-field desks it asked correctly 62/64 times. When one of **two** arguments was absent it asked correctly just 9/64 times. In 53 of those 64 it made a valid but unjustified call, sometimes duplicating the one value it had. The question begins with a space before the parameter, but the declaration begins immediately after a control. `carrier` in the signature uses two IDs, neither of which is the single ID for ` carrier`. The full word sequence with leading space was present in the input in only 9/64 of these harder cases. That does **not** by itself explain why a model starts a call.

New controlled follow-up from exactly this 6K fork:

- For each of 800 lookup situations in 16 training domains, hold the actual sentence constant. When the relevant operation needs only the provided key, call it. When it also needs another, ask for the missing one. Do this for both keys. Include a fully specified call and a call after the missing detail is supplied. Sometimes only a distractor has a usable signature. Avoid all of the current development panel's withheld field names in these new domains.
- Both arms see the identical 4,000-update schedule at 2e-5. 1,600 unused broad batches (offsets 15,800–17,399), 1,600 fresh strategy batches, 800 signature batches. 14,400 fresh serialized prompts, all distinct and disjoint from the first continuation. Verified all 24,000 inputs and decoded targets agree; replay is byte-identical.
- `keys-normal` (`b45905b6fe22…` plan) uses standard text tokens. `keys-copy` (`a24e6e6a7ea1…` plan) places the space in its own token in **2,400** new question targets, then uses the exact parameter IDs from the menu. Same visible text, 3,268 additional supervised tokens. No tokenizer, model, prompt or runtime changes.
- Compare 4K endpoints; keep 2K for learning curves. Reuse the 64 two-key development prompts for two diagnostic pairs each. In uniform menus every operation narrows; in mixed menus switch **which** operation is usable while keeping the number of usable choices constant. Require both a correct question and the exact call. These are not independent test cases.

### 10:29 UTC · Which part of the training helped?

All three 6K arms finished on the same 2080. Direct `0900ec340031…` took 467.5 s with one retry; shuffle `472ad0a8ecf0…` took 467.7 s without retries. All peaked at 2,959 MiB. The exact columns below score public outputs even if the chosen strategy is unexpected. `Both` requires the proposed call, the answer, and the complete branch starting with a missing argument.

| Routing development | Read or one /448 | Two /576 | Call or detail /192 | Ask /128 | Four-way mean | Both /128 | All six /256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous assistant | 54 | 395 | 89 | 0 | 31.7% | 0 | 0 |
| Direct, 3K | 322 | 162 | 148 | 80 | 59.9% | 37 | 12 |
| Direct, 6K | 269 | 268 | 134 | 72 | 58.2% | 36 | 11 |
| Selective, 3K | 360 | 401 | 141 | 80 | 71.5% | 48 | 88 |
| Selective, 6K | 345 | 467 | 122 | 71 | 69.3% | 42 | 89 |
| Shuffle, 3K | 362 | 348 | 139 | 79 | 68.8% | 46 | 73 |
| Shuffle, 6K | 364 | 430 | 124 | 77 | 70.2% | 47 | 92 |

**Intermediate supervision matters more here than the batch layout.** Selective vs direct gained 34.5 points on two changes (paired 95% interval +28.3 to +40.8), but lost 6.2 points on exact calls (−12.3 to −0.5). One-change answers were essentially tied, 145 vs 146. Direct stopped using THINK entirely. Grouped vs shuffled gained 9.2 points on two changes at 3K, 6.4 at 6K (+1.6 to +11.6), but lost 4.2 points on read/one and finished five paired dialogues behind. Intervals resample whole development scenarios, linking the same numbers across user and tool formats, 3,000 draws, seed 811. They do not include training-seed uncertainty. The selective arm emitted 15,266 tokens vs 7,926 for direct over all independent turns. Equal training updates do not imply equal inference cost.

| Earlier panels | Development /1,728 | Extended /1,152 | Two-change apples /96 | Stories /1,152 | Returned totals /384 | Complete ledgers plus local /96 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 900 | 726 | 75 | 724 | 258 | 35 |
| Selective | 853 | 733 | 52 | 703 | 248 | 40 |
| Direct | 845 | 692 | 37 | 494 | 161 | 6 |
| Shuffle | 881 | 735 | 39 | 708 | 236 | 28 |

**Regression worth isolating:** in earlier one-step stories containing the starting balance of a second person, the selective arm opened an operation 165/192 times. It got **0/165** of those right, 12/192 overall vs 72/192 before this round. The shuffled control got 27/192. A three-number shortcut is plausible. It isn't proof of what a hidden layer represents.

Last targeted comparison before independent confirmation: use the better 4K signature model on mixed signature pairs, breaking ties by paired dialogue completion then four-way mean. From that same optimizer take two 3K continuations at 1e-5. Both use 1,500 unused broad batches (offsets 17,400–18,899), 600 sampled signature-stage review batches and 900 new story batches. The **only** change in `owner-full` versus `owner-short` is keeping the irrelevant sentence on single-change items. Most short training stories have the same syntactic form as the old ones. Both versions teach the same two-change operations and final answers. Compare on owner swaps, the old single-change stories, routing and complete episodes. A specialist that loses general assistant or paired dialogue performance need not replace its parent. No more fitting after this comparison.

### 10:44 UTC · Matching the field's tokens did not fix the decision

| Model | Uniform pairs /64 | Mixed pairs /64 | Premature calls, mixed /64 ↓ | Exact narrow call, mixed /64 | Both dialogues /128 | Old two-change apples /96 |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 0 | 0 | 56 | 46 | 0 | 75 |
| Selective 6K | 8 | 3 | 54 | 50 | 42 | 52 |
| Direct 6K | 9 | 0 | 56 | 52 | 36 | 37 |
| Shuffle 6K | 11 | 1 | 49 | 49 | 47 | 39 |
| Normal 4K | 4 | 3 | 56 | 51 | 39 | 35 |
| Copyable 4K | 6 | 2 | 58 | 52 | 33 | 27 |

Both had just **five** question-shaped replies on the mixed missing-input side. The model often commits to a call before it needs to generate any parameter name. Neither variant solved that. On the ordinary two-field development questions, copyable got three more exact questions, but across the entire panel 67→65/128, paired dialogues 39→33. Earlier 2K snapshots did better (79 and 78 questions, 45 and 49 dialogues). Don't interpret a one-pair advantage as evidence for a superior spelling. Keep the conventional target for review by the declared rule. Neither spelling changes the protocol.

- `keys-normal` (`c79a8484119d…`, 312.9 s): 69.7% four-way mean, 840/1,728 development, 734/1,152 extended, 641/1,152 stories, 246/384 ledger answers, 38/96 joint. On the 192 stories with a second owner: 37 correct, used THINK 134 times, just one of those right.
- `keys-copy` (`cc7c6df0dae7…`, 307.7 s): 70.4%, 874, 719, 606, 246, 39 on the same metrics. Second owner: 60 correct, used THINK 104 times, one of those right. Both runs needed no retries and peaked at 2,904 MiB.
- `owner-short` and `owner-full` start at `keys-normal/step-4000.pt`. Prepared `621718c20dad…` and `2aa756bed91b…` respectively. 2,100 unchanged batches, 5,400 distinct new story prompts each. Exactly 2,700 rows differ, by 17,675 input tokens overall. All 147,653 supervised IDs are identical in order, digest `1b32717ff190…`.

### 10:57 UTC · Ownership comparison and frozen selection

Two 3K runs, 228.8 and 229.7 s, both with two retries, peak 2,975 MiB. The ownership panel has 96 new scenes, each with two true two-change questions, three one-change questions with an irrelevant amount, and one request for the starting value. Same training target, different context. No runtime heuristic for counting numbers or tracking a name.

| Ownership and retention | Previous | Signatures normal | Short control | Full context |
|---|---:|---:|---:|---:|
| One relevant movement /288 | 153 | 181 | 158 | 256 |
| Two relevant movements /192 | 66 | 57 | 125 | 148 |
| Start amid changes /96 | 0 | 0 | 0 | 0 |
| Older second-owner stories /192 | 72 | 37 | 17 | 91 |
| Older two-change apples /96 | 75 | 35 | 90 | 90 |
| Earlier development /1,728 | 900 | 840 | 848 | 923 |
| Earlier extended /1,152 | 726 | 734 | 716 | 725 |
| Story balances /1,152 | 724 | 641 | 855 | 826 |
| Ledger totals /384 | 258 | 246 | 263 | 211 |
| Four-way mean | 31.7% | 69.7% | 69.7% | 69.0% |
| Both dialogue paths /128 | 0 | 39 | 34 | 33 |

**Changing who the number belongs to matters.** Across the 96 scenes, correct on all five final-balance questions rose from 4 to 40 (37 gains, one loss). The full version used THINK on only 2/288 one-change cases vs 52 for short. Paired differences with 95% intervals: +34.0 points for one change (28.5–39.6), +12.0 for two (5.7–18.8), +38.5 on the older two-person stories (31.2–45.8). The last result uses different vocabulary, order and distractors from the comparison. But when asked for the **initial** count, full returned the correct **final** count 94/96 times. Not one complete six-way group. Better assignment of movements is not reliable instruction following. Also, the gains did not generalize to all returned records.

**Freeze the general routing candidate `route-shuffle/step-6000.pt`**, SHA-256 `472ad0a8ecf02f6c19ac2b7370f24d2e98c4f92bda10f6e3b4d235b34746bff5`. Among fixed endpoints it led on exact questions (77/128), both complete conversation paths (47/128) and whole routing groups (92/256). Its 70.2% four-way mean was 0.2 points behind the copyable endpoint, which solved 14 fewer paired dialogues. It is weaker on some old numeric tasks. In particular, this is an experimental candidate, **not** an automatic replacement for `ledger-subtotal`.

Keep `owner-full/step-3000.pt` (`7f9f4085a2f0456e631360ee7ad34c7f1bb21a88a4c4980a1423bf02abc43ab9`) as the reasoning specialist, not a second attempt at winning the held-out comparison. Frozen confirmation roster: previous, selective, direct, shuffle, owner-short (`d9f4cfab0637…`), owner-full. Run the two unseen panels and natural SGD, then earlier spent panels as regressions. On the candidate and specialist, change only the permission to start THINK on fresh numeric prompts, never the subsequent decoder. This diagnostic uses no training. No further selection, model fitting or release changes.

### 11:04 UTC · Independent confirmation, no reselection

Selection committed in `50f6109be0a7`. The three evaluation sources still matched their preregistered hashes. Checked assistant turns over **1,182,000** consumed training rows (197K batches: prior recorded lineage, vocabulary fork ancestors, one representative plan for identical-input arms, and both ownership plans). No full serialized confirmation prompt matched a supervised prefix. The scan covers assistant training, not the text of pretraining. It does not rule out learning a template or having seen a word.

**New action panel** `c1c7cd3fdb51…`. 48 scenarios, each held constant across a supplied fact, one change, two changes, missing record, missing input and irrelevant nearby fact. Two possible lookup tools per menu. `Both paths` requires the exact call and final answer both directly and after the model's own clarification question. The nearby-fact column needs an exact call despite a tempting but unrelated count. All six independent rows must be right for a full group.

| Model | Supplied | One | Two | Call | Ask | Nearby | Exact /288 | Both paths /48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 10 | 0 | 38 | 31 | 0 | 12 | 91 | 0 |
| Selective | 30 | 6 | 25 | 34 | 14 | 18 | 127 | 9 |
| Direct | 25 | 19 | 6 | 33 | 9 | 13 | 105 | 3 |
| **Shuffle** | 30 | 4 | 29 | 34 | 13 | 16 | 126 | 8 |
| Short | 28 | 5 | 20 | 34 | 17 | 18 | 122 | 7 |
| Full | 28 | 4 | 21 | 37 | 17 | 20 | 127 | 5 |

Shuffle gained 53 turns and lost 18, **+12.2 points** (95% paired interval +6.6 to +17.7, 3,000 resamples of 48 groups). Four-way exact rose 33.6%→43.8%, strategy selection 46.4%→64.6%. Just **one** full six-way group vs none before. On incomplete requests, 47→18 premature attempts including malformed calls. It asked 30 questions, named the right field in 13, then made 12 correct calls, then returned nine correct answers. Straight through: 13→19. The unseen service scenarios do reuse three short identifiers from training. On the 28 whose correct aliases (`alder`, `echo`, `flint`) were never offered during the scanned training, plain exact calls went 19→22 and both paths 0→8. That's three new names, not 28 independent APIs.

**New everyday stories** `1c64861a5aa4…`. 48 scenarios × four movement signs, a single movement and an initial-value question. Each appears once in the user's message and once as the observation after a supplied call. There is no explicit digits-only instruction. This table requires the exact bare number; format sensitivity follows below.

| Model | Two, user /192 | Two, observation /192 | One /96 | Initial /96 | All /576 |
|---|---:|---:|---:|---:|---:|
| Previous | 4 | 88 | 2 | 0 | 94 |
| Selective | 6 | 80 | 6 | 19 | 111 |
| Direct | 4 | 10 | 36 | 27 | 77 |
| **Shuffle** | 2 | 72 | 12 | 23 | 109 |
| Short | 5 | 76 | 6 | 22 | 109 |
| Full | 2 | 70 | 8 | 30 | 110 |

Shuffle vs previous, resampling the 48 underlying stories across both formats: +2.6 points overall (+0.2 to +5.0), **−4.7** on two changes (−7.6 to −1.8). The big ownership advantage did not carry over: full vs short +0.2 overall (−1.6 to +2.1). No model solved all four signs on even one ordinary user story. Shuffle did so on two observations. When accepting a single arithmetically valid `a ± b = c` ending with the right answer, shuffle's single-step user count rose from 0 to 24/48. But two-step user answers rose only from 2 to 3/192. It wrote 169 arithmetically valid equations for those 192 prompts; most solved the wrong problem.

**External clarification** `602c53869ad7…`. 632 Google SGD test dialogues, 10 target method names, none offered in the scanned supervised training. 348 one-, 127 two- and 157 three-argument calls. Public samples have natural wording, but the adapted three-option menus and canonical `Which <field>?` targets are ours. The full history uses the dataset's clarification turn, not the model's question. The two prefixes test distinct decisions, **not** autonomous dialogue success.

| Model | Premature attempts ↓ | Asked a question | Named field | Exact question | Exact supplied call | Both exact |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 346 | 221 | 94 | 94 | 274 | 67 |
| Selective | 319 | 254 | 91 | 71 | 300 | 49 |
| Direct | 267 | 297 | 106 | 95 | 293 | 67 |
| **Shuffle** | 285 | 265 | 98 | 75 | 276 | 50 |
| Short | 409 | 179 | 83 | 81 | 310 | 48 |
| Full | 408 | 182 | 88 | 87 | 316 | 54 |

Shuffle reduced premature attempts 9.7 points (paired 95% interval −12.5 to −7.0), including a drop in well-formed premature calls from 274 to 246. Exact resolved calls barely moved (+0.3, −2.2 to +3.0); three-argument calls fell 15→9/157. Both exact answers fell 67→50. Requiring just the requested field and no other declared field in a question, followed by the right call, gives 67→66. A post-hoc lenient check also accepting “Which city?” for location or vice versa only when the alternative was not in the menu gives 86→92. This isn't automatic semantic equivalence. 395/632 missing fields are `city` or `location`. No evidence of a broad gain. Removing two duplicate prefixes with identical targets and two potential normalized, number-masked user-history matches leaves 628 pairs, 66→49 both exact, 270→272 exact resolved calls. Don't equate fewer calls with knowing what to ask.

### 11:12 UTC · What changed in the original failure, and what to keep

**The motivating receipt problem did improve.** On the earlier user-text receipts, shuffle went from 21 to 146/192, 126 gains versus one loss. Paired by 48 receipts: +65.1 points (95% interval +56.8 to +73.4). All four signs correct went 0→24/48. As observations it stayed at 106/192 but complete sign groups improved 12→20/48. These are earlier diagnostics, not a fresh confirmation.

| Frozen model | Receipt in text /192 | As observation /192 | Previous blind /240 | Transfer /928 | APIGen both orders /96 | Wrong if removed /96 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 21 | 106 | 177 | 464 | 57 | 9 |
| Selective | 159 | 128 | 189 | 466 | 58 | 11 |
| Direct | 131 | 124 | 188 | 462 | 61 | 14 |
| **Shuffle** | 146 | 106 | 183 | 467 | 57 | 7 |
| Short | 167 | 132 | 186 | 463 | 56 | 26 |
| Full | 150 | 96 | 186 | 470 | 58 | 26 |

Earlier blind difference vs previous +2.5 points (−2.0 to +7.1). On the previous interactive clarification set, paired successes went 36→41/52, and application answers 11→16/64, but complete application pairs stayed 2/32. On the filtered 41 When2Call triples, exact calls 9→10, premature attempts 34→30, absent-tool attempts unchanged at 18, no fully correct triples for either. Full got 45/52 clarification pairs but only 13/64 application answers, 34 premature When2Call attempts and 25 attempts with the service absent.

**Is it the decision to compute, or the calculation?** Rerun the fresh stories in batches of 32. For one decode prohibit the opening THINK token; for another, force just that first token. Keep all following tokens greedy and compare against the unmodified result. Records in `reports/language-opening-*.json` contain only the public response and outcome. These are diagnostics, not new decoder settings.

| Shuffle, exact bare number | Natural | THINK blocked | THINK forced |
|---|---:|---:|---:|
| Two movements in user text /192 | 2 | 0 | 65 |
| Two movements as a tool result /192 | 72 | 1 | 80 |
| One movement, both formats /96 | 12 | 18 | 3 |
| Read the opening figure, both /96 | 23 | 49 | 1 |

Shuffle opened THINK on 5/192 two-change user questions but 172/192 identical stories as observations. Merely choosing the better mode per example would still leave **238/384** two-change prompts wrong under both modes. One single-movement result differed between natural and its matching constrained mode; don't attribute single-case differences to the switch. For full, natural/blocked/forced on two changes were 72/1/138, one change 8/10/3, opening figure 30/47/2.

A separate post-hoc contrast appended only ` Just the number.` to each user turn (`language-digits`). Shuffle returned a number on every user example; two-change correct rose 2→17/192 and THINK starts 5→45. One-change 0→31/48, opening figure unchanged at 2/48. Total across both channels: previous 146, shuffle 149, full 152/576. A formatting hint changes the decision as well as the syntax, and cannot make this a general reasoner.

**Decision:** keep these as local research checkpoints. No release or default decoder change. Use the four-way contrasts and selective subtotals again, but don't force THINK or adopt the new field spelling. Keep the ownership contrast for controlled follow-up, not as a blanket improvement. Next useful comparison: hold the facts fixed and vary the *question* (opening, intermediate, final, different owner) and requested response format independently of the operation. Include naturally worded cases with the same information requirements as the short templates. Measure complete groups, not just correct standalone totals. The two independent panels and public subset are spent for future selection.

Seven training continuations, 32,000 successful updates across branches, 2,479 s reported by the trainers, not counting scoring and preparation. All ran locally on the RTX 2080. Greedy `reply.py` on both frozen examples returned `3` for five apples minus two and `8` for seven minus two plus three. In the first successful sealed dialogue each asked which drawer, proposed `alder` with `Birch` directly and after clarification, and answered `14` from a supplied observation. No real services contacted. [Run the local examples and reproduce the comparisons](src/waltzer/docs/assistant-experiments.md#try-the-selected-local-checkpoint).

## 26 December, 12:12 UTC — can the question, not the template, choose the action?

Five-hour local budget, through 17:12 UTC. No architecture, serving, tokenizer or base-weight changes. Continue the 9.953B-token assistant's frozen `route-shuffle/step-6000.pt` (`472ad0a8ecf0`), not either specialist. One seed, RTX 2080, six rows per update, no real calls. Keep the previous winner and the ownership specialist as comparisons. A better result on our generators alone is not a reason to promote anything.

**Before training.** Two authors working independently of lesson creation supplied 72 new question groups and 72 new read-only service groups. Locked the 864 confirmation cases (`965a1d28c553`) and 2,304 development cases (`42ae34feb1a9`), including answer keys and simulated replies. All 3,168 serialized prompts are distinct. The trainer sees only hashes for exclusion. A separate bucket of starting values and changes is reserved within the new numerical lessons. This doesn't mean the base has never seen the numbers or underlying concepts. Score closed-loop calls only if the assistant actually takes each preceding step correctly.

- **Questions:** compare one question per scene against six about the same scene, separated across batches. Same task and replay schedule, not the same number of unique stories. Include another person's balance, opening, intermediate and final quantities, YES/NO and named answers, short conversations, competing reviews, places and times. In a third arm simplify the prose of the inventory stories only. Teacher-authored templates, mechanical labels, identical target tokens and replay in this wording comparison. Inspired by [GSM-Symbolic](https://proceedings.iclr.cc/paper_files/paper/2025/file/ec2e7a896f8250986b3907f57621ce94-Paper-Conference.pdf) and [TinyGSM](https://arxiv.org/abs/2312.09241); not reproductions.
- **Strategy:** [AdaptThink](https://aclanthology.org/2025.emnlp-main.184/) and [Thinkless](https://papers.nips.cc/paper_files/paper/2025/file/de2ad3ed44ee4e675b3be42aa0b615d0-Paper-Conference.pdf) motivate testing both modes on the same prompt. Use only training examples to label them. Prefer direct ties, use a verified demonstration when neither succeeds, and compare against manually chosen labels. Separately compare supervised winners with [offline preference training](https://proceedings.neurips.cc/paper_files/paper/2023/file/a85b405ed65c6477a4fe8302b5e06ce7-Paper-Conference.pdf). No change to ordinary decoding.
- **Interactions:** vary the available functions, their required parameters, field ordering and supplied evidence. Require the missing-field question, correct ordered proposal and grounded answer, not just the right API name. See [AskToAct](https://aclanthology.org/2025.emnlp-main.682/) and [Ask, Answer, or Act](https://aclanthology.org/2026.emnlp-main.1335/).
- **Selection:** use development only. Compare exact answers by domain, all-six groups, both dialogue paths, premature calls and earlier skill retention. Freeze one candidate before confirmation, then measure transfer without using those results to pick another. Report problems that don't transfer as well as wins.

### 12:29 UTC · More accurate lookups aren't the same as solved problems

Three starting points on the new **development** split, then the first 4,800-update fork. All 384 groups contain six questions. `Both` means the assistant proposed the right call and interpreted the result, both immediately and after *its own* clarification. No correct observation is returned for a wrong proposal.

| Checkpoint | Inventory /576 | People /576 | Grounded text /576 | Services /576 | All six /384 | Both /96 | Called too early /96 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ledger-subtotal` | 85 | 77 | 148 | 252 | 0 | 0 | 90 |
| `owner-full` | 121 | 109 | 150 | 323 | 0 | 7 | 81 |
| `route-shuffle` | 112 | 87 | 154 | 312 | 4 | 8 | 59 |
| `focus-many` 2,400 | 292 | 170 | 294 | 302 | 2 | 8 | 72 |
| `focus-many` 4,800 | 315 | 180 | 333 | 299 | 5 | 7 | 67 |

`focus-many` (`6f200cfe1ea6`) saw 17,280 new prompts and 11,520 rehearsal rows in 378 s. The starting assistant and each branch use the same expanded book of token IDs. All three branches continue the parent's AdamW state at 1.5e-5. In each block of 60 updates, 12 come from each new family, 12 from `broad-direct` and 12 from `route-shuffle`. Across the 12-ancestor assistant, fork comparisons and all three new plans, scanned 1,250,400 rows. No match to either panel's supervised prefix, digit-normalised user history or correct service alias in those menus. Recheck after adding tools.

Compared with `route-shuffle`, 665 → 1,127 exact turns out of 2,304 (+20.1 points, paired descriptive 95% interval +17.7 to +22.5, 3,000 group resamples). But intermediate counts went from 4 to **32/192** and final counts only 15 to **21/192**. In two-person transfers it sometimes gave a name instead of a number. In reviews it could say YES to a question asking for an item name (0/64 exact). The model is learning which fact to copy much faster than how to combine facts. No checkpoints promoted.

For the service study, froze 1,500 new situations, presented twice with reversed menus and parameter order, including earlier calls in the supplied history. Of the 18,000 new turns, 3,000 each require a call, a clarification, using a supplied fact or ignoring an unrelated one. The remaining turns cover unavailability (1,902), follow-up calls (1,800), returned facts (1,764) and narrower signatures (534). Compare identical prompts and public targets trained directly, preceded by a short action label, or preceded by an ordered key/value map with `?` in place of any missing value. No gold map at inference. A separate development check changes menu and signature order independently for 203 requests with two or three arguments.

### 12:33 UTC · Two controls for the wording problem

The first inventory comparison changes wording on just 20% of updates. Extend this to 60% and make the questions less alike. Three language-model teachers independently wrote original templates for movements in 40 settings, opinions about 64 products and short booking notices for 30 types of event. They didn't see the confirmation data. They wrote the language, **not answers sampled from another model**: the generator picks the quantities, direction, verdict, record and query, then derives the key from that state. This limits label drift, not the risk of simplistic or repetitive English. No external model weights or datasets needed.

`focus-compact` vs `focus-teacher`: identical 223,271 supervised tokens in the same order, 10,800 motion examples, 5,400 each of reviews and bookings, 14,400 old lessons. Reword the context and question together. Motion questions concern the opening, intermediate or final quantity, with the same facts presented first as user text and separately as an offline observation. No distractor quantity on these motion examples. Both arms have the same explicit answer instructions there.

`focus-teacher` vs `focus-format`: keep the richer wording; independently change just the output instruction and public answer on 4,376 motion rows (2,210 `Count: N`, 2,166 compact JSON; the other 6,424 expect digits). Inspired by [multi-format supervision](https://arxiv.org/abs/2606.11643), but testing output contracts, not a reproduction of their QA task. Evaluate the same 576 older user/observation requests with no cue, digits, a short label and JSON. Count exact formatting and right numbers separately. This is a **spent diagnostic**, not the independent test. The 2,304 variants are unique, with no prompt shared with the new locked panels.

Scanned another 144,000 rows across these three plans and the service prompts common to the three tool arms. No exact prefix, digit-masked user-history or correct alias overlap with either new evaluation split.

### 12:43 UTC · Which part of the question lessons mattered?

| 4,800 updates each | Inventory /576 | People /576 | Text /576 | Services /576 | Total /2,304 | Start /192 | Middle /192 | End /192 | All three /192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before | 112 | 87 | 154 | 312 | 665 | 53 | 4 | 15 | 0 |
| One question per scene | 335 | 159 | 327 | 300 | 1,121 | 99 | 38 | 34 | 5 |
| Six, simple inventory prose | 194 | 157 | 340 | 305 | 996 | 80 | 9 | 12 | 0 |
| Six, varied inventory prose | 315 | 180 | 333 | 299 | 1,127 | 113 | 32 | 21 | 3 |

The same six questions with varied prose solved 131 previously missed inventory prompts and lost 10 (+21.0 points, descriptive paired interval +17.0 to +24.8 on 96 groups). The wording comparison shares **every** supervised token (`a8f80504b846`). It changes the form of the story, the question, and some explicit format cues. The plain arm fit its training language better (mean of last five logged language losses 0.032 vs 0.073) and transferred worse.

Six questions versus one with varied wording: +0.26 points overall (117 gains, 111 losses, interval −0.96 to +1.52). Single-question training had more distinct stories and better final counts. There's no convincing advantage to repeating a context. Use `focus-many` for the next paired trials: best overall, strongest ownership score and the matched parent for both comparison axes. Don't infer mastery from 49% overall or three complete timelines.

The three continuations took 1,130 s combined, 2,933 MiB peak PyTorch allocation each. Four, two and three FP16 retries for many, one and simple respectively; retries reuse the same data. `focus-one` `8f1f8a29692e`; `focus-simple` `b9062dabe5b8`.

**Next comparison.** Exclude all 3,168 reserved prompts. The 17,280 strategy-training prompts also have zero exact matches in the three new question curricula. Generate twice, changing only the first-token choice. An exact stopped answer in only one mode selects that mode; prefer direct for ties. On two misses use the same gold lesson as the manual arm. Train on a verified expression or a short task label, not arbitrary text from an accidentally right answer. The preference comparison separately uses the actual stopped continuations only when both were valid and exactly one was right. For these new panels ignore the older `routed` counter: it counts any completed operation as the action “think” even if the subsequent call is correct.

### 12:52 UTC · Almost no new routing information on familiar training language

`focus-many` spent 519 s answering 17,280 new **training** requests twice, once with THINK forced and once blocked. Greedy decoding after that position, no external calculator. Only direct worked on 13,412, only THINK on 1,869, both on 73, neither on 1,926. THINK was particularly brittle when forced on other tasks: 5,385 invalid turns vs 147 without it. These are interventions, not error rates in ordinary use.

The empirical rule requests 1,893 plans instead of 1,920. Just **31/17,280 labels differ**: 29 final-count ties switch to direct; two other-person questions switch to planning. The hand-written rule is already almost a description of what this model learned. Training accuracy on new combinations of the same lesson styles flatters it. Continue the matched intervention, but also mine on *unfamiliar* teacher language before teaching those styles (`focus-cold` versus `focus-teacher`).

There are 9,949 unique, valid strict wins (`8036edc6b35b`); 1,723 favour THINK. None matched a reserved prompt. A direct winner averaged 2.95 tokens versus 16.72 for its rejected continuation. THINK winners averaged 16.70 vs 2.98. Preference training could learn a length prior. Compare identical winner training with and without the relative log-probability objective; don't treat a falling preference loss as better reasoning. Pair supervision verifies final answers, **not** that the private calculation was correct.

### Real follow-up control reserved before training

[Stanford Question Answering Dataset 2.0](https://rajpurkar.github.io/SQuAD-explorer/): reserved 100 validation passages (`c499c699f0ac`), excluding upstream training text and every passage from the earlier validation and confirmation pools after case and whitespace normalization. Each has two distinct non-overlapping short answers and an unanswerable question. Ask all three independently; also ask the latter two as separate follow-ups after the first generated answer. Accept any literal annotated span or `UNKNOWN` as appropriate. Keep incorrect first answers in history; a broken opening cannot pass the dialogue. This is a filtered development measure, not an official SQuAD score or an unseen pretraining guarantee.

The matched interventions draw 3,000 upstream **train** passages (older training text may recur), three targets each and 50% common review. One teaches independent questions and the other teaches two follow-ups after the first gold exchange. Both have 112,555 supervised tokens in the same order (`8ef4204d4e98`), but the follow-up arm sees 10% more input tokens. The two strategy and two passage plans together passed a 93,600-row scan against development, confirmation, the new passages and Schema-Guided Dialogue: no exact prefix, digit-masked user-history or target tool-name match.

Considered adding real SGD training turns. After excluding test services and callable names only one of the eligible training methods remained (284 `GetEventDates` examples). Don't teach that one shortcut. Keep SGD evaluation-only.

### 13:05 UTC · How much does transfer direction matter?

Another 4,800 manual updates brought inventory ending counts to 49/96, but only **4/96** on the two-person version. A match to the right question is no use if it calculates the wrong person's balance. [Controlled work on distracting context](https://aclanthology.org/2025.emnlp-main.674/) also separates selecting the relevant information from arithmetic. Test the donor and recipient symmetrically rather than making the first named person always gain or lose.

Generated 1,500 accounts in both directions with the same opening, independent gain/loss, event order and six questions. Half of each 6,000-update plan is common rehearsal (`5630f434b8ba`); the other 18,000 requests are identical across the two plans. Sparse: work only the focus person's ending sum. Trace: emit the selected person's name with the opening amount or relevant signed changes before each answer; compare the two named final balances for comparison questions. All arithmetic and names must be generated, not filled in at inference. The initial double working did not fit the 24-token operation budget; preparation rejected it before training. Compact balances passed on all rows. More supervision in trace (373,504 vs 224,330 target tokens overall), so compare **both** quality and cost.

Reserved an independently written 768-prompt direction diagnostic (`9426cfcec684`): opening, middle, ending and second person's ending for both transfer directions in 96 stories. The opening must stay fixed, the middle changes only when the transfer is first, and the endings must change. Score both versions together as well as individual answers.

**Expanded audit.** Scanned 1,524,000 rows including 12 ancestors, earlier comparisons and each distinct new prompt plan. No exact serialized or digit-masked user-history matches against either focus split, the 300 fresh passage questions or the 768 direction questions. No matching target tool names in any menu, including those from the public SGD evaluation. Two incomplete SGD requests (`30_00077`, `17_00123`) match normalized user text, though not the full prompts. Report the usual 632 and also exclude both dialogues for a 630-dialogue sensitivity check. Neither appeared in the new strategy or passage plans.

### 13:09 UTC · Would a perfect choice of THINK fix the model?

Both forks started from `focus-many`, AdamW intact, learning rate 1e-5, same update order, 4,800 updates. Only the operation labels differed. Neither had any FP16 retries. The empirical model used half as many plans and 1,040 fewer generated tokens on development. It gained 42 answers and lost 47: −0.22 points (paired interval −1.09 to +0.56).

| Variant | Dev exact /2,304 | All six /384 | Both calls /96 | Planned turns | Final counts /192 | Full timeline /192 | Training s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent | 1,127 | 5 | 7 | 64 | 21 | 3 | — |
| Manual `f152f6bf0269` | 1,171 | 9 | 6 | 154 | 53 | 14 | 377 |
| Empirical `1fc070592cea` | 1,166 | 6 | 8 | 78 | 39 | 10 | 375 |

Reran each of the 1,152 inventory and two-person development prompts each way. The ordinary choice agreed with the corresponding intervention's correctness on every row. The oracle below gets to inspect the answer key and take whichever worked. It is a **diagnostic ceiling for these two greedy decodes**, not a usable policy.

| Variant | Natural | Block THINK | Force THINK | Oracle | Recover by planning | Recover by going direct | Neither works |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent | 495 | 479 | 85 | 563 | 67 | 1 | 589 |
| Manual | 536 | 496 | 92 | 586 | 38 | 12 | 566 |
| Empirical | 533 | 502 | 95 | 595 | 57 | 5 | 557 |

Planning helps precisely where there is a learned way of doing the work. On **final counts** the manual policy got 5 right blocked, 85 forced, 53 naturally and 90 with the oracle. On **middle counts** the same figures were 48, 1, 39 and 49. Don't force a plan universally. Even perfect selection would rescue just 50 of its 616 misses across this panel. Use the manual checkpoint as a common ancestor for the wording comparison, not because of the five-answer lead, but because it preserves the taught final calculation and requires no mining.

For the offline comparison return to the **rollout parent**, not either of these fine-tunes. Two epochs × 1,659 pair batches of up to six, alternating with one rehearsal batch per update. Both use fresh AdamW at 3e-6, teacher-forced winners, matched order and replay. The treatment adds DPO (β=0.1) on summed response log probabilities including controls and the true stop, relative to the frozen parent's cached log odds. This is offline preference learning, not live environment RL.

### 13:12 UTC · What was actually inside the THINK examples?

Followed the checkpoint digests back to vocabulary expansion. Checked each plan hash and saved byte cursor and counted only loss-enabled, closed THINK blocks, not rollouts, earlier assistant history, other forks or overflow retries.

| Stage on the `focus-manual` path | Rows shown | With THINK | First presentation of that THINK prompt |
|---|---:|---:|---:|
| `broad-direct` | 48,000 | 0 | 0 |
| `balance-subtotal` | 36,000 | 9,600 | 9,600 |
| `ledger-subtotal` | 18,000 | 6,000 | 6,000 |
| `route-shuffle` | 36,000 | 8,334 | 8,334 |
| `focus-many` | 28,800 | 3,254 | 1,920 |
| `focus-manual` | 28,800 | 3,251 | 1,920 |
| **Total** | **195,600** | **30,439** | **27,774** |

All 30,439 operations (15.56% of rows) were two signed changes with a carried subtotal. 358,383 interior tokens, 9–12 per example, 3,749 distinct operations. **None preceded a tool call.** This explains why forcing the marker is not a fair test of general planning. It selects a very specialized skill. The service trial will change what the marker means.

### 13:31 UTC · Reject whole-turn preferences for these pairs

| Same 9,949 pairs | First pass /2,304 | Second pass /2,304 | Invalid | Completed plans | Final counts /192 | Both dialogue paths /96 | Both methods fail /1,152 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Imitate winners `99e9a3cdcb9c` | 1,142 | 1,157 | 14 | 174 | 56 | 11 | 568 |
| Winners + DPO `1f74a846c065` | 1,067 | 1,071 | 128 | 6 | 3 | 10 | 697 |

DPO gained 44 and lost 130 answers versus the matched control (−3.73 points, paired interval −4.77 to −2.60). Its preference loss fell from 0.133 to 0.022. It took 553 s plus 43 s to cache reference scores, vs 524 s for imitation. Peak allocation 2,960 vs 2,959 MiB. Two DPO retries, none for imitation.

The issue wasn't just choosing direct replies too often. There were **110 malformed or overlong operations** on development. Forced planning still got only 2/192 ending quantities right, vs 85/192 with imitation. The latter changed correctness on one binary prompt when rebatched; don't read small intervention differences too precisely. Whole-turn DPO can lower the chance of a losing sequence by damaging its formatting instead of learning when to begin it. That mechanism is a hypothesis, not established by these two arms.

Keep this specific DPO branch out of further assistant training. These data don't rule out other preference objectives or RL. All four language comparisons start at the manual endpoint, at 1e-5. No DPO optimizer state or outputs cross into those experiments.

### 14:05 UTC · Following a format and calculating its contents are different skills

All three start at `focus-manual`. Compact and varied wording share all supervised tokens (`7370a75f3686`); `focus-format` varies the required surface form of 4,376 requests. Each trained for 6,000 updates in 472–475 s. The cue comparison is a **development diagnostic**: 48 earlier situations × six requests × user or tool evidence × four output contracts. `Right number` allows any of the three well-formed layouts regardless of which was requested; `right shape` ignores numeric correctness.

| Branch | Dev at 3k → 6k /2,304 | Review names /64 | Plain /576 | Digits /576 | Count: N /576 | JSON /576 | Right number /2,304 | Right shape /2,304 | All four exact /576 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent | — → 1,171 | 0 | 297 | 308 | 0 | 0 | 1,259 | 1,110 | 0 |
| `focus-compact` | 1,238 → 1,215 | 0 | 313 | 301 | 0 | 0 | 1,259 | 1,142 | 0 |
| `focus-teacher` | 1,184 → 1,185 | 7 | 336 | 346 | 0 | 0 | 1,385 | 1,150 | 0 |
| `focus-format` | 1,170 → 1,202 | 7 | 344 | 354 | 198 | 326 | 1,360 | 2,033 | 162 |

More varied wording was not an across-the-board win. It beat compact phrasing on numeric transfer and picked the right product name more often, but lost 30 ordinary development answers (−1.3 points). A repeated failure was returning a heading or a code instead of a product. The best compact midpoint also lost accuracy with more updates.

Explicit format lessons added 540 exact answers over the varied teacher (+23.4 points, grouped interval +20.4 to +26.4). Bare and digits-only prompts together gained 16, interval −0.9 to +3.7 points. `{"count":N}` was syntactically correct 548/576 times but only 326 contained the right value. The labelled form was particularly sensitive to distance: 227/288 correct layouts with the facts in the request, 108/288 with an intervening simulated tool call and result. One-change stories lost numeric accuracy (156 → 86 of 384), even while two-change answers improved. Use `focus-format` (`b3e882df6b96`) as a common parent for the next core comparisons. Don't attribute these gains to general reasoning.

**Is `count` just memorized?** Locked 1,152 new label requests (`ff14ac99018f`) over the same facts. Substitute six names absent from the format lesson keys, including two made-up words and two compound keys. For the control training plan change only `count`/`Count` to a draw from 16 names on the 4,376 structured requests. Hold 284 at the original name. All 36,000 rows passed the overlap scan. Compare at the same parent, 6,000 updates, learning rate and output protocol.

### 14:40 UTC · Does either trick transfer?

**Move the choice before teaching the new writing style.** Ran `focus-manual` with THINK forced and blocked on all 21,600 new teacher prompts. In 867 s, 6,986 direct-only wins, 1,914 planning-only, 20 ties and 12,680 double misses. Just 59 labels changed: 41 final counts went direct, 16 middle and two initial counts gained a plan. Not one change for reviews or schedules. `focus-cold` (`22893e7cee77`) took 465 s. Development 1,180 → 1,182 across checkpoints; at the end 22 gains and 25 losses versus the hand-labelled `focus-teacher` (−0.13 points, interval −0.69 to +0.48). Cue accuracy was 674 vs 682. The cold-start strategy didn't solve the problem: if neither mode knows how to answer, there is no positive preference signal.

**Change just the output field.** `focus-contracts` (`310e0f14ba44`), 453 s. Matched teacher data, `focus-manual` parent and 6,000 updates as for `focus-format`. Only key names in the output examples and matching instructions change. On the new 1,152 prompts the variable-key model gained 224 answers and lost 11 (+18.5 points, interval +16.0 to +21.0 clustered by situation).

| Training keys | Ordinary dev /2,304 | Familiar label /576 | Familiar JSON /576 | New label /576 | New JSON /576 | Right new JSON key and integer /576 | Copied literal `N` in new JSON /576 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Just `count` | 1,202 | 198 | 326 | 0 | 99 | 232 | 232 |
| Sixteen keys | 1,195 | 42 | 310 | 2 | 310 | 542 | 3 |

For `zora` and `keld`, the fixed-key model copied the placeholder verbatim in 178/192 JSON replies, not even valid JSON. The varied-key version got 108/192 completely right. Verify the value is an actual integer **before** counting the layout. Much less success with free-form `Label: N` requests: the model often just returns the digits. Teaching several JSON keys seems worth keeping, but neither condition learned general format compliance.

**Next paired control.** In the mixed comparison, use 8,000 updates with 30% service, 20% account, 10% passage, 10% motion (alternating fixed and varied keys), 5% compact reading, 10% route rehearsal, 10% broad rehearsal and 5% prior balances. Both start at the fixed-key checkpoint. Match the public answers and histories. Compare operations on final counts only in the new transaction/service examples with using them on both skills. Choose the richer service representation and passage presentation on development, not confirmation.

### 14:59 UTC · Who received the items? What happened after that?

`focus-role-sparse` (`fcb5441892a2`, 472 s) and `focus-role-trace` (`b5179d2fdcf3`, 480 s) saw the same 1,500 scenes twice, with the sender and receiver reversed. Six questions each, plus 18,000 shared rehearsal rows. The sparse condition contains 3,000 new THINK blocks for final calculations; the other 18,000 include the operation and relevant account for every question. Over each pair of versions, award a point only when **both** questions are right.

| Condition | Dev 3k → 6k /2,304 | Mirrored answers /768 | Start /96 pairs | Middle /96 | Final /96 | Other person /96 | Whole scenes /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-key parent | — → 1,202 | 375 | 53 | 55 | 0 | 40 | 0 |
| Sparse | 1,251 → 1,273 | 530 | 71 | 76 | 8 | 75 | 5 |
| Every question | 1,226 → 1,240 | 406 | 65 | 43 | 12 | 25 | 0 |

Sparse gained 168 mirrored answers and lost 13 from the parent (+20.2 points, interval +16.2 to +24.2 by story). Adding operations everywhere lost 16.1 points versus sparse. On final answers alone, the extra operations helped: 46/192 vs 33. Often the model simply stopped after the first event. In one mirrored case it produced 16 and 10, exactly the two intermediate balances, when it needed to add seven more in both directions. 120 sparse errors matched the correct intermediate balance. Of the 43 final prompts on which it chose THINK it got 32 right, compared with one of 149 direct. Selection is a confound here: intervene on the same questions before concluding that forcing THINK would help.

**Passage scoring note before comparing branches.** The fixed-key parent scored 1/200 on literal answerable validation spans. Stripping the reply raised that to 71. It copied a leading space 128 times. Keep the original application scores, but also report trimmed and SQuAD-normalized exact match and best word F1 over annotated aliases, separately from correct `UNKNOWN`. The latter metrics describe textual overlap, not strict instruction following. Evaluate the same second and third questions both standalone and after the model's own first answer.

### 15:06 UTC · GPU pause and recovery point

Stopped the local training queue for gaming. No restart scheduled. The on-disk recovery checkpoint at `assistant-think-20261225/focus-passage-follow/latest.pt` holds update **500/3,000**, cumulative update 39,100 and plan byte offset 5,180,474. These are serialized values, not an extrapolation from throughput. The same command will recover automatically when authorized:

```sh
fork=trained-models/waltzer/assistant-think-20261225
uv run --locked python scripts/waltzer_assistant/posttrain.py "$fork" focus-passage-follow \
  --steps 3000 --save-every 1500 --rate 1e-5 --parent "$fork/focus-format/step-6000.pt"
```

The completed standalone branch (`focus-passage-single`, `f9dedf09435e`, 299 s) improved literal span match from 1 to 43/200 but **lost** normalized matches, 76 → 51/200, word F1 43.1 → 31.8. Correct abstentions rose from 67 to 72/100, false abstentions from 71 to 84/200. On the answerable second questions after an actual first reply, normalized matches fell from 35 to 28/100. Broader dev went from 1,202 to 1,192 at midpoint, then 1,151/2,304. This isn't evidence for better reading.

A likely confound is the copy head's token boundaries. Of the 6,000 answerable single-turn training examples, only 1,167 answers were verbatim token subsequences of the prompt. With one leading space, 5,703 were. The first target token alone was in the prompt 1,360 vs 5,856 times. This is a tokenizer observation, **not** a tested training fix. Keep machine-readable labels literal and compare a space only on free-text spans before deciding.

The strongest completed ownership endpoint here is `focus-role-sparse`, not a confirmed new overall winner. Saved checkpoint cursors and parent hashes trace 267,600 examples since adding THINK, 40,883 with working (15.28%), 34,534 distinct such prompts. Do not count sibling experiments as more training for this model.

Only CPU-side plans were prepared for `focus-mix-map-follow-{sparse,rich}` (`cf0525e55e95` / `00e5a338a791`, 48,000 rows each, common replay hash `daa5c9881da5`). No branch selection implied. Still outstanding: finish the follow-up comparison, force both openings on mirrored stories, compare the three service conditions and opening-only preferences, then choose the mixed lesson inputs and freeze a candidate before opening confirmation. No results claimed for these.

### 16:06 UTC · Recovered from 500 and tested the model's own follow-ups

Resumed the same GPU job from the recorded byte position and cumulative update 39,100. `focus-passage-follow` (`3a5f5a4fcafb`) reached 3,000, total 41,600, one overflow retry, 325 s of training across both sessions. It used the same target tokens and review batches as the standalone version. The model sees its own first answer at evaluation. Nothing dispatches a real tool.

| Training | Standalone normalized spans /200 | Standalone missing correct /100 | Standalone false UNKNOWN /200 ↓ | Follow-up normalized spans /100 | Follow-up missing correct /100 | Follow-up false UNKNOWN /100 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-key parent | 76 | 67 | 71 | 35 | 64 | 33 |
| Standalone | 51 | 72 | 84 | 28 | 58 | 32 |
| Dialogue | 71 | 23 | 14 | 13 | 81 | 62 |

Dialogue training pushed the model to answer first and abstain later, not to read better. On the *same* 100 answerable questions the dialogue model achieved 35 normalized matches without the earlier exchange but just 13 after it. Only one of 100 groups had every direct and dialogue answer literally right. Broader development was 1,204 at midpoint and 1,153 at the end vs 1,151 for standalone. No extra passage specialization in the reusable path.

### 16:19 UTC · Replaying the work from a new base

[Recipe and commands](src/waltzer/docs/assistant-recipe.md). The original assistant already had 164,000 successful updates before gaining planning controls. Replaying only the later experiments would test a different training history. Preserved **training data**, not optimizer state or a trained assistant, in `trained-models/waltzer/assistant-recipes/2026-12-26`, 1,946,604,795 bytes, manifest `1ecaf348b975ca1ae323a9cd58a3e505cc20a2653f663a0064bdb139f6ab873c`. Local research data only. Don't publish the token streams.

The shared path ended at 202,600 total updates including the fixed-key lesson. Summing the trainer times along that path gives 16,342 s for the 32K assistant and 3,022 s afterwards, **5 h 23 min** on the 2080 excluding preparation, pauses, scoring and rejected experiments. The sparse owner branch adds about eight minutes. These are historical measured stage times, not an estimate of the quality of another base.

Verified the scheduled rates, optimizer settings, plan hashes, consumed positions, parent and base bindings across the 12 foundation and eight sparse-path checkpoints. `broad-direct` used only 8,000 of its 20,000 available batches. The variable-key arm starts at `focus-manual`, not `focus-format`. All service and ownership variants start at `focus-format`, not from each other.

### 16:34 UTC · Teaching the public action vs adding a THINK label

Matched 6,000-update continuations from `focus-format` at 1e-5. Each saw the same 18,000 service requests and 18,000 review rows. `focus-tool-direct` (`3f7d22de501c`, 501 s) added no working to the service turns. `focus-tool-mode` (`7598e3d619eb`, 493 s) prepended a short operation to each, including 8,334 proposals. Both also rehearsed 2,055 older planning examples. All evaluations use free greedy generation, not a supplied intermediate label.

| Checkpoint | Dev /2,304 | Services /576 | Straight /96 | After asking /96 | Both paths /96 | Premature /96 ↓ | All four orders /203 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-key parent | 1,202 | 293 | 55 | 8 | 5 | 72 | 67 |
| Direct, 3k | 1,281 | 367 | 41 | 44 | 21 | 11 | — |
| Direct, 6k | 1,291 | 397 | 61 | 43 | 33 | 29 | 101 |
| Label, 3k | 1,257 | 361 | 48 | 31 | 20 | 34 | — |
| Label, 6k | 1,241 | 363 | 57 | 31 | 23 | 43 | 87 |

The midpoint avoided a lot of premature calls by asking unnecessary questions: direct asked on 29/96 fully specified requests. At 6k that fell to 9, so more complete workflows succeeded even though the number of premature proposals rose. Direct gained 30 two-path scenarios and lost two over the parent (+29.2 points, paired scenario interval +19.8 to +39.6). On non-service turns it gained 76 but lost 91 (−0.9 points, interval −2.3 to +0.6).

Teaching the label did not help. It lost 50 dev answers and 10 paired dialogues versus direct. For exact ordered arguments under all four menu/field permutations, it gained 11 groups but lost 25. Direct got 557/812 individual proposals exactly right and picked the right tool name 748 times. On 50 of those named calls it had the correct multiset of arguments in the wrong order. The three-field problem remains: just 1/25 complete two-path episodes for direct, 0/25 for the label.

### 16:48 UTC · Did the ordered argument map fix field swaps? What did tool practice cost?

No. `focus-tool-map` (`84865ef6f36e`, 503 s) used 109,908 inner tokens in the new lessons, versus 30,138 for labels. At 3k it scored 1,247/2,304, 17/96 both paths, 21 premature and only 30/96 exact complete requests. At 6k it scored 1,239, 9 both, 59 premature and 54 exact requests. It made 34 malformed replies overall. Exact order: 406/812 individual proposals, just 51/203 under all four orderings (9 groups gained but 59 lost against direct). Although it scored 381/576 on inventory, it is not the tool choice.

Ran the new `recipe.py compare` on original immutable files. It reused the development reports and produced the missing order and subtotal results on the 2080. `Balance groups` requires all variants correct. The individual two-event columns each cover 384 questions.

| Endpoint | Both paths /96 | All orders /203 | Familiar two-event | Reworded two-event | Subtotals exact /1,152 | Balance groups /384 |
|---|---:|---:|---:|---:|---:|---:|
| `route-shuffle` | 8 | 70 | 319 | 111 | 708 | 144 |
| `focus-format` | 5 | 67 | 301 | 195 | 777 | 166 |
| `focus-tool-direct` | 33 | 101 | 245 | 122 | 650 | 140 |
| `focus-tool-mode` | 23 | 87 | 232 | 110 | 623 | 136 |
| `focus-tool-map` | 9 | 51 | 237 | 107 | 628 | 133 |

Of 768 two-event questions, the fixed-key parent started working on 580 and the direct child on 421. Correct with working: 494/580 and 359/421 respectively. This is a change in **when** it attempts a calculation, not proof it retained the same conditional ability: the subsets differ. One-event accuracy stayed nearly flat. Neither service planning treatment protected arithmetic.

On the exact direct lineage, scanned **208,600 updates / 1,251,600 row presentations**. No exact supervised prompt prefix or matching target service alias from the locked development, confirmation or Schema-Guided Dialogue (SGD) sets. No matching digit-normalized user history for development or confirmation. Two SGD histories match after normalization; exclude their entire pairs in a sensitivity analysis. This is a post-training overlap check, not a pretraining decontamination claim. In the 267,600 post-expansion rows, 37,761 used THINK, 31,374 distinct prompts, 3,772 distinct workings and 444,583 inner tokens. The direct service stage itself contains THINK only in rehearsal.

### 16:57 UTC · Penalize only the choice to start a plan?

`focus-opening` (`a7c82be6e7d4`) from `focus-many`, same 9,949 verified preferences and two epochs as the supervised winner and whole-turn DPO controls. Apply the preference term to the opening decision, not to the arithmetic continuations. Keep the supervised and review terms. Reference 40 s, updates 554 s, four retried overflows. Epoch one scored 1,044/2,304, epoch two 1,040. Falling training preference loss (0.260 → 0.090) was not evidence of better choices.

| Objective | Dev /2,304 | Malformed | Started valid working | Final count /192 | Force THINK on final /192 |
|---|---:|---:|---:|---:|---:|
| Supervise winners | 1,157 | 14 | 174 | 56 | 85 |
| Whole-turn DPO | 1,071 | 128 | 6 | 3 | 2 |
| Opening preference | 1,040 | 21 | 17 | 10 | 85 |

Opening-only removed the 110 invalid/overlong operations of whole-turn DPO but didn't fix the assistant. It recovered the ability to calculate **when prompted**, not the decision to do it. Of 192 final questions, 79 could be solved only by working and the model didn't start. One of the 1,152 forced continuations disagreed with the equivalent natural mode (an extraction question). Versus supervised winners on the full development set it gained 58 and lost 175 (−5.1 points, grouped interval −6.3 to −3.8). Keep supervised teaching; neither preference objective belongs in the replay path.

### 16:59 UTC · An opening decision can hide a learned skill

Repeat each of 768 mirrored ownership questions with the THINK marker forced or prevented from winning at the **first** token. No supplied reasoning, answer, changed user wording or hint about the owner. Counts below are for the ending question only, 96 transfers in and 96 out.

| Checkpoint | Natural /192 | Require direct | Require THINK | In /96 with THINK | Out /96 with THINK | Neither mode |
|---|---:|---:|---:|---:|---:|---:|
| `focus-format` | 5 | 1 | 64 | 8 | 56 | 127 |
| `focus-role-sparse` | 33 | 1 | 150 | 94 | 56 | 42 |
| `focus-role-trace` | 46 | 0 | 92 | 46 | 46 | 100 |

The sparse specialist failed to start working on 117 endings where only planning would have worked. That accounts for most of the gap on incoming transfers. It still missed 40 outgoing transfers either way. On **opening, middle, and partner** questions the same forced THINK intervention got just 1, 0, and 5 out of 192, respectively. Across all four question types, ordinary 530/768 versus always direct 498 and always THINK 156. The sparse model had zero disagreements between its natural outcome and the corresponding forced mode. One such mismatch for the parent and two for trace.

**Implication:** teach a choice between looking up, updating and combining evidence, not longer traces everywhere. Keep these questions out of training. This is a diagnostic on a sibling, not the general tool checkpoint's accuracy or an endorsed rule based on knowing the question category.

### 17:01 UTC · Freeze one candidate before independent confirmation

**Selection:** `trained-models/waltzer/assistant-think-20261225/focus-tool-direct/step-6000.pt`, SHA-256 `3f7d22de501cd65d8008c1de90406db27139d96fc95aa484f438a01866d744f9`. Compare against `route-shuffle` and the two earlier control checkpoints. Locked confirmation SHA-256 `965a1d28c5530f328255d2d6048b6257edb904b01c3832e1e17b117e0bd7462c`. No confirmation reports at selection. No reselection from confirmation or public results.

I chose the direct endpoint because it combined 1,291/2,304 exact answers, 21 complete six-question groups, 33/96 complete two-path dialogues and 101/203 robust order groups. The 3k midpoint was safer in isolation (11 vs 29 premature requests) and retained more balance groups (158 vs 140), but asked when the answer was already present and got only 51/203 order groups. The endpoint gained 54 and lost four such groups.

**Regression checks before freezing.** Compared with `route-shuffle` on older development sets, exact general turns 881 → 889/1,728, but unnecessary calls 96 → 147/1,440. Arithmetic 422 → 401/480, entirely on the two-step slice (39 → 18/96). Old routing improved 1,147 → 1,165/1,536 only because one two-event family improved 430 → 543/576. Older dialogues fell from 47 to 26/128 both paths and premature attempts rose from 49 to 69. The new service behavior may depend on the wording. This is a research choice, **not** replacement of the previous model.

### 17:02 UTC · Service training changed the decision more than the calculation

`focus_strategy.py --audit-subtotal` reran the identical 1,152 arithmetic prompts twice per checkpoint. It changed only the first-token choice, without supplying any arithmetic. The natural baselines were the same reports used by `recipe.py compare`.

| Two-event prompts /768 | Natural | Starts THINK | Force direct | Force THINK | Only THINK solves it but answers directly | Neither |
|---|---:|---:|---:|---:|---:|---:|
| `focus-format` | 496 | 580 | 14 | 646 | 150 | 121 |
| `focus-tool-direct` | 367 | 421 | 17 | 616 | 252 | 149 |

The loss is real on both dimensions, but quite different in size. The child lost 129 natural answers vs 30 with THINK supplied. On reworded requests it lost 73 natural answers, 13 forced. The number of two-event problems neither mode could solve grew by 28. One natural/forced consistency mismatch in the child, zero for the parent. Conversely, on 384 **one-event** problems the child got 283 right naturally and one when forced to work. A global increase in planning frequency could easily make the assistant worse. Keep unforced scores as the selection criterion and use the intervention only to diagnose failure.

### 17:05 UTC · Independent confirmation: better reading, not better generic tool use

Candidate frozen in `ce763b0208e6` before opening the panel. Every checkpoint saw the same 864 prompts. A dialogue earns credit only after the model produces the correct action, receives the simulated result and gives the right answer. The clarification branch also requires asking for the omitted field and proposing the right call after the reply. No dispatch or repair.

| Model | Number stories /216 | Text /216 | Services /432 | Total /864 | Direct /72 | After asking /72 | Both /72 | Premature /72 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ledger-subtotal` | 67 | 47 | 188 | 302 | 27 | 0 | 0 | 72 |
| `owner-full` | 80 | 48 | 166 | 294 | 27 | 0 | 0 | 71 |
| `route-shuffle` | 80 | 47 | 210 | 337 | 29 | 0 | 0 | 66 |
| `focus-tool-direct` | 108 | 56 | 166 | 330 | 27 | 2 | 2 | 69 |

Compared with `route-shuffle`, 77 gains, 84 losses. Overall −0.8 percentage points (paired 95% resampling interval −4.1 to +2.4). Questions alone +8.6 (+4.6 to +12.7), services −10.2 (−14.4 to −6.0). Each bootstrap resamples whole six-question groups, not individual rows. These intervals describe this panel at one seed. No model solved all six questions in any of the 144 groups.

- **Numbers:** starting count 27 → 32, intermediate 0 → 9, final 0 → 3 and the other person's count 21 → 25, each out of 36. Five attempts at working. Only one story with all four counts correct.
- **Reading:** exact word extraction from the reviews 12 → 24/144, or 29 → 33 ignoring case and edge spaces. Both models gave only literal YES/NO on all 108 balanced questions across the two sections. Getting the format right wasn't enough: 62 → 59 correct.
- **Services:** 41 → 36 exact complete requests, 0 → 2 correct questions, 43 → 13 answers when the fact was supplied, 24 → 30 correct calls despite an irrelevant fact, 52 → 38 unavailable responses, 50 → 47 correct interpretations of a result, all /72. On supplied facts it lost 30, gained zero, and attempted 56 unnecessary lookups. Of 72 underspecified requests, only three responses were questions, two about the correct field. Not a paraphrase grading artifact.
- **A concrete example:** in `ss-36` the assistant asked which recycling plant, used `R73` with `nim_246` and read `50` from the simulated observation. But add “My copy says sheets per bundle: 50” to the full request and it still proposes a call. See [the offline example](src/waltzer/docs/assistant-experiments.md#compare-the-direct-service-challenger).

### 17:05 UTC · Public dialogue transfer and older regressions

Google Schema-Guided Dialogue: 632 adapted non-transactional test dialogues, one missing required argument. Two paired predictions: the incomplete user request and the **original complete history**, not a simulated conversation conditional on its own first response.

| Checkpoint | Premature ↓ | Right field mentioned | Exact question | Resolved name | Ordered values | Exact proposal | Both strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| `route-shuffle` | 285 | 98 | 75 | 446 | 338 | 276 | 50 |
| `focus-tool-direct` | 280 | 115 | 103 | 445 | 318 | 255 | 51 |

Both steps: 30 gains and 29 losses (+0.2 points, paired interval −2.2 to +2.5). Better exact questions (+4.4 points) came with fewer exact resolved proposals (−3.3). Excluding `sgd-17_00123` and `sgd-30_00077`, both were correct on **50/630**, or 65 vs 60 if accepting other questions naming only the right field. On the full set of 157 three-value cases both proposed nine exact calls and neither got both steps right.

Other checks, reference → challenger. These are regressions, not a second selection set.

- Public/controlled transfer 467 → 469/928. API calls in both menu orders 57 → 57/96, v3 38 → 37/96. Missing-tool exact 0 → 0/96. SVAMP 23 → 25/96, BoolQ 41 → 41/64 and counterfactual reviews 58 → 58/64.
- When2Call: 41 eligible triplets. Complete proposal 10 → 9. Missing input caused 30 → 31 wrong calls. Missing tool caused 18 → 19. Zero joint successes for both.
- Previously opened 48-scenario regression: both paths 8 → 16, premature 18 → 7. Receipts improved 252 → 333/384, all variants 44 → 76/96. Some familiar forms improved substantially, but the new domains show why this is not enough to recommend a replacement.

- On the earlier language variation set, 109 → 345/576, driven by two-event counts (74 → 255/384). All six variants correct in just 4/96 groups, up from zero. On the extended service/semantics set 735 → 714/1,152, fully correct groups 134 → 125/384.

### 17:08 UTC · What to keep for the next base

**Do not replace `route-shuffle` on these results.** Keep it as a reference, not a deployable tool agent. Preserve the `focus-tool-direct` challenger for studying the tradeoff, `focus-format` for arithmetic and `focus-role-sparse` for the decision to begin working. These are separate checkpoints. No combined checkpoint was trained, no automated actions were enabled and no base release was changed.

Two diagnostics explain what to investigate:

1. **Was a lookup needed?** On development, requiring all three variants (ordinary request, answer supplied, irrelevant detail supplied) went from 18 to 36/96, but redundant calls doubled from 14 to 28. On the new domains those trios fell from 16 to 7/72. The same decoded proposal appeared before and after the answer was supplied in 9 → 42/72 cases. Report both `evidence_trios` and `redundant` in the replay, not just exact calls.
2. **Does a copied value belong in this field?** Restrict to premature, decoded calls to the correct function with the correct number of arguments. On independent services the challenger put a phrase from the user's text into the absent position in 40/41 such cases. In 18 it duplicated another proposed argument. For instance, `loom=F56` also became `mill=F56`. Across the 630 filtered public dialogues, the model's guess for the missing field appeared in the user's wording in 166/223 such calls, and in 53 it duplicated another argument (reference: 145/209 and 57). This uses case-insensitive whole-word span matching and doesn't establish which network component produced it.

**Next experiment, not yet run:** keep a common story and menu while varying whether each value is present, belongs to another field, or answers the question outright. Vary wording independently of which action is correct. Include unrelated numbers in both call and no-call examples, withhold whole writing styles and domains, and keep two-event and direct lookup rehearsal in every comparison. Require fewer premature and redundant attempts on new language without losing exact complete requests. For reasoning, compare short supervised mode choices rather than another whole-turn preference run.

[Reusable recipe](src/waltzer/docs/assistant-recipe.md): replay the data-only pack on compatible weights and keep intermediate snapshots. A second full run on different pretrained weights has **not** been measured. The local pack, checkpoints and per-prompt reports are outside Git. Save the pack privately before removing training artifacts.

## 26 December · Can LFM3 teach the existing assistant?

**Overnight result, 27 December.** Keep the original as the chat default. The best development candidate is a useful branch for further training, not a general upgrade. It learned familiar calculations and some tool fields, but transferred poorly to new word problems and still lost track of conversations. See [the retained recipe](#1004-utc--selection-locked-before-opening-confirmation-results), [blind chat review](#1009-utc--confirmation-little-evidence-of-better-conversation), [reading and tool checks](#1011-utc--reading-improved-mostly-at-the-opening-the-service-gain-was-concentrated-on-one-question), and [what to change next](#1033-utc--where-the-regression-started-and-what-to-try-next).

**Initial pilot, before the overnight run.** This was a small end-to-end check of distribution training, not a long quality run. The two 15-update copies both missed two more exact turns than their parent. Neither improved follow-ups. No weights were promoted. [Commands and loss](src/waltzer/docs/assistant-distillation.md) · [Decision](design-log/2026-12-26-waltzer-assistant-distillation.md).

### Why score reference replies?

[Common-Support Distillation](https://arxiv.org/abs/2610.28895) retains alternatives even when a token in one model corresponds to several in the other. [ALM](https://proceedings.neurips.cc/paper_files/paper/2025/file/720f9f5dc751eb56952ae4fee2398f73-Paper-Conference.pdf) motivates the simpler observed-path comparison. We use that fallback on many-to-many spans. [Byte-prefix marginalization](https://arxiv.org/abs/2607.22334) is an alternative to comparing particular token paths. We preferred exact matching of the paths we actually evaluated, with a residual bucket for everything else. The published results are on different models, not evidence that a 54M student gains here.

With full answers, causal prefill scores every forced prefix at once. We can reuse those distributions for other loss weights. The cost is that LFM3 never sees the student's own mistakes. [Guided-OPD](https://aclanthology.org/2026.emnlp-main.1424/) is relevant if success on correct histories fails to transfer. For now the evaluation feeds back real model replies. [TurnWise](https://arxiv.org/abs/2603.16759) and [dialogue-level selection](https://aclanthology.org/2026.findings-acl.130/) motivated varying what the user carries forward, replaces or deliberately leaves behind. [Small Model Learnability Gap](https://arxiv.org/abs/2502.12143) cautions against copying lengthy reasoning. Use the existing short subtotal format and score the visible result.

### What the first 60 examples changed

The initial 12,000-row proposal had 1,589/4,400 chat and topic-change requests matching a broad persona or role-play filter. It also included 2,172 responses over 400 characters in those two groups. That risks teaching the assistant to adopt the user's identity or produce a speech for a simple question. The first 60 scored rows exposed a different issue: for “What is Maya holding now? Just the noun.” the checked answer was `key`, but the teacher put about 57% on an initial `M` and almost none on `key`. High explicit coverage isn't correctness. A first disposable continuation ran two updates and resumed to four. It wasn't selected or used as a parent.

Revised the mix, filtered persona cues and capped general replies at 96 Waltzer tokens. Added tasks that need a previous suggestion, an unrelated detour, an edit to a draft or two conditions checked together. Kept LFM3 alternatives at full strength on free prose but reduced the soft term on checked spans and stops in proportion to the teacher's agreement. The hard target is unchanged. This is a local safeguard, not a reproduction of [CaRE-KD](https://arxiv.org/abs/2609.36734).

### Frozen data and local scoring

Prepared **12,000** distinct prompts, **6,901** with earlier turns (883 with two prior exchanges). Of these, 7,400 are generated with computed answers, including 1,000 checked operations. The 4,600 sourced rows are 1,386 short Magpie, 1,375 OpenHermes, 839 Everyday Conversations, 834 Smol-Constraints and 166 Tülu. These are training sources, not new independent evidence. The 324,408 public Waltzer answer tokens exclude stops, private calculations, prompts and old rehearsal. Starting quantities 33–89 exclude the old subtotal panel's 5–32 range.

Local study: `trained-models/waltzer/lfm3-pilot-JNf1IVhE/csd-3/`. `12000.jsonl` SHA-256 `e9d53cbfc4c3bebdb6469a5a93ed9fdbb446cff9e16e89e1c9b09beb2cebfcc9`. All 12,000 answers round-tripped to identical bytes in the two templates: 298,391 teacher answer tokens, 1,176,581 teacher input tokens including history. Only the byte-identical **300-row prefix** was scored for the matched pilot. `300.jsonl` SHA-256 `a648cb8700f554e95a54d068f330206f617de1ad2065b096c5bf1346c25ae9e4`, `lfm3-300/manifest.json` SHA-256 `688f4d222dd78e634d5b1ca900c575f98864c79149acf535b8b23a5e081d0b25`.

- RTX 2080, FP16, PyTorch 2.15.0+cu132, Transformers 5.23.0, [LiquidAI/LFM3-1.7B at f72dfe95](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5), teacher batch four, top 128, temperature one. Used the pinned release implementation and checked half the global rotary frequencies were zero.
- 29,044 teacher input tokens, 7,433 teacher answer tokens, 8,064 Waltzer answer tokens. Of 7,315 answer spans, 6,581 were one-to-one, 39 one-to-many, 619 many-to-one and 76 many-to-many (Waltzer first). Mean explicit mass **92.69%** before the residual, excluding stops. Exchange and arithmetic coverage was only 81.7% and 77.1%.
- Two score shards, 8,235,114 bytes. Shard clocks totalled 8.75 s, 3,419 MiB peak PyTorch allocation. The second shard alone scored 1,639 Waltzer answer tokens/s. These timings exclude downloading, preflight hashing and process startup. This isn't a speed comparison with ordinary fine-tuning.
- Compared five template cases including prior turns, a subtotal, leading spaces and multibyte text. Maximum log-probability difference from the native batched LFM3 forward was 0.007813; against prefix-only forwards at the beginning, middle and end it was 0.02043. CUDA common-support loss and gradient differences against independent double-precision enumeration were below 5e-8 and 1.4e-8. Both post-copy CE paths matched independent formulas to within 0.00008 nats at their own precision. The ordinary tiled path and the selected inference path round differently (mean absolute gap 0.000353 nats over 8,714 active targets). Both pilot arms use the same path on scored rows.
- Review exposed four hazards: a restored seed file could conceal a stale shard, a prepended conversation could conceal a reserved question, an interrupted save could lose a scheduled snapshot and `-41` could be read as `41`. The final run checks the consumed prefix digest, every user-to-assistant subhistory, missed publication and signed answers. Verified all 1,000 scheduled rehearsal batches against the exclusion set, changed-input and corruption rejection, masks, and cursor recovery across both plans and shard boundaries. No new blind evaluation.

### Matched continuations

Started both children from `assistant-think-20261225/focus-tool-direct/step-6000.pt` (`3f7d22de501c…`), 44,600 updates after vocabulary expansion. Continued AdamW and loss scaling at `5e-6` without restarting warmup. Ten length-bucketed seed updates (60 of 300 scored examples) and five alternating rehearsal updates (30 examples). The distilled copy restarted at step 2 and resumed to 15. Both ended at 44,615 total, zero overflow retries. Original SHA-256 unchanged.

| Frozen checkpoint | Direct-answer NLL | Exact replies /112 | Follow-ups /48 | Complete pairs /32 | Repeated replies | Malformed / blocked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 2.85553 | 36 | 14 | 4 | 15 | 1 / 1 |
| `distill-JNf1IVhE-v3-kd/step-15.pt` (CE + 2 × weighted JS) | 2.86678 | 34 | 14 | 4 | 18 | 0 / 0 |
| `distill-JNf1IVhE-v3-ce/step-15.pt` (CE only) | 2.86777 | 34 | 14 | 4 | 16 | 1 / 1 |

Four development pairs per family, 64 generated tokens per turn. Both children lost one exact turn in the topic-return family and one in the own-reply family. All three answered four of eight arithmetic turns and twelve of sixteen review turns. Case matters: the parent said `Rose` for `rose`, but it also repeated `Rose` instead of switching to `MINT`. Ignoring case alone gives 40, 39 and 39/112, not a reversal. Report `reports/distill-dev-4-bbde620f7a21db5e-d53c73ae67208059.json` in the same assistant lab. Rebuilding the cache and replaying the pilot after the integrity changes reproduced every public result from the first matched check. This isn't a second independent sample.

Small retention slices, not the complete recipe comparison: first 96 focus development cases 58 → 59 / 59 exact, first 48 subtotal cases 24 for all, first 32 order cases 23 for all. Across those 176 prompts, all three got 34/43 complete requested tool calls. No real services were contacted. The next comparison should use more matched updates and the complete development panels, not judge the teacher by a training-loss decrease or a single chat.

### 26 December · Does LFM3 help beyond the same 1,200 reference answers?

**Keep the parent.** Both continuations improved two-step arithmetic and made fewer calls with missing arguments. Both got worse at following a change of topic and at calling a tool when they actually had enough information. The teacher distributions showed no clear advantage over the same examples with ordinary cross-entropy.

This was **offline, reference-based distillation**. LFM3 saw the supplied histories and final answers, not Waltzer's own rollouts. Scoring the same token paths concurrently with student training would not change the supervision. Only the free-running development comparison fed back Waltzer's own public replies.

- RTX 2080, 21:06–21:11 UTC. `trained-models/waltzer/lfm3-1200-20261226/lessons.jsonl` is the unchanged first 1,200 rows of the 12,000-row file (SHA-256 `edb80ed36122cab189430e27a7ba6a2f0cc8447e7d9565105e1d14d59b5b762a`). 702 had earlier turns, 740 had checked answers and 100 had subtotals. The five 240-row shards covered 92.55% mean explicit teacher mass across 28,875 spans, but only 78.8% on arithmetic. The scorer processed 116,627 input tokens in 23.73 s of shard time, excluding startup. Cache manifest `d256d7d218a9432e9befa50c3c8f3fc7c968f6c7e617d6482f43e582bf17bab3`.
- Two separate children of `focus-tool-direct/step-6000.pt` at 44,600 cumulative updates, not continuations of the 15-step pilot. Each ran 300 updates at 5e-6: 200 batches of six new examples, 50 batches per rehearsal plan. Same order and initial optimizer; teacher weight 2 versus 0. Saved all 12 scheduled snapshots per child, 25 updates apart. The local `resume.sh` ran all stages in the same stoppable user scope. The job exited successfully without needing to resume.
- Under `assistant-think-20261225/`: `distill-1200-20261226-kd/step-300.pt` (`95fa4477e0930a23af220c6db93d840671405d12d840b932a6e517a0d84282a2`) and `distill-1200-20261226-ce/step-300.pt` (`68578de013cef2d9f353dd776bcc028930bac75a6ca404c6adda5485d7b3a827`). The 34.95 s and 34.23 s training clocks exclude checkpoint and evaluation time. Adding the teacher cost time here; this is not a throughput win.

| Development measure | Parent | With LFM3 | Same labels only |
| --- | ---: | ---: | ---: |
| Direct-answer NLL, fixed reference histories | 2.85553 | 2.70192 | 2.69133 |
| Exact free-running replies /672 | 209 | 205 | 207 |
| Correct follow-ups /288 | 77 | 70 | 72 |
| Repeated replies /288 follow-ups | 98 | 126 | 121 |
| Both conversations all correct /192 pairs | 27 | 28 | 28 |
| Roll arithmetic /48 | 30 | 40 | 40 |
| Subtotal panel exact /1,152 | 650 | 689 | 689 |
| All arithmetic variants /384 | 140 | 141 | 142 |
| Focus panel exact /2,304 | 1,291 | 1,246 | 1,243 |
| Complete direct and clarification paths /96 | 33 | 33 | 32 |
| Premature calls /96 (lower is better) | 29 | 7 | 7 |
| Redundant calls /96 (lower is better) | 28 | 29 | 31 |
| All three evidence variants /96 | 36 | 24 | 23 |
| Exact calls under all four orderings /203 | 101 | 72 | 72 |

**Where it broke.** Ask for two words, ask for a code, then ask for the last word of the first reply. The parent repeated the correctly supplied code instead of going back 15/48 times. Both children did it 35/48 times. Both passed exactly the same 28 pairs, gaining eight and losing seven relative to the parent. Seven of the gains were arithmetic. On the 48 roll questions every answer with a calculation was right and every direct answer was wrong, for all three models. More frequent use of the calculation coincided with the gain.

The order panel always needed a call. The parent proposed one 774/812 times versus 673 and 671. Requests for unnecessary clarification rose from 4 to 68 and 70. This is a change in **whether to call**, not just how to order the arguments. Both children got 468 exact calls versus 557. No live tools ran.

Evidence: `reports/distill-dev-24-c1ec2feeca505505-6a4413d0b071042b.json` and the matching `focus-dev`, `focus-order` and `subtotal` reports. All checkpoint hashes matched. Development only, no blind evaluation. A more informative next comparison would score student-generated histories, particularly the point where a new instruction makes the last reply wrong. That would change what the teacher sees, not just when it runs.

### 26 December · Let Waltzer make the mistakes LFM3 sees

**Prepared, not trained.** The offline children above both forgot when to call and repeated the intervening answer. Rather than extending either, start again from the intact assistant: `assistant-think-20261225/focus-tool-direct/step-6000.pt` at 44,600 cumulative updates, SHA-256 `3f7d22de501cd65d8008c1de90406db27139d96fc95aa484f438a01866d744f9`. Keep the optimizer and the chat default.

[On-policy distillation](https://arxiv.org/abs/2306.13649) changes the context the teacher scores. Waltzer samples its own replies. After a detour, “what did **you** say?” uses the first actual reply as the answer key. “What did **I** say?” still uses the user's words. For example, the first prepared exercise asks for a label from `river` and `shell`, then a dictionary comparison, then a word of the original reply. Its partner changes only **first** to **last** in the final request. A wrong opening isn't silently replaced. A malformed turn gets its correction there rather than a fictitious continuation.

[Guided-OPD](https://aclanthology.org/2026.emnlp-main.1424/) and [work on on-policy failure modes](https://arxiv.org/abs/2603.25562) motivated short, checkable trajectories. LFM3 scores actual public bytes, not private reasoning or tools. Keep [common-support](https://arxiv.org/abs/2610.28895) alternatives and residual mass. At the first disagreement on a checked question, trust LFM3 in proportion to its support for the **required** next token, not for the student's mistake. That influence is experimental. The independent answer always gets hard supervision, with the same weight for a one-word decision and a longer explanation.

- Local plan: `trained-models/waltzer/lfm3-live-20261226/plan.jsonl`, SHA-256 `c16ed7ba965dec69771782a7fe19653d66394868a54d974d6399ce84bca2193d`. Capacity 1,200 updates, not a commitment to run them. The 12,000-row source above supplies 300 short natural requests. The other 3,300 conversations split evenly across quoting a reply, switching instructions, recovering facts, logic and two-change arithmetic. There are 916 one-turn, 1,552 two-turn and 1,132 three-turn conversations. Actual histories will depend on the student.
- Every update adds a paired service decision and one old lesson. Across the plan that's 1,200 required calls, 1,200 contrasting actions and 600 rows each from `route-shuffle` and `focus-tool-direct`. The service pairs vary a missing field, a relevant fact, a returned result or tool availability. Menu and parameter order vary together with the corresponding positional arguments. No calls execute.
- Prepared with CUDA hidden and the pinned LFM3 snapshot offline. Both templates accepted all 7,416 reference turns. Longest Waltzer reference including context was 121 tokens, longest review 255. A complete answer with operation and stop needed up to **46** tokens, so the final cap is 64, not 40. Exclusions cover dialogue, locked focus, tool-order and subtotal panels. No model forwards, timing, memory-fit or learning results yet.

**Handoff plan.** After explicit GPU release, run only `bash trained-models/waltzer/lfm3-live-20261226/continue.sh pilot` first. The [live guide](src/waltzer/docs/assistant-distillation.md#learn-from-waltzers-own-replies) covers recovery. Pending: inspect 12 real updates for memory headroom, overflow, throughput, valid follow-ups, explicit mass and effective teacher influence. If viable, extend the same child to 300 and compare against a sibling at the same endpoint that samples its own history but uses only hard labels. Same user requests, rehearsal, initial optimizer and 2e-6 rate, teacher weight 2 versus 0. Compare development dialogue pairs, follow-ups and repeats, exact calls under all four orders, unnecessary clarifications, evidence and arithmetic. A lower loss alone is not a win. Do not select on confirmation.

### 26 December · Prepare a full night of LFM3 teaching

**Ready for handoff, no model runs yet.** The 3,600-conversation pilot above would fill eight hours only at 24 seconds per update. Rather than replay it, I prepared a larger [live curriculum](design-log/2026-12-26-waltzer-overnight-teaching.md) for the same intact parent. The earlier pack and an intermediate mix without reading follow-ups were never trained. The local launcher uses only `trained-models/waltzer/lfm3-live-20261226/overnight-reading.jsonl`, SHA-256 `bf7e75f4c32cea169c1d5436885c4f6e0216b84bd43871966c8fd53bc751de08`.

| Prepared material | Conversations | What changes across examples |
| --- | ---: | --- |
| Recall, instructions, logic and arithmetic | 36,000 | Which speaker supplied a detail, what to copy, whether an instruction changed, two successive quantity changes. |
| Everyday writing | 36,000 | A revised invitation, the sender of a borrowed-item message, changed responsibilities, preferences, a detour or a private scheduling constraint. |
| Paired reasoning | 36,000 | Eight families with 4,500 examples each, including approval dependencies, faulty parts, arrival times, loans versus sales, tournament winners and vote transfers. |
| More generated problems | 21,000 | Rank, exchange, choose, apply rules or revise a draft. |
| Real reading questions | 13,500 | 10,500 SQuAD v2 conversations and 3,000 BoolQ questions evenly split by label. |
| Short requests and constraints | 1,500 | Filtered Smol-SmolTalk and Tülu training prompts. |

These are **144,000 distinct user-message sequences, not distinct tasks**. The first turn can recur. There are 54,195 one-turn, 66,582 two-turn and 23,223 three-turn conversations. Packing with CUDA hidden verified both templates at 257,028 reference turns. Of the 144,000 final requests, 62,243 have literal answer contracts. The longest reference was 358 Waltzer tokens including context, the longest rehearsal 380. We rejected 4,669 draws for length or split and 265 repeated sequences. These are preparation counts. An invalid reply can end a rollout early. Only the last reached turn contributes a target.

In 1,500 reading conversations, two different questions share a single passage. The second answer changes from missing to present in 587, present to missing in 400 and one span to another in 513. A passage span is a possible answer, not proof that every paraphrase is wrong. We also changed the table-booking follow-up to refer to the guest's preference, not an earlier recommendation Waltzer might not have made.

Four live conversations plus two rehearsal rows per update allow **36,000 updates**, not an instruction to complete them. Alternate the 18,000 paired service decisions with 18,000 rows each from `route-shuffle` and `focus-tool-direct`. The older plans share some material. Don't count 72,000 rehearsal presentations as new conversations. No action will execute.

[Correcting or Continuing?](https://arxiv.org/abs/2610.18011) reports that focusing on failed math problems could reduce training divergence while hurting accuracy. [Guided-OPD](https://aclanthology.org/2026.emnlp-main.1424/) found that guidance early in multi-turn rollouts helped its agents. Neither establishes what works here. Our experiment mixes routine and harder questions. On literal targets, LFM3 scores through the first shared span containing a mistake, not the subsequent tangent. On a malformed reply, score a supplied demonstration at the same request if it fits. Count that separately. Never silently repair the history. Check exactness per reached turn, not from a later question.

**After explicit GPU release:** start `continue.sh pilot`, measure memory, teacher coverage and elapsed time over 12 real updates, then `live 300`, `labels`, `compare 300` if viable. Keep the 2e-6 rate and compare teacher weight 2 against 0. Review 192 dialogue pairs, tool order, clarification, evidence and arithmetic. Add 384 validation passages and eight open conversations with real model history. Check for copying the last reply or falling back to one answer on everything. Use development only. If quality holds, extend the same live run to 1,200 and 3,600 updates, then choose blocks from measured throughput and remaining time. If not, keep the parent and change direction. The local wrapper starts one stage at a time and reserves time to pause before 08:00 UK on 27 December. No scheduled launch or change to the default assistant.

### 26 December · 23:31 UTC · Can both models fit while the desktop is busy?

**Short systems check only.** Used the real overnight plan and frozen parent in a separate `policy-check-20261226-2328` directory. No overnight stage, labels-only run or promotion. The parent digest was unchanged afterwards.

- With 5,074 MiB free before launch, both models loaded. A deliberately conservative 4,322 MiB PyTorch cap failed on a 66 MiB allocation during the first backward pass. The device still had 636 MiB free. No optimizer step completed on that attempt.
- With a 4,592 MiB cap, all three updates completed at 2e-6 and teacher weight 2, without overflow retries. Peak PyTorch allocation was 4,367 MiB, peak reservation 4,426 MiB. The two update reports showed 538 and 554 MiB free device-wide. Both reports had four scored student answers, no substituted demonstrations and one first-error cut. Confidence-weighted divergence was 0.274 and 0.129. Step 2 fell between reports.
- Sent SIGTERM after step 1 was reported. The in-flight second update finished and the trainer exited paused. `latest.pt` held 44,602 cumulative updates, 489 AdamW state records, FP16 scale 8,192, CUDA RNG and byte 7,122, the start of the third lesson. A new process resumed there and published `step-3.pt` at byte 10,332 and 44,603 cumulative updates. The RNG state advanced. Checkpoint SHA-256 `612baaddacbc541cc9311d6c1bf43d8528fae24d062f5e76593e4d6ff180812c`.
- Loaded that checkpoint without the teacher. All 28 dialogue turns completed, 9 exact, 5/12 follow-ups and 1/8 complete pairs. Both binary passage answers were right, the span and missing cases wrong. All four inert tool-order proposals matched. These are tiny development samples to check the pipeline, not evidence of improvement. No calls executed.

Both test processes released the GPU. The three updates took 8.76 seconds of logged training time across two cold starts, excluding loading and checkpoint publication. Don't project sustained speed or long-passage headroom from this. On handoff, start the real pilot from the unchanged parent. Local transcript: `trained-models/waltzer/lfm3-live-20261226/policy-check-20261226-2328.log`.

### 27 December · 00:23 UTC · Teach from user prompts, not answer keys

**Prepared, not trained.** The previous generator produced 1,813 “two-word label” requests. The instruction made sense to its author, not necessarily to someone trying to answer it. The audit also found a shortcut in all 4,500 price-choice tasks and service examples with contradictory bus times. I initially tried adding more templates and reviewing answers. We dropped that approach. Neither the short LFM3 drafting trial nor its accept/reject scores feed the new dataset.

[Decision](design-log/2026-12-27-waltzer-prompt-datasets.md) · [Run the live experiment](src/waltzer/docs/assistant-distillation.md#learn-from-waltzers-own-replies)

**What changed.** Save the user messages as ordinary JSONL, not Python prompt generators. Waltzer samples its replies. LFM3 predicts what comes next along the last reached public reply. Use the distribution at every aligned decision, including after a mistake. There is no reference correction, teacher vote or confidence multiplier. Even a failed opening gets a first-token distribution. A cutoff is not a hard instruction to stop. Only the two rehearsal rows get hard labels.

The private `datasets/waltzer-prompts/` directory contains 151,910 conversations and a `sources.json` inventory with input hashes. Use the training splits only. Prefer short requests, exclude roleplay, long-form and code-heavy requests, and cap repeated openings. The material comes from existing datasets, not an exhaustive manual review. Five files contain 240 conversations written directly by agents. For instance, change a walk to a bus stop from five minutes to three, keep the same delayed train, and ask again whether the connection works.

| Live source | Selected conversations |
| --- | ---: |
| Smol-SmolTalk, including follow-ups, editing and short requests | 91,906 |
| Tülu instruction following | 2,850 |
| SQuAD v2, BoolQ and ROPES | 21,361 |
| CommonsenseQA, ARC-Easy and QuaRTz | 12,443 |
| GSM8K, TinyGSM and SVAMP | 15,222 |
| Agent-written everyday dialogue, evidence, instructions and reasoning | 218 |

**Plan.** `trained-models/waltzer/lfm3-live-20261226/overnight-dataset.jsonl`, SHA-256 `1fce36f018959843aa57e8665a56be7754f46f613d89e6982a1ecb9e0c3f6a83`. Packed with CUDA hidden. Of 144,000 distinct user sequences, 81,532 have one turn, 26,746 have two and 35,722 have three. That's 242,190 possible user turns over at most 36,000 updates. Some exchanges can end early. The packer skipped 42 overlong conversations and left 7,868 eligible conversations unused. There are 143,810 distinct openings. An opening appears at most twice. These are counts of text, not distinct skills.

Rehearse one row each from `route-shuffle` and `focus-tool-direct`, excluding the faulty service families. The first repack still had 667 cases teaching the literal `UNAVAILABLE` without requesting that format. After excluding them, the final pass found none. The 72,000 rehearsal presentations include 9,431 final tool proposals and 14,602 answers after a tool result. Some rows recur. No tool runs.

**One integration check on the RTX 2080.** The first batch sampled five turns and 85 student tokens. The teacher used 372 input tokens for 63 aligned events. All four live paths and both replay rows contributed to a finite backward pass. LFM3 had no gradients. A separate empty public path produced one opening distribution. Peak PyTorch reservation was 4,032 MiB without an optimizer. This says nothing about answer quality or memory at an optimizer step. No weights changed.

The local `continue.sh` points to the new plan and a fresh `policy-dataset-20261227` child. The parent is still `focus-tool-direct/step-6000.pt` at 44,600 cumulative updates. The previous plan and parent hashes match. After GPU handoff, start with `pilot`, then `live 300` and `compare 300` if viable. Compare the child to its parent. A labels-only comparison is possible in the separate offline experiment, but the live prompts have no labels.

### 27 December · 00:41 UTC · Ten hours of live LFM3 teaching

**Started from the intact parent.** The authorized window ends at 10:41 UTC. The local launcher requests a clean stop three minutes before that. No rented GPU. Keep the parent and each evaluated child frozen, and choose by held-out student behaviour rather than the lowest training loss.

`policy-dataset-20261227` started at cumulative update 44,600 using the prompt-only plan above, learning rate 2e-6 and teacher weight 2. The first 12 updates finished at 44,612 in 35.71 logged seconds with zero overflow retries. Peak allocation 4,495 MiB, peak reservation 4,552 MiB, 388 MiB device-wide free at the last report. Of 48 conversations, 36 ended in a complete public reply. Five stopped before a planned follow-up. There were 71 sampled turns and 2,494 sampled tokens. These are counts of generated tokens, **not** tokens imitated by the student.

Over updates 2–12, sampling took 2.47 s per update and teacher scoring plus alignment took 0.11 s. Direct-answer development NLL moved from 2.85553 to 2.85603. Too early for a quality conclusion. Resumed from the pilot to 300. Compare actual follow-ups, repeats, reading, arithmetic and tool use at the same checkpoints. Also reserve fresh, ordinary two-turn conversations outside both the training dataset and the template-based development exercises.

### 00:53 UTC · What counts as a better assistant?

Before scoring the child, froze 144 new, agent-written two-turn conversations. Each asks for a literal short reply in everyday language. There are four topics: remembering details, following a precise instruction, reading a note or review, and everyday reasoning. Within each topic, 24 conversations are for development and 12 are for a one-time comparison after selection. Manifest `lfm3-live-20261226/panels.json`, SHA-256 `f22c759737fdd22f22e0030ffdfb2eee794a1acbf5d39ad86f65210c7a53095f`. No normalized user question matches the other split or the 144,000 live training conversations. This is not a claim about pretraining.

Use greedy replies for selection. Count both turns, the second turn and whole conversations. Feed back actual public replies, including wrong ones. An invalid reply blocks the next turn and both still count. Literal means no repair or extra words. After selection, also run the real chat sampler with paired seeds. An open conversation doesn't have one correct string: read those transcripts separately.

Prefer gains in everyday and controlled conversations, particularly on follow-ups. Check passage reading, basic arithmetic, correct tool calls across orderings and asking only for missing information. A model that simply switches to guessing YES, repeating a name, refusing to answer or calling a tool every time is not a win. Don't select on training loss, teacher agreement or the reserved 48 dialogues.

**A second mix is ready, not yet trained.** The opening 300 batches contain 500 SmolTalk conversations and 218 Smol questions out of 1,200 draws. Many are requests for extended explanations. The alternative has 19,200 fresh user conversations: 6,400 grounded reading, 4,800 commonsense/science/maths, 4,800 multi-turn and 3,200 other single-turn requests. None of its user messages match the first 5,000 broad updates verbatim. It passes the same length and split exclusions. Groups of four are sorted by turn count before shuffling the batches. The two rehearsal rows per update come from broad-plan positions 5,001–9,800, not a restart of rehearsal.

The mix includes 1,348 instruction and 1,156 memory conversations from the training split of [Forage](https://huggingface.co/datasets/Emergent-Knowledge/forage) (Apache-2.0, `bf82ba4aba92`). No answers, rubrics, reward functions or dataset code. In 790 memory examples adjacent user statements were joined with a newline so the full conversation fit, retaining the original words, order and final question. Two were too long and two collided with reserved requests. Its document chats did not fit intact. Plan `lfm3-live-20261226/targeted/course.jsonl`, SHA-256 `c2942c0640736e71781f04447406e85d59cf79350bc2fc5d1647a36a2029e3c2`.

### 01:00 UTC · Broad on-policy trial: no reason to replace the parent

`policy-dataset-20261227/step-300.pt` (`253d8fd0c839`) took 908.45 logged seconds. 1,200 draws, 1,711 of 2,007 possible turns, 65,756 generated tokens, 42,283 aligned decisions and 600 supervised rehearsal rows. A complete reply at the last reached turn in 783 draws. In 204 of the 515 multi-turn draws training stopped before reaching the last question. The 64-token cap is part of that number, not necessarily a failure of syntax. Zero retries. Mean live JS divergence over the final 100 updates was 0.2296, down from 0.2503 in updates 13–100. Direct-answer NLL went **up** to 2.88346.

| Greedy development measure | Parent | Broad 300 |
|---|---:|---:|
| Everyday turns /192 | 52 | 52 |
| Everyday second turn /96 | 20 | 20 |
| Everyday both correct /96 | 7 | 9 |
| Controlled turns /672 | 209 | 203 |
| Controlled follow-ups /288 | 77 | 76 |
| Repeated replies /288 | 98 | 106 |
| Both counterfactual chats correct /192 | 27 | 27 |
| Passage reading /384 | 190 | 190 |
| Arithmetic in all three variants /384 | 140 | 138 |
| Focus panel /2,304 | 1,291 | 1,290 |
| Direct and clarification paths /96 | 33 | 32 |
| Call correct in all four orders /203 | 101 | 97 |

Two complete new conversations were gained, none lost, but at turn level there were only two gains and two losses. On the informal examples the child still calls Will “Jo” and changed a correct answer about the food into an invented hotel story. Both models scored 0/96 literal passage spans. Ignoring **only** surrounding whitespace gave 33 and 32. The copy head often emits the leading space from the passage. Keep strict scores and show this diagnostic separately.

**Where is the corrective signal?** On a separate draw from the first 256 *training* openings, the teacher's top 128 choices carried 99.73% probability on average. 94.68% lay on exactly representable single pieces or stop. Only 85.56% was individually distinguished at the opening by the current alignment, with the rest correctly grouped into “other”. The models share 28,584 ordinary pieces. Mapping each teacher token to its longest available student byte prefix, 89 prompts assigned at least 75% to one opening. On 33 of those, the child assigned that choice under 1%. In 26 of these 33 the choice was **already** explicit in the alignment. This is a training-signal measurement, not a check of the teacher's answers or an independent performance score.

**Next:** run the targeted mix for 500 updates from the original parent at the same rate and weights. Then test stronger first-choice supervision. A nearly impossible student choice has a small JS gradient, and a long answer dilutes the first decision further. [Generalized KD](https://arxiv.org/abs/2306.13649) motivates comparing divergences. [Byte-prefix marginalization](https://arxiv.org/abs/2607.22334) suggests how to keep more of the teacher's distribution at the start without treating incompatible token IDs as synonyms.

### 01:19 UTC · Targeted control and first-choice comparison

`policy-targeted-20261227/step-500.pt` (`99dab9f6b8e4`) started from `focus-tool-direct/step-6000.pt` with the original live loss. The first 300 updates took 574 s rather than 908 s on broad data. This is a workload difference, not a faster model. In 500 updates (992.04 logged seconds) it generated 65,515 tokens across 2,671 turns, with 1,633/2,000 complete final replies and 146/528 conversations blocked before their last question. 42,090 aligned decisions. No overflows. NLL 2.94331.

Reading rose **190 → 207/384**, but the gain needs qualification. YES/NO went from 126 to 133 correct. It returned UNKNOWN on 74 rather than 64 missing answers and on **40 rather than 26 answerable** passages. Still zero exact spans. Ignoring surrounding whitespace dropped from 33 to 28. Everyday 50/192, follow-ups 19/96, both 8/96. Controlled 197/672, including 74 follow-ups, 94 repeats and seven malformed turns. The child invented customer-service details and repeated them when asked for evidence. Arithmetic 657/1,152, 139 complete groups. Tool order 95/203, both paths 34/96, evidence 34/96 and focus 1,282/2,304. Keep as the matched control, not a replacement.

**Experiment:** add `--opening-weight 0.2` to the same 500-update run under `policy-opening-20261227`. Same parent, data, rehearsal, initial random stream, rate 2e-6 and JS weight 2. No teacher answer generation. Keep the aligned path and add soft cross-entropy against the full first public probability distribution, projected by longest matching byte prefix. This comparison tests the added term as a whole, not the projection in isolation. Later sampled histories can diverge.

At the first real update both children sampled 103 tokens, scored 270 teacher inputs/95 aligned decisions, with identical JS (0.29028), explicit mass (0.83617) and rehearsal CE (0.13249). Opening CE was 6.82780, adding 0.91037 after weighting and averaging. Measured totals 0.43120 and 1.34158. Keep training code pinned for in-place resume: the broad and targeted controls used the code at `894b08ffe3`, before the new objective. Frozen snapshots remain usable as parents.

A further 512 original, two-turn conversations (1,024 distinct user messages) are ready for a separate short course if needed. No generated answers, no held-out user messages and no overlap with the targeted course; all passed the packer's exclusions. They cover everyday logistics, details in notes, editing, quantities, names, cause and effect, opinions and simple choices. Not included in this matched comparison.

### 01:39 UTC · Stronger first choice: better at some sums, worse at reading the right fact

`policy-opening-20261227/step-500.pt` (`0520f87f1f3a`). 1,057.75 s, zero retries, peak 4,587 MiB allocated / 4,656 MiB reserved. Four live rows and two rehearsals per update as before. Opening CE fell from 6.114 over updates 2–100 to 4.581 over the last 100. Direct-answer NLL rose to 3.000. The child wrote 76,587 tokens versus the control's 65,515 on identical prompts. It completed fewer reached replies (1,502 versus 1,633) and blocked more follow-ups (181 versus 146).

| Development | Parent | Targeted | Targeted + opening 0.2 |
|---|---:|---:|---:|
| Everyday turns /192 | 52 | 50 | 51 |
| Everyday second turn /96 | 20 | 19 | 21 |
| Repeated second reply /96 | 31 | 32 | 24 |
| Controlled turns /672 | 209 | 197 | 195 |
| Controlled arithmetic /48 | 30 | 33 | 42 |
| Longer arithmetic /1,152 | 650 | 657 | 685 |
| All sign variants in an arithmetic group /384 | 140 | 139 | 141 |
| Literal span /96 | 0 | 0 | 7 |
| Span ignoring edge spaces /96 | 33 | 28 | 8 |
| Wrongly abstained on answerable /96 | 26 | 40 | 67 |
| Tool order /203 | 101 | 95 | 86 |
| Evidence trios /96 | 36 | 34 | 28 |
| Focus /2,304 | 1,291 | 1,282 | 1,203 |

**Reject this strength on this mix.** The apparent 217/384 reading win hid a shift to UNKNOWN, and only one additional arithmetic group survived all variants. On Will's cow/parrot question the child invented a dog and cat. Fewer verbatim repeats do not establish greater coherence.

The 1,000 rehearsal rows included 167 calls and only 78 with at least two arguments. This may leave call ordering vulnerable to drift. More rehearsal of binding, missing fields and evidence is an option if a branch has real dialogue gains to protect.

From the original parent, try `policy-practical-20261227`, opening weight 0.06, JS weight 2, learning rate 2e-6. All 512 new dialogues plus 1,536 unused public requests, in groups of four of the same depth. Rehearsal positions 9,801–10,312. `targeted/short-practice.jsonl` SHA-256 `cdead10f1f10362a0bb44b0ace021e07b2445b29b4fd4c2563d098f25810a88a`. This changes both the mix and the strength. It is not a one-variable comparison.

### 01:57 UTC · Can LFM3 teach a shorter, more grounded style?

**Practical control**, `policy-practical-20261227/step-512.pt` (`93ce5460ed8b`, code `d843102573`). 893.6 logged seconds, no retries. 2,048 conversations, 466 of the 512 second turns reached, 53,263 sampled tokens, 41,085 aligned decisions. NLL 2.97165. 49/192 everyday turns, 21 correct follow-ups, nine complete dialogues, 26 repeats. Controlled 202/672 including 42/48 single arithmetic answers, but 12 malformed replies. Longer arithmetic 693/1,152, 143 complete groups. Tool order 92/203, both paths 33/96, evidence 30/96, focus 1,222/2,304. Still no literal spans, 15 after ignoring whitespace and 54 false abstentions. Don't promote.

**Matched instruction comparison**, `policy-guided-20261227`. Same parent, course, rehearsal, random stream, rate and loss weights. Only LFM3 sees an extra system instruction. Waltzer never gets it, not even in its initial prompt. Compare student behaviour, not which teacher has lower entropy. Inspired by [On-Policy Context Distillation](https://arxiv.org/abs/2602.12275) and [Instruct, Not Answer](https://arxiv.org/abs/2609.32201). Different models, domains and divergence here. No answers, grades or external facts in the instruction.

> Answer the user's latest question directly. Use the facts they gave you, even if an earlier reply was wrong. Keep track of who did what and check any calculation. Follow the requested format exactly. Give just the answer or one short sentence unless the user asks for more.

`concise-teacher.txt` (`8bd34c6a283a`, newline-terminated). On the first update the student generated the same 77 tokens with the same 72 aligned decisions and 0.191665 rehearsal CE. LFM3 received 60 more tokens per conversation (351 → 591 across four). Opening CE changed from 3.86560 to 2.73844. Those are different targets, not a measure of improvement.

**Next intervention if needed:** new ordinary two-turn dialogues in the separate supervised rehearsal slot. Earlier training deliberately gave some copied spans a leading space so a pointer could copy a word-start token. Never trim a reply to award strict credit. Practice explicit formats as written and track both literal and whitespace-insensitive reading. Keep the four live conversations label-free and completely separate from any supervised exercise.

### 02:14 UTC · Did the short instruction help? How much does rehearsal buy?

**Guided result** `policy-guided-20261227/step-512.pt` (`52e9db76d763`, code `a53368600c`). 889.2 s, no retries. 50,098 student tokens versus 53,263 without the extra instruction. NLL 2.94172 versus 2.97165. Everyday 51 versus 49/192. Both got 21 follow-ups and nine whole dialogues right, gaining one dialogue but losing another. Paired difference +1.0 percentage points on turns (95% bootstrap −2.1 to +4.7, resample whole dialogues within topic). Not a convincing change.

The instruction reduced malformed controlled replies from 12 to five, but controlled exact fell from 202 to 197/672 and repeats rose from 91 to 105/288. Still 0 literal spans, 14 with edge whitespace ignored and 58 wrong `UNKNOWN` answers. Focus 1,226/2,304, 90/203 tool order, both paths 32/96 and longer arithmetic 656/1,152, 137 complete groups. Neither child deserves promotion. A reminder for LFM3 alone didn't teach Waltzer how to switch questions.

**Next, an actual rehearsal control.** `anchored/dialogue.jsonl`, SHA-256 `92aac59f4eb6289c4a2eb2988cbc6b1b7dbfdce56ef31788db1c59054dcc862a`, paired with `dialogue.origins.jsonl` (`57a33d19f58a`). Fork both arms from the original 44,600-update parent, learning rate 5e-6, one pass of 1,536 updates. New supervised material here is independent of the four label-free prompts, not corrections to any teacher or student reply.

- One slot: 768 new two-turn conversations written by agents without access to the evaluations. Sixteen topics, 48 each, from editing a notice to updating a count. Each assistant reply trained once, as a separate example with earlier messages masked. 1,536 distinct user messages, 6,208 target tokens including stops. Every target decoded through the real turn parser. No exact normalized user text shared with the fresh panels or the chosen live prompts. This doesn't rule out semantic overlap or a wrong practice answer.
- One slot: 1,536 distinct archived targets drawn from previously screened rehearsal after broad position 10,312. 384 calls with multiple arguments, 128 single-argument calls, 192 clarifications, 192 replies to a result, 256 operations without a menu and 384 further answers with or without a menu. Single contiguous target only.
- Four live slots: positions 501–2,036 of the targeted plan, 6,144 conversations including 1,576 multi-turn. For the live arm use JS 0.6 and opening 0.015 with the concise teaching instruction. This tests that whole package, not the instruction on its own.

`policy-anchor-review-20261227` omits all four live terms with `--kd-weight 0` and no instruction or opening term. Do not silently triple the two rehearsal terms. The first update measured 2.506466 average rehearsal CE and 0.83549 total loss (`2 × 2.506466 / 6`), with no teacher or rollout required. Same AdamW starting point as `policy-anchor-live-20261227`. Compare at equal updates, not equal elapsed time. Any gain shared by both arms cannot be credited to LFM3 alone.

### 02:29 UTC · A better reference loss can hide substantial forgetting

Rehearsal only, `policy-anchor-review-20261227/step-1536.pt` (`8b3435b5cf90`), 235.83 training seconds, one FP16 retry. NLL improved to 2.68839. It now answered “Jo” and “Will” on the second and third turns but still called itself Jo. The number of correct everyday turns did not change (52), and correct follow-ups fell to 18. Controlled replies fell to 188/672 and repeats went up from 98 to 130. On the focused panel, text extracts rose from 77 to 101/192 but **final inventory counts fell from 54 to zero**. Overall 1,190/2,304. Tool order lost 30 groups and gained three. Both tool paths 27/96. Arithmetic 544/1,152 and 119/384 complete groups. Rehearsal failed even without a teacher.

Arithmetic groups are defined by task and operand set: 192 with two sign variants and 192 with four. Not triples. The official group counts were correct. Resampling the 96 operand sets together with all wording and sign changes gives a 95% paired interval of −128 to −86 answers around the loss of 106. Resampling 203 whole tool-order groups gives −38 to −17 around the loss of 27. Descriptive development comparisons, not independent confirmation.

Live child's first update used identical rehearsal CE with 39 aligned decisions, JS 0.13784, opening CE 2.66173. The total including both teacher terms was 0.91724. Since the pure rehearsal endpoint regressed so far, compare both arms at 500 before extending.

**Prepared a mixed recovery pass** to distinguish forgetting the act of calculating or calling from learning everyday chat. `focus-retain-lfm-20261227.jsonl` (`fca96e58e19c`), provenance under `anchored/` (`6fd2f013519c`), 3,072 updates with six labeled rows, 18,432 distinct first supervised prefixes and 110,099 target tokens. Every 96 updates:

- 174 direct-service rows from the original parent's training, in a separate study, not a change to the live packer's exclusions. Omit the four clock domains entirely. Require complete, distinct, supplied arguments in proposals, answers grounded in the history and explicit fallback instructions. Include complete, incomplete, already answered and irrelevant-evidence cases.
- 252 from prior balances, sparse transfers, multiple questions about one text, movements, opinions and recall. Another 62 earlier routing, evidence, conversation and reasoning lessons. Keep the original operation masks.
- 32 new supervised conversation turns not used in the first 500 updates above. 24 SQuAD training answers and eight missing answers, 12 YES and 12 NO from BoolQ train. No matching normalized live user question from the anchor course in these public QA rows. A 3:1 ratio deliberately tests whether the abstention habit can be reversed.
- All assistant boundaries passed the reserved-prefix exclusions. There are 28 exact prompt repeats with the first 500 archived rehearsal rows, intentional rehearsal of old skills. No additional teacher calls in this pass. Compare the same pass on different parents to separate recovery from live teaching.

### 02:40 UTC · Same 500 updates, with and without LFM3

The live arm (`policy-anchor-live-20261227`, `4d20185d4213`) took 861.99 s, 2,000 conversations, 52,434 Waltzer tokens, 34,194 aligned events and 67 blocked follow-ups. No overflow. The rehearsal arm (`policy-anchor-review-20261227`, `7233c7e1e61a`) trained on exactly the same 1,000 labeled rows. Both started at the same parent optimizer. NLL was almost identical (2.75511 with LFM3 and 2.74991 without).

| Development | Parent | Rehearsal | Rehearsal + LFM3 |
|---|---:|---:|---:|
| Everyday /192 | 52 | 53 | 55 |
| Both turns /96 | 7 | 7 | 10 |
| Repeated second answer /96 | 31 | 36 | 37 |
| Controlled /672 | 209 | 178 | 180 |
| Controlled repeats /288 | 98 | 143 | 144 |
| Used a private calculation on focus /2,304 | 89 | 1 | 1 |
| Arithmetic /1,152 | 650 | 480 | 493 |
| All tool orders /203 | 101 | 79 | 75 |
| Both tool paths /96 | 33 | 29 | 30 |
| Wrong abstention on supplied answer /96 | 26 | 43 | 62 |

A gain of three whole conversations over rehearsal alone, but no evidence of a general fix. The issue isn't simply teacher disagreement: both arms almost lost the decision to calculate, and the live child replied “A cow” to both questions about the cow and parrot. Stop at 500. From each child and the parent independently, run the prepared 3,072-step consolidation at 5e-6.

**Next live experiment:** change whose answer prefix we score. [Teacher Should Think Ahead](https://arxiv.org/abs/2609.22254) motivates comparing teacher-led starts against a student drifting down a poor path. This is a smaller intervention, not a replication. Keep Waltzer's actual earlier turns. At the final question, let LFM3 take up to eight greedy public steps. Compare the soft distributions along that path. Never mark a truncated answer as requiring a stop. Never promote a draft to a hard target, use a judge, or ask LFM3 to invent user questions. The same 500-update plan isolates the path choice, including the absence of a private calculation on the final turn. A changed objective or implementation requires a new run directory, not resuming a different schedule under the old name.

### 02:50 UTC · Separate the answer path from the strength of the correction

**Two new children from the original parent.** `policy-prefix-20261227` and `policy-prefix-kl-20261227`. Same first 500 updates of the anchored course, 5e-6, teacher weight 0.6, opening weight 0.015 and concise instruction. LFM3 writes up to eight public tokens of the final answer in both. Earlier replies still come from Waltzer. This comparison doesn't force later histories to be identical once the students diverge.

[Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649) treats the source of the path and the divergence as different decisions. [Guided-OPD](https://aclanthology.org/2026.emnlp-main.1424/) studies teacher turns in agents. These are motivations, not evidence that the same recipe works with this capacity or tokenizer gap. Here we switch only the last answer prefix, not whole trajectories.

For a public event the teacher favors but Waltzer considers almost impossible, Jensen–Shannon can exert very little pressure on Waltzer's logits. Try forward KL, `--forward-kl`, on the same events. Keep split paths in log space. Calculate the probability of “other” by summing where a path first diverges, not subtracting a number close to one. The teacher never labels the decision to calculate or to call a tool. Compare downstream behaviour, **not** JS and KL loss values. A fixed coefficient doesn't imply equal gradient scale.

**Conversation course ready.** The recovery pass after live teaching reached 968/1,152 on arithmetic but still repeated a wrong answer in 37 of the 96 everyday follow-ups (parent 28). Only 512 of its 18,432 lessons were the new everyday second turns. Teach ordinary connected questions using [Reddy, Chen & Manning's CoQA](https://stanfordnlp.github.io/coqa/) [training data](https://huggingface.co/datasets/stanfordnlp/coqa/tree/0d9e9952f1ef6e5415492d3d84b5873259137e3c). Use only CNN (Apache) and Gutenberg/Wikipedia (CC BY-SA), no RACE or MCTest. Exclude normalized validation stories using only the story column, earlier reserved questions and duplicate stories. No CoQA evaluation for selection.

`focus-coqa-20261227.jsonl` (`74426f131dae`), provenance `anchored/focus-coqa-20261227.sources.json` (`65a4b5d74b0c`). Keep each whole passage, the original question sequence and preceding human replies. Supervise one short answer per story with its real stop, maximum 512 tokens for the whole record. 768 first turns, 1,792 second, 896 third, 384 fourth and 256 fifth. Of these 4,096 answers, 3,046 are literal strings in the passage and 507 are yes/no. Keep valid repetitions. Two stories plus four archived tool, arithmetic and evidence rows per update. 2,048 updates, 81,851 targets. This arm tests practice with clean histories; development still feeds back the student's own replies.

### 02:57 UTC · The recovery pass teaches arithmetic, not a general conversation repair

All three completed the same 3,072-step plan. Directly from the original parent `focus-retain-control-20261227` (`c38eb8322269`, 263.35 s), after the 500-step rehearsal `focus-retain-replay-20261227` (`b55fac3165c6`, 265.46 s), and after the 500-step LFM3 arm `focus-retain-live-20261227` (`4a59c4f42f3c`, 263.55 s). One FP16 retry each.

| Development | Original | Direct recovery | After rehearsal | After LFM3 |
|---|---:|---:|---:|---:|
| Everyday /192 | 52 | 57 | 55 | 55 |
| Follow-ups /96 | 20 | 20 | 19 | 19 |
| Both turns /96 | 7 | 9 | 9 | 9 |
| Wrong verbatim repeats /96 | 28 | 33 | 37 | 37 |
| Controlled /672 | 209 | 182 | 188 | 189 |
| Strict extract /96 | 0 | 15 | 14 | 14 |
| Ignoring edge whitespace /96 | 33 | 17 | 16 | 16 |
| Arithmetic /1,152 | 650 | 964 | 969 | 968 |
| Complete arithmetic groups /384 | 140 | 243 | 246 | 245 |
| All tool orders /203 | 101 | 86 | 86 | 84 |
| Both tool paths /96 | 33 | 35 | 35 | 34 |
| Premature proposals /96 | 29 | 15 | 16 | 15 |
| Focus /2,304 | 1,291 | 1,334 | 1,321 | 1,327 |

**The substantial arithmetic gain was also present with no prior teacher stage.** Of 96 operand sets the direct pass improved 88 and worsened none (+314 individual answers, paired bootstrap +279 to +349). It used a private operation in 710 rather than 421 arithmetic answers. In reworded two-event stories 54/96 groups passed all signs versus 12 previously, but for reworded one-event stories this was just 1/96. Not general mathematical reasoning. The two anchored children now give identical replies across both turns of 93/96 everyday dialogues. Direct recovery is a useful candidate for further work, not an automatic promotion: it lost 15 ordering groups, and the extraction improvement is mostly formatting.

**Next live course frozen.** `anchored/reask.jsonl` (`1ff658394fd1`, origin map `72e111db83c9`). 6,144 conversations including 1,024 pairs of distinct SQuAD training questions with disjoint answers on the same paragraph. Keep the paragraph on the first turn and the original question and instruction on each. No live labels. On the second turn the teacher sees Waltzer's actual first answer. The right answer is still in the paragraph even if that first answer was wrong. Also 768 Forage threads, 108 earlier independently written conversations, and ordinary instruction, science, maths and chat requests. No normalized user message repeats in the plan. Two fresh review slots per update, 575 private operations and 741 tool proposals across 3,072 targets.

**Runtime note.** Transformers rejected `use_model_defaults` before the first update. Use `GenerationConfig` with explicit greedy decoding, temperature 1 and repetition penalty 1 instead of inheriting LFM3's chat penalties. The restarted JS job took a real optimizer step with four teacher paths (20 text pieces and 24 comparisons), no student generation on that single-turn batch, rehearsal CE 2.506466 unchanged, loss 0.91803. No judgment of teacher answers.

### 03:22 UTC · The teacher-led path is quicker. Does it teach better answers?

The JS child `policy-prefix-20261227/step-500.pt` (`aa9a652d9cf3`) took **602 s versus 862 s** on student-written paths. LFM3 supplied 1,948 prefixes, 13,275 native text pieces. Waltzer sampled 18,410 pieces. Of 17,684 aligned decisions, mean explicit teacher mass across prompts was 96.2%, up from 87.1% over 34,194 decisions. Coverage and count are different: shorter prefixes need fewer decisions. Neither arm had overflow retries.

The forward KL child `policy-prefix-kl-20261227/step-500.pt` (`948b5ce5e0fe`) took 628 s, no retries. Same 20 prefix pieces, 24 events, opening and rehearsal losses in the first batch. Initial KL 0.96261 vs JS 0.13982. Across the run, 1,892 teacher paths, 12,872 teacher and 22,928 student tokens, 20,652 events. Blocked follow-ups rose from 52 to 108. The average KL declined from 2.11 on updates 2–100 to 1.67 in the last 100.

| Development | Waltzer path JS | LFM3 path JS | LFM3 path forward KL |
|---|---:|---:|---:|
| Everyday /192 | 55 | 55 | 52 |
| Follow-ups /96 | 20 | 20 | 19 |
| Controlled /672 | 180 | 180 | 182 |
| YES correct /96 | 76 | 74 | 84 |
| NO correct /96 | 55 | 61 | 25 |
| Wrong abstention /96 | 62 | 58 | 79 |
| All tool orders /203 | 75 | 74 | 60 |
| Arithmetic /1,152 | 493 | 494 | 511 |
| Direct NLL | 2.75511 | 2.75600 | 2.72164 |

JS gave identical text on both turns of 93/96 everyday chats across the two paths. KL at this strength looks better on NLL but lost most NO answers and made no private calculations on the focus panel. **Keep the faster path for experiments. Do not select either checkpoint.** If using KL again, reduce its weight and change rehearsal before exposing a stronger candidate.

**Are repeats just the pointer?** `lfm3-live-20261226/echo_sources.py` (`54cfdef1f624`) replayed the actual development histories and decomposed the first-token probability. The original model repeated its previous reply incorrectly 28 times. In 21, the vocabulary head alone already ranked the same token first. On average 30% of the selected token's probability came directly from pointing into that reply. Returning only that pointer mass to vocabulary changed six of the 28 choices, but two had an accepted first token both before and after. Across all 96 follow-ups the count stayed 22. Concatenating both user messages and dropping the assistant turn entirely scored 18 whole answers versus 20, and can break genuine references. This is diagnostic only. The vocabulary and copy heads share contextual states; it doesn't rule out influence from the earlier answer inside the model.

**Next, keep direct recovery fixed** and compare CoQA with two ways of presenting Facebook [bAbI 1.2](https://huggingface.co/datasets/facebook/babi_qa), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), English 10k train only. Same 8,192 protected rows across all three. No bAbI support labels in the prompt. Exclude the earlier `support_lessons` held story buckets, held passage prefixes and reserved prompts. Use original questions and answers. All three courses take 2,048 steps at 5e-6.

- `focus-babi-turns-20261227` (`e6ba2df891ca`): each user turn adds the events since the previous question and asks the next one. Include earlier recorded answers, supervise only the last answer and stop. Of 4,096 stories 1,024 genuinely repeat the last answer. In 1,879 the last supporting fact precedes the previous question.
- `focus-babi-flat-20261227` (`3cde6b27ca2a`): present the same events and last question at once with no previous questions or answers. Same 73,372 target tokens (`39ff18db974c`), 1,012,535 vs 1,116,424 input positions. Test on independent conversations, not in-template story accuracy.

### 03:39 UTC · Does practising complete stories help an unrelated conversation?

All three children reached cumulative step 49,720. `focus-connected-20261227` (`3f67c23e83fd`) took 378 s. `focus-babi-turns-20261227` (`b3ab727f6113`) and `focus-babi-flat-20261227` (`4852709307c6`) each took 170 s. One recovered FP16 retry in each.

| Independent development | Recovery parent | CoQA | bAbI turns | bAbI flat |
|---|---:|---:|---:|---:|
| Everyday /192 | 57 | 59 | 61 | 62 |
| Second reply /96 | 20 | 19 | 21 | 21 |
| Both replies /96 | 9 | 10 | 11 | 9 |
| Controlled /672 | 182 | 198 | 199 | 203 |
| Wrong repeats on controlled follow-ups /288 | 143 | 150 | 135 | 127 |
| Correct literal span /96 | 15 | 18 | 17 | 17 |
| Both service paths /96 | 35 | 35 | 40 | 40 |
| Correct call across every order /203 | 86 | 91 | 89 | 92 |
| Focus /2,304 | 1,334 | 1,325 | 1,352 | 1,333 |
| Arithmetic /1,152 | 964 | 971 | 978 | 970 |

With identical bAbI targets the dialogue format made little difference to unrelated second answers. Only two second-turn decisions changed correctness between formats, one in each direction. The paired 95% resampling interval for the difference in total turns was −5 to +3. The multi-turn arm won 40 focus groups and lost 21 against flat. Its arithmetic gain hides a large wording gap: 190/192 familiar groups, 60/96 novel two-change groups, **3/96 novel one-change groups**. The multi-turn child scored nine more everyday answers than the original 44,600-update model but also repeated a wrong controlled reply 37 more times and lost 12 all-order tool cases. Don't claim a general conversation fix.

**Next fork.** Take the multi-turn arm for its complete conversations and combined focus performance. On the first 500 `reask` batches compare identical rehearsal alone and with LFM3, eight teacher tokens at most, concise guidance, KL weight 0.12 instead of 0.6, no added opening loss, rate 2e-6. This is a new ancestor and mix, not an isolated coefficient study. Separately prepare ordinary situations that support two independent questions in either order. Include genuinely identical answers as well as switches. Prior story questions were not interchangeable in this way.

### 03:47 UTC · Ask either question first

**Data.** 768 new training situations across 16 topics, two independent questions per situation. Each question occurs once on its own with the context and once as a follow-up to the other. The questions are fixed text in `lfm3-live-20261226/paired-turns/*.jsonl`, not Python-generated variations. Four reviewers checked the agent-written labels. Corrected a question about when a character woke up that had incorrectly implied why. No user message matched 68,693 excluded normalized messages. All 3,072 targets round-tripped through the assistant turn parser. This checks formatting, not semantic perfection. Nothing here grades LFM3.

The answer actually stays the same in 128 situations, so always avoiding the previous answer would fail. Each quarter has one presentation of each situation. Within each 24-update block there are six from each topic; each update has four new examples at the same depth and two rehearsal rows. The 1,536 distinct rehearsal prompts include 330 calls with multiple arguments and 260 calculations. None are shared with the preceding `reask` plan.

- `focus-paired-20261227.jsonl` (`18402f96eaf2`), 768 updates, 23,950 total targets. The reference path uses the recorded prior answer. Source map and hashes `anchored/focus-paired-20261227.sources.json` (`36efb6ba9fa4`).
- `anchored/paired-turns.jsonl` (`c81cf4cd05da`), same order, user text and rehearsal only. On a follow-up, Waltzer supplies its own first answer before LFM3 teaches. No recorded answer enters that teacher path.
- Compare standard supervision against two treatments of the first token where the required reply differs from the previous one. Either give its **correct token** four extra copies of the loss, or add **−4 log(1 − p(stale token))**. Normalize by ordinary supervised token count. Don't penalize the shared prefix, a stop, control tokens, a legitimate repeat, an operation or a tool call. There are 1,346 eligible contrasts including rehearsal. Of these, 80 come after a shared prefix. All three start from one frozen parent at 7e-6.

The negative loss is motivated by [Li et al., 2020](https://aclanthology.org/2020.acl-main.428/). It addresses an identifiable competitor in the training conversation, not every word in the request. A possible failure is refusing to repeat even a correct answer. Keep ordinary greedy inference unchanged and check genuine follow-ups, complete chats, tool selection and calculations as well as repetitions. Local research objective `paired_loss.py` (`b8d3ad4bbd2e`), maximum 1,518 padded inputs per batch.

### 04:06 UTC · Fewer echoes are not the same as better listening

The two `reask` children of `focus-babi-turns` both reached 50,220 total updates with no FP16 retries. The first rehearsal CE was identical (0.106563). `policy-reask-control-20261227` (`ffe2ccd78256`) took 77 s. `policy-reask-lfm-20261227` (`595b5d4dd7eb`) took 551 s: 2,000 draws, 1,966 teacher paths, 34 blocked follow-ups and 16,967 aligned events. Compared to the control it gained one everyday answer (62 vs 61) and changed **zero** second-turn correctness decisions. It lost five whole service sessions and five all-order cases without winning any new ones in either test. Both got 243 arithmetic groups. Lower KL prevented the severe arithmetic collapse but did not yet justify extending the run.

Return to step 49,720. Here are the first three paired-course children. All had 768 updates and fewer than three overflow retries. Digests in column order: `3a4811d6051e`, `2b1f870cba03`, `704065daac5a`. Times 61, 59, 62 s. The two treatments counted exactly the planned 1,346 differences.

| Development | Standard | Penalize stale | Reward correct more |
|---|---:|---:|---:|
| Everyday /192 | 62 | 66 | 60 |
| Second reply /96 | 23 | 24 | 23 |
| Both replies /96 | 12 | 13 | 12 |
| Wrong everyday repeats | 35 | 22 | 24 |
| Controlled /672 | 194 | 186 | 192 |
| Wrong controlled repeats | 133 | 99 | 95 |
| Passage /384 | 201 | 191 | 195 |
| Tool order /203 | 79 | 73 | 75 |
| Both service paths /96 | 33 | 34 | 31 |
| Arithmetic /1,152 | 993 | 992 | 982 |

On the everyday panel the penalty broke 15 existing repeats. Eleven were still wrong, two became correct and **two correct repeats became wrong**. One new repeat appeared. The controlled panel lost four complete groups and gained none. Extra emphasis on the correct answer also suppressed echoes. Keep these snapshots for comparison, not a production repetition penalty. The overall loss on these short exercises is not comparable across objectives.

**Next.** On this same paired course, compare LFM3-generated public prefixes with a no-teacher replay control, rate 7e-6 and KL coefficient 0.4. `paired-brief.txt` (`3bf9059a19bf`) asks for exact spelling and no extra explanation. No change to inference.

**Research lead.** [MAIGO](https://aclanthology.org/2026.emnlp-main.962/) and [canonical-context distillation](https://arxiv.org/abs/2605.30251) ask whether a less contaminated view of the same evidence helps. Our independent questions let us compare two views without resolving ambiguous pronouns. Fix the 49,720-update student's generated earlier replies across arms, including errors. Compare the same labels alone or mixed with LFM3 distributions on those label prefixes. Only the teacher view varies between the two mixed arms: complete raw exchange vs original evidence plus the latest question. No previous assistant answer or previous question in the latter. This uses a **frozen student history**, not a reproduction of their on-policy methods.

### 04:22 UTC · The teacher recovered a few follow-ups but lost tool decisions

`policy-paired-20261227` and its `-control-` sibling both took 768 updates
from `b3ab727f6113` at 7e−6 with the same two protected rows per update.
The live arm added LFM3 forward KL (0.4) on up to eight teacher tokens.
Of 3,072 draws, 58 couldn't proceed past Waltzer's first response;
3,014 yielded teacher paths, 16,930 aligned events. 770 s vs 112 s,
zero retries. No teacher answer was graded.

| Dev at 50,488 cumulative updates | Parent | Review only `fc23d7b83daa` | Live `ddaa8c9da1bf` |
| --- | ---: | ---: | ---: |
| Everyday turns /192 · follow /96 · both /96 | 61 · 21 · 11 | 60 · 21 · 10 | 62 · 25 · 14 |
| Everyday protocol errors · wrong repeats | 0 · 32 | 0 · 34 | 4 · 32 |
| Controlled /672 · repeats /288 | 199 · 135 | 191 · 137 | 195 · 124 |
| Passage /384 · false UNKNOWN /96 | 203 · 34 | 198 · 34 | 201 · 39 |
| Exact in all four orders /203 · both tool paths /96 | 89 · 40 | 82 · 36 | 73 · 32 |
| Balance questions /1,152 · complete groups /384 | 978 · 253 | 980 · 254 | 990 · 255 |
| Focus /2,304 | 1,352 | 1,351 | 1,304 |

Against the control, 6 previously incomplete conversations became fully
correct and 2 went the other way. Paired 95% intervals in **counts**:
whole conversations +4 [−1, 10], controlled echoes −13 [−24, −2],
all-orders −9 [−16, −3], focus −47 [−74, −21]. The best development
text likelihood of this pair (2.435 vs 2.631) does not buy reliable
actions. Keep the parent.

Next isolate *which history the teacher sees*. Frozen parent replies
(`f88f9f55d5a4`, source `85bd1ec09c74`) replace 1,534/1,536 earlier
answers, including 1,078 differing from the authored one. Two invalid
replies leave the recorded history in place. The questions refer to
the initial evidence, so the final label stays valid. For 201 genuinely
different-answer pairs, *repeating the model's mistake would now be
correct*. This is another reason not to apply a blanket echo penalty.
Compare hard labels alone with LFM3 on those same labeled prefixes,
either the evidence + current question or the full student transcript.
All arms share 9,876 targeted tokens including end markers and the same
rehearsal. This is a fixed student-history snapshot, not online sampling.

### 04:39 UTC · Give LFM3 the evidence, or give it the whole chat?

**Keep the 49,720-update parent for now.** For these independent questions,
removing the previous reply from the teacher's input helped arithmetic a
little but made no difference to which everyday turns the student got
right. Neither version protected the broader assistant well enough.
All three `focus-history2-*-20261227` children used Waltzer's own earlier
answers, identical masks and six examples per update, 768 steps at 7e−6.
Hard = labeled answers. Clean and raw replace 40% of the public token
objective with live forward KL. Review still gets 100% of its label loss.

| Development | Hard `aa4c4b60dcb3` | Clean `e093f6bd4aa3` | Raw `a9ec1a7f2795` |
| --- | ---: | ---: | ---: |
| Everyday /192 · follow /96 · whole /96 | 61 · 22 · 11 | 61 · 22 · 11 | 61 · 23 · 12 |
| Wrong repeats · protocol errors | 29 · 0 | 33 · 0 | 31 · 2 |
| Controlled /672 · follow /288 · repeats | 203 · 79 · 113 | 198 · 75 · 114 | 202 · 73 · 113 |
| Reading /384 · false UNKNOWN /96 | 203 · 27 | 208 · 31 | 210 · 33 |
| All orders /203 · both tool paths /96 | 76 · 35 | 79 · 34 | 80 · 33 |
| Arithmetic /1,152 · complete groups /384 | 994 · 258 | 1,006 · 264 | 1,000 · 261 |
| Focus /2,304 | 1,261 | 1,269 | 1,251 |
| Teacher inputs · aligned decisions | — | 394,170 · 8,984 | 432,520 · 8,984 |
| Training seconds | 113 | 177 | 184 |

Clean vs hard: +12 arithmetic answers [3, 22] but −5 controlled answers
[−14, 3]. Raw vs clean: one more whole conversation but 18 fewer exact
focus answers [−31, −6]. These are exploratory paired intervals on dev,
not claims about independent seeds. Compared with teaching on *recorded*
earlier answers, using the actual student history cut controlled echoes
from 133 to 113 with labels alone. Everyday follow-ups went from 23 to 22.

**Memory lesson.** The original full-batch hard arm (`3115a55f08db`) fit,
then the joint run failed at the copy head: six rows padded to a single
long rehearsal left no room for activations alongside LFM3. No failed
state was used. The local `history_course.py` runner (`fefa0ff3fac4`)
now accumulates complete rows in slices of at most 384 padded input tokens.
It divides CE by the update's token count and KL by the update's event
count, not each slice's size. One optimizer step, no loss of examples.
Reran the hard control with this layout. Its peak dropped from 2,210 to
1,327 MiB; both joint arms peaked at 4,624 MiB with zero overflow retries.

### 04:39 UTC · Scale up the public questions, not the model

Started `focus-ground-clean-20261227` from the saved 49,720-update parent,
not a child with weaker tools. Lower rate (4e−6), 30% clean-view KL, 2,048
updates. `ground-source.jsonl` (`df6beb856150`, origins `66f655fab7f4`)
contains 2,048 *distinct* contexts from the original training splits.
1,344 SQuAD v2, 368 ROPES, 240 QuaRTz, 96 BoolQ. Two existing questions
per context, both orders, each question once alone and once as a follow-up:
8,192 teaching turns. 224 contexts have two identical answers. The
SQuAD paragraphs are outside our earlier question pools. BoolQ and the
qualitative comparisons may reinforce older training. Each update adds
one archived service interaction with the menu reversed and one earlier
reasoning, evidence or language example. No grading or screening of LFM3.

New **development** check `public-transfer.jsonl` (`80fb3738ef7e`):
100 ARC-Easy and 100 CommonsenseQA validation questions. Ask for the
letter and for the text. Move the answer every time between two balanced
orders. Also ask two different questions on each of 39 QuaRTz and 50
ROPES validation contexts. 978 freely decoded answers, no option masking,
no credit for guessing a fixed position twice. It's a filtered diagnostic,
not an official benchmark score. The final everyday chats remain sealed.

### 04:54 UTC · Better extraction scores can hide worse answers

`focus-ground-clean-20261227/step-2048.pt` (`47d0ec7abffd`, cumulative
51,768) completed in 683 s after freezing student histories. 4,083 real
first replies, 3,178 different from the reference; 13 invalid replies
used recorded history. Exposure `a9e423c910c2`. 33,434 active reference
tokens, 1,685,972 LFM3 input tokens, 29,498 aligned events, mean explicit
mass 95.5%, one recovered overflow, 4,637 MiB peak. No teacher filtering.

**Reject the continuation.** Against its 49,720-update parent, controlled
exact rose 199 → 211 and complete controlled groups 20 → 25. But everyday
turns fell 61 → 54 and whole conversations 11 → 9. False `UNKNOWN` on
answerable questions fell 34 → 22; correct abstention on missing answers
fell even more, 55 → 36. We taught it to guess. Reading 203 → 178, both
tool paths 40 → 30, all orders 89 → 81, arithmetic 978 → 971, focus
1,352 → 1,248 (paired difference −104 [−135, −75]).

The new public development check exposed a problem with comparing literal
strings alone. Below, **literal / after trimming outer whitespace only**.
No change to the scorer or model.

| Public validation subset | Original 44,600 | Parent 49,720 | Grounded 51,768 |
| --- | ---: | ---: | ---: |
| ARC-Easy letter /200 | 51 / 51 | 50 / 50 | 49 / 49 |
| ARC-Easy option text /200 | 0 / 46 | 1 / 35 | 8 / 29 |
| CommonsenseQA letter /200 | 40 / 40 | 44 / 44 | 51 / 51 |
| CommonsenseQA option text /200 | 0 / 58 | 0 / 37 | 4 / 27 |
| QuaRTz two-choice /78 | 1 / 46 | 7 / 32 | 30 / 31 |
| ROPES extraction /100 | 0 / 41 | 13 / 13 | 18 / 19 |

On QuaRTz, answers with extra whitespace fell 46 → 1 between the last
two columns. Both variants correct after trimming stayed at **3/39**.
The original often printed a leading space but still chose the better
answer. Formatting is useful for apps. This is not evidence that the new
student understands more. Letter results are near chance. Preserve the
original and test protecting that earlier reading ability explicitly.

### 04:54 UTC · Teach decisions across different tool protocols

[Tool-call drift](https://arxiv.org/abs/2607.07050) shows that even a
high-mass shortlist can drop the important decision. [Small-model routing
variance](https://aclanthology.org/2026.findings-emnlp.2063/) is a reason
to measure wrong names, incomplete calls and lost call recall separately.
Neither result establishes that this particular student will benefit.

Starting from `b3ab727f6113`, compare identical labels alone, with an
extra one-hot decision loss, and with an extra LFM3 decision loss. Each
batch contains two presentations of the **same request** with opposite
menu and parameter orders, a genuine clarification, an already answered
request and two older skill examples. The call labels are from the
original training split, not the held-out domains or aliases. Every text
and signature matches its archived interaction after reversing the menu.
No service executes. 768 updates at 6e−6, extra weight 1.5 per decision.

Local plan `actions-native.jsonl` (`e7a274376095`), runner `1d5480b1b594`.
Use the teacher's [native tool template](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/chat_template.jinja)
with named parameters and Waltzer's own positional format. On 3,072 gates,
match the probability of calling versus the **entire** complement in each
vocabulary. Then compare the relative probability of leading pieces for
1,536 menu-name choices and 3,824 argument choices at the correct field
boundary. Only compare candidates with disjoint openings in both models.
16 ambiguous fields retain ordinary supervision only. These are local
preferences, not probabilities of whole names or an execution guarantee.

### 05:14 UTC · A high call rate can look like better tool selection

Four siblings of `b3ab727f6113`, 768 updates each (50,488 cumulative).
`focus-tools-{plain,sharp,live,fields}-20261227/step-768.pt`. These are
Waltzer outcomes. No filtering, grading or execution of LFM3's choices.

| Objective | Checkpoint | All four orders /203 | Both service paths /96 | Premature calls /96 | Already answered but called /96 | Everyday /192 | Focus /2,304 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | `b3ab727f6113` | 89 | 40 | 15 | 27 | 61 | 1,352 |
| Labels | `2f5d0102eb7e` | 85 | 36 | 10 | 25 | 60 | 1,359 |
| Labels + one-hot decisions | `176a45e9d2fd` | 87 | 31 | 7 | 27 | 60 | 1,350 |
| Labels + LFM3 on all decisions | `fcba5f64f1ce` | 99 | 11 | 79 | 65 | 59 | 1,291 |
| Labels + LFM3 inside calls only | `b82b370890f1` | 90 | 36 | 10 | 28 | 60 | 1,356 |

**Do not use the transferred call gate.** Against one-hot decisions, the
teacher arm gained 12 order groups [1, 23] and lost 20 complete service
paths [−31, −9]. On two-argument requests phrased in ordinary language,
16 → 28 of 52 worked in all orders. But it called when details were
missing on 79 of 96 cases. A tool-only benchmark rewards guessing that a
call is always required. The service comparison catches the failure.

The fourth arm (`5449b78f6bad`) kept the original labels for the decision
to act and transferred only 5,360 name and argument preferences. Compared
with labels alone, it recovered **five** order groups [−1, 12] and no
additional complete service paths [−4, 4]. No measurable everyday gain.
Keep the parent. Plain / one-hot / live / fields took 132 / 137 / 282 /
208 s. LFM3 saw 963,565 / 504,662 input tokens on the last two arms.
Peak allocated 4,638 MiB. One recovered overflow on fields, none otherwise.

### 05:14 UTC · Let the teacher write the answer, not just its opening

Start again from the 49,720-update assistant, not a tool experiment.
The previous teacher-forced runs could only teach a distribution along
an existing answer. Can generating short demonstrations online also
teach Waltzer to explain an answer instead of just repeating a noun?
Motivation: [context distillation](https://arxiv.org/abs/2209.15189)
and [concise maths demonstrations](https://aclanthology.org/2026.findings-acl.2155/).
This is a small local adaptation, not a replication.

`focus-speak-20261227`, local `path_mentor.py` (`d2ad78bd726a`),
`natural-brief.txt` (`024ec9d20c24`) and `fresh-dialogue.jsonl`
(`a80e9170ded0`). Four live requests per step: LFM3 sees a short
instruction to answer concisely and show a short calculation when useful.
Only Waltzer produces the earlier public turn. Teacher supplies up to 36
tokens, capped at 64 Waltzer tokens. 55% aligned forward KL and 45%
imitation of the actual public demonstration, weight 0.35 per reply.
No hard stop at a length cutoff. No imitation of the student's own
errors. Two archived skill lessons per step at full weight. LR 4e−6.
Save every 256 updates; measure after 512 before extending to 1,536.

All 6,144 prompts are existing dataset text: 1,664 open requests, 1,152
two-turn conversations, 640 brief edits, 416 reasoning requests, 1,152
CommonsenseQA, 160 ARC-Easy and 960 maths stories (754 TinyGSM, 206 GSM8K).
No teacher answer cache. The first 512 steps use 2,048 requests, not a
claim that all 6,144 have been used.

Prepared a separate follow-on course, **not yet trained**, to address
the guessing and whitespace failures. `instruct-source.jsonl`
(`f06674c2c21c`), origins `62cb89a78280`, brief `c82b8cb0373f`.
4,096 pairs, one view per half: 1,536 CommonsenseQA and 1,024 story
questions in different reply formats, 768 SQuAD v2 answerable/missing
pairs sharing a passage, 384 QuaRTz and 384 ROPES pairs. 635 of the
SQuAD paragraphs may be familiar, not the specific question IDs. Use
existing training presentations and strip only the target's outer
whitespace. Keep separate strict and trimmed measurements. Every
update also revisits two prior skills. Exclude evaluation and reserved
prefixes. Use the same 8,192 requests and 4,096 rehearsal rows in a
label-only control if this looks useful.

### 05:31 UTC · Natural demonstrations: some better replies, no clear win

`focus-speak-20261227/step-512.pt` (`a2e8fe2273af`, total 50,232).
867 s of training, zero retries, 4,431 MiB peak. Of 2,048 requests,
318 reached a follow-up and 62 stopped at an earlier student turn.
1,986 live teacher paths, 698 with a natural stop within the cap.
70,222 actual imitation tokens, 68,763 aligned events, 96.25% mean
explicit probability, 346,960 teacher input tokens. A short demonstration
was often just the beginning of a reply. Stopping at 36 pieces is not
evidence of an answer being complete.

Against `b3ab727f6113`, 61 → 62 literal everyday turns (paired difference
+1 [−4, 6]), 21 → 22 follow-ups, 11 → 11 complete dialogues; one blocked
follow-up at the generation limit. In the food review it correctly said
NO about the two-hour wait and could now quote the review as evidence.
It still called itself the user's sister, repeated Friday after the pool
was rescheduled and suggested a cow for an omelette. Controlled exact
199 → 185 (−14 [−23, −5]), focus 1,352 → 1,328 (−24 [−47, −2]), complete
service paths 40 → 36, all tool orders 89 → 87. Public science and
commonsense option text after trimming 72 → 63 of 400. **Don't extend
this branch.** The 1,024 remaining batches are unused.

### 05:34 UTC · Check whether the arithmetic improvement transfers

The original 44,600-update assistant and its 49,720-update descendant
share an architecture and tokenizer but have different strengths. Try
one FP32 midpoint, no learned weights or grid search. Related:
[LM-Cocktail](https://aclanthology.org/2024.findings-acl.145/),
[Merge to Learn](https://aclanthology.org/2024.findings-emnlp.915/).
`blend-reading-math-20261227/midpoint.pt` (`3fa6def9121b`), local
`midpoint.py` (`249eb12281cc`). This is one inference model. No invented
training step, optimizer moments or resumable parent state.

**New independent development measure.** Some SVAMP questions have
already appeared as unlabeled prompts in the overnight plans, so don't
call that corpus unseen. Took two new [TinyGSM train shards](https://huggingface.co/datasets/TinyGSM/TinyGSM/tree/5049a7840fa546985eaae4c698d5daf6fdf7b47d/data)
(696,830 rows each; shard 1 `45c0a71d5a07`, shard 2 `7b9a1e286264`).
Use `school_problems.py` to recognize a single operation with both
operands in the text, never execute a dataset program. Exclude prior
school problems, SVAMP, GSM8K and training/development collisions
even after masking the digits, folding case and dropping punctuation.
Keep the source and derived data local. These are simple, filtered
synthetic stories, not evidence about general maths or a new generator.

Locked `arithmetic-transfer/questions.jsonl` (`c2fe3a8e45f7`) from
shard 2 before training. 128 each of addition, subtraction, multiplication
and division. Ask each original question and separately repeat it with
the existing “Give just the number.” instruction. Score that instruction
literally. The original question made **no** format demand. On seeing the
initial model's valid equations, added a diagnostic that accepts either
the literal answer or a complete equation with the correct operator,
supplied operands and answer, allowing swapped operands for addition and
multiplication. No credit for a number merely appearing in the response.
Freeze both measures for future comparisons.

| Development | Original 44,600 | bAbI 49,720 | Midpoint |
| --- | ---: | ---: | ---: |
| Arithmetic in the earlier controlled stories /1,152 | 650 | 978 | 871 |
| New unconstrained question, literal digits only /512 | 5 | 70 | 18 |
| New unconstrained, digits or correct equation /512 | 461 | 335 | 444 |
| Explicit digits-only instruction /512 | 453 | 440 | 451 |
| Both forms correct /512 | 421 | 308 | 405 |
| Controlled conversations /672 | 209 | 199 | 218 |
| Everyday /192 | 52 | 61 | 60 |
| All tool orders /203 | 101 | 89 | 95 |
| Both service paths /96 | 33 | 40 | 36 |
| Public option text after trimming /400 | 104 | 72 | 98 |
| Answerable spans after trimming /96 | 33 | 18 | 13 |
| Said UNKNOWN on answerable spans /96 | 26 | 34 | 57 |

The newer continuation lost 113 full question pairs [−133, −93],
despite a large gain on two-event inventories. Even the midpoint lost
16 [−28, −4]. The midpoint's higher aggregate passage score (211/384)
came with **57 false abstentions**. Keep the original in contention.
The first literal-instruction arm now branches directly from that
checkpoint, not from bAbI or the midpoint. Frozen plan `7e1366febd30`,
2,048 steps at 4e−6, 30% forward KL on the four new reference paths.

**Next tests prepared, not results.** Two live teaching opportunities:

- Shard 1: 2,048 other word problems (768 each addition/subtraction,
  256 each multiplication/division). Public plan `operator-public.jsonl`
  (`4960899cd56e`), *not* the earlier unrun private-only version
  `5348767ce5db`. Preserve the useful visible equation. Given the same
  question, LFM3's native instruction asks which one operation applies.
  Transfer its relative probabilities of `+ - * /` (IDs 19, 21, 18, 23)
  to the corresponding operator after Waltzer writes the first number
  (43, 45, 42, 47). This is a soft auxiliary loss, not an answer filter.
  At each of 1,024 steps, two problems and four prior skill lessons.
  Compare LFM3, extra one-hot and label-only supervision.
- Real multi-turn practice: `memory-mentor.jsonl` (`c97945af274c`),
  brief `1df39cdd32f8`. Take 448 memory and 480 instruction-following
  threads from [Forage train](https://huggingface.co/datasets/Emergent-Knowledge/forage).
  Teach once at an earlier request and once at the final request, each
  with the student's own newly generated history. The user words remain
  in source order. No recorded assistant placeholders, rubrics or
  rewards. Plus 128 short edits and 64 TinyGSM requests. Some prompts
  appeared on prior sibling experiments, not on the proposed parent.
  2,048 draws, up to four turns, 1,024 rehearsal rows.

### 05:59 UTC · Better at letters, worse at reading the options

Trained the matched control too. Both branches start at `3f7d22de501c`
and reach total 46,648. Control `focus-literal-hard-20261227`
(`6e180ac3a392`, 405 s, two recovered FP16 overflows); LFM3
`focus-literal-live-20261227` (`26477712ebef`, 643 s, one recovery,
4,637 MiB peak). The latter used 1,531,402 native teacher tokens, 27,540
aligned decisions with mean explicit mass 94.7%. Below, *paired* options
require the same correct answer under both orderings. The open question
in the word problems accepts a complete correct equation too.

| Development | Original | Labels | Labels + LFM3 |
| --- | ---: | ---: | ---: |
| Public letter /400 | 91 | 108 | 121 |
| Public option text, literal /400 | 0 | 50 | 42 |
| Same, stripping outer whitespace /400 | 104 | 55 | 45 |
| Paired option text, trimmed /200 | 21 | 14 | 14 |
| Correct missing answers /96 | 64 | 82 | 86 |
| False UNKNOWN /96 | 26 | 70 | 74 |
| Everyday /192, then follow-up /96 | 52, 20 | 53, 22 | 52, 22 |
| Controlled /672, then wrong repeats /288 | 209, 97 | 201, 116 | 202, 137 |
| Tool orders /203 | 101 | 70 | 80 |
| Both service paths /96 | 33 | 32 | 33 |
| Inventory arithmetic /1,152 | 650 | 979 | 983 |
| Both word-problem forms /512 | 421 | 335 | 318 |
| Invalid or overlong word problems /1,024 | 12 | 105 | 124 |

The teacher recovered ten all-order menus relative to labels alone
[+4, +17], but cost 17 word-problem pairs [−27, −8]. No net everyday
gain. The high abstention rate was present by step 1,024 in the teacher
arm (77 false UNKNOWN). **Keep neither.** The same answer can be correct
when named by letter but wrong when written out. Related evidence:
[Task Competence Is Not Instruction Following](https://aclanthology.org/2026.luhme-1.9/).

**Next forks.** Run the public math plan against the 49,720 story parent.
Alongside that investigation, prepare a different way to preserve old
skills. [Lu et al.](https://aclanthology.org/2026.findings-emnlp.1299/)
studied old-model soft targets during continual pretraining. Test whether
that also helps a small assistant. Return to the original assistant for
both the starting weights and the *old-skill* reference. Use **live LFM3**
only on new questions, not for teaching Waltzer-specific action syntax.

- `preserve-source.jsonl` `348db71f0fd6`, source map `048e452cdff1`,
  metadata `587c7f325f5d`. 1,536 updates. Each has two turns from the
  fixed 768-situation corpus, one story or private skill and three
  rehearsal rows. Keep the student's actual first reply for the
  follow-ups; show LFM3 the corresponding standalone question with
  the original context.
- 9,876 public answer tokens with 30% forward KL, 9,585 hard targets
  from bAbI, balances and account events. Rehearsal has 32,876 targets
  covering one-step word problems, reading, tool calls, results,
  clarification, roles and conversation. Compare labels against 85%
  original-model KL + 15% labels on precisely those rehearsal tokens.
- Local `retain_course.py` `16bb0a5ac7e5`. Cache the original **Waltzer**
  probability vectors in FP32 on disk to avoid loading three models on
  an 8 GB card. No top-k loss of original vocabulary mass. LFM3 and
  student share the GPU. Use the same optimizer, per-update token
  denominator and cursor across treatments. No change to inference.
- Audited [Unnatural Instructions](https://huggingface.co/datasets/mrm8488/unnatural-instructions-core/tree/7791769bbc6675c142b5f81cc8e2de0ce44de7ab)
  train as a source of short commands. Even after screening, requests
  included “output the opposite” of a question without a given answer,
  or finding the odd one out with no criterion. Don't use it here.

### 06:22 UTC · The teacher and student need the same unfinished calculation

Four forks from `b3ab727f6113`, 1,024 updates each at 5e−6, total
50,744. Same 25,384 equation targets and 29,617 old-skill targets, no
FP16 retries. The first three use `operator-public.jsonl`. Ordinary
CE takes 171 s. Add 1.5 times the loss at the operator, conditioned
on the four symbols, for each other run. No teacher rating or filtering.

| Development | Equations only | Extra one-hot | LFM3 sign | LFM3 equation prefix |
| --- | ---: | ---: | ---: | ---: |
| Training seconds | 171 | 172 | 200 | 204 |
| Original wording, correct /512 | 487 | 489 | 334 | 487 |
| Explicit digits only /512 | 458 | 462 | 454 | 456 |
| Both /512 | 445 | 450 | 304 | 442 |
| Used addition /512 (128 correct labels) | 128 | 127 | 300 | 127 |
| Inventory arithmetic /1,152 | 966 | 957 | 972 | 963 |
| Everyday turns /192 | 62 | 62 | 63 | 62 |
| Whole conversations /96 | 11 | 11 | 12 | 11 |
| Controlled /672 | 195 | 196 | 195 | 196 |
| Both tool paths /96 | 37 | 36 | 37 | 37 |
| All tool orders /203 | 96 | 96 | 96 | 96 |

`focus-arithmetic-{plain,sharp,live}-20261227`: `fe9f066bf50f`,
`401517cf09e9`, `ae897c0dae01`. `focus-equation-live-20261227`:
`050e6ec33cd5`. All produced 512 complete equations on the bare
questions and zero invalid turns across the 1,024 attempts. Grammatical
shape alone hid a serious failure. On a question about 12 pots with
8 flowers apiece the sign-only student wrote `12 + 8 = 20.`.

**Intervention.** Keep the student side exactly the same. In the
last column ask LFM3 to write a normal equation and provide the first
operand, just as on Waltzer's teacher-forced path. Check that the four
native continuations encode ` +`, ` -`, ` *`, ` /` as individual tokens
1510, 640, 767, 1406 after the number. Waltzer already wrote the shared
space. `equation-public.jsonl` `3d403224ab8b`, metadata `0d7fa45bf8ae`,
179,012 native tokens (isolated signs 183,108). The framed student
wrote `12 * 8 = 96.`. Both-form accuracy gained 138 pairs [120, 156]
against isolated signs, but **not** against ordinary equation training
(−3 [−8, 2]). The instruction and prefix changed together. Don't
attribute the benefit of the examples to LFM3. Keep the aligned
and extra one-hot runs as candidate parents, not the sign-only branch.

**Retention now running.** Exposure `c77e9d59464d`: 1,533 actual first
answers (1,145 different from the reference), three recorded fallbacks.
Original-model reference `67a83a358a9b`, 32,876 × 32,832 probabilities.
The same input and optimizer history are used in each retention arm.

**Additional final-only test frozen.** [CoQA validation](https://huggingface.co/datasets/stanfordnlp/coqa/tree/0d9e9952f1ef6e5415492d3d84b5873259137e3c/data)
`d66f4811dd13`, [sources and licenses](https://stanfordnlp.github.io/coqa/).
Use the first two human questions in each CNN, Wikipedia and Gutenberg
story, with the whole passage on turn one, and Waltzer's own answer
on turn two. Dropped 17 of 300 passages whose normalized text appeared
in train. 283 left, 566 questions. `coqa-confirm/pairs.jsonl`
`cbed324b0b00`, `coqa_confirm.py` `544e1c50f0f6`. Keep literal, normalized
and token-overlap F1 separate. One reference and two turns, **not** the
official CoQA score. No student scored here until selection is locked.

**Next grounded teaching experiment prepared.** `evidence-user.jsonl`
`0cc472b751cd`, teacher-side roots `4f4e456eb5be`, manifest
`c499885c469c`. From [SQuAD v2 train](https://huggingface.co/datasets/rajpurkar/squad_v2)
select 1,024 passages with three different real questions. Generate
one opening reply and fork that exact history. Each follow-up has a
different, unique answer location in the original passage. 61 roots
also have one legitimately repeated reference answer. LFM3 sees both
possible spans in one randomized order for both questions. The
student sees **neither option list nor position labels as inputs**.

Only 486 of 2,048 first answer tokens have the same ID as their
source token. A leading space is part of 1,562 source tokens. Can
we teach *where to look* even if the spelling doesn't tokenize the
same? Compare the existing copy head's two relative query/key scores
at the answer opening. The shared sink and gate cancel. Keep all answer
CE and four matched replay examples per update. Compare LFM3 soft
A/B targets, hard span targets and no auxiliary term. Related:
[attention-guided answer distillation](https://arxiv.org/abs/1808.07644)
and [copy-augmented QA](https://aclanthology.org/2022.acl-short.47/).
Our approach needs no attention matrices from LFM3 or new parameters
at inference. Local runner `evidence_transfer.py` `92f8455d9452`.

### 06:41 UTC · Preserving the old assistant’s probabilities helps some skills, not its decisions as a whole

Two branches directly from the 44,600-update assistant. Same 1,536 updates at 4e-6, same previous student replies (`preserve-exposure.jsonl` `c77e9d59464d…`), 9,876 new answer positions including 8,984 aligned LFM3 events from 329,658 native inputs. Same 30% LFM3 guidance on new examples and the same 9,585 additional signed-balance targets. The **only** intervention is the other 32,876 review positions: teach the previous assistant’s entire next-token distribution with 85% weight plus 15% labels, or use labels alone. First frozen divergence was zero, as it should be for the original weights. Both students finished at 46,136 updates.

| Development measure | Original | Frozen + labels | Labels | Aligned equation branch |
|---|---:|---:|---:|---:|
| Everyday turns /192 | 52 | 62 | 61 | 62 |
| Follow-ups and whole conversations /96 each | 20 / 7 | 24 / 13 | 25 / 13 | 21 / 11 |
| Wrong repeats /96; broken conversations | 28; 0 | 29; 2 | 31; 0 | 34; 0 |
| Controlled turns /672; complete groups /192 | 209; 27 | 208; 30 | 211; 31 | 196; 19 |
| Reading /384; false UNKNOWN /96 | 190; 26 | 198; 37 | 202; 50 | 203; 34 |
| Complete tool order groups /203 | 101 | 84 | 76 | 96 |
| Both service paths /96 | 33 | 36 | 38 | 37 |
| Both versions of a new word problem /512 | 421 | 410 | 416 | 442 |
| Signed balances /1,152 | 650 | 953 | 960 | 963 |

Soft vs hard fixed nine menu groups and broke one (paired bootstrap difference +2 to +15 groups), but still **lost 17** versus the original. It recovered quite a bit of answer content on ARC and CommonsenseQA (102 vs 64 /400 after trimming) yet returned only **1 vs 4 literal** matches. The two treatments traded one complete everyday conversation each, and the soft one introduced an unterminated and an invalid turn. Low mean divergence on familiar prefixes doesn't protect the right decision on a novel prefix. Neither is the new parent. Soft `focus-retain-soft-20261227/step-1536.pt` `eeb4e9903b9d…`, 435 s/0 retries; hard `focus-retain-labels-20261227/step-1536.pt` `59c263c62135…`, 414 s/2 recovered retries. No claim about the effect of LFM3 from **this** comparison: both had it.

**Next, keep the full equation branch and test two different kinds of evidence.** The passage experiment is running first. For a tool follow-up, [Found in Conversation](https://arxiv.org/abs/2605.24432) compares full and incremental views with the same information. Their setting is 3–14B models and self-distillation. This is a smaller, cross-model adaptation, not a replication.

- `field-views.jsonl` `aa30c355d8d4…` (manifest `9364398f3709…`): 96 two- and 96 three-field service requests from the existing training split. Keep the actual user words. For the direct question, a similar but irrelevant note and a clarification, change **only the required argument order** in the correct definition, holding the rest of the menu fixed. Rotate every slot and the corresponding target. Each pair gets an incomplete request, an already-answered request and two non-service reviews. 576 updates, 3,456 distinct prefixes excluded from the protected lists; no live tools.
- On the clarification, LFM3 sees the original fully specified question while Waltzer sees the actual three messages. Require identical name, fields, meanings and values. The user sometimes says “Use Roots.”, not just “Roots”. Exclude narrower signatures, ambiguous first pieces and insufficient unused orders. Ask LFM3 only for **relative preferences over the supplied values** at the 2,880 argument starts. No imitation of the teacher’s call threshold or syntax. Compare against identical label-only training. Native roles and names are already supported by the existing runner.
- No training on APIGen, When2Call, or the reserved final panels. [ConvoMem](https://huggingface.co/datasets/Salesforce/ConvoMem) is a benchmark under CC BY-NC 4.0; don't turn it into an extra training source.

### 07:01 UTC · Distinguish finding evidence, giving an answer, and being useful in an actual chat

**Evidence diagnostic, development only.** Held back [SQuAD v2 validation](https://huggingface.co/datasets/rajpurkar/squad_v2) paragraphs, no paragraph from train or the 192 earlier reading-panel IDs. Exclude normalized training questions. Require three original questions with different short answers, majority agreement on a unique literal answer location and the same words across annotations ignoring punctuation, case and initial articles. Exclude boundary merges with trailing paragraph whitespace. 329 paragraphs eligible, freeze 320 across 33 article topics (`span-forks.jsonl` `3825692e088a…`, seed 27120643). Not official SQuAD scoring.

Ask two of the questions separately with their passage, then after a common first exchange on that passage. Both follow-ups see **the same self-generated answer**. A failed opener costs both follow-ups; never fill it in for evaluation. At the first public answer decision read the pointer’s score on the requested position relative to the competing answer, and whether it outranks **all** other passage positions. Separately count exact unassisted text against any reference, also after trimming whitespace. No teacher, options or reference answers in the input. Compare against identical label-only training and a hard location lesson; group uncertainty by article. `measure_evidence.py` `87973c78ca0e…`, Ruff and ty clean.

**Independent real-user check, after selection only.** Freeze 64 human prompts, including 16 with a second turn, from [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) train (Apache 2.0, Köpf et al.). This is our held-out slice of their training data, not a claim that the base model never saw a similar question. **None used for these lessons**. English, non-deleted, non-synthetic, rated requests; screened public prompt text only (881 threads, 159 short everyday, reasoning or editing candidates at ≥.55 classifier confidence). Chose familiar questions and follow-ups that make sense without relying on a particular previous reply. No human or LFM3 answers in the panel. The familiar wording is a deliberate contrast to the strict answer-format exercises.

`open-users/turns.jsonl` `f5f760bc317d…`, 80 user messages, none matching the normalized blocklist. `open_chat.py` `6eafe844cd4e…` runs the real chat settings, starting seed 383001 and separate paired streams per utterance. Compare the original with the **already selected** candidate. Hide model identities and randomize sides by thread. A response must actually answer the question, not just sound plausible. Allow both to fail. Report this as a qualitative check, separate from the exact counts. Neither this nor CoQA, the final everyday split or the focus confirmation will choose the model.

### 07:10 UTC · Better at locating an answer doesn't necessarily mean better at giving it

Ran all three forks from the same 50,744-update equation checkpoint (`050e6ec33cd5…`) for 1,024 updates at 4e-6 to 51,768. Two questions per passage after one common opening reply. Of 1,024 histories, 854 differed from the recorded opener, six had no usable reply and used the recorded opener for **training only**. All three courses used that same exposure (`c5a72cbdaec7…`), 10,602 new and 29,133 review targets. First-step ordinary CE identical (0.70546). Auxiliary location weight 0.75 where enabled. LFM3 processed 455,264 native inputs online for 2,048 soft preferences. No model or sampling changes at inference.

| Development | Original 44,600 | Equation parent | Labels only | + LFM3 location | + Gold location |
|---|---:|---:|---:|---:|---:|
| Independent answers /640 | 100 | 129 | 186 | 186 | 186 |
| Follow-up, correct location vs other answer /640 | 480 | 482 | 514 | 543 | 546 |
| Follow-up, best location in entire passage /640 | 157 | 129 | 168 | 200 | 201 |
| Exact follow-up answer /640 | 71 | 113 | **177** | 167 | 165 |
| Ignoring surrounding spaces /640 | 95 | 120 | 200 | 198 | 198 |
| Both forked answers exactly right /320 | 4 | 12 | 21 | 17 | 17 |
| Incorrectly repeated the opening reply /640 ↓ | 62 | 101 | 67 | 67 | 59 |
| Everyday turns; whole chats /192; /96 | 52; 7 | 62; 11 | 57; 10 | 56; 10 | 57; 10 |
| Controlled turns /672 | 209 | 196 | 205 | 209 | 206 |
| All tool orders /203; both paths /96 | 101; 33 | 96; 37 | 87; 36 | 88; 35 | 88; 35 |
| Both word-problem formats /512 | 421 | 442 | 440 | 439 | 439 |

**What transferred?** The same labeled questions without the auxiliary term did most of the useful work. Adding the teacher improved top position by 32 follow-ups (95% interval +18 to +48, resampling 33 article topics), but **lost 10 exact answers** (−17 to −4). After trimming spaces the difference was −2 (−10 to +6). Direct location labels gave essentially the same result. Compared with the parent the teacher course did find more content too: the reference words appeared without the rival answer in 243 vs 204 follow-ups. Mere mention isn't a correct answer; 152 original replies exceeded ten words, versus three after this course.

**Why the disconnect?** 164 of 640 source tokens already start exactly like the majority answer. In 329 cases removing just the first space makes the same piece; 147 have a different segmentation. For the leading-space group the plain and teacher branches both reached 326 questions. The right position ranked first 36 vs 57 times, yet returned exactly the right string **61 vs 57** times, or 81 each after trimming. The copy head can find “ London” but copying that ID does not emit “London”. In the exact-piece group the teacher got 103 exact replies, in the resegmented group just seven. These groups also differ in content; that is a diagnostic, not proof of cause.

`focus-evidence-{plain,live,sharp}-20261227/step-1024.pt` hashes `3120329eb2d0`, `23a1972b19a4`, `282264ecfe62`; 273 / 339 / 278 s respectively. No retries. Keep these as reading specialists for now. Everyday and tool costs argue against automatically extending them.

**Next tests.** The 2,048 previously prepared user threads/requests are now running on the equation parent, with Waltzer writing intervening replies and LFM3 teaching on the actual thread. 512 updates at 3e-6. Increase the demonstration cap to 48, not a forced stop. The input is ordinary user text, not the benchmark answers.

Also freeze a more direct test: `answer-views.jsonl` `0acdcd8f1858…` (manifest `c37f767fb43a…`). Keep the exact student and teacher sequences above. Transfer the two-way preference to the **public output pieces where the two valid answers first differ**, rather than internal locations. 31 passage pairs share an opening, 50 shared pieces total. None need distinguishing a stop from a word. Verified all labels and native contexts against the previous course. Run the same 0.75 soft and hard comparison; reuse the identical plain control. No forced options, normalization or answer rewriting in the application.

### 07:26 UTC · A shorter public teaching course and a whole-answer alternative

The first longer memory run is halfway through. At 256 updates (`c8d42cbf2af9…`) the tutor produced 972 public paths from 1,024 requests; 52 stopped before the planned final exchange. 396 stopped naturally within 48 native tokens. The rest are **prefixes**, not necessarily complete answers. 42,376 aligned distributions, 45,472 actual demonstration targets, 197,480 teacher inputs, 13,522 tokens from Waltzer writing the earlier replies. 607 seconds, zero overflow retries. These are execution counts, not correctness.

**New ordinary requests.** Too many previous questions warranted long answers. Chose prompts that have a reasonable short answer, without looking at teacher output. Added [Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a), from Databricks contributors ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)). The user text is the original instruction, or the supplied context followed by the instruction. No Dolly assistant responses. Source data stay local.

| New live course | Requests |
|---|---:|
| SmolTalk and related short questions, edits and follow-ups | 1,584 |
| Dolly: familiar concepts / simple explanations | 560 / 64 |
| Dolly: short passage questions / classification | 192 / 320 |
| TinyGSM: one / two steps | 64 / 288 |

A separate classifier looked only at **user questions** (9,043 Smol, 4,192 Dolly, 542 TinyGSM). Excluded long, specialist, ill-defined and advanced problems; capped repeated opening word patterns and excluded numeric wording duplicates against prior arithmetic families. This is a question screen, not proof of clarity. No teacher answer review, filtering, synthetic Python prompts or answer cache. 2,476 single requests and 596 two-turn exchanges, 3,668 distinct normalized messages. Split each category across thirds. Add 1,536 distinct earlier supervised reviews, one service and one reasoning or language row per update. Keep the 768 steps interruptible at every update with named 256-step snapshots.

`short-mentor.jsonl` `984a53442336…`, manifest `a0a847d96831…`, `short-brief.txt` `5b0da4555708…`. Try 3e-6, 48 tokens, 0.6 per live example vs 1 per review, 45% actual public demonstration and 55% aligned forward KL. No loss on a fabricated answer end. This compares a practical recipe, not an isolated change in teacher strength.

**Can Waltzer match a question to a whole reply?** Related: [preference-aligned distillation](https://aclanthology.org/2025.findings-acl.822/), [contrastive prompt-response matching](https://arxiv.org/abs/2603.19294). We have two genuine continuations after an identical opening. Compare the total log probability of assigning both replies to the right questions against swapping them. Divide the difference by two. Compute the teacher's soft preference the same way using its native A/B scores. A fixed bias for a particular answer, length or punctuation cancels; it must respond differently to the questions. This is an auxiliary binary loss, not DPO or a new decoding rule.

Keep the same 10,602 true labels and 29,133 review positions as the location study. The 10,602 pieces of deliberately swapped replies never become imitation targets. All 2,048 switches are distinct and fit within 282 tokens including the answer. Activation checkpointing recomputes one passage at a time during backward to bound memory. Local `match_answers.py` `b3831c77d25e…`, Ruff and ty clean. The question is whether the next-piece experiment leaves enough room to justify this more expensive objective.

[Super-NaturalInstructions](https://github.com/allenai/natural-instructions#license) also has paired [MCScript](https://aclanthology.org/L18-1564/) questions, but task 165 lists the instance license as unknown. Do not mix it into these training courses. Don't treat named train files from a reorganization as proof of the original benchmark split.

### 07:47 UTC · More memory conversations didn't make a better conversationalist

`focus-remind-20261227/step-512.pt` `012489fbce09…`, 51,256 cumulative updates, 1,539 s, 4,534 MiB peak and one recovered FP16 retry. 2,048 requests, 1,684 teacher demonstrations, 784 of those naturally stopped. 61,288 Waltzer tokens, 427,995 native teacher inputs, 74,754 supervised demonstration labels and 85,252 aligned distributions. Mean explicit probability 91.4%.

In the first half, 52/1,024 conversations didn't reach the last question. On the longer second half that was **312/1,024**. A block can include running out of the 64-token student budget. The teacher still scores the reached turn, not the intended later one. KL fell from 2.55 to 2.13 across two *different* mixes, not a held-out loss curve.

Against the aligned equation parent:

- Everyday answers 62 → 59, second answers 21 → 22, whole dialogues 11 → 10. Incorrect repeats fell 34 → 29, but two new unexpected controls and two unterminated turns blocked four follow-ups. When asked about Will and Jo it now answered “Jo” for both names.
- Controlled answers 196 → 193, complete groups 19 → 19, incorrect repeats unchanged at 129. Passage reading 203 → 196. Focus 1,342 → 1,305.
- Both tool paths 37 → 33, complete menu groups 96 → 76 (one fixed, 21 broken). The same word problem correct with and without the numeric-only instruction fell 442 → 421 (one fixed, 22 broken). Ordinary worked answers only fell 487 → 483.

Reject the continuation. A longer answer and lower divergence are not the same as a useful response. Try the shorter public questions separately, not on this child.

### 07:47 UTC · Some evidence for LFM3 when filling arguments

`focus-slots-{fields,plain}-20261227/step-576.pt` (`c9a33e66805a`, `5c641c334f03`) both started at `050e6ec33cd5`, same 576 updates at 4e-6 to 51,320. First supervised loss 0.01949837 on both. Only fields added 1.5 times the conditional loss at the 2,880 argument decisions using 377,339 native LFM3 inputs. 152 vs 98 seconds, peak 4,637 vs 1,340 MiB, zero retries.

| Development | Original assistant | Equation parent | Labels only | + LFM3 fields |
|---|---:|---:|---:|---:|
| Everyday turns; whole chats | 52; 7 | 62; 11 | 61; 11 | 61; 11 |
| Controlled turns; complete groups | 209; 27 | 196; 19 | 198; 18 | 199; 18 |
| Complete menus, two fields /103 | 63 | 62 | 58 | 61 |
| Complete menus, three fields /100 | 38 | 34 | 33 | 41 |
| Both service paths /96 | 33 | 37 | 36 | 36 |
| Premature calls /96 ↓ | 29 | 28 | 12 | 12 |
| Focus /2,304 | 1,291 | 1,342 | 1,339 | 1,352 |
| Signed balances /1,152 | 650 | 963 | 991 | 990 |
| Both word-problem formats /512 | 421 | 442 | 440 | 439 |

The teacher recovered 13 complete menus over label training and lost two (+11/203; paired resampling by request +4 to +19). Example: `bulletin(August, Kent, weather)` became `bulletin(August, Kent, Jazz)`. Nine recoveries were radio cases, four were wildlife; both losses were wildlife. **Not 13 independent domains.** On individual proposals, novel wrong values dropped 104 → 90 while pure ordering errors barely moved (59 → 60). There were 564/812 exact proposals with the teacher, 550 with labels but **566** on the equation parent. The tendency to ask instead of calling comes from the shared curriculum, not specifically the teacher.

Try ordinary extra weight at exactly those same positions, then compare on the [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) **development** conversations. The separate missing-field **test** split stays for after selection.

**Next conversation fork.** Start from the field student and use `turn-assign.jsonl` `05a2bccf8189…` (manifest `8d2797f5f195…`). The earlier 768 authored situations are new to this lineage's 40,320 training presentations since the handoff, though previously tried in siblings. 640 unique situations have two different answers. Show each pair directly and with the frozen earlier student's actual first replies (`f88f9f55d5a4…`, two recorded fallbacks). LFM3 sees the clean information and current question, 255,424 native inputs. Keep the 128 situations where both answers **should** be identical as 512 ordinary supervised turns, not contrasts. Include 4,608 additional reviews, particularly arguments, missing information and arithmetic. 1,280 steps, 7,680 unique prefixes, 9,876 new and 36,930 review targets. These plans are not weights.

### 08:04 UTC · Copying a position, picking a word and actually answering

`focus-wordview-{live,sharp}-20261227/step-1024.pt` (`4b6f7e28562c`, `b1a410800415`) from `050e6ec33cd5`, same evidence examples, reviews and 4e-6 rate as the pointer study, same initial CE 0.70545846. Instead of ranking two source positions, apply the 0.75 conditional term to the first different **reply token** after mixing both output heads. 2,048 decisions with 455,264 native teacher tokens or the corresponding hard choices, 339/276 seconds, 4,639/1,342 MiB, one recovered FP16 retry each.

| 640 changed follow-ups in 320 pairs | Correct source outranks alternative | Best passage position correct | Exact reply | After trim | Both replies exact |
|---|---:|---:|---:|---:|---:|
| Same training, labels alone | 514 | 168 | 177 | 200 | 21 |
| LFM3 on pointer | 543 | 200 | 167 | 198 | 17 |
| LFM3 on reply | 522 | 177 | 170 | 195 | 18 |
| Hard choice on reply | 524 | 178 | 171 | 197 | 20 |

The reply teacher improved the position comparison by eight over ordinary training but **lost seven complete answers** (paired 33-topic resampling −13 to −1). Versus hard choices, −1 (−6 to +3). It returned the same answer across the two different questions 29 times; four pairs were incomplete. In 400 of 640 requests the first normalized word didn't match any accepted beginning. Just 38 got that word but lost the rest after excluding whitespace-only differences. Fixing how it stops will not solve that.

Soft/hard: each 56 everyday turns (19 follow-ups, 10 whole), 207 controlled, 1,290 focus, 964 signed balances. Complete menus 87/88, both service paths 36/35. Word problems correct both ways 437/439. Neither replaces the parent. ARC option text after trimming 35/200 on both and CommonsenseQA 33/200, well below the original assistant (46/58 respectively). No broad semantic win hiding behind the string metric.

### 08:04 UTC · A follow-up should sometimes change the answer and sometimes not

The candidate with the stronger menu results (`c9a33e66805a`) still answered only 5/48 everyday instruction turns correctly. On 14 of its 24 follow-ups in that category it repeated an incorrect answer. Previous repeat penalties also broke legitimate repetitions. Test the whole-answer assignment objective described above on `05a2bccf8189…` at 3e-6 with weight 0.75. Contrast against the same supervised rows, not a different set of conversations. Assignment recomputes four paths separately; the ordinary CE control packs rows in slices, so FP16 arithmetic is not byte-identical across implementations.

Additional, separate training source `revision-balanced.jsonl` `fb5d18eccf70…`:

- Eight writers supplied 384 original JSONL conversations about wording, plans, roles, practical choices, formats, small quantities, personal notes and consequences. Each contains one user request, its short answer and **two independent** follow-ups. No prompt templates or model-specific tokens.
- Screened for duplicate and reserved prompts, fit, distinct follow-up answers and unclear exercise labels. This was an automated screen on the **source data**, not LFM3. It flagged some perfectly solvable questions. Used high-confidence rows plus two manually reviewed wording cases. Fixed 32 per subject, including eight where a follow-up legitimately keeps the earlier answer. Never feed an alternate follow-up or its answer into the other branch.
- Plan 256 updates with recorded openings and another 256 with the student's own earlier replies. Supervise the initial answer once. 1,792 distinct reviews exclude the field lineage, both planned dialogue courses and the short public course's reviews. LFM3 sees the original request, current question and two possible answers in one common randomized order (120,646 input tokens). Only the student must generate freely. No student results yet.

The frozen-history builder `revision_views.py` (`a2056a62028f…`) passed Ruff and ty. Use the same frozen histories in matched comparisons. No need to collect new SGD training examples for this: requiring distinct service, method **and** description from the two evaluation splits leaves just three read-only intents in the training archive, two calendar tasks and one event lookup.

### 08:10 UTC · Argument distributions did more than reweighting, especially across two menu orders

The matched sharp control `focus-slots-sharp-20261227/step-576.pt` (`a95f93ecd76e…`, 96.8 s, 1,340 MiB, zero retries) used the same `field-views.jsonl` `aa30c355d8d4…`, manifest `9364398f3709…` and runner `5449b78f6bad…`. At exactly the same 2,880 decisions, give weight 1.5 to a point mass on the labeled field's value instead of LFM3's distribution. This is **extra weight on the relative choice among arguments**, not on the whole answer.

Hard choices got 90 complete menu requests, compared to plain training's 91 and the teacher's 102. Against hard choices, 14 complete requests improved and two regressed (paired resampling +5 to +20). Of 812 presentations, both got the name right 750 times; the complete calls differed 544 → 564. Unseen values 109 → 90, pure order errors 58 → 60. Focus 1,337 → 1,352. Both got 61 everyday answers, 21 follow-ups and 11 whole conversations. Both solved 439 word problems in both formats.

**External check.** Same 1,413 [SGD development](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) dialogues (`81685ebadbe6…`), 14 services. `dialogue_calls.py` uses the recorded user and assistant history before the first read-only service use. Only literal user arguments, complete operation in order through EXECUTE. Score the next-token argmax at every correct prefix. It must get **all** tokens correct, not just recognize the method. No actual service runs. “Both” reverses the tool menu; “relocated” changes one earlier location but keeps the last exchange fixed and requires *both* calls.

| Development checkpoint | Exact /1,413 | Both menu orders /1,413 | Earlier detail /450 | Relocated /215 | Both orders by arity (1/2/3) |
|---|---:|---:|---:|---:|---:|
| Original assistant | 560 | 464 | 130 | 46 | 277 / 178 / 9 |
| Aligned equations | 555 | 474 | 126 | 41 | 290 / 179 / 5 |
| Fields, plain | 545 | 469 | 122 | 42 | 280 / 183 / 6 |
| Fields, hard | 542 | 462 | 124 | 42 | 278 / 178 / 6 |
| Fields, LFM3 | 553 | 485 | 129 | 44 | 282 / 194 / 9 |

The teacher wins 20 vs loses four **both-orders** examples against plain, 27 vs four against hard. Eight services improve and one declines against either control. Paired resampling of 14 equally weighted services estimates +1.57 percentage points vs plain (95% interval +0.28 to +3.61) and +1.93 vs hard (+0.46 to +4.23). Single-order differences include zero. Against the original, both orders improve by 21 examples but 15 come from Travel, and the service-level interval crosses zero. Only **9/264 three-argument requests** work in both orders. These are development results, not evidence for a reliable general agent. Keep `c9a33e66805a` as the working parent. There is a reason to use LFM3 for argument identity, **not** to let it set when to call.

**Retention experiment to try.** [Task arithmetic](https://arxiv.org/abs/2212.04089) adds a fine-tuning delta to a different checkpoint. [Layer-aware experiments](https://aclanthology.org/2025.findings-emnlp.644/) suggest updates can differ substantially by layer. The field branch and our earlier incorrect-repeat penalty started from the same story student. From that point, the two updates' cosine similarities in the input, shared loop, output and pointer weights are +0.018, +0.001, −0.006 and +0.008. The total including the raw prediction bias looks quite different (+0.862): 62 unused control logits near −9,924 dominate that tensor. Do not treat this as functional similarity.

Try retaining the full field student **plus half the change** made by the earlier penalty relative to the story checkpoint. Compare with simple averaging, keep the 62 reserved rows unchanged on the additive path, and never mix optimizer states. `add_delta.py` (`54dc3172fe61…`) passed Ruff and ty. These are inference candidates, not resumable training checkpoints or evidence that two capabilities automatically add together.

### 08:32 UTC · The dialogue examples helped more than the assignment loss

`focus-assignment-{live,plain}-20261227/step-1280.pt` (`1049ac2686d7`, `11f83974b7e1`), both 52,600 cumulative updates from `c9a33e66805a`. Matched `05a2bccf8189…` data, 3e-6, ordinary hard loss initially 0.171819 vs 0.171786 from separate FP16 slicing. The whole-answer path scored both assignments for Waltzer, recomputed each path for the backward pass and read 255,424 native LFM3 tokens. 931 vs 221 s, 4,633 vs 1,372 MiB peak, neither retried. Mean supervised loss 0.3257 vs 0.3254. No need to infer from loss; we have paired answers.

| Development | Fields parent | Plain examples | Plus LFM3 assignment |
|---|---:|---:|---:|
| Everyday /192 | 61 | 64 | 64 |
| Correct follow-up /96 | 21 | 24 | 24 |
| Both turns /96 | 11 | 12 | 12 |
| Wrong repeats on everyday follow-ups ↓ | 32 | 29 | 29 |
| Controlled /672; complete /192 | 199; 18 | 211; 21 | 211; 21 |
| Wrong controlled repeats ↓ | 134 | 128 | 131 |
| Passage reading /384 | 204 | 204 | 206 |
| Complete menus /203 | 102 | 93 | 94 |
| Both service paths /96 | 36 | 37 | 38 |
| Public services in both orders /1,413 | 485 | 459 | 461 |
| Signed amounts /1,152 | 990 | 984 | 982 |
| Public word problems correct both ways /512 | 439 | 428 | 424 |
| Entire focus panel /2,304 | 1,352 | 1,296 | 1,291 |

The two children agreed on **every everyday right/wrong decision** and produced the same text on 95 of 96 whole dialogues. Versus the parent, four follow-ups gained and one was lost. Dad packed the tent, not the “kit”. A guest likes cream but the host doesn't. It now chose the cheaper pack of notebooks. Yet a correct scarf became a “hugger”. The entire improvement in everyday turns came from follow-ups, with a paired interval of −1 to +7. Weak evidence for the examples and **no measurable benefit for a 4.2× more expensive objective here**. Do not reuse the whole-answer path just because a teacher is available.

**What regressed?** Exact short extracts 100 → 64 (plain) or 65 (assignment) out of 192. Final inventory answers 33 → 17 or 14, with plans attempted 33 → 14 or 11. Arithmetic on the dedicated balance panel barely changed. On SGD the two children got arguments right at least as often given the correct name (805/807 vs 801), but identified the method less often (983/981 vs 1,018). Maintaining one skill score can hide a change in **when the model uses that skill**.

**Next, try a short repair without resetting.** Start from the faster plain child, which still descends from both earlier LFM3 stages. `preserve-abilities.jsonl` `aa3590579da0…` (manifest `ad9aaa75153f…`), 576 updates at 3e-6. Each batch repeats a teacher-aligned pair of signatures, one ask-or-known anchor and one public equation. Add one worked-or-direct numerical example and one short reading/role label from existing training-only archives. Of 3,456 distinct prefixes, 2,304 deliberately rehearse earlier stages, 1,152 are new to this path since the handoff. 28,128 active targets, 288 with a THINK block. Compare 1.5× teacher choice weighting against the same examples without the extra term. In parallel with planning this course, a separate shorter public **live demonstration** trial has started from the field student, not from either dialogue child.

**Reproducibility:** pinned `lfm3-live-20261226/continuations/fields.json` (`6d5ba8ce85b8…`) locally. Each parent, tokenizer, trainer and data digest checked against recorded identities. From the 44,600-update assistant to the field checkpoint: 6,720 updates on 40,320 examples, 259,803 supervised tokens, 4,928 aligned decisions with 556,351 native teacher inputs and 789 logged training seconds. This is the cost of the retained path, not of finding it. No weights, optimizer state or training text in Git.

### 08:54 UTC · A higher reading score from extra abstentions

`focus-simple-20261227/step-256.pt` `06383c6fb278…`, total 51,576. The first 1,024 requests of `short-mentor.jsonl` `984a53442336…` used 386 SmolTalk, 379 Dolly, 123 Smol questions, 117 TinyGSM and 19 everyday-chat examples. Of 198 follow-ups, 172 reached the new question; the other 26 stalled on Waltzer's opening. LFM3 supplied 998 demonstrations, 662 naturally completed within the cap. 6,452 actual prior student tokens, 168,355 teacher input tokens, 38,322 demonstration labels, 36,795 aligned events. 547 s, 4,507 MiB peak, no retries.

At 3e-6 and 0.60 per live example, reading rose **204 → 214**. Correctly answering UNKNOWN went from 57 to 67 but false UNKNOWN from 35 to 41. Correct spans fell 17 → 16, YES/NO combined rose 130 → 131. Only one more correct everyday answer (62), identical success on each follow-up and a new blocked conversation. Controlled 199 → 195; focus 1,352 → 1,320; both service paths 36 → 32. Complete menus 102 → 88, losing 15 while recovering one. Both word-problem formats 439 → 420, losing 20 while recovering one. **Stop this arm here**, with the remaining 512 batches unused and its resumable checkpoint intact.

### 08:54 UTC · A short review can recover calculation without undoing follow-ups

Two continuations of the plain dialogue child `11f83974b7e1`. `focus-integrate-{live,plain}-20261227/step-576.pt` (`e170185d7622`, `5bc6d90ad7a9`), 53,176 cumulative updates. Matched `aa3590579da0…`, same first CE 0.04663205. Teacher/ordinary: 168/91 seconds, 4,636/1,339 MiB, no overflow. LFM3 supplied 3,456 conditional decisions with 427,843 input tokens. It did **not** choose the routing policy.

| Development | Before dialogues | After dialogues | After review | Review + LFM3 |
|---|---:|---:|---:|---:|
| Everyday turns; follow-ups; whole | 61; 21; 11 | 64; 24; 12 | 64; 24; 12 | 64; 24; 12 |
| Controlled turns; whole groups | 199; 18 | 211; 21 | 212; 20 | 213; 20 |
| Final inventories correct /192 | 33 | 17 | 34 | 34 |
| Used working on final inventories /192 | 33 | 14 | 36 | 36 |
| Signed amounts /1,152 | 990 | 984 | 1,002 | 1,003 |
| Complete sign groups /384 | 259 | 255 | 263 | 264 |
| Word problems correct both ways /512 | 439 | 428 | 430 | 432 |
| Exact extract /192 | 100 | 64 | 65 | 65 |
| Exact extract, ignoring only outer space and case | 131 | 135 | 136 | 136 |
| Complete menus /203 | 102 | 93 | 95 | 97 |
| Both service paths /96 | 36 | 37 | 37 | 38 |
| Public methods /1,413 | 1,018 | 983 | 1,003 | 1,008 |
| Public calls /1,413 | 553 | 545 | 542 | 555 |
| Public calls both orders /1,413 | 485 | 459 | 468 | 481 |
| All focus /2,304 | 1,352 | 1,296 | 1,310 | 1,317 |

The two review arms recovered the **same 17 additional ending counts** in aggregate. The extra teacher term recovered 14 public both-order cases over ordinary review, losing one. Seven services improve, one declines (mean by service +0.28 percentage points, [−1.17, +1.28]). A promising pattern on the same development set, not a second independent replication. Relative to the pre-review assistant, 19 more balances [9, 30], 21 more focused answers [4, 39], no net difference in successful everyday follow-ups (one in each direction).

**Diagnosis of the apparent extraction loss:** there were only 12 unique expected strings. 33 of the 35 net losses against the field parent came from two names, `Slate` and `Quartz`, now often returned in lowercase. Before vs after: 15 → 50 case-only errors, 16 → 21 whitespace-only, **61 → 56 actually different text**. Capitalization counts for literal instructions. Don't claim a collapse in understanding, don't change the evaluation, and don't add these names to a training plan.

`lfm3-live-20261226/continuations/integrated.json` (`c441986417e4…`) pins all six stages including the original checkpoint, plans, runner hashes and measured counts. Since handoff: 8,576 updates, 51,456 presentations, 334,737 supervised labels and 8,384 live decisions over 984,194 teacher input tokens. 1,178 logged training seconds on the retained path, two recovered FP16 retries.

**Next, change the timing, not the content.** Compare these two stages against the same 1,856 updates interleaved by relative progress, keeping each stream internally ordered. `turns-with-rehearsal.jsonl` `6905770a314a…`, spec `ef3f947e528c…`, 74,934 supervised labels. Local `weave.py` `1b19841fcd1e…` checks every encoded batch against its original and uses the same decision loss only on maintenance batches. Start from the field student and keep the rate fixed at 3e-6. A second interleaved run uses ordinary CE on both streams. Ruff and ty passed. No selection data in these courses.

### 09:08 UTC · Preserve the useful part of teacher scoring

Added [a decision trainer](scripts/waltzer_assistant/distill_decisions.py) and [the data contract and commands](src/waltzer/docs/assistant-distillation.md#transfer-one-decision). Keep the original exploratory runner with its frozen checkpoints. The tracked study code (`fc85f050d3cd…`) retains ordinary supervised targets and adds LFM3's conditional distribution only at identified answer, operator or argument alternatives. It deliberately omits the teacher's call gate and negative-result methods. Use the same `posttrain` optimizer, atomic cursor, CUDA RNG and loss-scale recovery. Keep six rows in every treatment. Bound student slices to 384 padded positions, reuse teacher scores for overflow, skip the teacher entirely in the zero-weight control. Ruff, ty, guide links and shell examples passed. The revision pair will exercise the two paths and a real continuation at the change of histories.

**Can Waltzer keep the user's formatting without changing the content?** Try one new, deliberately narrow lesson alongside the conversation study. A person copying a sign that says `Summer Social` might need `Summer Social` or `SUMMER SOCIAL`. The two requests are independent. If the student always copies the sign, it solves one request but never both.

Eight independent writers supplied 512 original pairs as training data, not Python prompt generators. Dropped one awkward wording. An automated editor screened the **source statements and labels only**, not the teacher. Kept 46 of the remaining eligible pairs from each writer, by confidence (minimum 0.75), then split within writer with seed 27319529. Entire office and ordering writers held out; from each other writer 40 training and six diagnostic pairs. Two common short answer strings recur across splits (`Saturday`, `March 9`); no full prompt overlap.

- `preserve-forms.jsonl` `a11bfce8041c…` (`293df4832316…`), 240 batches at 4e-6 from one fixed student. Two requests per pair, plus four reviews per update. 480 new utterances, 960 different reviews (including 160 two/three-argument calls), 2,452 new target pieces and 6,619 review pieces. Reviews exclude all steps in the integrated lineage and planned revision study.
- Compare the first piece distinguishing the two requested strings, mapping alternatives by meaning, not ID. Only transfer when the two tokenizers' decoded prefixes **agree byte for byte**: 234 pairs, 468 decisions, 16,704 native teacher tokens. For six other pairs keep all labels but no soft decision. 43 pairs compare stopping now to continuing. One arm adds weight 1.5, the other only has the ordinary labels.
- `turn-surface/panel.jsonl` `970a9370d739…`, provenance `f7ee663bc5ee…`. Report both exact outputs on 36 new pairs from familiar writers and 92 pairs from the two unused writers. This is a new development diagnostic, not part of the final lockbox. Check extraction, unrelated conversations, word problems and both service paths before considering a format gain useful.

### 09:11 UTC · Review at the end or throughout?

`focus-woven-{live,plain}-20261227/step-1856.pt` (`db882c910e0f`, `062f132211a3`), 53,176 cumulative. Both began from the same field parent with identical first CE 0.17178607. One recovered overflow each; 392/305 seconds and peak 4,669/1,372 MiB respectively. `continuations/woven.json` `e5e7959e5023…` records 334,737 labels and 984,194 teacher input tokens since handoff: exactly the same counts as the sequential live run.

| Same 1,856 updates | Sequential plain | Woven plain | Sequential + LFM3 | Woven + LFM3 |
|---|---:|---:|---:|---:|
| Everyday turns; follow-ups; whole | 64; 24; 12 | 64; 24; 12 | 64; 24; 12 | 64; 24; 12 |
| Controlled turns; whole groups | 212; 20 | 213; 22 | 213; 20 | 210; 20 |
| Final inventories /192 | 34 | 27 | 34 | 27 |
| Signed amounts /1,152 | 1,002 | 990 | 1,003 | 993 |
| Both word-problem formats /512 | 430 | 428 | 432 | 430 |
| Reading /384 | 206 | 203 | 206 | 203 |
| Both service paths /96 | 37 | 37 | 38 | 37 |
| All four menu orders /203 | 95 | 93 | 97 | 94 |
| Public calls exact in both orders /1,413 | 468 | 462 | 481 | 470 |

Within the woven pair, LFM3 recovered eight public calls over the control, losing none. But compared with **ending** on that review it recovered two and lost 13, across eight declining services and one improving. It also lost ten signed amounts [−17, −4]. The one clear benefit of weaving was two fewer repeated replies on everyday conversations, without more correct answers. Use `e170185d7622` as the existing parent for the revision study, keeping both optimizer and RNG. This is a result about these short schedules, not a general rule against interleaving.

### 09:20 UTC · Would a change of request teach it to stop copying its last reply?

`revision-shared.jsonl` `7afcb713bb6c…` (`461e52bc1311…`) from `e170185d7622`. 256 opening questions, two independent continuations for each. 255 usable opening replies from Waltzer, 201 different from the source string, one recorded substitute for an invalid turn. Kept all 201 mismatches. Repeating the opening was legitimately correct for 64 of the 512 ordinary follow-ups, 60 of 512 after replacing the history. Total 3,072 examples, 2,962 distinct prefixes, 16,077 supervised tokens. For 21 situations the two allowed replies shared an initial token sequence, so transferring only the first token would not have distinguished them.

`policy-revise-{live,labels}-20261227/step-512.pt` (`962db6404231`, `b8face4621df`). Same first CE 0.57022691, two recovered FP16 overflows each, 53,688 cumulative updates. The live arm added weight 0.75 on 1,024 decisions, using 120,646 LFM3 input tokens; 112 seconds/4,637 MiB vs 87 seconds/1,340 MiB. **Real restart**: at update 256, snapshot `3f7a1f1d2cad…` pointed to byte 1,661,143, the exact boundary of the student-history phase. Relaunched with `--steps 512`; both consumed the entire 3,434,205-byte file. Matched manifest, parent, trainer digest and recorded teacher exposure.

| Development | Integrated | Revision labels | Revision + LFM3 |
|---|---:|---:|---:|
| Everyday turns; follow-ups; whole | 64; 24; 12 | 62; 23; 12 | 64; 24; 12 |
| Wrong everyday repeats | 31 | 35 | 33 |
| Controlled turns; whole groups | 213; 20 | 215; 20 | 218; 18 |
| Wrong controlled repeats | 129 | 138 | 135 |
| Final inventories /192 | 34 | 18 | 14 |
| Signed amounts /1,152 | 1,003 | 990 | 989 |
| Both word-problem formats /512 | 432 | 431 | 429 |
| Complete menus /203 | 97 | 89 | 92 |
| Both service paths /96 | 38 | 39 | 39 |
| Public calls exact in both orders /1,413 | 481 | 466 | 463 |
| Short extractions exact /192 | 65 | 83 | 84 |
| Same extracts ignoring case and whitespace | 136 | 134 | 131 |

**Don't promote either.** On the same controlled pair both students ran to the 64-token cap twice and blocked another four turns. The teacher arm did learn to emit more exact strings, but did not improve everyday follow-ups or choosing the right text. It lost 36 public calls while recovering 18, spread over nine declining and three improving services. Working was attempted for just 12 final inventories versus 36. This is the second conversation lesson to impair when Waltzer uses arithmetic. Try precision formatting separately from the integrated parent, not downstream of this change.

**Next independent training path.** Revisit the 46,136-update dialogue student `59c263c62135…`. It completed 31 controlled groups instead of the integrated student's 20 and repeated itself less, but solved just 76 complete menus, including only 22/100 with three arguments. Keep that student and its optimizer. Apply the same two positive lessons (`equation-public.jsonl`, `field-views.jsonl`) at their original rates and decision weights using the tracked runner. Of 6,144 equation-course rows, 1,105 repeat prefixes from `preserve-exposure.jsonl`, including 768 new-task positions, not just reviews. All 3,456 field-course rows are different from both earlier stages. None of the three plans contains an exact prompt from the new formatting panel. This tests a shorter route, not a pure controlled change to a single variable.

### 09:27 UTC · Better at copying the whole phrase, still not at transforming it

`policy-exact-{live,labels}-20261227/step-240.pt` (`0fb1240f36db`, `ace2cffa638c`), both from `e170185d7622` to 53,416 cumulative, same first supervised CE 0.93454003. Live 49 seconds/4,637 MiB/two retries, ordinary 41 seconds/1,339 MiB/one retry. Both consumed all 1,231,512 plan bytes. The live arm used all 468 decisions including 86 stop/continue choices. Six pairs had no shared text boundary and still learned from the reference.

| Held-out instruction development | Original | Integrated | Labels | + LFM3 |
|---|---:|---:|---:|---:|
| Literal answers /256 | 25 | 48 | 64 | 63 |
| Answer occurs verbatim in request /187 | 25 | 48 | 63 | 62 |
| Must produce a different string /69 | 0 | 0 | 1 | 1 |
| Both instructions, familiar writers /36 | 0 | 0 | 1 | 1 |
| Both instructions, unused writers /92 | 2 | 5 | 6 | 7 |
| Same output for both requests /128 | 37 | 58 | 61 | 57 |
| Invalid /256 | 14 | 3 | 2 | 2 |

For example, `Garden` became `Garden veggie pizza`. A balance of `$86.20` became `86.20` on request, instead of `62`. But exactly one of the 69 answers that **wasn't** in the request succeeded on either treatment: adding `@` to a handle. No student got both instructions right on any of eight capitalization-only pairs. The teacher gained 15 exact answers over the integrated student [6, 24] but only three whole pairs [−2, 8], resampling whole situations within writer. The two treatments returned identical strings on 239 of 256 turns, and disagreed on correctness on only three. Evidence for the examples, not for LFM3 on this choice.

**Cost elsewhere.** Both went 64 → 60 everyday, 24 → 22 follow-ups, 12 → 13 whole chats, with the same new control failure. Controlled accuracy fell from 213 to 202 and signed balances 1,003 → 975 (no sign group improved). Both word-problem formats 432 → 420/421 for labels/teacher. In the separate 192 short extraction tasks, literal answers rose 65 → 74/73 while case- and whitespace-insensitive answers fell 136 → 132/131.

The original reason to protect routing was borne out. On public service dialogues the teacher child filled arguments correctly given the name more often (807 → 825), **but picked the method less often** (1,008 → 918). Both-order calls 481 → 428: 61 lost, eight gained, 11 services worse and none better. Ordinary training also fell to 436. Keep the integrated parent. A clean label-copy task is not a substitute for chat and tool rehearsal.

### 09:39 UTC · Shorter LFM3 path restored menus and kept its dialogue strengths, but not every skill

Reused `59c263c62135…`. With the tracked decision trainer, `policy-rebuild-equation-20261227/step-1024.pt` `bda1f0b3d1df…` reached 47,160 updates and `policy-rebuild-fields-20261227/step-576.pt` `47587c8b89aa…` reached 47,736. 205 and 146 seconds, 4,638 and 4,637 MiB, zero retries, both exact file cursors. Verified each recorded parent, plan, sidecar, runner, tokenizer and teacher digest.

`continuations/shorter.json` `c011c91319d7…` includes the earlier 1,536-step dialogue course. From the 44,600-update assistant: **3,136 updates**, 18,816 rows, 17,711 distinct prefixes, 128,669 supervised targets, 886,009 native teacher tokens, 8,984 aligned distribution events and 4,928 conditional decisions. 765 logged training seconds including the first stage, vs 1,178 on the integrated route.

| Development | Dialogue parent | + equation course | + field course | Integrated |
|---|---:|---:|---:|---:|
| Everyday turns; follow-ups; whole | 61; 25; 13 | 64; 26; 13 | 65; 26; 13 | 64; 24; 12 |
| Wrong everyday repeats | 31 | 29 | 29 | 31 |
| Controlled turns; whole groups | 211; 31 | 215; 31 | 203; 22 | 213; 20 |
| Reading; false UNKNOWN | 202; 50 | 197; 51 | 195; 48 | 206; 35 |
| Matched instruction answers /256 | 42 | 36 | 34 | 48 |
| Signed amounts /1,152 | 960 | 954 | 1,000 | 1,003 |
| Both word-problem formats /512 | 416 | 429 | 424 | 432 |
| Three-field menus, all four orders /100 | 22 | 31 | 39 | 36 |
| Complete menus /203 | 76 | 89 | 97 | 97 |
| Both service paths /96 | 38 | 34 | 37 | 38 |
| Premature actions /96 | 20 | 34 | 11 | 14 |
| Public calls exact in both orders /1,413 | 377 | 424 | 443 | 481 |

The shorter option recovered 27 complete menus and lost six. Both-order public calls rose by 66 (91 gains, 25 losses). Still 38 behind the integrated option: 11 of 14 services worse, one better. Three controlled replies failed to finish correctly, blocking six subsequent turns. The 26 vs 24 correct everyday follow-ups come from three improvements and one regression [−2, +6]. Not enough evidence to prefer its incomplete requests, more frequent abstention or weaker reading. **Keep the integrated option ahead for now.** All three short-path checkpoints solved zero of 69 literal edits where the required answer was absent from the message.

**Final development comparisons.** Run the planned midpoint and additive anti-repeat comparisons, the field/earlier-dialogue midpoint, and one 50:50 average of the two complete routes above. These last two routes have exactly the same number of correct menus but disagree on 12 requests. Does averaging preserve the short route's conversation strengths without its cost to tool calls? The averages are for inference only. Also give the earlier eight-piece on-policy LFM3 branch (`ddaa8c9da1bf…`, 14 whole dialogues but four broken replies) the already frozen 576-update review at its original 3e-6 and 1.5 weight. No changes to the decoding policy or final tests.

### 09:45 UTC · Suppressing an echo rarely fixes the follow-up

Two read-only FP32 combinations of the field and negative-example branches. `blend-slots-anti-20261227/midpoint.pt` `ce14dc15a1d0…` is their 50:50 average. `blend-slots-correction-20261227/residual.pt` `232b2ca789dd…` retains all the field weights and adds half of the negative-example update since their common story ancestor, leaving reserved rows unchanged. Neither has an optimizer or a training cursor.

| Development | Field | Average | Add half update |
|---|---:|---:|---:|
| Everyday turns; follow-ups; whole | 61; 21; 11 | 63; 23; 12 | 62; 23; 12 |
| Wrong everyday repeats | 32 | 29 | 30 |
| Wrong controlled repeats | 134 | 118 | 112 |
| Controlled turns; whole groups | 199; 18 | 202; 15 | 207; 16 |
| Reading /384 | 204 | 194 | 193 |
| Signed amounts; complete groups | 990; 259 | 995; 261 | 1,008; 269 |
| Both word-problem formats /512 | 439 | 417 | 430 |
| Both service paths /96 | 36 | 40 | 34 |
| All four menu orders /203 | 102 | 92 | 94 |
| Public calls exact in both orders /1,413 | 485 | 459 | 467 |

The midpoint broke six existing everyday echoes, the additive treatment five. Each produced only **one** correct new answer from those broken echoes. Each introduced three new wrong repeats. The additive update did solve ten more complete sign groups without losing one, but cost eight menu groups, 18 public calls, eleven reading answers and two complete controlled groups. Neither displaces the integrated student. On the evidence check the average preferred the correct passage location on 497/640 questions, put it first on 139, answered exactly on 134. Changing the preferred location alone would not have answered the question.

**Last paired recovery question.** The short-route 47,160-update student lost nine complete controlled groups during the field-only course. Rather than chain more updates onto that decline, take `bda1f0b3d1df…` itself through the 576-step combined review instead. Same review as the eight-piece branch. 2,843/3,456 review prefixes new to the short route, 613 repeated. Compare before and after, keeping both students regardless of outcome. This tests the whole review recipe: the examples and learning rate both differ from the field-only continuation.

### 09:52 UTC · Can the midpoint keep both routes' correct calls?

Both remaining combinations used the same FP32 midpoint method as above. No training examples or test sets involved in building either checkpoint.

| Development | Field + early dialogue `696575da7255…` | Integrated + short `8b1a1cf8c839…` | Integrated |
|---|---:|---:|---:|
| Everyday turns; follow-ups; whole | 64; 23; 11 | 63; 23; 11 | 64; 24; 12 |
| Wrong everyday repeats | 33 | 29 | 31 |
| Controlled turns; whole groups | 205; 24 | 209; 19 | 213; 20 |
| Malformed; later turns blocked | 2; 4 | 1; 2 | 0; 0 |
| Reading; false UNKNOWN | 208; 40 | 208; 42 | 206; 35 |
| Signed amounts; complete groups | 980; 251 | 999; 261 | 1,003; 264 |
| Both word-problem formats | 431 | 429 | 432 |
| Both service paths; premature | 39; 15 | 40; 12 | 38; 14 |
| Complete menus | 88 | 99 | 97 |
| Public calls exact in both orders | 438 | 467 | 481 |

The second average retained all **91** menus both parents got right, four of each parent's six unique wins and none of the 100 neither solved. A real advantage on these examples, but only two groups over each parent. On the larger service set it gained nine and lost 23 relative to integrated. Only one of 14 services improved, eight declined. Four everyday echoes disappeared without a single new correct answer on those questions. The average's 42/256 literal instruction answers included six whole pairs but no transformations. Both blends lag the trained model on keeping a conversation going, so keep `e170185d7622…` as the development leader.

### 09:59 UTC · Recovering a student trained on its own dialogue history

`policy-paired-recover-20261227/step-576.pt` `8b1c4cb88742…` grew from `ddaa8c9da1bf…` to 51,064 total updates. Same frozen `preserve-abilities.jsonl` used by the integrated student: 3,456 choices conditioned on 427,843 LFM3 input tokens, 3e-6 rate and 1.5 decision weight. Full 5,616,266-byte plan consumed in 170.5 training seconds; no retries, 4,636 MiB peak.

The review repaired three of the four broken everyday replies, but not the token-limit failure. It lost one follow-up and one whole conversation (62→61 turns, 25→24 follow-ups, 14→13 whole). On the controlled histories, 195→214 turns and 16→23 complete groups with no previously complete group lost. Arithmetic contributed 14 of those 19 new correct turns. Two broken responses still blocked four later turns. Literal instructions slipped 50→46/256.

**Rehearsal helped the student apply the right tool again.** Complete menus 73→99 (+27/−1), both service paths 32→39, public calls correct in both orders 365→427 (+82/−20). Correct public method names went 838→936 while the correct-argument count given the method stayed at 807. Relative to the integrated course it still lost 54 both-order calls, with 11 services worse and only one better. Also 393 vs 432/512 word problems correct both ways; on 40 it failed where integrated succeeded, with only one reverse case. Its stronger 1,342 vs 1,317 development total on the familiar 2,304-item panel would have pointed us the wrong way for transfer. Keep as an interesting alternate, not the general assistant.

### 10:04 UTC · Selection locked before opening confirmation results

**Use `trained-models/waltzer/assistant-think-20261225/focus-integrate-live-20261227/step-576.pt`**, SHA-256 `e170185d7622f818b56c6c688cb86f36fcc7d8e75000dca32aafee40c7b3c60c`. This is a real optimizer checkpoint at 53,176 cumulative updates, not the average or just the newest snapshot. Retain the previous `focus-tool-direct/step-6000.pt` `3f7d22de501c…` at 44,600 for comparison. No change to chat defaults. No reselection or further teaching on the basis of confirmation scores.

Last challenger `policy-rebuild-balanced-20261227/step-576.pt` `1216604479c9…` used 170.46 seconds, 4,636 MiB, zero retries, the full same review with 3,456 decisions and the same 47,736 total updates as its field-only sibling. It improved on its equation parent in complete menus (89→99), both service paths (34→40), signed amounts (954→990) and public calls correct twice (424→435). It gave up one everyday dialogue, ending on 64 turns, 25 follow-ups, 12 whole, 27 wrong echoes. A useful cheaper recipe: 17,098 distinct prefixes since handoff. Its 29 vs 20 complete controlled groups over integrated look compelling until split: **eight of the nine extra were single-turn arithmetic pairs**. On the four actual multi-turn families it finished four groups vs three, with 73 vs 76 correct follow-ups. Both got 12 whole everyday dialogues. The shorter one had a malformed reply and two blocked turns, 52 vs 35 false UNKNOWN, 34 vs 48 exact instruction answers, 431 vs 432 paired word problems and 435 vs 481 both-order public calls (17 gains and 63 losses). Fewer echoes did not translate to more complete conversations. Prefer the broader transfer and consistency of integrated.

**What survived from the night.** Six stages from the original assistant: mixed supervised rehearsal (3,072), bAbI turns with rehearsal (2,048), LFM3 operation choice inside equations (1,024), LFM3 field assignment (576), ordinary conversation with rehearsal (1,280), combined teacher review (576). The retained path added 8,576 updates, 51,456 example presentations, 334,737 supervised target tokens and 8,384 live decisions over 984,194 native LFM3 tokens. Checkpoint, teacher, tokenizer, inputs and per-stage identities in local `continuations/integrated.json` `c441986417e4…`. 1,178 logged training seconds on this path. This is a *mixed* recipe, not evidence that distilling the entire next-token distribution would do the same thing.

Across all alternatives `continuations/trials.json` `e5a712b730c2…` reconciles 64 completed training endpoints with their immutable snapshots, parents and progress. 64,824 optimizer updates, 380,288 presentations, 30 numerical retries, 22,790 seconds of recorded training, excluding setup, evaluation, weights-only combinations and the abandoned unsaved OOM. Do not add these updates to one model's age.

**Confirmation protocol.** Compare just the original and selected students on reserved two-turn conversations (greedy and the actual chat sampler with seeds 12345, 25981, 40882), blind A/B inspection of sampled replies to 64 public user threads, and first-two-turn CoQA validation with the model's own history. Reuse earlier frozen focus and public service checks as retention diagnostics, not fresh evidence. No real service runs. Report limitations and failures even if they contradict development selection.

### 10:09 UTC · Confirmation: little evidence of better conversation

Only the two frozen checkpoints from `d18028a3ac`. First look at these 48 everyday dialogues, 12 per topic. Every follow-up uses the model's own answer. Exact means the requested response, including case and format. The three seeds repeat the **same 48 conversations**, not 144 independent ones. For the intervals, average seeds within each conversation and resample whole conversations within topic.

| Held back | Original | Integrated | Paired change, 95% interval per 48 dialogues |
|---|---:|---:|---:|
| Greedy, correct turns /96 | 24 | 25 | +1 [−5, +7] |
| Greedy, correct follow-ups /48 | 9 | 8 | −1 [−5, +3] |
| Greedy, both correct /48 | 4 | 5 | +1 [−2, +4] |
| Chat sampler, correct turns /288 across three seeds | 68 | 77 | +3.0 [−2.7, +8.7] |
| Chat sampler, correct follow-ups /144 | 28 | 32 | +1.3 [−2.3, +4.7] |
| Chat sampler, both correct /144 | 6 | 10 | +1.3 [−1, +4] |
| Chat sampler, wrong repeats /144 | 19 | 21 | +0.7 [−3, +4] |

The selected model finished more conversations on each sampled pass (2→3, 4→5, 0→2), but the difference is small and uncertain. Zero failed generations on either side. **No convincing gain in staying on topic or avoiding repeats.** In greedy mode both models named the right pair of red socks. When a second blue sock was added the original said YES, integrated said NO to whether all four could now be paired. When a reviewer kept a mistakenly delivered soft pillow, integrated correctly answered “soft” on both questions. Exact repeats are sometimes useful.

**Open chat.** Sampled normal OpenAssistant user messages, 64 threads, 80 turns, seed 383001, no answer key. Blinded checkpoint identity independently by thread (32 on each side). Four automated graders, each responsible for one disjoint group of 16 threads, one paired assessment per turn. Both replies could score zero. This is a qualitative screen, not human preference data or a benchmark of the teacher. Local `open-users/paired-ratings.json` `264b7aed032d…` contains the order, grades and reasons.

| Grade | Original | Integrated |
|---|---:|---:|
| Actually useful | 0 | 3 |
| Partly helpful | 4 | 3 |
| Wrong, unhelpful or missing | 76 | 74 |

Five improvements, three regressions and 72 ties. **All 16 natural follow-ups scored zero for both models.** All three top marks for integrated were short choices: “Yes.” about airflow for plants, “Kilogram” among three length units, and a requested preference between two bears. That last one is subjective. Neither could identify the first US president. The new model returned all 80 replies, the original hit its generation limit once. Median whitespace-separated length on successful replies fell from 22 to 7.5 words. Shorter is not the same as more correct.

**Why the mix matters.** Decoded every masked target in the *retained six stages only*, separating calls and removing THINK spans and control tokens. Counts reconciled with the six plans and 334,737 supervised tokens. Of 51,456 presentations, 10,473 were calls. Of the 40,983 visible text answers, **32,091 were one word, 37,843 were one to three words (92.3%), and only 17 exceeded ten words**. Seven of those 17 included a prior user turn. Overall 5,204 targets contained THINK and 12,473 inputs had multiple user turns. Many opportunities to practise a tool, number or short label, almost none to explain an answer. This does not isolate a cause or imply a model-size ceiling. The next comparison needs to measure the full-answer distribution, not just how many chats are in the input.

### 10:11 UTC · Reading improved mostly at the opening. The service gain was concentrated on one question.

**New CoQA confirmation.** 283 validation stories after deduplication (95 CNN, 94 Gutenberg, 94 Wikipedia), first two questions per story, one reference each. For the second turn the model saw its own first answer. Not the official multi-reference benchmark. Resampled whole stories within source. Local panel `cbed324b0b00…`.

| Metric | Original | Integrated | Paired change [95% interval] |
|---|---:|---:|---:|
| Literal answers /566 | 22 | 47 | +25 [14, 37] |
| Outer whitespace ignored /566 | 39 | 54 | +15 |
| Normalized /566 | 79 | 94 | +15 [−2, 32] |
| Normalized first /283 | 37 | 54 | +17 |
| Normalized follow-up /283 | 42 | 40 | −2 [−15, 11] |
| Normalized both /283 | 7 | 14 | +7 [0, 14] |
| Mean token F1, points | 22.99 | 25.75 | +2.76 [−0.59, 6.06] |

Ten of the 25 extra exact answers disappear just by trimming the edges. After normalization the new model gained 26 openings and lost nine. On the second question it gained 20 but lost 22. Wrong verbatim echoes on the second turn rose from 50 to 53. A better chance of getting the first detail, not reliable use of the next one.

**Previously frozen retention panels.** The 864-question focus check improved 330→350, but malformed answers rose 15→19. Text 56→67/216, quantities 108→110/216, service decisions 166→173/432. Initial quantity 32→35/36, intermediate 9→3, final 3→2: very different from familiar signed amounts. On 72 simulated services direct calls improved 36→41 and direct end-to-end results 27→30. Premature attempts at missing information fell 69→57; only four correct clarification questions, three complete clarified paths and **3/72 correct on both paths**, up from two. Nothing was dispatched.

**Public Schema-Guided Dialogue, 632 requests.** These are two independently scored decisions. The later call is given the recorded clarification and value, not evidence that the first reply succeeded. Both must be correct for a paired success.

| Measure | Original | Integrated |
|---|---:|---:|
| Correct missing-field question | 103 | 155 |
| Named the correct field, paraphrases allowed | 115 | 155 |
| Premature attempts, including malformed | 280 | 253 |
| Correct call with value supplied | 255 | 249 |
| Both correct | 51 | 87 |
| Both, excluding two known normalized overlaps /630 | 50 | 86 |

**All 45 newly correct pairs asked “Which location?”** Nine other pairs regressed. Paired change +36 [22, 50], but location accounts for 329/632 items and moves 42→80. On the remaining 303 it goes 9→7. Outside location and city neither assistant asked the correct question even once in 237 attempts. By tool arity, both decisions correct went 41→77/348 for one field, stayed 10/127 for two and 0/157 for three. This is not a general clarification win.

Checked the retained plans, not just the final scores. 10,473 calls used 696 distinct method names. No exact target method overlap with these 632 public calls **in the six added stages**. Among 3,291 visible question targets with menus, “Which location?” occurred three times, “Which city?” six, and the other 11 required strings never occurred. This rules out simply replaying many copies of these two exact questions overnight, not exposure before the handoff or a preference for familiar field words.

### 10:17 UTC · Two follow-up diagnostics with both models frozen

These are post-hoc interventions on the already reported cases, not additional independent evidence or a model selection pass. Local runner `history_schema.py` `3c02da65bc86…`. Independent output hashes `958d04d3b88f…` and `62f769f8189d…`.

**Does a bad first answer explain the next mistake?** Replaced just the previous assistant message with CoQA's reference first answer, then generated the second. Its own reference was never in the prompt. On integrated, that changed 140/283 responses. Echoes fell 58→28, but normalized successes moved only 40→45 (12 gains, seven losses, change interval −3 to +13). Original moved 42→48. Among 228 selected-model histories with a nonempty wrong opening and a different second target, 26→31. Even clean histories leave most answers wrong. The first mistake matters, but correcting it is not sufficient.

**Does changing only the field label break tool use?** For every one of the 329 public `location` cases, changed that parameter in *every* matching tool, not just the correct method. Same requests, descriptions, argument order, recorded clarification, answer and values. No alias collisions. Measured each side separately. The original, place, area and site are one-token fields in these questions. `search_location` is three.

| Field | Retained exact question targets | Original exact asks | Integrated exact asks | Integrated exact calls once supplied | Integrated both |
|---|---:|---:|---:|---:|---:|
| location | 3 | 83 | 134 | 192 | 80 |
| place | 0 | 0 | 0 | 174 | 0 |
| area | 61 | 13 | 33 | 179 | 14 |
| site | 229 | 170 | 197 | 186 | 119 |
| search_location | 0 | 0 | 0 | 200 | 0 |

Neither model named the requested field on all variants even once. But integrated made the correct call *after the value was supplied* on every version of 162 requests vs 155 originally. Strict schema fidelity is not the same as a human understanding the question. With `place`, integrated still said “Which location?” 128 times. Allowing any of the five labels in “Which …?” or “Which … do you mean?” and still requiring the right call yielded 75/329 for `place` and 33/329 robust across all five names (original 19). This loose diagnostic excludes “Which city?” and can overcredit imprecise questions. The behavior depends on the field vocabulary, not merely how many subwords it takes.

**Last arithmetic diagnostic.** Compare these same two students on the existing public SVAMP test stories, given the expression vs inferring it from English. Also use the 217 verified one-operation examples with the original named and opaque menus in both orders. These cases were used with earlier models and are not a new independent test. Use the current THINK-capable decoder, credit commutative argument order only where valid, and never run an expression or dispatch a tool.

### 10:22 UTC · The signed-amount gain did not generalize to SVAMP stories

Ran the earlier [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP/tree/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef) test split with the current THINK-capable greedy decoder. No complete normalized story from either SVAMP split occurred inside the 70,477 user-message presentations in the six retained stages, even with digits masked. This says nothing about pretraining, related story structures or earlier exposure. Local `natural_arithmetic.py` `09254f89f214…` reused the original question wording, menus and aliases; scores `4db31d9f078c…` and `242662681c2e…`. No tools or dataset expressions executed. Only a correct proposed action received its static result.

| Public diagnostic | Original | Integrated |
|---|---:|---:|
| Number from the story /300 | 45 | 33 |
| Number given the equation /300 | 135 | 138 |
| One operation, direct from the story /217 | 43 | 30 |
| One operation, named calculator, initial order /217 | 57 | 52 |
| Same, both orders /217 | 34 | 31 |
| Opaque calculator aliases, initial order /217 | 40 | 34 |
| Same, both orders /217 | 14 | 10 |
| Both names and both orders /217 | 12 | 7 |

The story regression is real on this set: two gains, 14 losses, paired difference −12 [−20, −5] resampling by operation. On 12 of those losses the student could still calculate the supplied equation. For example, when two children were initially on a bus and the new total was ten, it answered `10` to how many more, but `8` given `10 - 2`. Both returned plain digits nearly every time (299 and 296/300). Not a formatting artefact.

For 50 cases with both required operands at most 20 **plus distractors**, the new model got 50/50 supplied equations, 6/50 stories. With readable calculators it selected the right method 35 times, the right operands in the right order (or a legal commutation) nine times and both six times. Every correct call produced the correct final answer. **The main gap here is turning the story into the right calculation.** Do not mistake the strong in-distribution balance score for general arithmetic reasoning or replace the original default on that basis.

As a retrospective diagnosis, trace the public **development** partition through the six saved stages and the matched label-only or live alternatives. No additional training or selection, no intermediate models on the 300 questions. The equation-only control used a different teacher-side prompt plan but all 2,048 student tasks and 4,096 rehearsal rows were equal. The assignment comparison, unlike the other three, changes batch layout as well as loss; interpret as a recipe contrast.

### 10:33 UTC · Where the regression started and what to try next

Traced all six retained stages and four alternatives on SVAMP **development** (700 stories, 544 eligible for the calculator). The calculator columns require the right method, operands, argument order where relevant, and the correct final answer after receiving a recorded result. A “wrong input number” means the *wrong* answer exactly matches a whole numeral in the story. It does not identify which network component produced it.

| Saved stage | Story /700 | Supplied equation /700 | Wrong input number /700 | Named calculator /544 | Both menu orders /544 |
|---|---:|---:|---:|---:|---:|
| Original | 110 | 373 | 102 | 140 | 102 |
| Mixed supervised review | 99 | 368 | 150 | 134 | 89 |
| bAbI turns | 107 | 367 | 134 | 139 | 95 |
| Equation + LFM3 | 109 | 362 | 131 | 138 | 92 |
| Tool fields + LFM3 | 103 | 366 | 160 | 126 | 85 |
| Conversation | 97 | 368 | 158 | 129 | 86 |
| Combined review + LFM3 | 100 | 370 | 141 | 131 | 88 |

The largest increase in wrong numbers already in the question came **before any LFM3 stage on this path** (+48). The field course added another 29, and the final review removed 17 net. Across the path the increase was 39 [23, 56]. On the separate 300 test items it went 52→62. This pattern accounts for six of 14 lost test answers, not all. Whole calculator successes in both orders fell 14 on development [−26, −2].

**Matched controls.** Given the same student examples, adding the LFM3 distribution at the operator, field and combined-review stages shifted story accuracy by −2, 0 and 0 out of 700. Each shifted complete calculator successes in both orders by +1/544. The field-only supervised alternative already made 159 wrong input-number answers vs 160 with LFM3. The assignment recipe with an extra teacher comparison got 91 vs 97 stories, with a different batch layout. These are separate comparisons at the same parents, not a full teacher-free replay. They point to the lesson mix rather than a single damaging teacher update. No change to the locked selection.

**What to try next.** All 2,624 visible equations in the retained operator and combined-review tasks supplied exactly two numbers. Both were needed, neither exceeded 32. Only 158 put the operands of subtraction or division in the opposite order. There was no need to identify an irrelevant quantity. On 112 of the 217 public one-step test problems the reader had to do just that.

1. Teach **which two numbers matter**, not just the sign. Use public stories with extra quantities. Pair the same facts with different questions and different required arguments. Require the right answer on both versions. Keep some previously solved calculator calls in each review.
2. Balance missing-field names and rename them during training. Score on unseen names, including compound ones. Separate giving a useful clarification from spelling the exact schema key.
3. Budget for **complete responses** and follow-ups, not just prompt counts. Use real multi-turn prompts with ordinary short explanations, with the teacher seeing the student's previous answer. Compare against identical supervised examples. Keep one-word tasks where the user actually asked for them. Use a new blind set before making any change to the default.

**Local handoff.** The original remains runnable with the usual no-argument chat command. To try the selected branch without changing it:

```sh
uv run --locked python scripts/waltzer_assistant/chat.py \
  trained-models/waltzer/assistant-think-20261225/focus-integrate-live-20261227/step-576.pt
```

Under `trained-models/waltzer/lfm3-live-20261226/continuations/`, `confirmation.json` `d1557320acfb…` links both optimizer checkpoints, chat commands and 20 model-specific result files. `arithmetic-attribution.json` `4b12626c2b5c…` links the 11 frozen development traces, intervals and scorer versions. Raw prompts, weights, optimizer state and per-example outputs stay local. The training and evaluation scope exited; no remote machines or real tool executions were involved.

## 27 December · Can complete LFM3 conversations teach Waltzer to reason?

### 10:51 UTC · A new continuation, not more of last night's course

**Question.** The previous open chat comparison showed little improvement. It never gave Waltzer a sustained diet of the larger model's own conversations. What changes if LFM3 supplies the *entire* target, including the reasoning, on real user requests?

Keep `focus-tool-direct/step-6000.pt` (`3f7d22de501c…`, 44,600 cumulative updates, 10B base) intact. Continue its weights, AdamW moments and loss scaler in `conversation-lfm3-20261227`. The earlier integrated child is a different experiment. Local RTX 2080, window ending 13:50 UTC. No rental. No student-written training responses, target rewriting, teacher grading, short-answer requests or rehearsal in this comparison. Stopped the initial answer-only generation at zero published examples and zero student updates. Restarted with both spans in a new format and directory.

**Source.** `conversation-20261227/train.jsonl`, SHA-256 `8dd38ebbd9d9d128b5fcebb8af288f7f0c9f0d0e010366d58550852f805e9818`. The [packer](scripts/waltzer_assistant/conversation_pack.py) pins one English WildChat-1M shard, reviewed human English OpenAssistant 2 training trees and standalone Dolly instructions. It takes one request per conversation and its intact earlier messages, never the source answer to that request. Only the new teacher turn gets gradients. Disjoint roots and normalized user requests, prior reserved inputs excluded. No additional privacy scrub.

| Split | WildChat | OpenAssistant | Dolly | Total | Follow-ups |
|---|---:|---:|---:|---:|---:|
| Teaching pool | 19,024 | 3,567 | 1,189 | 23,780 | 9,512 |
| Development | 80 | 15 | 5 | 100 | 50 |
| Blind comparison | 80 | 15 | 5 | 100 | 50 |

Pool size is **not** the number trained. Frozen 20-request blocks hold source and follow-up mix fixed before any generation. Blind comparisons judge the assistant's eventual answers, both with supplied context and with its own earlier replies. Keep incomplete generations in the denominator. The teacher isn't the judge. Measure stops, reasoning length and responsiveness separately: producing more text isn't success.

### 11:00 UTC · First six demonstrations and limits audit

The first six WildChat requests (two follow-ups) took 107.84 s to sample with native Transformers generation. All six stopped naturally and fit. LFM3 generated 9,593 thinking pieces and 5,348 answer pieces plus 12 boundaries. In Waltzer's encoding: 10,881 thinking pieces, 6,451 answer pieces, 18 markers including EOD. All six thoughts exceeded 256 Waltzer tokens. The largest complete target before EOD was 5,571. These are demonstrations, not student outcomes.

- **Historical limits.** The old foundation course accepted ≤560 assistant characters and ≤180 supervised tokens in 384-token examples. Consolidation further selected ≤260-character replies. Old policy rollouts reserved 64 tokens, and the previous runtime limited THINK to 24. This is a plausible source of short-answer bias, not evidence that size alone or those limits caused it. No such output budgets in the conversation course.
- **Active selection.** Broad lexical filters excluded 2,375 WildChat, 43 OpenAssistant and 3 Dolly candidates under `junk`. Some exclusions can be legitimate creative or symbolic requests. Dolly's 4,467 contextual records were not considered. The fixed source mix leaves unused eligible prompts. Preserve the frozen split for this comparison. Future packs should keep supplied passages and distinguish malformed formatting from subject matter.
- **Distribution loss.** Hard supervision includes every accepted target. Soft alignment distinguishes shared byte events, not every token in the 128K teacher vocabulary. The observed span and semantic stop are explicit where comparable. Unmatched alternatives share a remainder, including many-to-many splits. First six: 92.0% explicit probability averaged across 14,215 events. A wider shortlist alone cannot fix tokenizer mismatch. Each conversation has equal weight, so one token of a long derivation has less influence than one token of a short reply.
- **Real versus artificial bounds.** Cached prefill, projection tiling, student score tiling and activation recomputation manage memory without clipping text. Native teacher context and Waltzer's 8,192 input positions are real bounds. Count untrainable turns, never present an arbitrary cutoff as a natural stop.
- **Measurement.** Short-format `score_assistant` stops on the opening THINK marker and can call it a blank reply. Its literal-answer scores are not an open chat evaluation. Use the actual runtime and record the decoding policy. Cross-turn repetition penalties can hurt exact copying. Do not equate programmatic control filtering with reasoning ability.

### 11:08 UTC · First complete student updates

`conversation-lfm3-20261227/step-4.pt` `a9e46cf784b7…` is an optimizer checkpoint at 44,604 cumulative updates. The checkpoint's receipt matches lesson 16. The teacher sampled 48,519 tokens on 7,384 prompt tokens in 561.08 s. Two of 18 naturally completed turns needed 14,390 and 8,500 student input positions. The 16 intact ones (12 WildChat, three OpenAssistant, one Dolly, six follow-ups) contributed **21,584 thinking tokens, 16,240 answer tokens and 48 markers**. All 16 thoughts were longer than the old limit. No quality filter.

The [complete-turn recipe](src/waltzer/docs/assistant-distillation.md#learn-from-complete-lfm3-turns) uses 70% forward KL and 30% hard cross-entropy, averaging each reply separately. LFM3 scores both transitions. Waltzer learns the opening THINK with a hard target because it was in LFM3's prompt. Four conversations per AdamW update at 5e-6. Across 31,119 aligned events, 92.4% of teacher mass was individually represented. Student time 6.91 s, peak 3,361 MiB, no overflow retries. These are training statistics on different questions, not evidence of better replies.

**Next measurement.** The teacher spent over 80 times as long generating as Waltzer did learning. Speed up the teacher by filling a free slot with another request, not by ending an answer early. Check incremental token log probabilities against an independent native forward pass. Measure the cost of long examples separately.

**Why measure free generation?** [Li et al.](https://aclanthology.org/2023.acl-long.150/) reported gains for 125M–1.3B students on symbolic reasoning. [Luo et al.](https://aclanthology.org/2025.emnlp-main.251/) found that small models can deteriorate when they learn long solutions and accumulate their own errors. [Boizard et al.](https://aclanthology.org/2026.emnlp-main.776/) compared the extra cost of reasoning and direct instruction tuning at 0.5B–14B. None establishes what will happen on this smaller model. Keep the requested full traces, measure how often the student starts and completes them, and judge the answers separately.

### 11:22 UTC · Alignment, recovery and the cost of long requests

The first eight-slot GPU decode ended in OOM. One request outgrew the fast cache, then Transformers tried to prefill the entire 8,192-token prefix again with the original cache still resident. No new lesson was committed. Replayed from source row 18 with the fast cache released and 512-position cached prefill chunks. The previously saved teacher prefix, original parent and `step-4.pt` are unchanged. Also made the student require a committed journal line as well as a matching file and receipt. This guards the gap between a write and journal publication on power loss.

`step-12.pt` `6bf2f343a1d5…` resumed from four updates and now matches the first **48** complete teacher turns. Cumulative 44,612 updates, 19.91 student seconds, zero overflow retries. These 48 turns are 37 WildChat, nine OpenAssistant, two Dolly, 18 follow-ups. Supervised 65,707 thinking tokens, 47,198 answer tokens, 144 controls. The 48 demonstrations all used more than 24 thinking tokens.

**Teacher cost:** 156,704 generated tokens on 26,689 input tokens in 1,195.02 sampling seconds across 55 requests, not counting the failed attempt, loading or the independent second scoring pass. Seven complete WildChat turns needed 8,500–18,496 student input positions. They account for 59,094 native generated tokens. These weren't learned. Among the first 50 requests the median Waltzer prompt length was 74 for the 43 that fit and 1,966 for the seven that didn't. This is a material source of selection bias, not a reason to clip at a predetermined answer length.

**Fidelity:** On 32 new accepted replies, compare the sampled token's unmodified log probability from the incremental GPU path with the separate native scoring pass over the same tokens. Mean absolute difference 0.00197 nats, worst individual difference 0.03304. These are probability comparisons, not grading LFM3. The projection distinguished 93.2% of teacher mass on thinking and 92.8% on answers. 15.4% and 18.5% of events needed a split on one or both tokenizers. Only 1.9% and 1.8% were many-to-many.

The next scheduling change tries more simultaneous shorter caches, then halves the number of slots and doubles their capacity for unfinished replies. Same native history and sampling rule throughout. No forced stop.

### 11:30 UTC · The student rarely assigns probability to either thinking boundary

On the same **32 unseen** teacher trajectories, compare the frozen parent with the first four updates. These are lessons 16–47, so `step-4` hadn't seen them. No generated student text is in this measurement. The [probe](scripts/waltzer_assistant/conversation_probe.py) gives both models the same correct prefixes. Lower NLL is better. The three probabilities compare each legal transition with ordinary text before applying sampling or penalties.

| On the next 32 turns | Original | Four updates |
|---|---:|---:|
| Thinking text NLL | 3.09150 | 3.08778 |
| Answer text NLL | 3.14376 | 3.14109 |
| Mean probability of opening THINK | 2.05e-6 | 2.00e-6 |
| Mean probability at the real END_THINK | 7.01e-9 | 7.02e-9 |
| Mean probability at final EOD | 0.810 | 0.806 |
| THINK in the top 50 | 0/32 | 0/32 |

Both text NLLs improved on all 32 questions, by very little. Median opening rank after four updates was 14,503.5. At the end of the actual teacher's thinking, END_THINK ranked 28,484th. Removing a 24-token limit doesn't teach the model how to start or stop. Increasing sampling temperature alone can't select a marker outside top-k. Local `transfer-16-a.json` `2178b861dad7…`.

**Equal data, more adaptation.** Compared `step-12` with `conversation-direct-lr-20261227/step-48.pt` `917cafc2f73d…`. Same parent, exact same 48-lesson receipt, same losses. The latter uses one conversation per update at 3e-5, so both optimizer frequency and rate changed. 19.43 training seconds, no retries.

| First 20 development questions | Original | Four per update, 5e-6 | One per update, 3e-5 |
|---|---:|---:|---:|
| Completed with supplied history /20 | 20 | 20 | 19 |
| Completed with own history /10 | 10 | 10 | 8 |
| Median answer tokens, stopped fixed cases | 39 | 41 | 65 |
| THINK started, fixed | 0 | 0 | 0 |

No reply caps or forced controls. The faster-adapting child had three context exhaustions, one blocking a later question. Four independent blinded automated reviewers scored the original and faster child on the 20 fixed answers and 10 own-history follow-ups. **Neither got even partial credit on this slice** (`dev48-fast-grades.json` `0a4a0429cc4c…`). Some answers were superficially on topic but made up facts or missed the task. Replayed follow-ups are the same requests, not ten new independent users. This is a hard floor for comparison. Keep the blind set closed and also check simpler tasks.

**Next comparison.** Keep every hard label and aligned distribution, but account for the three structural choices once per turn rather than only once among thousands of tokens. Add 0.02 times the hard loss at each of THINK, END_THINK and EOD. Compare to the unweighted one-conversation schedule on identical demonstrations. Don't force THINK or impose a length at inference.

### 11:42 UTC · 100 full replies, including 40 follow-ups

114 real requests generated **348,822 native tokens**. Fourteen completed teacher turns exceeded the 8,192-position student context. They account for 131,261 of those tokens. This is the biggest measured data loss. Started retaining over-context native paths at source row 55, verified each of the next seven against its digest and output length. The earlier seven have counts only. No lesson was cut to fit.

The 100 that fit are 77 WildChat, 17 OpenAssistant and six Dolly. The 253,410 student targets break down as 150,920 thinking, 102,190 answer, 300 controls. Median 1,121.5 thinking and 883 answer tokens. Even the shortest thought was 224 tokens. The teacher used 13–4,039 student tokens for the answer. Asking whether the teacher really had such short answers was the right question: **the earlier experiment wasn't measuring native LFM3 behavior**.

Resumed both children to the exact same teacher prefix `c6037ed4d774…`: `step-25.pt` `7b8844bd8657…` (44.34 training seconds), higher update rate `step-100.pt` `67701a6cd982…` (44.10 s). No retries. Interactive chat on `step-12` still couldn't write about dogs or label a five-point scale. Reset did clear the history. No THINK appeared on those two prompts.

**Where time goes.** The 48-request group at row 55 ran 16×4,096 → 8×8,192 → 4×16,384 → 2×32,768 slots. It completed 35, then 42, then 47, then all 48. 154,597 generated in 442.05 sampling seconds, 462.08 seconds including scoring and saving. 349.7 native generated tokens/s and 254.6 usable targets/s of sampling. 4,270 MiB peak allocated. Mean absolute log probability discrepancy from independently scoring accepted prefixes was 0.00172 nats, worst 0.05522. The next group of ten slowed to 117.9 usable targets/s. Different requests, not a controlled speed ratio. Schedule complete groups of **requests** next rather than backfilling single-item batches for an exact usable count.

**Research update:** [Li et al., Solving Without Stopping](https://arxiv.org/abs/2609.37326) found that on-policy training could fail to teach new stops in 0.6B–4B reasoning students. [He et al.](https://arxiv.org/abs/2611.19925) separately distilled stop vs continue probabilities. [Brown et al., Settle](https://arxiv.org/abs/2609.38997) trained the existing end-of-thinking marker with a regularizer on other predictions. Different models, problems and training setups. Here the teacher has provided **real positive stops**, so first try weighting those labels. Also measure the chance of surviving earlier positions on the same correct prefixes. Don't cut off solutions, use a correctness oracle or assume that longer is better.

### 11:50 UTC · Does explicit supervision change the decision to think?

Yes. On 32 new teachers' turns after 48 demonstrations, the marker-weighted student could actually select THINK. Each row uses the same prefix at each position. This is **not** answer accuracy. The runs repeated the parent measurement to within 2e-8 in the reported averages (`transfer-48-a.json` `830134c5bbcf…`, `transfer-48-b.json` `ed6027cc8c87…`).

| 48 lessons except parent | Thinking NLL | Answer NLL | THINK in top 50 | END_THINK in top 50 | Mean P(correct EOD) |
|---|---:|---:|---:|---:|---:|
| Parent | 3.0984 | 2.9507 | 0/32 | 0/32 | .759 |
| 5e-6, batch four | 3.0775 | 2.9363 | 0/32 | 0/32 | .732 |
| 3e-5, batch one | 2.8377 | 2.7601 | 0/32 | 0/32 | .275 |
| Same plus marker weight .06 | 2.8709 | 2.7879 | 30/32 | 17/32 | .682 |

The two higher-rate students both learned the text. The one with no extra marker loss became **less** likely to open THINK than before. With the new loss the median rank for THINK was 1, but for END_THINK it was still 49. Mean probability of closing at the true boundary was only .00531. After resuming `conversation-boundaries-20261227` from `step-48` `b17615504eab…` to `step-100` `a6d43fc125c6…` (44.55 s, zero skips), sampled the first four real development requests without supplying a thought. All four started THINK, three reached answers after 10, 210 and nine reasoning tokens. On the other request Waltzer used 8,156 re-encoded thinking tokens and ran out of context. These are format gains, not a useful assistant yet. In particular it gave one digit when asked for descriptions of a rating scale.

**Next tests:** the current sampler discourages copying loops in the answer, not during the newly long THINK phase. Compare the same four draws with normal text penalties in both phases. Keep tool calls exempt, including when a name or number just occurred in thinking. Separately, compare a student trained to predict when the teacher wants to *continue*, not just the two stop positions. Across the first 100 complete demonstrations, LFM3's mean probability of the two actual stops was .906 and .942. On earlier aligned 1:1 positions, the product of the probabilities of continuing averaged .951 and .910. Don't treat unprojected split-token stops as negative labels.

**Retention control before changing sampling.** Sampled 224 real first-turn requests including paired conditions (`retention-parent.json` `e77a7dd78f8b…`). Original assistant: 44/64 exact BoolQ, 18/32 correctly missing SQuAD, 0/32 strictly matching a listed span but 9/32 ignoring surrounding whitespace only. APIGen proposed the exact call in 19/32 normal and 19/32 reversed menus, both orders on 17/32. 26/32 complete text replies with the tool absent. Twelve groups met all three tool checks. This is not a test of the quality of a refusal. One malformed proposal in the reversed menus. No tools were executed.

### 12:06 UTC · Matching stop *and* continue beats teaching only the stops on correct prefixes

Generated 210,882 teacher tokens for 64 requests in 535.26 sampling seconds (562.79 including scoring and saving). 55 intact new lessons. Eight context misses, all eight native paths and hashes checked. LFM3 itself stopped once without END_THINK (source row 171, 5,035 tokens). No valid transition to align. Counted it separately rather than inventing the boundary or grading the text. Across 178 requests the students now have 155 complete demonstrations, 406,810 supervised targets and 63 follow-ups. Marker-only `step-155` `b8c507e85d7e…` and stop/continue `step-155` `9b165bece148…` matched the same prefix. 71.60 versus 74.36 student seconds, zero overflow retries.

**Compare the frozen 100-lesson checkpoints on the next 40 intact replies**, before either could use those examples. New `conversation-decisions-20261227/step-100.pt` `1780ee731c94…`. Same parent, data order, batch, optimizer, rate and opening loss. Use .02 times the **sum** of the binary cross-entropies across all shared 1:1 positions for END_THINK and EOD instead of .02 times each of their two final hard losses. Their original CE and projected teacher terms still apply. The actual optimizer loss agrees with the logged components within 5e-6.

| Same 40 new turns | Parent | No extra boundary losses, 3e-5 | Markers only | Stop and continue |
|---|---:|---:|---:|---:|
| Thinking text NLL | 2.940 | 2.628 | 2.653 | 2.644 |
| Answer text NLL | 2.789 | 2.514 | 2.542 | 2.533 |
| Mean probability of THINK | .000003 | <.000001 | .964 | .960 |
| Mean probability of not ending thinking early | 1.000 | 1.000 | .218 | .555 |
| Mean probability at correct END_THINK | <.000001 | <.000001 | .937 | .791 |
| Mean probability of not ending answer early | .032 | .356 | .133 | .424 |
| Mean probability at correct EOD | .765 | .232 | .656 | .372 |

Multiply those five probabilities **within** a turn, then average the products. This measures the likelihood of making all the structural decisions assuming correct text all the way, without rewarding a model that never stops. Stop and continue improved over markers only on 34/40 turns, mean 1.68% → 4.06%. Difference +2.37 percentage points (paired 95% bootstrap +0.74 to +4.46, 12,000 resamples of conversations). It also had lower text NLL on 39/40 thinking spans and 38/40 answers. The joint probability is still low. Not a claim of better reasoning when Waltzer supplies its own text. Reports `transfer-100-{a,b}.json` `7fb7d5592cb9…` and `f01ecdc91d2c…`.

**Rejected sampling change.** Extending chat's 1.15 token and repeated-phrase penalties to thinking made two of the same four requests hit the full context instead of one. Both completed replies were only one token. All four seeds, questions and `step-100` marker weights matched. Every one of the parent's 224 retention outcomes was unchanged (it never opened THINK). Restored the existing answer-only penalties. No cutoffs added. Reports now bind the sampling code as well as model, settings and inputs.

**Development protocol.** To avoid a floor on complicated requests, independent readers classified the 100 development requests by required skill without seeing candidate outputs. Excluding the first 20 already sampled left 40 ordinary requests: 20 concrete writing or instruction following, 13 everyday questions, seven basic reasoning or context tasks, including 23 follow-ups. Preserve all 40, shuffle by ID then seed 345813, `everyday.jsonl` `d50f5702f9f1…`. This is a secondary diagnostic, **not training or the blind test**. For reproducibility the one-based dev indices are 23, 25, 26, 28, 30, 31, 33, 35, 36, 39, 41, 42, 44, 45, 47, 48, 50, 54, 56, 59, 62, 63, 66, 71, 74, 76, 78, 79, 81, 84, 87, 89, 90, 91, 92, 94, 95, 96, 97, 100.

**Next:** check for overusing THINK on simple questions and tool menus. Try the repository's existing inference-only midpoint of each child with the parent and of the two children with each other. [Morrison et al.](https://aclanthology.org/2024.findings-emnlp.915/) and [Xiao et al.](https://aclanthology.org/2024.findings-acl.145/) motivate the preservation comparison. Never average optimizers or silently substitute a merge for a training snapshot.

### 12:24 UTC · The ranking reversed when Waltzer had to generate

**Wave through request 258.** LFM3 finished another 80 prompts (246,395 native generated tokens, 546.26 s generation, 580.76 s total, 4,270 MiB peak). 58 requests finished using the first cache allocation, 73 by the second and all 80 by the third. Nine exceeded the student's context, all archived intact and verified. The other 71 added 190,478 supervised targets. Cumulative 226 lessons: 174 WildChat, 39 OpenAssistant, 13 Dolly. 92 follow-ups. 360,951 thinking text tokens, 235,659 answer tokens and 678 controls, 597,288 targets in all. Including the over-context requests and the missing delimiter there were 806,099 native generated tokens.

**The forced-prefix result replicated.** Evaluating the 155-update students on lessons 155–194, the mean probability of the full sequence of boundary decisions rose from 4.03% to 8.22% on switching from markers to stop/continue. Paired difference +4.19 points (95% interval +1.54 to +7.06), improved on 31/40. Text NLL improved a little too, 2.438 → 2.433 thinking, 2.338 → 2.331 answer. Report `transfer-155-a` `0f79dc9b7337…`.

**The generation result did not.** Both students reached update 44,826 with zero overflow retries, receipt `866dc9ae72b0…`. Same four development requests, same seeds, current terminal sampler, no imposed length. This is a failure screen, not a held-out assessment.

| Candidate | THINK starts | Closed and answered | Unclosed thinking at context end | Seconds |
|---|---:|---:|---:|---:|
| Markers `1c66d2b26d8a…` | 4 | 4 | 0 | 7.1 |
| Stop/continue `0bead045518d…` | 4 | 1 | 3 | 209.1 |
| Midpoint of parent and stop/continue `f33dbb972a47…` | 1 | 3 | 1 | 66.8 |

The three stop/continue failures contained 7,459, 8,185 and 8,157 re-encoded thinking tokens. The one answer was one token. Markers terminated after 217, 301, 33 and nine thinking tokens, but two answers had at most two tokens. Asked for a text about dogs, the marker model offered to suggest a dog instead of writing the text. No credit for producing convincing delimiters. Verified a completed THINK, answer and `/reset` on the actual terminal with seed 13949197364967291871 at marker step 100. Reports `dev-{marks226,decisions226,mid226}.json`.

**Retention risk.** On 100 development conversations and 224 opening decisions with a familiar format, compare the top legal first token, not call success. In the 64 offered-menu cases with a valid tool (32 questions in two orders), TOOL_CALL ranked first 62 times in the original assistant but just 25 and 26 with markers and stop/continue. Both children favored THINK on 99/100 chat cases and 0/128 BoolQ and SQuAD prompts. Averaging the two children restored little (27/64 calls). Averaging either child with the parent restored 62/64 calls but incorrectly favored a call 19/32 or 18/32 times with the tool absent, versus 7/32 previously. This does not address forgetting reliably. Report `openings-226` `8b1509881741…`. Parent sampled retention matched all 224 prior outcomes. It finished all 40 ordinary development turns plus 23 own-history sequences.

**Next comparisons.** Keep the marker objective as the reference. Explore whether Waltzer needs a stronger signal when almost none of the teacher's answer is present. Inspired by [Ji et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/0d6da26625f780df1572cf7c8dc3faa6-Paper-Conference.pdf) but **not** adopting prefix-only training. Add 0.25 times the mean of two separately normalized inverse-position KL losses, one per text span. Keep the complete teacher trajectory and all controls. Compare NLL over the first 16 tokens, full texts, and real completions. Separately test preservation of tool routing without mixing old labels into the LFM3 targets. [Distill and Replay](https://aclanthology.org/2020.coling-main.318/) motivates retaining a distribution on earlier inputs. [Welleck et al.](https://arxiv.org/html/2002.02492v1) give another possible explanation for nontermination: top-k and nucleus can remove a stop token. That has **not** been established as the cause here.

### 12:41 UTC · Response starts and preserving the tool decision

**Teacher through request 354.** Another 96 requests, 274,707 tokens in 632.22 s sampling (669.10 s total). 75 finished in the initial allocation, 89 by 8K, 95 by 16K. The last response finished in a 32K cache. One completion was 16,979 native tokens. Ten more context misses archived and verified, 86 new intact turns including 37 follow-ups. Cumulative 312 complete responses out of 354 requests, 129 follow-ups. LFM3 generated 1,080,806 native tokens. Waltzer learned from 475,699 thinking tokens, 320,412 answer tokens and 936 controls. These are **797,047 student targets**, not 1.08M: different tokenizers and 42 unusable turns. 661,870 aligned events with about 93% mean explicit probability mass plus the tail.

**Two separate treatments against the same marker control.** The 226-lesson snapshots were evaluated on the next 40 demonstrations (25 initial requests, 15 follow-ups). Lower NLL is better. The first 16 tokens are a measurement only. `transfer-226-{a,b}` `d95a2edda364…` and `8b1fa97c2458…`.

| Student | Thinking start | Answer start | Full thinking | Full answer |
|---|---:|---:|---:|---:|
| Original | 3.461 | 4.241 | 3.107 | 2.806 |
| Markers | 2.030 | 3.267 | 2.699 | 2.511 |
| Markers + inverse-position KL, `8ccfb6f33b2e…` | 1.625 | 2.711 | 2.691 | 2.486 |
| Markers + menu retention, `be0493eaeb8d…` | 2.027 | 3.261 | 2.700 | 2.511 |

**Starts.** `--start-weight 0.25` improved both start losses on 40/40 turns each against markers. Mean change −0.405 nats for thinking (paired 95% interval −0.466 to −0.346), −0.556 for answers (−0.660 to −0.457). Answer start improved by 0.583 on first requests and 0.511 on follow-ups. Beyond the first 16 tokens of each answer, NLL still fell by 0.016 over the remaining 38,574 tokens (38/40 turns improved). No shortening, teacher screening or changed sampling. This measures the ability to predict the teacher, not to answer unaided.

**Menus.** `--menu-weight 0.05` adds a KL penalty on four first decisions per update against the original assistant. The matching `focus-tool-direct.jsonl` digest `7b8ead9a971a…` is recorded in its checkpoint. The first 6,000 plan updates contain 28,438 tool inputs, 22,357 distinct, 25–267 tokens. Take inputs in their original order only through the first ASSISTANT marker. No earlier answer or label, APIGen evaluation input, or tool execution. Compare the entire legal opening distribution, not just its top token. The first KL was zero before the models diverged. The full LFM3 training stream was identical.

| Top first token after 312 lessons | THINK, chat /100 | TOOL_CALL, available /64 | TOOL_CALL, missing /32 |
|---|---:|---:|---:|
| Original assistant | 0 | 62 | 7 |
| Markers `5ab6fa6db4b2…` | 99 | 18 | 2 |
| Markers + start `0bfd636e91e4…` | 99 | 20 | 1 |
| Markers + menu `d0564039329b…` | 99 | 61 | 12 |

Unprotected students favored THINK even on 30–31 missing-tool cases. Restoring calls does not guarantee abstention or correct arguments. Report `openings-312` `88474720057c…`. Compared with 142.37 s and 3,259 MiB peak for the markers, menu preservation cost 171.79 s and 3,464 MiB in training. No extra inference model. Resumed from 226 in both treatments. All four students, including stop/continue `76431dd1cebd…`, reached cumulative update 44,912 with the same receipt `939f8b7436b5…`, no overflow retries and all logged loss components reconciling to within 5e-6.

**Interpretation.** The parent midpoint had only 0.005 mean END_THINK probability at the correct transition versus 0.764 for its stop/continue child. Preserving routing in training looks preferable to globally interpolating weights. The combined student will get the same full turns with both bonuses. [Li et al.](https://aclanthology.org/2025.findings-acl.1301.pdf) warn about long reasoning traces for small students. [Kajitsuka et al.](https://aclanthology.org/2026.emnlp-main.2265.pdf) emphasize measuring against the pre-distillation model. Neither establishes what this 54M model can learn in a few hundred demonstrations. Keep the parent as the benchmark and the original default.

### 2026-12-27 13:15 UTC — Stronger beginnings did not make a chat assistant

**Model.** `conversation-starts-menus-20261227/step-312.pt` (`4dbb45c5fb96…`) completed 44,912 cumulative updates. Exactly the same 797,047 targets and `939f8b7436b5…` receipt as the three comparison students. Zero retries, 170.85 s, 3,464 MiB peak allocation. The recomputed logged objective differed by at most 0.000003. Neither additional loss replaced any of the teacher's reasoning or answer labels.

**What went wrong.** On developer prompts this model preferred THINK on 49/50 initial requests and 50/50 follow-ups. Its first decision preferred a call on 62/64 tool-present inputs but also on 13/32 absent ones. The first four actual chat samples (`dev-both312.json`, `6f72e4f04776…`) all ran out of context *before ending thinking*. They spent 280 seconds generating no usable answers. The marker-only student had completed four at step 226. Those are different steps, not an isolated comparison of the two extra losses. Do not select by teacher-forced scores or first decisions.

**Failure while collecting.** In a group of 128 additional native requests, 88, 118, 126 and 127 finished by KV capacities of 4,096, 8,192, 16,384 and 32,768 positions respectively. The 64K graph allocation and native prefill coexisted when the 2080 ran out of memory. None of those 417,949 generated pieces were committed. The initial 354 requests (312 lessons) remain intact. Don't count these attempts as training or report a million supervised targets.

**Why try shorter thoughts?** [Liquid's documentation](https://docs.liquid.ai/lfm/key-concepts/thinking) describes a thinking switch, not effort levels. On pinned revision `f72dfe95…`, passing `reasoning_effort='low'` produced identical input to default on 48/48 actual prompts (19 follow-ups). Turning thinking off would defeat the experiment. Keep it enabled, steer the teacher with a system message and use that same context when scoring the complete response. Keep Waltzer's prompts unchanged.

**First instruction.** “Think briefly. Work through only the essential steps, then give a concise, complete answer. Respect the user's requested format and level of detail.” On the same first 32 training requests, native output fell from 83,878 to 68,840 pieces (−17.9%, shorter in 26/32). This was mostly **shorter answers**, not less thinking. Mean answer length fell from 988 to 509; mean thinking rose from 1,631 to 1,641 despite median thinking falling from 1,011 to 825. Two long thoughts alone used 8,906 and 7,587 pieces. Paired bootstrap 95% interval for mean thinking change: −281 to +349. Same source IDs, not identical sampling streams: the early natural pilot used several different batch sizes. No grading or retrying teacher responses.

**Result.** `brief-turns` (`fc42674740fb…`) supplied 30 intact lessons, including 12 follow-ups. The child `conversation-brief-20261227/step-30.pt` (`624a37bffd84…`) learned 40,900 thinking + 16,785 answer + 90 control targets with the combined settings, no overflow. All four diagnostic requests returned something, but none opened a thought and the answers were still weak. Thirty updates are too few to attribute this to the instruction. Next, target the reasoning effort itself rather than asking for a shorter answer.

### 13:20 UTC · Ask for low reasoning effort, not a short answer

**Protocol.** `conversation_teacher.py --instruction` places the exact text of the request for effort in the teacher's system role and the lesson manifest. The reproducible [command](src/waltzer/docs/assistant-distillation.md#generate-and-learn) leaves LFM3's native thinking, sampling, final answer, stops and both student losses intact. The original conversation still conditions Waltzer. Different instructions require separate directories. These are instructions, not a native effort switch or a guarantee of length.

| Same first 32 requests, native tokens | Ordinary | Brief across both spans | Low reasoning effort |
|---|---:|---:|---:|
| Median thinking | 1,011 | 825 | 648.5 |
| Mean thinking | 1,631 | 1,641 | 1,405 |
| Mean answer | 988 | 509 | 689 |
| Total generation | 83,878 | 68,840 | 67,079 |
| Whole records fitting Waltzer | 29 | 30 | 29 |

**Interpretation.** Targeting effort reduced total output by 20.0% and shortened thinking on 20/32 against ordinary and 24/32 against the brief instruction. A paired bootstrap gives −834 to −201 tokens per request overall versus ordinary; the thinking-only interval (−574 to +155) still includes no change. Outliers matter: one thought ran for 10,570 tokens. The same 29 original cases fit, including 11 follow-ups. All 30,118 thinking, 19,580 answer and 87 marker targets were consumed at `conversation-low-effort-20261227/step-29.pt` (`ceabe47f59d3…`), no retries. This is a separate continuation from the original assistant rather than a second showing of the same prompts to the long-turn student.

**Recovery tested on the 2080.** Write teacher token IDs and their incremental scores by source row before each cache expansion. Switch to native single-context generation rather than pairing a 64K graph cache with a second 32K prefill cache. Interrupting after two expansions committed seven rows and staged 25. On restart with `--lanes 1`, the 24 complete draws kept their original generation times and lengths. The last unfinished one continued from 8,097 pieces; its intact archived bytes begin with exactly that prefix. All 32 source IDs accounted for once. The parallel decode path and separate scoring prefill agreed to mean absolute log-probability difference 0.00202 on usable examples. This tests single-cache continuation, not a promise that a 262K teacher context fits in 8 GB.

### 13:21 UTC · Did sampling hide the end of thinking?

`conversation_trace.py` observed the original first-draw and replay path without another random draw. On development case 2, the combined step-312 child's observed result matched its uninstrumented report except for timing. No END_THINK in 8,185 thinking pieces. Of 8,170 overlapping 16-token windows, **8,010 (98.0%)** repeated a previous window, even though no identical tokens were adjacent. This is a phrase loop, not a single repeated token.

END_THINK was outside the top 50 on every draw. Even before temperature or filtering, its **peak** probability was 0.000177 and its summed probability along this particular path was 0.000232. Top-k did remove it, but the model was already assigning almost no probability to closing. This does not estimate an unfiltered rollout: different draws would change the future prefix. Do not force a stop or claim that increasing top-k will fix it. Report `trace-both312.jsonl`, `6c70db77c0ea…`.

### 13:43 UTC · Low effort across 96 paired prompts, then change just the student rate

**Does the length change persist?** Yes for total length. Across the next 64 prompts alone, generation fell 19.1%. Across all 96 matched requests, 262,131 → 211,276 native tokens (−19.4%; 71/96 shorter, paired bootstrap 95% interval −806 to −258 tokens/request). Median thinking 1,022.5 → 725.5, mean 1,775 → 1,506 (63/96 shorter, mean difference interval −555 to +9). Mean final answer 953 → 693. Shorter demonstrations overall, not a guarantee of less thinking or better answers. No teaching-example quality screen.

**Throughput.** Eight complete turns did not fit, down from ten. The 88 usable lessons included 37 follow-ups: 69 WildChat, 15 OpenAssistant and 4 Dolly. 105,267 thinking, 67,072 answer and 264 control targets. Explicitly aligned probability mass averaged 92.96%. Native draw time was 634.4 s at 333 pieces/s excluding alignment and launches. This is not a controlled throughput speedup against earlier runs with different parallelism. Both children consumed all 172,603 targets, receipt `e65cbf012837…`. Both inherited the original assistant and optimizer; 44,688 cumulative updates and no retries. Neither was trained on the other's answers.

| Same complete demonstrations and auxiliary losses | 3e-5 | 1e-5 |
|---|---:|---:|
| Student seconds, excluding teacher | 40.0 | 39.9 |
| Development prompts with top-1 THINK | 96/100 | 11/100 |
| Top-1 CALL, relevant tool present | 62/64 | 62/64 |
| Top-1 CALL, relevant tool absent | 25/32 | 20/32 |
| Actual completed chat answers, first four | 0/4 | 4/4 |

**Selection.** At 3e-5 (`conversation-low-effort-20261227/step-88.pt`, `c48195f60205…`) all four responses exhausted context before closing their thoughts. At 1e-5 (`conversation-low-steady-20261227/step-88.pt`, `ef3d9be3eb3f…`) none of the four thought; the short answers remained weak. The run identities differ only by rate. At 13:35:55 UTC, before either blind generation, froze the latter against `focus-tool-direct/step-6000.pt` (`3f7d22de501c…`). Local selection receipt `c9ba69087c78…`, blind split `6ef15e30c738…`. Use ordered matched prefixes, independently shuffle A/B and score the answers without seeing thinking. No replacement candidate after unblinding.

**Retention.** Identical 224-task panel `ba0c18d4abc2…`, client, sampler and evaluator. No tool executed. Compare full proposals against supplied arguments, not just first-token preferences. Report `retention-steady-full.json`, `4e7086477c4a…`.

| Held-out outcome | Original | Low effort, 1e-5 |
|---|---:|---:|
| BoolQ exact YES / NO | 44/64 | 41/64 |
| SQuAD exact span | 0/32 | 0/32 |
| Span after trimming outer whitespace | 9/32 | 8/32 |
| Missing answer: exact UNKNOWN | 18/32 | 24/32 |
| Exact call, normal / reversed menu | 19 / 19 of 32 | 18 / 20 of 32 |
| Exact call in both orders | 17/32 | 18/32 |
| Completed text instead of calling an unavailable tool | 26/32 | 15/32 |
| Both orders correct and no invalid call when missing | 12/32 | 10/32 |

The missing-answer gain doesn't extend to tool availability. Eleven original successes became failures with the relevant tool removed, and none moved the other way. A text response on that control need not be a good refusal. Preserving the first distribution on old menus did not preserve the full behavior.

### 13:48 UTC · Blind result and handback: keep the original assistant

**Method.** Compare the frozen 1e-5 child to its parent with the ordinary chat sampler, identical per-turn seeds and no token cutoff below physical context. Blind reviewers saw the last user request, the corresponding history and the two independently shuffled answers, not weights, teacher responses or thinking. Grade each answer 0 (wrong, irrelevant or no help, including failures), 1 (useful but incomplete), or 2 (useful and correct). One independent rating per pair. Replays use the same users with model-generated history and are not extra independent users.

| Matched cases | Parent completed | Child completed | Parent partial / useful | Child partial / useful |
|---|---:|---:|---:|---:|
| Fixed context: 17 first requests + 15 follow-ups | 32/32 | 28/32 | 1 / 0 | 0 / 0 |
| Replay from first user, own history | 13/13 | 9/13 | 0 / 0 | 0 / 0 |

**Failure mode.** Four of 32 fixed trials and four of 13 replays ran out of context thinking. Every time this child opened THINK in these trials it failed to close it. The parent never opened it. The child did not win a single quality comparison. The only partial credit went to an original-model answer that identified a first priority but did not complete the ranking. The tasks included programming, composition and explanation, not just simple questions. This small, difficult panel shows no demonstrated conversational improvement; it is not an estimate of all the capabilities of a 54M model.

**Decision.** Leave `focus-tool-direct/step-6000.pt` as the chat default. Shorter teacher turns modestly helped data collection, not demonstrated reasoning. Learning when to start a thought outpaced learning how to finish one. More teaching on identical settings risks making the model less usable. Next hypothesis, not a result: get LFM3's distribution after Waltzer's own partial attempts, especially just before a repeated phrase, and compare self-generated thought closure with unchanged decoding. Keep the missing-tool control alongside it.

**Receipts and limits.** In `trained-models/waltzer/conversation-20261227/`, `blind-original.json` (`b8ec7621f1e4…`) and `blind-chosen.json` (`aa501a672eaf…`). Four disjoint grade packets: `confirmation-{first12,13-32,own7,own-rest}-grades.json` (`72ab9302eb2c…`, `374be60acaff…`, `b7714a4a3cba…`, `8884887af68c…`). The time guard interrupted replay 14 of 15, so only 13 complete paired replay records were graded. No individual failed response from those pairs was discarded. This was an ordered subset of 100 reserved requests, not the whole holdout.

The three teacher directories are `full-turns`, `brief-turns` and `low-effort`. The latter two repeat source prompts for comparison, not more distinct users or a single cumulative student. On disk, all four recent children (combined 312, brief 30 and both low-effort 88s) have frozen snapshots and resumable `latest.pt` with optimizer state and matching position. Both GPU scopes were inactive by 13:47:42 UTC. No training was left running.

### 27 December 14:14 UTC · What does LFM3 predict inside Waltzer's own loops?

**Question.** The 88-update low-effort child answered 28/32 earlier requests. The other four started thinking and used the entire context without returning an answer. Does seeing the teacher's next-token probabilities *where Waltzer actually goes wrong* teach it to exit? [Generalized knowledge distillation](https://arxiv.org/abs/2306.13649) motivates sampling the student's states. [Fu et al.](https://arxiv.org/abs/2603.25562) caution that local guidance on a degenerate prefix can be unreliable. A decrease in the loss is not a pass.

**Protocol frozen before comparison.** Fork `conversation-low-steady-20261227/step-88.pt` (`ef3d9be3eb3f…`, 44,688 cumulative updates) with its optimizer. Leave chat on `focus-tool-direct/step-6000.pt`. Start `conversation-policy-20261227` at zero-based training conversation 500, using the same real-user pack and exact low-effort teacher instruction. No evaluation prompts or supplied assistant replies enter training. Use the actual chat sampler with seed family 91027. Carry Waltzer's own prior answers to follow-ups and save the current dialogue with the optimizer. One attempt per update, `1e-5`, first comparison after 48 updates. No hard student targets, supervised rehearsal, external judges in the loss, forced THINK or artificial generation cutoff.

**Method.** [Training commands](src/waltzer/docs/assistant-distillation.md#learn-from-waltzers-own-thinking-and-answers) and [decision](design-log/2026-12-27-waltzer-on-policy-thinking.md). For each turn the frozen LFM3 scores exactly the sampled reasoning and answer, with native controls. We compare distributions on common byte paths, the observed path, applicable stops and the probability left over. Distinguish the top 128 teacher candidates per position, not the full vocabulary. Mean forward KL plus 0.25 times inverse-position KL, restarting within each phase. A failed turn teaches the visited states but not an invented closing token. Compare the teacher's probability of continuing the actual thought at the beginning and tail with its probability of ending it.

**Evaluation.** The four previous failures (one-based blind rows 8, 11, 26, 29) are regression cases now, not fresh evidence. Reserve one untouched 20-request block (blind rows 41–60, `op-holdout.jsonl`, SHA-256 `226853113e38…`), half follow-ups. Compare like-for-like sampling with seed family 73027 on supplied history and by replaying the users with each model's own earlier answers. An unfinished thought is a failure, a direct reply is not a successful thought, and tool proposals are never executed. Check the existing 32 groups of tool, reading and short-answer controls separately.

### 14:22 UTC · The first 48 on-policy turns taught direct replies, not thought closure

**Actual coverage.** On the RTX 2080 the child took 166.9 seconds for 48 updates across 31 conversations, including 17 follow-ups. Waltzer sampled 11,398 tokens in 109.3 seconds. LFM3 processed 24,111 native input pieces in 49.5 seconds including transfers and alignment. The 8,565 aligned events distinguished 79.2% of teacher mass on average, with the balance in the remainder. Two FP16 retries reused the original draws. Peak PyTorch allocation 4,090 MiB. Snapshot `conversation-policy-20261227/step-48.pt` (`77f98c75eddc…`, total 44,736). `op-first.log` contains one `DRAW` per actual attempt.

**Failure mode.** None of the 48 sampled attempts opened THINK. 47 stopped; one fourth turn used all 7,454 remaining predictions without ending its answer. The median sampled length rose from 19.5 to 54 to 143.5 in consecutive groups of 16 on different prompts. Meanwhile, mean raw opening probability of THINK fell from 7.39% to 0.15% across the 100 development prompts, and top-choice THINK fell from 11 to zero. This is **not** evidence the model learned how to end a thought.

**Four known failures.** Same requests and seeds as the earlier trial. Two now ended with a direct answer. One was unrelated and the other earned partial credit in a shuffled 0/1/2 review. Two others still exhausted context, this time in the answer rather than in THINK. No fully correct recovery. `op-stress-op48.json` (`4554a6aca9af…`), `op-regression-grades.json` (`ed9cdbdd2a99…`). The earlier results came from before extracting the shared sampler; the separate fresh comparison runs both snapshots through the same current implementation.

**Regression panel.** Before → after in 32 groups: exact call 18 → 18, reversed order 20 → 20, both orders 18 → 18. When no suitable tool was supplied, complete text fell 15 → 14; this is not a usefulness score. Exact YES/NO rose 41 → 43 of 64; missing answers stayed 24/32 and extracted spans stayed 0/32. `openings-op48.json` (`40dd5a16c052…`), `retention-op48.json` (`d2df54193529…`). No substantive tool gain.

**Separate diagnostic.** Use `conversation-low-effort-20261227/step-50.pt` (`8e53fd7f39c3…`, 44,650 total, 74/100 top-choice THINK) to get actual thinking trajectories without forcing the route. Same live settings, seed and starting conversation. This is a different starting policy, not another 4 updates appended to step 48. Inspect the probability LFM3 assigns to closing and to continuing a repetition. For scale, in this sibling's original 50 complete teacher demonstrations the median probability at the real end of reasoning was 99.33%; 47 of 50 were above 50%. That is a different prefix distribution, not a paired comparison.

### 14:27 UTC · The teacher often predicts the loop once it has begun

The reasoning-prone sibling (`conversation-policy-thought-20261227/step-4.pt`, `362e063720e9…`) completed one direct reply. The other three turns opened THINK on their own and none closed it. No invented endings, skipped trajectories or hard labels. All 17,859 aligned thought events contributed to gradients.

| Training row, user turn (zero-based) | Waltzer thought tokens | 16-token windows repeated | Teacher probability of the observed next piece, first → last 128 | Highest probability of END_THINK anywhere |
|---|---:|---:|---:|---:|
| 500, 1 | 8,003 | 92.4% | 30.9% → 80.9% | 1.84% |
| 501, 0 | 8,172 | 86.6% | 24.8% → 91.8% | 12.40% |
| 502, 0 | 7,810 | 98.3% | 35.0% → 99.7% | 0.70% |

The teacher probabilities refer to **LFM3's pieces** of the same sampled bytes, not Waltzer token IDs or a judgment of correctness. A repeated window is one already seen earlier in the same thought. These three failures are consistent with the [agreement trap](https://aclanthology.org/2026.emnlp-main.1817/), not an estimate of its frequency. We used neither early termination nor the paper's reverse-KL objective. The four draws used 24,135 student tokens, 18,930 teacher input pieces, 212.0 seconds of sampling and 9.5 seconds of scoring and transfers. Total 225.9 seconds, 4,160 MiB peak PyTorch allocation, zero retries. `op-thought.log` and `openings-opthink.json` (`cfe2aee296a1…`). Top-choice THINK rose from 74 to 77 of 100 development prompts.

**Control: can they predict the right transition when given a good history?** Use `conversation_probe.py` on `full-turns` lessons 160–175, original training source rows 184–199. These are complete LFM3 examples without the extra effort instruction, disjoint from all four checkpoints' conversation updates. `op-transfer160.json` (`dc3b3845feb5…`) contains all 16 paired records per checkpoint. This is teacher forcing, not free-running chat.

| Pair | Thought text NLL | Answer text NLL | Mean probability of END_THINK at the real end | Mean probability of EOD at the real answer end |
|---|---:|---:|---:|---:|
| Steady, before → 48 updates | 2.592 → 2.558 | 2.970 → 2.943 | 0.00167% → 0.00096% | 56.2% → 28.2% |
| Reasoning-prone, before → 4 updates | 2.556 → 2.553 | 2.938 → 2.936 | 0.0919% → 0.1188% | 60.9% → 61.0% |

Both children predicted the teacher's ordinary tokens better in each of the 16 examples, not just on the longest examples. Neither ranked the true thought ending first on any of them. Even with correct history, the 48-update child's answer stop fell from first place on 14 examples to 9. Improving the text distribution and learning when to stop are different outcomes.

### 14:48 UTC · Matched on-policy result: longer replies, no reliable multi-turn improvement

**Keep the chat default.** On the reserved 20 requests, the 48-update child answered three questions that its immediate parent lost to unfinished thoughts. It never entered THINK on this panel. That is a different behavior from learning to close a thought. On the separate reasoning-prone branch we repeated two preselected failures (rows 8 and 11) before and after the four updates. Both attempts on both checkpoints ran out of context *inside* THINK.

| Frozen checkpoint | Supplied history: finished / 20 | Fully useful / partial / zero | Own history: finished / 10 | Own history: at least partial / 10 |
|---|---:|---:|---:|---:|
| Chat default, focus-tool-direct 6000 | 20 | 0 / 2 / 18 | 10 | 0 |
| Low-effort parent, steady 88 | 17 | 0 / 1 / 19 | 5 | 0 |
| On-policy child, 48 | 20 | 1 / 2 / 17 | 7 | 0 |

**How to read this.** The ten replays are the follow-up subset of the same 20 conversations, not ten more independent requests. We supplied the original users and let each assistant produce its own preceding answers. We matched IDs, user order, decoding code and per-turn seeds across all three checkpoints. Five separate blind review packets shuffled the three candidates per request. A failed conversation got zero, including any that never reached the final user. One model judge per item, not human or expert grading. The one full-credit answer distinguished threatened from endangered under US law. A single such judgment on a difficult mixed panel is weak evidence.

**What changed?** Among the 17 fixed cases both parent and child completed, median answer length rose from 8 to 91 re-encoded tokens. The child was longer on 16. In the ten replays it finished four conversations the parent had failed, lost two that the parent had finished, and both failed one. All three of the child's replay failures exhausted context in answer text before the last request. The parent's five replay failures were all unclosed thoughts. A longer answer and a lower loss on the teacher's text did not establish better reasoning.

**Tool control.** The shared sampler replayed all 224 original parent records identically, including malformed calls. Both models kept 18/32 exact calls in both orders. Ignoring surrounding whitespace on the extracted-span task gives 8/32 → 7/32 rather than the strict 0 → 0. No suitable tool: 16 → 18 actual call proposals, 1 → 0 malformed attempts. No calls were executed.

**What to try next, not yet tested.** Mix complete teacher turns with on-policy feedback about early mistakes. Keep the teacher's real closing transitions in each training block. Look for an increase in spontaneous *completed* thought-and-answer turns, not merely fewer openings or longer replies. Retain the same tool controls and use a new blind block.

**Receipts.** Under `trained-models/waltzer/conversation-20261227/`, `op-holdout-{default,before,op48}.json` (`a8ee61d2b771…`, `c06a1ea4f99d…`, `879a67d54b81…`), `op-heldout-{fixed,rollouts}-grades.json` (`4eed5f11c2e9…`, `d1794c9c0777…`), `op-stress-thinker-{before,after}.json` (`5b9310ec518f…`, `4f885afcf93c…`) and `retention-op-before.json` (`6b6fd4576353…`). Both children have an intact optimizer and a `latest.pt` linked to their frozen endpoint. Next source rows 531 and 503, respectively. Both local GPU scopes were inactive by 14:47:40 UTC. No model was promoted.

## 27 December · Release investigation, first two hours

### 17:25 UTC · Can we improve a whole conversation without forgetting tools?

**Starting point.** Keep the current chat checkpoint `assistant-think-20261225/focus-tool-direct/step-6000.pt` (`3f7d22de501c…`, 44,600 cumulative updates), its 10B base and the expanded tokenizer. Fork independent continuations with the saved AdamW state and FP16 scaler. One local RTX 2080, no rental. Stop by 19:25 UTC. No release or change of chat default in this session.

**What counts.** Grade actual answers with the same per-turn seeds and sampler, both on supplied history and after feeding each model its own replies. An unfinished turn or an unreachable follow-up fails. Extra words, THINK starts and lower reference loss do not earn credit. Check exact instructions, grounded answers, calls in both menu orders and calls when the appropriate tool is absent separately. No action is executed. Do not select a checkpoint on the final confirmation block.

**Source split.** Reserve the entire [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) test file (`be6773dcce14…`) before the new draws. For a practical conversation comparison, use original OpenHermes single turns and Magpie two-turn prefixes, not templates or teacher-written questions. Exclude long, highly technical and many knowledge-heavy tasks, earlier preview rows, and user matches in the original prepared pools, the first two courses and the December 27 open conversation pack. Sample with seed 1291327, disjoint after normalizing punctuation, case and whitespace. The local study directory `trained-models/waltzer/release-study-20261227/` contains 40 development requests (`practice.jsonl`, `ff8ca7b3bea2…`), 80 reserved for further comparisons (`reserve.jsonl`, `1b07dd099300…`) and 58 separately sealed (`sealed.jsonl`, `5be03a0566ec…`), half follow-ups in each. This is a selected slice, not a population score or proof of pretraining non-overlap.

### 17:30 UTC · A complete record isn't the same as a complete training turn

**Pilot.** `release-natural-20261227` used train shard 2 of 4 (zero-based, `aefcac6571ab…`). Seed 271725. Length-bucket complete, alternating records that fit 576 input positions in six-row batches, no clipped text. 4,608 OpenHermes, 1,134 Magpie, 306 Everyday Conversations and 864 Smol-Constraints records. One in four updates repeated a batch drawn without replacement from the parent's plan. Run `posttrain.py` at `1.2e-5`, snapshots every 384 updates. Step 1,536 (`fc0603b052ab…`) reached 46,136 cumulative updates in 197.79 training seconds, 3,571 MiB peak allocation, zero overflow retries. 2,300,951 non-padding inputs, 1,575,739 predicted tokens. Plan `2161402eca26…`, `natural-origins.jsonl` `9de2c20ad5f9…`. Verified the frozen and latest files are the same snapshot with the right parent, plan, tokenizer and final byte cursor.

**Not a candidate.** I used the original record formatter in this pilot. It omits the word boundary that THINK chat supplies before user text. It supervises every answer's text but adds a stop only at the end of the record: 10,069 answers, only 6,912 stops on the new material. Replaying arbitrary parent batches also included 156 final literal `UNAVAILABLE` answers. This was my data assembly error, not a change to the shared formatter.

**Correction.** Restart the comparison from the untouched chat parent, not the pilot. Use `cf_plan.prefix`, `completion` and `lesson` for every individual reply. Earlier replies are now input only; every target includes exactly its own end marker. Add 11 other complete single-turn examples from the same shard to fill batches. Interleave 560 updates from the filtered `overnight-dataset.jsonl` rehearsal rows (`1fce36f01895…`), not its generated requests. `release-turns-20261227`: 10,080 natural turns, 3,360 review rows, 2,240 updates, same rate, snapshots every 560 updates. Plan `21440e31ec66…`, origin indices `649447ee99ef…`, seed 271726. This comparison changes the rehearsal, framing and update count together; it cannot isolate the effect of spacing.

### 17:44 UTC · More complete replies are not necessarily better replies

`release-turns-20261227/step-2240.pt` (`35a342754cfc…`) reached 46,840 cumulative updates from the original assistant. Each of the 10,080 natural answers now gets exactly one supervised stop. There were 9,779 distinct serialized prompts: repeated greetings explain part of the difference. Of the targets, 3,157 are follow-ups. Another 3,360 rows rehearse earlier skills. 2,972,997 non-padding inputs, 1,597,107 targets, 265 seconds, peak 3,532 MiB, no FP16 retries.

| 96 short diagnostic conversations, greedy | Both right | First right | Follow-up right | Repeated an answer |
|---|---:|---:|---:|---:|
| Unchanged assistant | 7 | 32 | 20 | 31 |
| Rejected pilot | 7 | 34 | 21 | 35 |
| Corrected turn boundaries | 8 | 33 | 17 | 36 |

In the actual sampler both the parent and corrected branch finished 24 supplied-history requests and 12 own-history replays without errors. Median reply length went from 35 to 63 words (34.5 to 64 in replays). On the editing request with “at there desk”, the corrected model repeated the error. A stop isn't evidence of a useful reply.

**Next, keep the conversational examples fixed and add the teacher to one copy.** Two continuations from `35a342754cfc…` share 2,816 AdamW updates at `1.2e-5`, including inherited optimizer state. `release-dialogue-20261227.jsonl` (`50e05401eebd…`) has 6,000 complete [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M) responses, 2,160 [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) human responses and 4,512 [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) answers including passage questions, extraction and summaries. There are 3,480 follow-ups. Use whole examples fitting the 768-position supervised batch bucket, not truncated completions. Rehearse 4,224 other rows drawn from two earlier tool courses. 4,512,088 inputs, 2,211,120 targets. Labels `dialogue-labels.jsonl` (`668f0d04ec4e…`), coordinates `82ff64de82aa…`, seeds 271727/271728. The small public reading and unfamiliar service panels are separate from these lessons.

`release-mentor-20261227` adds a full LFM3 demonstration to the gradient on every eleventh update. Use exactly the stored distributions and complete reasoning, transition and answer, not a teacher score on the student's answer. The 256 prompt IDs are distinct from the ordinary conversation examples. 88 low-effort and 168 native generations, `distil-order.jsonl` (`cd121124251d…`, seed 271729). That's an additional 362,443 reasoning tokens, 245,344 reply tokens and 768 controls. Apply the 70% forward KL / 30% label mix at 502,806 aligned byte positions with mean retained teacher mass 93.22%. Retain the existing marker and opening losses. Study driver `mix_turns.py` (`a97914be33d9…`). Compare the value of **adding** these examples, not equal compute or soft vs hard targets.

**How we'll tell.** Use paired seeds, normal chat sampling and the full context budget. Judge what the response actually answers, separately from fluency. For [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k), score the first substantive exchange after the greeting and the follow-up using the model's own replies. Separate development, second-look and sealed files (`5fb8535ef483…`, `bf2cd34d3321…`, `757ed604a2ad…`). Check unseen three-tool menus in original and rotated order, then with the right tool removed. Never dispatch. Short passage questions use a distinct MCTest/RACE subset of CoQA validation, excluding the previous evaluations and any matching training story. Development/confirmation manifests in `release-study-20261227/{menus,reading}` (`f817d387e0e0…`, `2a4271e4acac…`). These are diagnostic slices, not official benchmark results.

### 17:52 UTC · Is the student listening to the latest question?

A blind model grader, with order shuffled independently within each thread, gave the original assistant 1 fully useful and 2 partially useful answers across the first 36 user turns. Corrected turn training got 0 full, 1 partial. These are the first 24 development requests, including both replies for the 12 multi-turn cases. The original's only full credit was “NO” to whether the moon directly affects human emotions. Very low floor, small panel and subjective grading: don't select on this difference. `turn-audit-blind.json` (`ddcdf46dbc44…`) keeps the exact replies, rubric and hidden order for review.

**Simpler exchanges.** [Hugging Face's Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) was written for small assistants. The four Smol-SmolTalk train shards contain 2,252 such conversations but only five different greetings. Skip incomplete exchanges, held-out user matches and duplicate user sequences. From 1,562 threads, teach 1,500 initial substantive answers and 3,000 follow-ups. Half start at the question, half keep the greeting. Give the greeting itself just 24 targets, not thousands. All responses intact. This is targeted replay of a public source, not a claim that every training example is new to Waltzer.

`release-everyday-20261227.jsonl` (`9c886c433d08…`), labels `8be1a13d1405…`, origins `6030379b8e08…`. Seeds 271730/271731. 1,000 updates with 1,476 earlier-skill reviews; 651,345 inputs and 175,932 targets. Compare ordinary supervised training to `release-information-20261227`, from the same **original** assistant, same order, AdamW state and `1.2e-5` rate.

**Change one loss.** Inspired by [Gu et al., CIG-SFT](https://arxiv.org/abs/2610.12995), equations 7 and 19. Their results are on much larger math and coding models. Here the frozen assistant reads the *same* correct answer twice, with the current request present or blank, leaving the conversation history in place. If seeing the request reduces the surprise of a word, give it more weight than generic filler. Use their temperature 0.3, a detached coefficient and a 25% ordinary-loss floor so unlikely targets and stops still teach. Rehearsal unchanged. This **also changes the average gradient scale**, so any apparent gain merits a scale control. Local driver `cue_loss.py` (`a1b30284e779…`). No changes to generation.

### 18:04 UTC · The teacher changed the opening decision, not reliable completion

**Both branches finished.** `release-dialogue-20261227/step-2816.pt` (`f108dc2e3402…`, 376 s) and `release-mentor-20261227/step-2816.pt` (`e3be97a4adb0…`, 480 s) reached 49,656 cumulative updates. Each peaked at 3,777 MiB and recovered one FP16 overflow. Checked final offset, optimizer checkpoint and parent hashes. The mixed training counters reconcile to 256 teacher turns, 608,555 hard targets including controls, 306,429 aligned reasoning events and 196,377 answer events.

| Development measure | Original | Conversation labels | Labels + LFM3 |
|---|---:|---:|---:|
| Short greedy conversations, both correct /96 | 7 | 9 | 9 |
| Short greedy follow-up /96 | 20 | 23 | 24 |
| Short greedy repetitions /96 | 31 | 33 | 35 |
| Everyday own history, full / partial out of 24 replies | 0 / 5 | 2 / 5 | 2 / 4 |
| Everyday supplied history, full / partial out of 12 | 0 / 2 | 0 / 0 | 0 / 1 |
| General own history, full / partial out of 36 replies | 1 / 2 | 0 / 3 | 0 / 2 |
| General supplied history, full / partial out of 24 | 1 / 1 | 0 / 1 | 0 / 1 |

The blind model reviews (`everyday-one`, `everyday-one-given`, `practical-one`, `practical-given`) used paired normal sampling. “Own history” on general chat includes the same 12 single-turn samples plus both turns of the other 12. Do not sum those rows. Individual grades can be generous. On what to wear outside in the cold, the original answered “Eggshells.” The label student suggested warm clothing and then warm socks. The teacher student suggested gloves for the user's feet. Both students still invented facts about dolphins.

**The actual failure is not a short evaluation limit.** On the general panel the teacher student opened THINK on three of 48 sampled turns (including separate supplied-history and replay calls). All three ran out of the **full** 8,192-token context without closing or answering. 24,168 re-encoded thought tokens, no useful reply from those three calls. The other models never opened THINK here. Neither did any model across the 48 everyday generations each. The old 64-token greedy test additionally blocked one follow-up on labels and five with LFM3, including three invalid controls. Don't mix that with the full sampler.

**Retention, same two trained students, 32 groups.** Labels → LFM3: exact calls in both positions 17 → 19, text with the correct tool withdrawn 25 → 24, all three together 12 → 15 (three repairs, no losses). Each had one reversed-menu proposal run to the physical context limit, plus two malformed calls. Both returned 64/64 literal YES/NO strings and got 44/64 answers right. Normalized reading spans 8 → 8 (zero byte-exact), correct `UNKNOWN` 18 → 21. Small evidence for retained tools, not for better reasoning. Even the whole-dialogue result is a trade: one fix and one loss between students. Don't promote either. Keep the two short-conversation forks independent.

### 18:16 UTC · Short conversations, then questions with evidence

**No convincing gain from reweighting the words.** Plain short-conversation practice (`c23203228b32…`, 85.68 s) and the information-weighted fork (`6251949ca17b…`, 83.95 s plus about 30 s to score the labels) both reached 45,600 cumulative updates, 2,836 MiB peak, no retries. Frozen token scores `81d28b9d0c88…`: 103,443 of 163,227 non-rehearsal targets had positive credit. Mean credit 0.229. Noninitial pieces also present in the new request averaged 0.398, history-only 0.157, others 0.172. The floor brings mean weight to about 0.45, not 1.

| Measure | Original | Plain short replies | Reweighted |
|---|---:|---:|---:|
| Both greedy answers correct /96 | 7 | 6 | 6 |
| Individual greedy answers correct /192 | 52 | 51 | 51 |
| Repeated replies /96 | 31 | 34 | 32 |
| Everyday own history, full / partial out of 24 | 0 / 4 | 0 / 6 | 0 / 7 |
| Everyday supplied history, full / partial out of 12 | 0 / 1 | 0 / 3 | 1 / 4 |

All 48 real-sampler generations per arm finished without THINK. In `everyday-two` the gain over plain practice is one more partial reply. Even the identical original changed by one partial on regrading. Asked about cold feet, one model suggested knee pads and the other keeping the feet cool. No case for adopting this loss.

**Protect tool use, not just fluency.** Rescored the unmodified assistant on the earlier 32-group sampler: 44/64 YES/NO correct, 10/32 normalized spans (zero byte-exact), 18/32 unknown, 17/32 exact calls in both orders, 26/32 text when unavailable, 12/32 all three. Different test: 48 unfamiliar service requests from [SGD](https://huggingface.co/datasets/google-research-datasets/schema_guided_dialogue) and [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) APIGen, equal numbers, one or two arguments. Exclude training names/descriptions using the local plans through the parent. With the normal sampler the parent got 18/48 exact in position one, 21 after rotation, 31 names correct in both, only 15 whole calls correct in both. With the target withdrawn it gave text on 47/48, not necessarily a *useful* refusal. No dispatch. `menu_trials.py` (`69b91e56e143…`) saves all three outcomes.

Only **one** of the 96 positive-menu mistakes or successes was a plain argument swap. Of 96 proposals, 39 were correct, 12 invented values, 12 used other literal spans, nine repeated a field, 11 were malformed, seven made no call and five chose a different tool. Two-field questions containing quoted values got **0/20** versus 9/26 for two unquoted, space-aligned fields. Different tasks and sources, not yet a controlled effect. Try training on quoted and unquoted literal fields without ever changing the inference input.

**Reading study, running.** Fork `3f7d22de501c…` again. [CoQA](https://huggingface.co/datasets/stanfordnlp/coqa/tree/0d9e9952f1ef6e5415492d3d84b5873259137e3c) train `4272ee344ef2…`: 1,024 each from CNN, Gutenberg and Wikipedia, no MCTest or RACE. Exclude duplicate stories and normalized validation matches. Use the actual passage and first four consecutive exchanges. No unknowns or repeated questions in these examples. Each of the 12,288 answers is supervised separately, including 9,216 follow-ups and 1,633 yes/no. Keep 2,400 complete Everyday turns and 3,744 earlier skill reviews identical across runs. Seeds 271732–271734. `story-source.jsonl` `e07acf4bd1d6…`, origins `d38cfe8e3073…`.

- `release-stories-20261227` (`57487482d3fc…`): normal assistant serialization, 5,764,197 inputs, 182,366 targets.
- `release-boundary-20261227` (`a1cf3dba8f3b…`): give only the nonbinary story answers an initial space, including when part of earlier history. Same batches, 5,760,428 inputs, 180,990 targets. Of 10,655 nonbinary answers, 1,965 → 7,753 now have exactly the same token sequence as a span of the opening user message. That includes the question as well as the passage. This is a tokenizer property, not accuracy.

3,072 updates each, `9e-6`, save every 768. No inference-time trimming or inserted words. Compare the same 40 development exchanges (31 held-out validation stories), normalized single-reference exact match and word F1, second turn with either the model's or the original first answer. A further 60 exchanges on 47 stories are for confirmation, not tuning. This is a selected short reading task, not the CoQA leaderboard.

### 18:24 UTC · Separate using evidence from guessing, and copying from tool selection

`release-stories-20261227/step-3072.pt` (`b9a571e28459…`) finished its 3,072 updates in 465.48 training seconds, cumulative 47,672. 2,996 MiB peak, one recovered FP16 overflow. Verified plan, parent, tokenizer, final cursor and latest snapshot. The user requested a 15-minute GPU break. Stopped the second branch at 18:17:37 UTC, before its first recovery point. Archived its short progress record (`5e28489c75ac…`) separately. Restart it from the same original parent no earlier than 18:32:37. The session still ends by 19:25.

**Selection before looking at the reading results.** Count correct free-text spans separately from binary answers, and report how often *both* answers are right when the second turn gets the actual first reply. Use the same sampling settings and seeds. Estimate uncertainty by resampling whole stories, not treating every turn as independent. For a diagnostic, `reading/question-only.jsonl` (`144f9d2e7860…`) removes the passage from each opening question and keeps the same ID. A lower score without the passage is evidence that the extra information helps. Do not penalize an appropriate refusal to guess a missing fact.

**Next comparison.** The 25 December quote test changed the prompt at inference and could corrupt literal text. Instead, leave inference alone. Use the same 3,072 training questions in three versions: original list of three same-arity tools, cyclically rotated list, or unrelated replacement of the right tool. A positive proposes one inert action. A missing operation gets one of the existing no-tool replies. No execution, generated tool result or new invented user task.

- Reuse the training-only v3/Glaive/ToolACE pool in `rebinding_plan.py`. Exclude evaluation questions, descriptions and names; require distinct scalar fields present once in the request. Filter likely standalone computations and compound actions. This is noisy rehearsal, not a new held-out source. `field-source.jsonl` (`c7212043bac0…`): 1,568 target names, 1,024 one-field, 1,728 two-field and 320 three-field tasks. Of 5,440 argument values all occur exactly once in both renderings. On 1,098 requests the user mentions them in a different order than the declaration.
- Keep ordinary user text in the control. In the treatment, quote eligible values in one positive presentation and about half the missing-tool versions. Changed 1,487 original-order, 1,487 rotated and 1,456 missing-tool prompts. No label changes. Validate each new target through the runtime parser. Same tool and argument bytes, including spaces, and same EXECUTE or text stop.
- Planned 2,560 updates: 9,216 field examples, 1,536 [Smol-Constraints](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) examples from the train split, 1,536 additional Everyday turns, 2,304 reading replays and 768 older skill reviews. Seeds 271735–271739. Original questions with whole answers, not requests to produce bullets without a topic. Deduplicate question stems, exclude similar stems to the held-out format cases, check the requested count and screen for missing source documents. 1,032 list, 360 sentence, 96 placeholder and 48 word-count requests. This does not certify every answer as correct.
- Judge useful content apart from output shape. The 24+24 format panels (`7252f4c1c1b2…` manifest) are heavily skewed toward lists. A well-formed list of irrelevant claims fails the content test. Use ordinary user questions and unfamiliar menus to catch regressions. Reserve the separate confirmation data until after the candidate is fixed.

### 18:46 UTC · Copying a passage is easier than picking the right phrase

Resumed at 18:32:37 UTC. `release-boundary-20261227/step-3072.pt` (`834663900c37…`) reached 47,672 cumulative updates in 562.08 training seconds, 3,007 MiB peak and one recovered overflow. Both reading checkpoints have the original parent, complete cursor, optimizer state and matching saved plan. The slower run shared the desktop GPU under different conditions, so this is not a speed comparison.

| Development measure | Original | Ordinary story answers | Space-aligned story answers |
|---|---:|---:|---:|
| Exact free-text answers /53 | 7 | 9 | 10 |
| Free-text predictions actually found in the passage /53 | 21 | 29 | 42 |
| Exact yes/no /27 | 13 | 16 | 15 |
| Opening / follow-up correct, each /40 | 8 / 12 | 9 / 16 | 10 / 15 |
| Follow-up given the reference first answer /40 | 11 | 15 | 14 |
| Both correct with own history /40 | 2 | 5 | 3 |
| Mean token F1 over 80 answers | 34.6% | 37.3% | 42.2% |
| Blind review fully correct /80 | 26 | 27 | 36 |
| Both answers correct on earlier greedy control /96 | 7 | 8 | 5 |
| Unfamiliar calls right in both orders /48 | 15 | 13 | 10 |
| Unfamiliar names right in both orders /48 | 31 | 29 | 29 |
| Text when the intended operation was absent /48 | 47 | 47 | 48 |

**Measured, not a diagnosis of comprehension.** All 80 replies per model ended normally. The aligned student copied a passage string twice as often but just three more exact free-text answers than the original. Paired bootstrap over 31 stories, 5,000 resamples: +7.6 F1 points, approximate 95% interval −2.0 to +18.2. The 27 free-text opening questions with the passage removed got **zero** exact matches from each model. Restoring it gave 2, 3 and 4 correct respectively. On “Where is the park?” the original guessed Oakland. The aligned version said “next to the hotel” with the passage and guessed New York City without it.

**Check the judge too.** Each anonymous candidate received its own prior replies. The grader saw both questions, the passage and one reference per question (`reading-one-blind.json` `e4e33ad978b1…`, grades `2c84e5f198c9…`). It allowed valid alternatives such as “in the castle” for “the castle”. It also credited “the beach” where the reference says “summer camp”: Sally went to both, but only met the friend at camp. It sometimes penalized a reference-matching follow-up after the model introduced the wrong person. Don't treat these subjective grades as the main score.

**Costs.** Against the original, the aligned model fixed one joint tool case and lost six. The paired change over 27 target-name groups is −5/48 (approximate 95% interval −9.4 to −1.1 cases). Fewer malformed proposals, but 14 repeated-field failures in 96 positive menus versus nine. Old greedy reasoning follow-ups fell 6 → 2 of 24. This is not a replacement for the parent.

**Next, try to repair the tradeoff.** Continue two *experimental* copies of the aligned reader because it has the strongest evidence-copy signal to preserve. Require recovery on tools and check conversation, not just reading. `release-fields-20261227` (`dc62ae0a12fc…`) vs `release-punctuation-20261227` (`7f955e1953a8…`), 2,560 steps at `9e-6`, save every 640. Same ordered 413,060 supervised tokens (`0935f8edfb05…`), same shared batches (`724fdda59cf4…`), origin index `1af28133abb6…`. Quoting changes the input total from 2,602,889 to 2,620,823. No duplicate supervised prefixes found outside the 768 old reviews. Do not select either by training loss.

### 19:00 UTC · Tool practice repaired the reading branch. Quoting didn't win.

`release-fields-20261227/step-2560.pt` (`c07bce66a144…`, 257.62 s) and `release-punctuation-20261227/step-2560.pt` (`7769bc3bf465…`, 255.45 s) reached 50,232 cumulative updates. Each peaked at 3,319 MiB with one recovered overflow. Checked plan offsets, parents, tokenizer, snapshots and optimizer configuration. The user quotes are the only change between the two input plans. Comparisons against the original also include reading, everyday conversation and old skill practice.

| Development measure | Original | Reading parent | Ordinary fields | Quote augmentation |
|---|---:|---:|---:|---:|
| Unseen names right in both orders /48 | 31 | 29 | 34 | 33 |
| Whole call right in both orders /48 | 15 | 10 | 20 | 19 |
| Of those, SGD /24 and APIGen /24 | 9 + 6 | 7 + 3 | 11 + 9 | 11 + 8 |
| Exact calls over all positive presentations /96 | 39 | 30 | 48 | 47 |
| Explicit stock refusal when absent /48 | 46 | 44 | 48 | 48 |
| Free-text reading answers correct /53 | 7 | 10 | 11 | 11 |
| Total correct including yes/no /80 | 20 | 25 | 25 | 26 |
| Reading word F1 | 34.6% | 42.2% | 43.6% | 43.8% |
| Short greedy conversations, both right /96 | 7 | 5 | 6 | 6 |

The ordinary field course repaired 11 and lost one joint menu case against its own reading parent. Against the original it repaired seven and lost two (net +5, approximate 95% interval −1.3 to +11.3 over 27 target-name groups). Both orders matter. For a three-bedroom apartment in San Jose, the reader repeated `3` for both fields on the rotated menu. The new student recovered the city and the number. That does not make it reliable: 11 of its 96 positive proposals still repeated a field and 12 failed to delimit an argument.

Quote augmentation improved quoted **single** arguments 9 → 12 of 16 positive presentations, but quoted **pairs** fell 2 → 1 of 20. Both-order success net −1/48 against ordinary practice (one repair, two losses). The first `apigen:3233` proposal used the full 8,094 remaining tokens without finishing. It did not enter THINK. The original, reader and ordinary field branch had no such failure on this panel. Keep ordinary field practice for the next comparison.

**Don't overinterpret abstention.** The original gave text 47 times when the requested tool was missing but one was the false assertion that UTF-8 is encryption. The aligned reader sometimes answered a locally solvable question correctly without a function (“Is the letter 'b' a consonant?”). All 48 missing-menu responses from each new branch were stock refusals. That's useful for an unavailable hotel search but unnecessarily unhelpful when a fact is obvious. Separate explicit refusal, no call and usefulness.

**What did we gain in instruction following?** On the 24 Smol-Constraints questions, original / ordinary / quotes passed all measured formatting requirements on 15 / 15 / 13. Blind grading **ignoring format** found 3 / 3 / 5 fully useful answers. Only **3 / 1 / 3** got both right. Asked for a pizza recipe, the ordinary student gave bullets about making pizza sauce suitable for smoothies. No exact prompt, reference or complete training question stem in either format panel among the 1,536 newly selected lessons. Templates and topics recur. `formats-fields-grades.json` `6fc49607e101…`. Separate reading review `6a9bc2400627…` gave 26 / 37 / 37 full credits of 80, subject to the same grading limitations as above.

**Control running.** `release-direct-fields-20261227` starts the exact ordinary plan `dc62ae0a12fc…` at `3f7d22de501c…` rather than `834663900c37…`. This skips the 3,072-update reading phase, not the 2,304 reading examples inside the mixed course. Same `9e-6`, 2,560 steps. Test whether the extra phase earns its time after considering ordinary conversations and tools.

### 19:06 UTC · Freeze one candidate, not a new default

**Is the reading phase necessary?** `release-direct-fields-20261227/step-2560.pt` (`d0712cbdd69c…`, 256.02 s, 3,319 MiB, one recovered overflow) reached 47,160 cumulative steps. The only checkpoint configuration difference versus `release-fields` is the parent. The two routes tied at 25/80 exact reading, 11/53 free-text and 3/40 whole exchanges. Direct training did better on openings (13 vs 10), worse on follow-ups (12 vs 15) and word F1 (39.0% vs 43.6%). The extra reading phase cost 562 s for an uncertain 4.6-point F1 difference (paired interval −0.5 to +10.1). Robust calls 19 vs 20; old greedy dialogues 3 vs 6. Direct formatting 17 vs 15, but no fully useful **and** compliant answers vs one. Both scored 0 full, 6 partial of 24 everyday answers.

I froze `release-fields-20261227/step-2560.pt` (`c07bce66a144…`) at **19:06:09 UTC**, before running the four confirmation panels. Prefer the better follow-ups, no observed runaway tool proposal, and the slight tool advantage. This is a working candidate, not a finding that the more expensive route is necessary. Selection receipt `release-study-20261227/frozen-choice.json` (`c68474ddce3d…`), 11 endpoint receipts in `checkpoint-ledger.json` (`7c020d012abb…`). The 25,232 completed updates are **across forks**, including a disqualified pilot; the candidate itself adds 5,632 updates to the existing assistant. Chat still loads the original.

### 19:12 UTC · Fresh confirmation: stronger passage answers, no clear tool or chat win

Same decoding per ID and turn, temperature 0.9, top-k 50, top-p 0.95, repetition penalty 1.15, phrase penalty 4, no cap below the physical context. No retraining or model selection on these results.

| Unused confirmation cases | Original | Frozen candidate |
|---|---:|---:|
| CoQA individual answers, normalized exact /120 | 22 | 45 |
| Of those: free text /81 | 10 | 21 |
| Of those: yes/no /39 | 12 | 24 |
| Follow-up with own first answer /60 | 6 | 20 |
| Follow-up with supplied first answer /60 | 6 | 21 |
| Both turns correct with own history /60 | 1 | 9 |
| Mean reading word F1 | 23.2% | 47.2% |
| Correct name and arguments in both menu orders /72 | 30 | 30 |
| Wrong proposals when target missing /72, lower is better | 13 | 8 |
| Both exact calls and no call when absent /72 | 25 | 26 |
| Everyday fully / partly useful out of 64 replies | 1 / 8 | 2 / 15 |
| Whole everyday exchanges fully useful /32 | 0 | 1 |
| Smol-Constraints format /24 | 16 | 16 |
| Fully useful and correctly formatted /24 | 3 | 1 |

**Reading transfers to new stories.** 47 distinct stories, no shared story with development. Use 5,000 paired resamples of stories: +23 exact answers, approximate 95% interval +10.5 to +36.2; +24.0 F1 points, interval +14.0 to +34.5. The candidate fixed 16 follow-ups and lost two. Asked what Frank attacked with and what it was made of, the parent replied “blanket” twice. The candidate got both “sword” and “cardboard”. The blind model grader allowed paraphrases (`reading-confirm-grades.json`, `97de90b1d795…`): 32 → 64 fully correct. This is secondary. It accepted “Martha” for the bird sitting outside and “Sandy” where the reference says “Justin” in a passage with several conversations. Even the better model got only 9/60 exchanges entirely right by the literal rule.

**Tool gains did not replicate.** Three newly right, three newly wrong in both orders. Joint wins/losses 5/4. The 72 requests represent 38 target names, disjoint from development, including the substitutes. SGD has only two targets repeated 18 times each. `FindProvider` stayed at 1/18, `GetEventDates` rose 3 → 4/18, APIGen fell 26 → 25/36. Resample by target name: net 0 exact (interval −5.7 to +3.9), five fewer absent attempts (−11.8 to 0). All other absent responses were explicit stock refusals. Some questions were directly answerable. No calls were executed.

**Ordinary conversation remains poor.** In 32 real threads after the greeting the candidate got one complete conversation: plants need water, nutrients and sunlight, then plants use sunlight for photosynthesis. With the provided first answer instead of its own, fully useful follow-ups went 0 → 3/32. The candidate also invented words such as “sleep-depoleration”. Same output-shape score with two fixes and two losses; useful content alone 4 → 2 of 24. Blind model grading, not human ratings (`everyday-check-own-grades.json` `27057037f734…`, `formats-check-grades.json` `c3b933f447e4…`). All text turns on these four comparisons finished. The gains do not justify promoting the candidate to a general chat default.

### 19:22 UTC · What changed when we changed only the words?

All of these diagnostics are **after** selection. They did not change weights, the frozen comparison or any default.

**A tool can be available, described accurately, and still effectively invisible.** All 18 held-out `FindProvider` requests mention a salon. The original description says “Search for a hair stylist by city and optionally other attributes”. Each model solved 1/18 in both menu orders. Insert “at a salon” or “at a parlor” after “stylist”, with identical token counts, seeds, requests, arguments and distractors. Original: 15/18 vs 2/18. Candidate: 12/18 vs 0/18. Three candidate completions in the salon condition were malformed. No tool ran.

Is “salon” just a better description? Change the *request* too. Keep the 16 cases where the entire serialized prompt has equal length in both menu orders and all four conditions. Scores require the correct name **and** arguments in both orders.

| Request / description | Original /16 | Candidate /16 |
|---|---:|---:|
| beauty salon / salon | 13 | 7 |
| beauty salon / parlor | 0 | 0 |
| beauty parlor / salon | 0 | 0 |
| beauty parlor / parlor | 6 | 5 |

The preference reverses. This is strong evidence for word matching on **one operation**, not 16 independent services. The same issue was present before the reading course. Inputs `wording-equal.jsonl` (`24a53628967e…`) and `wording-cross.jsonl` (`734fc6fa33fc…`).

**The shortcut pays in training.** On the 3,072 distinct mixed-course tool requests, ignore names and parameters. Count distinct shared English words of at least four letters between request and description. The correct tool is uniquely highest 2,346 times; 681 ties, only 45 outright losses. Two or more shared words occur for 1,428 correct tools but in just three menus with the target removed. In confirmation, the candidate got 30/55 robust calls where this rule won and 0/17 otherwise. Fourteen of those 17 were from the same salon service. Even with a wording match the model still has to place the right arguments.

**Best next experiment:** keep the requests, rotate accurate descriptions which do not repeat the user's nouns, and add wrong operations which *do* repeat them. Include cases where the right tool is missing. Compare against identical ordinary training, with different services reserved for evaluation. This tests whether the model learns the requested action instead of just finding a shared word.

### 19:22 UTC · Transfer, regressions and handoff

- **Answering from evidence:** [SciQ validation](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815), evaluation only. Without choices or evidence, neither matched the short reference on any of 32 science questions. On the 29 with an explicit reference in the support text, adding that text got 5 → 10 exact and 29.3% → 45.9% word F1. Six fixes, one loss. Exact matching penalizes good longer answers. This looks more like learning to extract than acquiring facts.
- **Missing evidence:** old 32-group regression suite, not a new independent test. Normalized spans 10 → 13, but correct abstentions when the passage lacked the answer fell **18 → 11** (one fix, eight losses). Both binary answers right 15 → 14. Both menu orders and the missing-tool control 12 → 16. Malformed tool responses 1 → 5. Missing *text evidence* and missing *tools* are different skills.
- **General conversation:** 16 OpenHermes requests and 16 two-turn Smol-Magpie threads (`reserve.jsonl`, first 32). Blind model grading gave 4 → 3 fully useful, 0 → 2 partial of 48 turns. Neither completed a whole thread correctly. Supplying the real first answer instead got one fully useful follow-up per model. Both fixed “They was walking” to “They were walking”. Both still struggled with the cow and parrot conversation. The candidate invented details such as a seed growing to “27 inches”.
- **Repeated familiar prompts:** 16 paired sampler seeds per question, *not* 16 different problems. The original always answered `1 + 1 = 2` and `5 - 2 = 3` on the addition and Sally questions. The candidate gave the simple addition equation alone 9/16, and a sound subtraction answer 3/16. Five subtraction replies ended with the right number, two with faulty reasoning. Sally replies ending in 3: 16 original, 11 after reading with the space, 6 after mixed-only, 5 after both. No THINK block in these draws. `sampling-study.jsonl` (`852adda74f48…`), `math-replay.jsonl` (`eab49b0dd8dd…`).
- **Does that mean generally worse arithmetic?** No clear change. Used original [SVAMP development](https://huggingface.co/datasets/ChilleD/SVAMP/tree/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef) questions, not a new holdout. Two different positive operands up to 20, both written in the story, no other numbers, verified single addition or subtraction, duplicate number-masked wording removed. Of 17 additions and 55 subtractions, blind reference-based grading gave **26/72 each** (5 + 21 vs 8 + 18). Nine gained and nine lost. Both wrote `13 - 17 = 4` for a haircut, a numerically right answer with invalid work. All 144 outputs, paired seeds and checkpoint identities verified; the live log filter missed `72/72` and returned nonzero, not the samplers. `arithmetic-transfer.jsonl` (`de5a2a68bf05…`), grades `bd0df27ec1c1…`.

**Decision:** retain the new checkpoint for work on grounded answers. Do **not** replace the original assistant. Next time protect abstention and actual arithmetic during reading practice, and check paraphrases rather than rewarding more of the same calls. `trained-models/waltzer/release-study-20261227/session-results.json` (`4f9441f66707…`) records the choice, paired comparisons and 43 artifact hashes. Verified the selected and original checkpoint hashes and left the three reserved panels unused. The scoped GPU worker was inactive, with no Waltzer compute process, at 19:22 UTC. Weights and prompt-level records stay local.

### 20:01 UTC · Prepare tool reasoning and task-level reinforcement learning

**Prepared, not trained.** Continue the reading and ordinary-field child at 50,232 updates (`release-fields-20261227/step-2560.pt`, `c07bce66a144…`). No chat or release change. The earlier [single-decision trial](#2238-utc--reinforcement-learning-changed-decisions-not-consistently-for-the-better) recovered some calls but also increased unnecessary actions. The new comparison asks whether thinking before an action helps Waltzer **finish** work. [Run and recovery](src/waltzer/docs/tool-rl.md).

On the workstation with CUDA hidden and Hugging Face offline, checked both v3 structured sources (8,516,598 training rows and 10,600 validation rows), the parent and base, rehearsal plans and pinned LFM3 files. Seed 271927. All selected recorded actions round-tripped through the assistant parser and recorded environment. Local course: `trained-models/waltzer/tool-rl-20261227/`.

| Split | Records | What was frozen |
|---|---:|---|
| Training pool `0697d2d9ae12…` | 16,384 | 7,949 tasks in 1,174 schemas. 8,192 single calls and 8,192 chains of 2–7 calls. |
| Mentor `cf7986830b84…` | 2,048 | 410 decisions after a user, 819 follow-on calls and 819 replies after results. 819,224 teacher input tokens, longest 722. No outputs yet. |
| Replay `c56a742b17af…` | 2,048 | 512 each from reading, logic/arithmetic, conversation and unavailable-operation training. |
| v3 development `ea6f8becb2e0…` | 384 | All 12 validation schemas. Only single calls, so this cannot measure chained execution. |
| Chain development `08835e950cb2…` | 128 | 24 schemas reserved from the v3 training source before selecting this course. Not independently unseen by all ancestors. |

**Word matching is less useful here.** Count distinct shared runs of four or more English letters in each request and tool description. The right first tool is uniquely highest on 4,677 training records, tied or beaten on 11,599, and alone on 108. On the chain panel it ties or loses on 113/128. Only 44 training workflows contain a second user turn. Multiple calls are not the same as dialogue practice.

**Pilot design.** Use 128 student updates at 2e-6 from the full parent state. First generate 32 complete teacher lessons in a separate process. Give LFM3 only the current menu, visible transcript and the next recorded decision as rationale guidance. Transfer complete THINK spans with byte-aligned forward KL and hard labels. Supervise the actual call or reply in Waltzer's protocol. Don't give the answer key to the student. The teacher is a demonstrator, not the reward judge.

Compare the same 32 teacher lessons, 32 rehearsals and 64 next-action labels with and without a [leave-one-out policy gradient](https://arxiv.org/abs/2402.14740). In the RL arm, draw four attempts per state. Half the groups start at the first request and half at later states. No bonus for thinking. An exact action unlocks the recorded observation, and only finishing earns full credit. Subtract already-earned credit before assigning later advantages. Strict text grading misses paraphrases and the recorded order can reject other workable routes. Track mixed-reward groups, completed tasks in both menu orders, missing-tool attempts, reading, abstention and arithmetic. No release threshold. No teacher generations, GPU measurements, restart trial or learning results yet.

### 20:39 UTC · Four samples gave a learning signal, but almost never a complete solution

Ran the [tool reasoning pilot](src/waltzer/docs/tool-rl.md) on the local RTX 2080. The student and matched control each started at `c07bce66a144…`, finished 128 successful updates at 2e-6 (50,360 cumulative), and saved their own optimizer, scaler and next draw. Both consumed the identical 32 lessons through receipt `33f73d454a04…`, plus 64 next decisions and 32 rehearsals. Frozen children in `assistant-think-20261225/`: `tool-rl-20261227/step-128.pt` (`b3392211ed50…`) and `tool-rl-control-20261227/step-128.pt` (`d207ae77675c…`). Neither replaces its parent.

**Teacher cost.** Native LFM3 generation plus scoring took 127.22 s, 4,132 MiB peak. All 32 requests produced usable lessons: six initial decisions, 13 further calls, 13 answers. From 12,395 teacher input tokens and 42,712 generated pieces, Waltzer received 46,710 reasoning pieces, 64 block markers and 657 verified action/answer tokens. Median reasoning length 838 student tokens, longest 5,651. The aligned events covered 95.3% explicit probability mass on average across lessons. The teacher saw the next decision as guidance, not the next observation. This is demonstration, not a measure of how often the teacher solves an unknown task.

| Training draws, four per state | From the user | From a later state |
|---|---:|---:|
| Groups with different rewards /32 | 18 | 6 |
| First sampled decision correct /128 | 68 | 11 |
| Finished the remaining task /128 | 2 | 6 |
| Attempts with invalid turns /128 | 5 | 1 |
| Generated decisions | 206 | 134 |
| Opened / closed THINK | 1 / 0 | 0 / 0 |

Only **24/64 groups** contributed a policy gradient. Starting later did not automatically simplify the problem: 23/32 of the supplied states required a text answer, and the grader mostly requires the exact recorded phrasing. Both the single- and multi-call tasks reward partial progress. The two successes from the user cannot be attributed to completed thinking: across all 340 sampled decisions the only THINK block never closed. The opening loss fell from 18.79 on the first demonstration to 6.35 on the last seven on average, but those were different requests. This isn't evidence of better reasoning.

**Student cost.** RL 192.63 s vs control 16.90 s, excluding the common teacher and held-out comparisons. Both peaked at 3,125 MiB and recovered two FP16 overflows. The RL arm sampled 15,277 tokens. Its last seven whole-task groups averaged 311 tokens per attempt versus 33 for the first 25. On the tiny eight-request checks each child completed one single-call task and no chains. Score the frozen models on the full development panels before drawing conclusions.

### 21:10 UTC · More explicit thinking after a result, no clear gain from RL

The user requested the GPU for gaming. Stopped the evaluation job and released the RTX 2080. Both 128-update runs had finished. The full multi-call comparison and decision probabilities below are saved under `trained-models/waltzer/tool-rl-20261227/`. The parent finished the single-call panel (158/384 initial calls, 16/384 strict completions). Interrupted the RL single-call panel. Neither the matched single-call comparison nor the new sampled transfer panels are complete. No checkpoint promotion or automatic restart.

**Multi-call development.** Same sampler and seeds, 128 requests from 24 schemas held out of this continuation, not necessarily earlier training. A proposed call only reveals the recorded observation when the operation and arguments match. No external actions. Counts use the original order unless stated otherwise.

| Measure /128 | Parent | Same lessons, no RL | Lessons + RL |
|---|---:|---:|---:|
| Exact first call | 51 | 51 | 52 |
| Exact first call in both menu orders | 34 | 37 | 38 |
| First two calls correct | 16 | 16 | 16 |
| All required calls correct | 8 | 8 | 8 |
| All required calls correct in both orders | 4 | 1 | 1 |
| Strict completion | 0 | 1 | 1 |
| Full answer credit after blinded review | 1 | 2 | 2 |
| Attempted a call or returned an invalid turn with the first tool removed | 128 | 128 | 128 |

The two children gave identical recorded outcomes on 126/128 original requests. Both reopened the same ticket correctly after checking the recurrence, but failed with the menu reversed. No model solved a chain strictly in both orders. The parent and both children proposed 126 calls and produced two invalid turns after tool removal. Another operation might sometimes be useful, so this is not 128 proven harmful actions.

**Check the grader.** Ten requests had at least one final text reply following all required calls. I shuffled and deduplicated the 14 different answers by request. A model reviewer saw the question, observations, reference and anonymous answers, not which checkpoint generated them. It accepted “Finding: R521 uniquely matches the sheet and both upright marks.” despite the extra label, and credited the parent's correctly reported trim fault. This secondary measure is subjective. Each model failed to complete the required calls on 120/128 cases, though not the same 120. In the single-call panel the parent included the normalized tool result in 134 answers but earned only 16 strict completions. A copied value isn't always a correct answer, but the language reward misses real successes.

**What opened and closed mean.** Count an opening when Waltzer samples `<THINK>`, a close when it samples `<END_THINK>`. Across 388 original and reversed multi-call decisions per model, the parent opened none, control opened six and closed four, RL opened five and closed four. All four completed blocks in each child led to an answer before the required evidence was collected. The RL model used the available context without closing on the derivative-offset task. Neither child's strict success used THINK.

**Separate model preference from sampling.** Feed each identical correct prefix through each checkpoint. Measure the first-token probability among legal choices, then count prefixes where THINK still has nonzero probability at temperature 0.9, top-50 and top-p 0.95. This supplies correct earlier calls, so it includes states the model cannot reliably reach by itself.

| Decision | Mean raw THINK, parent → RL | Retained by sampler, parent / control / RL |
|---|---:|---:|
| First call, 512 requests | 0.00454% → 0.0462% | 0 / 0 / 0 |
| Need another call, 219 states | 0.000028% → 10.71% | 0 / 146 / 145 |
| Need the final answer, 512 states | 0.00064% → 3.20% | 0 / 155 / 153 |

With no tools, THINK survived on none of 80 supplied-history reading turns and just one of 72 arithmetic questions for each model. The increased probability after observations is shared by the two children. It does not show RL caused it, or that more explicit reasoning improved decisions. The next comparison should distinguish choosing the next operation from returning a correct result in different words. First address the reward that rejects valid answers, and measure whether a block actually improves the next choice before scaling up sampling.

### 22:35 UTC · Prepare supervised tool practice and LFM3 distillation without RL

**Ready, not started.** Resume `tool-rl-control-20261227` from its saved update 128 (`d207ae77675c…`, 50,360 cumulative). The pilot's policy gradients cost an extra 176 student seconds without improving chain completion. Keep the supervised next decisions, LFM3 reasoning and four rehearsal families. Do not generate policy rollouts or change the chat default.

From the workspace root, when the GPU is available:

```sh
lab=trained-models/waltzer/assistant-think-20261225
HF_HUB_OFFLINE=1 uv run --offline --locked --group distillation python -Bu \
  scripts/waltzer_assistant/tool_rl.py "$lab/release-fields-20261227/step-2560.pt" \
  trained-models/waltzer/tool-rl-20261227 "$lab/tool-rl-control-20261227" \
  --no-rl --steps 512 --save-every 128
```

The parent argument identifies the course, not the restart point. The trainer reads the child's `latest.pt` with the optimizer, scaler, random state and data cursor. The local base, parent, course splits, objective files and cached LFM3 snapshot match the pilot. With CUDA hidden, the cache reader recovered all 32 lessons and the saved receipt `33f73d454a04…`. Nothing was generated.

The target is **512 total updates on this branch**, or 384 more. LFM3 first supplies 96 additional complete lessons. The next 96 prompts cover 20 opening decisions, 38 further calls and 38 answers; over-context lessons can change this mix. The student also gets 192 supervised decisions from 96 single-call and 96 multi-call cases, plus 24 examples each of reading, logic, dialogue and missing tools. Keep 2e-6 and review snapshots at 256, 384 and 512. Ctrl-C pauses either phase; rerun the same command to resume.

Compare against step 128 on the same development cases. Count correct operations and arguments through the whole chain, whether the answer uses the result, and whether the model stops when evidence or a tool is missing. Check reading and arithmetic before selecting anything. Reconsider RL only when sampled attempts can reliably supply both successful and unsuccessful examples and the reward credits valid paraphrases.

### 23:22 UTC · Waltzer learned to start a reasoning block, not to end one

**Finished the planned no-RL continuation.** `tool-rl-control-20261227` resumed at 128 and stopped at 512, 50,744 updates across the lineage. The three frozen snapshots at 256, 384 and 512 are `fcd3d2c21f98…`, `f37b67a1b3e0…` and `8b61cebda38b…`. The saved cursors and teacher receipts match the 64, 96 and 128 consumed lessons respectively. `latest.pt` is the same snapshot as `step-512.pt`. No change to chat.

The teacher needed 98 requests to add 96 complete demonstrations. Two would have needed 8,879 and 8,604 positions; both were replaced, not truncated. The 96 gave 20 first decisions, 38 later calls and 38 finishes. Waltzer saw 159,370 reasoning tokens, 192 boundary tokens and 2,258 action or answer tokens. It also practised 96 direct opening decisions, 35 further calls, 61 answers and 96 rehearsals. Training took about 45 minutes on the 2080 including generation and evaluation. LFM3 accounted for 567 s; the 384 student updates took only 57.3 s. Most of the time went into evaluating long replies at 256, 384, 500 and 512. Student peak 3,234 MiB, one additional recovered FP16 overflow.

**Same eight single-call and eight chain requests at each snapshot.** Results below are original order, not the larger 128-chain panel above. Mean loss weights each update equally within the preceding 128 updates. These are different training examples in each window, not a held-out loss curve.

| Update | Mean loss | Correct first call /16 | Correct calls across 8 chains | Strictly finished single / chain | THINK started / closed | Tokens sampled |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 1.535 | 5 | 2 | 1 / 0 | 0 / 0 | 333 |
| 256 | 0.885 | 6 | 4 | 0 / 0 | 3 / 0 | 24,328 |
| 384 | 0.876 | 6 | 5 | 1 / 0 | 3 / 0 | 24,087 |
| 512 | 0.741 | 7 | 5 | 1 / 0 | 5 / 0 | 40,144 |

At the additional recovery evaluation at 500, one of four THINK blocks closed. No chain was solved there either. From 128 to 512 the exact first call in **both** orders improved from 5 to 6 of 16. With the needed first tool removed, 10/16 still attempted a call or returned an invalid turn. Do not select the new checkpoint on these small samples.

**Isolate starting from stopping.** On the same 219 development states that require another tool, supply the correct history. Mean probability of opening THINK rose from 10.8% at 128 to 62.7%, 81.5% and 83.3%. On 512 states requiring a final answer it went from 3.2% to 46.8%. This measures choices given correct prior decisions, not actual task success.

Then give each snapshot the exact 96 new training demonstrations, stopping just before the expected control. This is a fit diagnostic, not transfer. LFM3 assigned the closing marker median probability 0.990 at the final aligned event. Waltzer's median opening probability went from 0.0129 to 0.878. Its median closing probability barely moved: 1.53e-8 to 1.70e-8. At step 512 the best rank of `<END_THINK>` at any of the 96 demonstrated endings was 16,242. It never made top-50 at any snapshot. Removing the nucleus filter alone would not fix this.

**Why investigate loss weighting next?** The opening label gets one third of the demonstration objective. The closing event shares the reasoning third with the rest of the block. The median ratio of the opening coefficient to the sum of the closing KL and label coefficients is about 1,116:1 on these examples. This is not a measured gradient ratio or proof of causation. The opening loss fell from 11.24 to 1.43 across the first and last windows, while reasoning KL moved only 2.44 to 2.31. Before adding more steps or RL, compare explicit closing supervision with the current objective. Check both the intended stop and premature endings, then require actual answers after thinking. No follow-on run started.

### 2026-12-27–28 UTC — Give END_THINK its own learning signal

**Question.** Does Waltzer keep thinking because we gave the opening marker a third of a demonstration but averaged its only ending into a long trace? The 128 cached LFM3 lessons had a median 1,121.5 Waltzer reasoning tokens. At the demonstrated end, LFM3's median stop probability was 98.4%. At earlier aligned positions the median *sum* of its stop probabilities per lesson was 0.000104.

**Intervention.** [Split the boundary weight](design-log/2026-12-27-waltzer-tool-think-boundaries.md) between opening and stopping. Give the latter 70% summed teacher stop/continue cross-entropy and 30% label loss at the demonstrated end. Keep the original reasoning (including its end) and action losses. Track empty blocks and correct decisions following a closed block separately. No forced stops, temperature changes, shorter traces or RL.

**Matched replay.** Code `a644e23c06`, parent `release-fields-20261227/step-2560.pt` at total 50,232, `tool-rl-20261227` course, `--no-rl --steps 512 --save-every 128`, learning rate 2e-6. New child `tool-stop-control-20261227`, not a continuation of `tool-rl-control-20261227`. The initial opening, reasoning and action losses matched exactly. At every saved point the parent, course, teacher receipt and settings matched the control; only the objective and evaluation source hashes changed. Each logged demonstration loss matched its components to within 0.000006. The RTX 2080 used 3,258 MiB peak allocated, retried two FP16 updates and spent 74.49 seconds updating weights; generating the uncapped evaluations took most of the wall time. Final checkpoint `step-512.pt` SHA-256 `2791ecbcde5fbb0d83f688852e7537f63d81bcff45ab0b64a2a3234e27917c1c`.

Means per 32 demonstrations, weighted by lessons in each logging interval. Losses are in nats. The total is not comparable across objectives.

| Updates | Opening | Closing | Stop/continue sum | Action |
|---|---:|---:|---:|---:|
| 1–128 | 13.22 | 18.08 | 13.35 | 0.743 |
| 129–256 | 5.66 | 15.75 | 12.41 | 0.635 |
| 257–384 | 3.67 | 13.58 | 11.07 | 0.630 |
| 385–512 | 2.16 | 12.03 | 10.39 | 0.605 |

**Does it recognise the end when given the right text?** At update 384 we supplied the next 32 intact lessons, before either run trained on them. Mean loss on END_THINK conditional on ordinary text or stop fell from 18.17 to 12.55. Median rank improved from 28,327 to 5,505, but not one ending ranked in the top 50. Estimated probability of continuing through the entire supplied prefix without stopping early was 99.95% versus 99.68%. This measures stop decisions along the teacher's path, not whether Waltzer can generate that path.

At update 512, on the same 96 **already trained** demonstrations as the earlier diagnostic, conditional end loss fell from 18.07 to 9.99. Median stop probability rose from 1.70e-8 to 3.70e-5. Just 3/96 endings reached the top 50 and only 1/96 survived the temperature 0.9, top-50, top-p 0.95 probe without repetition adjustments. The end beat the position 32 tokens earlier on 95/96 traces but beat **every** earlier position on only 9/96. A blanket boost to the stop logit could also trigger many premature endings.

**Does Waltzer finish the task on its own?** Same eight single and eight chained development cases, original menu order and identical random streams. Entries are old → revised. The checkpoints reuse the same tasks, not independent samples.

| Step | First decision correct /16 | Blocks closed / started | Tasks solved /16 |
|---|---|---|---|
| 128 | 5 → 6 | 0/0 → 0/0 | 1 → 1 |
| 256 | 6 → 4 | 0/3 → 0/1 | 0 → 0 |
| 384 | 6 → 4 | 0/3 → 0/3 | 1 → 1 |
| 500 | 7 → 4 | 1/4 → 0/3 | 1 → 1 |
| 512 | 7 → 4 | 0/5 → 0/3 | 1 → 1 |

The revised checkpoint generated 24,287 tokens versus 40,144 at 512 because it started fewer blocks, not because it finished them. Neither solved a chain. On 1,243 held-out decision prefixes with correct history supplied, mean opening probability fell from 2.91% to 0.50% initially, 83.3% to 61.3% when another call was needed and 46.8% to 26.5% before a final answer. Local reports are `opening-stop-control-*`, `stop-control-teacher-boundaries-*` and `stop-survival-{original,revised}-step-*` under the course directory.

**Decision.** Better learning signal, not a better assistant. Keep the original checkpoints and chat selection. For a next experiment, teach the ending before reinforcing more openings, contrast the correct end against tempting earlier positions in the same trace, and check first-call accuracy as well as natural closures. No further training started.

## 28 December · Can many complete demonstrations teach Waltzer to finish thinking?

### 00:21 UTC · Start from the reading and tool assistant

**Question.** After 512 updates on a small LFM3 course, Waltzer still ran through the end of the context on every sampled thought in the final comparison. Can it learn the transition from reasoning to a useful action by imitating many more intact examples? Try ordinary next-token SFT, not RL, live generation, a learned judge or a bonus for ending early.

The parent is `release-fields-20261227/step-2560.pt` (`c07bce66a144…`, 50,232 prior updates). Restore weights, AdamW, scaler and CUDA state. Preserve the existing chat choice and all ancestors. Local RTX 2080, 00:21:16–10:21:16 UTC including evaluation time. [Recipe, download commands and recovery](src/waltzer/docs/assistant-distillation.md#learn-from-public-reasoning-traces). Preparation `524c8b42db`, trainer `7950d2b47b`.

**Data.** Downloaded 89,888,640,716 bytes across five requested splits and verified each source against its published SHA-256. These are the complete selected files, not all the unrelated splits in the upstream repositories. Choose random offsets across each Nemotron file. Partition by a stable hash of the normalized opening user request *before* selecting a decision. Keep 64 distinct held-out requests per split. This does not claim that every tool name or paraphrase is novel. The short phase uses the shortest eligible thought by character length within each sampled training conversation; the mixed phase admits multiple decisions from other conversations. Neither cuts a thought or fabricates a stop. A single fixed-signature tool call or a text response must round-trip through the native parser, including the observed stop. Do not execute public calls.

| Source | Updates /20 | Short turns | Median thought tokens | Total supervised tokens |
|---|---:|---:|---:|---:|
| Nemotron v4 Agentic tools | 8 | 4,000 | 68 | 1,030,801 |
| Nemotron v4 multi-turn instructions | 5 | 2,500 | 611 | 3,660,503 |
| Nemotron v4 chat | 3 | 1,500 | 706.5 | 2,977,380 |
| SmolTalk2 agent tools | 1 | 500 | 34 | 27,957 |
| SmolTalk2 multi-turn reasoning | 1 | 500 | 350 | 431,106 |

That's **4,277,961 thought tokens** among 8,127,747 supervised public tokens in the opening pool. These are *available*, not counts already trained. Every shuffled block also has one original v3 tool decision and one reading, logic, dialogue or no-tool rehearsal. Equal update weight per turn, equal token weight within the turn, not equal token counts per source. Only the current reply is supervised. Long rows recompute hidden blocks and tile the vocabulary projection; the copy head still sees all causal history. Start at 1e-5 with no change to the 8,192-token context.

**Baseline.** Fixed sampling seeds, first 16 development decisions in each tool source. On Nemotron the parent produced four valid proposals, two correct names, **0/14 exact calls** and five errors. On SmolTalk2 it returned text for all 16 and **0/15 exact calls**. It did not start a thought on any of the 32. The original course's first eight single and eight chained development cases measured 4/16 first decisions and 0/16 completed tasks. A different 20-case diagnostic (four per source, correct reasoning supplied) measured 15.216 nats on THINK, 19.872 on END_THINK, 7.379 on the first token after it and 1.836 on the final stop. Zero correct closures ranked in the top 50. Track the preceding position too: raising every stop probability could shorten generation without improving the decision.

### 00:31 UTC · First complete thoughts, not yet correct tool selection

`open-sft-short-20261228/step-2500.pt` (`753a56a3145a…`), 449.46 training seconds, 3,569 MiB peak allocated. Three FP16 retries reused their original rows. `open_trace_score.py` (`38e49d6c1c`) measured all 320 development decisions with the correct prefix. Mean nats per turn, equal weight per decision:

| Supplied reference | Parent | +2,500 |
|---|---:|---:|
| Opening marker | 14.737 | 1.431 |
| Thought content | 3.094 | 2.585 |
| Closing marker | 19.640 | 8.419 |
| First action token | 8.239 | 4.073 |
| Action content | 2.302 | 1.794 |
| Final stop | 1.649 | 1.903 |
| Whole turn | 2.959 | 2.319 |

The mean conceals two regimes. END_THINK loss is already 2.085 on 49 Nemotron calls and 0.535 on 50 SmolTalk2 calls, but still 14.459 on multi-turn instructions and 14.545 on chat. The cost of stopping at EXECUTE improved; the cost at the end of text worsened. Whole-turn loss improved on all 320, while the final stop improved on just 62.

**Let it generate instead.** First six held-out prompts per tool source. Five of five Nemotron thoughts and five of six SmolTalk2 thoughts closed naturally, none empty. One SmolTalk2 thought continued for 8,089 tokens and hit the context. Eight well-formed proposals, zero exact matches on 11 call targets. Four correct names, all `web_search`. In the full SmolTalk2 development panel all 50 call targets use that one operation. An alternative search query may be equally useful, and identifying that tool alone tells us little about routing. The Nemotron panel has 45 different names across 49 call targets. Keep it separate from SmolTalk2 and from the older executable-by-replay task panels. No external actions taken.

**Next.** Resumed from the exact 2,500 cursor. A further 160,401 public turns are ready for mixed-length training (160,943,779 targets of which 81,324,871 are thought pieces). Unlike the tool source, the Nemotron instruction/chat median barely differs across phases. The main change there is new contexts, not a curriculum from tiny to enormous responses.

### 01:16 UTC · Closing the block is learnable. Calling the right tool is harder.

**Session pacing.** At the user's request paused at update 4,279, confirmed the saved optimizer cursor was 4,279, and resumed there with idle time after successful optimizer steps until 09:00 GMT. No change to learning rate or objective. Before: an instantaneous 96% GPU use, 81°C, 86% fan. The adjusted 60-second mean was 68.37% use, 77.7°C, 76.37% fan, 172 W. Another minute later in the run averaged 67% use. The original 10:21:16 deadline still applies.

**Finished the first pool**, `open-sft-short-20261228/step-10000.pt` (`f4de9f29df5e…`, 60,232 total updates, 2,073.9 training seconds including pacing, 3,609 MiB peak, six recovered overflows). All 9,000 public demonstrations plus 500 original decisions and 500 other reviews. On the 320 held-out reference paths whole-turn loss fell to 2.127, thought content 2.360, END_THINK 4.037, action 1.634 and final stop 1.741. The 49 Nemotron calls reached 0.899 closing loss but 64 chat responses still averaged 8.387. Among 121 long thoughts (513+ tokens), only 12 had more than 10% probability on the supplied closing token, up from one at 2,500. Length and source are confounded.

**Natural sampling, same settings and seeds.** All 32 open tool prompts now elicited a nonempty thought and all 32 closed. Median thought length 23.5 on Nemotron, 35.5 on SmolTalk2. This does **not** mean all turns finished: one exhausted its context after closing. Of 14 Nemotron call targets, one correct name and zero exact calls. For the drone weather question it selected the live weather service but supplied `117.3` instead of `-117.3` for 117.3°W. SmolTalk2 had 13/15 correct names and 1/15 exact queries. Seven malformed or unfinished actions across the two sources. Waltzer proposed a tool on all three turns that should have returned text. On the paired original 8 + 8 tasks: 5/16 first decisions, 1/16 solved, 4/4 thoughts closed. It got portable equipment stock right, **but not when the tool order was reversed**.

| Development comparison | Parent | Short 10K |
|---|---:|---:|
| CoQA normalized exact /80 | 25 | 27 |
| Follow-up given own first response /40 | 15 | 13 |
| Both reading answers /40 | 3 | 3 |
| Reading word F1 | 43.58% | 42.95% |
| Correct name and fields in both menu positions /48 | 20 | 9 |
| Returns text if operation missing /48 | 48 | 27 |
| Both positions plus no false call /48 | 20 | 8 |
| Invalid or unfinished turns /144 | 12 | 43 |

The 48 service requests are the earlier development panel, not the reserved confirmation set. The joint criterion gained one and lost 13. When the target was absent, Waltzer tried calling a tool in 16 of 20 turns with thinking and one of 28 without. All 11 context exhaustions occurred on turns with thinking. This is an association, not a randomized comparison of thinking versus not thinking.

**Response.** Preserve this branch, then try a short SFT refresher from exactly this checkpoint. The first 256 six-row updates from the original training-only `release-fields-20261227` plan (`dc62ae0a12fc…`, 39,646 supervised targets) include 594 field proposals, 270 absent-tool examples, 270 reading answers and 402 other examples. Use 5e-6. Check whether it restores these earlier skills *and* whether the new reasoning behavior survives. No generation settings or public references changed.

### 01:29 UTC · How much rehearsal?

Same `open-sft-review-20261228` trajectory from short 10K, not two seeds. The second sample continued from 256 to 768 using the next 3,072 original examples, including 1,212 positive proposals and 666 absent-service examples. `step-256.pt` (`fff8f18d21d2…`, 35.1 s) and `step-768.pt` (`4023d81d6c39…`, 105.4 s total), no overflow retries.

| Same development panels | Short 10K | +256 | +768 |
|---|---:|---:|---:|
| Reading exact /80 | 27 | 26 | 27 |
| Reading word F1 | 42.95% | 44.65% | 46.41% |
| Correct fields in both positions /48 | 9 | 15 | 17 |
| Text when service absent /48 | 27 | 35 | 38 |
| Both positions and no false attempt /48 | 8 | 11 | 15 |
| Menu turns hitting context /144 | 11 | 0 | 0 |
| Public thoughts closed / opened on 32 | 32/32 | 29/29 | 25/27 |
| Public turns hitting context /32 | 1 | 0 | 5 |
| Correct Nemotron name /14 | 1 | 5 | 3 |
| First local task decision /16 | 5 | 4 | 7 |
| Local tasks solved /16 | 1 | 1 | 1 |
| Supplied END_THINK NLL /320 | 4.037 | 4.024 | 3.996 |

The refresher didn't erase the closing token. It mainly changed **where Waltzer starts thinking**. The first 256 updates reduced thinking from 75 to 26 of the 144 menu turns and recovered six two-order calls without losing any. The longer refresher reduced thinking to 11 and raised the joint score, but had five public context exhaustions, three of them after closing or without ever thinking. Neither got an exact Nemotron payload on these prompts. One `get_fruit_info('santol')` instead of `'santol fruit'` may be fine, but losing the west longitude sign or replacing 3,600 with 1 is not.

**Decision:** retain both. Start `open-sft-mixed-20261228` from the 256-step checkpoint (60,488 total), the one with zero context exhaustions across both menu panels and better Nemotron routing. Keep 1e-5, the same source proportions and full targets. Start at block 500 to continue rather than recycle the original course's review stream. Try 20,000 additional updates before deciding whether to increase the frequency of rehearsal. The 768-step checkpoint remains a useful alternate for old tasks. No default changes.

### 03:08 UTC · Twenty thousand broader updates: the difference between closing and answering

`open-sft-mixed-20261228/step-20000.pt` (`d29e90de3621`, total 80,488) continued the
256-update recovery checkpoint at 1e-5, starting at block 500. Took 86.6 min on the 2080:
eight mixed-precision retries, 3,608 MiB peak allocated. GPU busy averaged 71.5% over
90 s at the previous pacing, 66.6% over 120 s after nudging that to 0.75 active time.
The 18,000 public turns in this stage supplied 18,043,645 target tokens including
9,133,532 thought tokens. Cumulative public exposure **on this branch** is 27,000
turns, 26,171,392 targets, 13,411,493 in thoughts, excluding the separate direct
rehearsals. These are presentations, not a claim of unique problems.

The broader teachers helped even when prompts were held out. Across 320 reference
turns, mean closing-token loss fell from 4.024 to 2.265, full-turn loss from 2.132
to 1.965 (319 improved), and action loss to 1.521 (295 improved). Conditional on
the correct trace, the median probability of closing at the right boundary was 97%
for 33–128 thought tokens but only 9.5% for 513+. Getting a teacher's preceding
tokens and finding an exit from the model's own text are different problems.

- Same 32 public tool decisions, unforced: 32 nonempty thoughts closed. For the
  14 Nemotron reference calls it got four names and one exact call, for 15
  SmolTalk calls all names but zero exact queries. **None** of the three expected
  text responses after a tool produced one. Both Nemotron cases repeated a call
  already in the prompt, including one where the tool had explained its limitation.
- Old menu panel: 7/48 correct in both orders vs 20/48 before trace SFT, 28/48 text
  when absent vs 48/48, 7/48 joint. Only 7/64 available-menu turns with thoughts
  were exact, compared with 16/32 without. Those subsets differ in difficulty;
  that alone doesn't establish that thinking causes errors. Two exhausted context.
  Old scripted episodes: 6/16 first calls correct, none completed. CoQA 24/80
  exact (11 then 13), mean word F1 .391, all 80 stopped.
- First three held-out instructions, three chat and three SmolTalk constraints,
  each allowed the remaining 8K window: 9 starts, 6 closes, 5 nonempty answers.
  One ran out *after* closing. A finished answer still ignored a lowercase-only
  request. Tool-only completion made the issue look much more solved than it is.

Next compare two children from **this** checkpoint, each 1,536 × 6 at 5e-6.
`open-rehearse-field-20261228` (`0477de213328`) replays zero-based batches
[256,1792) of the frozen field course. `open-rehearse-result-20261228`
(`5834bfd443e1`) keeps the first two batches of every three in the same positions
(shared digest `37c970c7de8b`) but spends the third on **what to do after a result**.
From v3 `tool-rl-20261227/train.jsonl`, shuffle eligible chained then single
examples with Python RNG seed 281227. Take one randomly selected post-result call
from the first 1,536 chains, the final answer from the next 768 and from 768
single-call cases. Mask everything through the relevant assistant marker, keep
through EXECUTE or EOD. Sort by decision kind and length, batch in sixes and
shuffle batches with a fresh RNG of the same seed. No validation/chain probe
schema or ID overlap. Same 9,216 rows per child, 246,603 vs 236,844 targets.
No extra penalty for repeats: a second call is sometimes exactly what's needed.

### 03:20 UTC · The targeted post-result refresher didn't win

Both 1,536-step children finished with 82,024 lifetime updates, 3,319 MiB peak
allocation and no retries. Same tests, no forced thoughts, no external tool execution.

| Development measure | Mixed 20k | Ordinary field | Replace one in three with post-result |
|---|---:|---:|---:|
| Seconds of extra training | 0 | 216 | 230 |
| 320 reference turns: mean turn / close loss | 1.965 / 2.265 | 1.976 / 2.201 | 1.976 / 2.113 |
| Public tools: thought closes / starts out of 32 | 32/32 | 28/28 | 27/27 |
| Nemotron correct names / 14 | 4 | 4 | 4 |
| Text when a public tool result needed a reply / 3 | 0 | 1 | 1 |
| First correct / whole episodes solved of 16 | 6 / 0 | 7 / 0 | 6 / 0 |
| Older menus: both orders / missing / joint of 48 | 7 / 28 / 7 | 13 / 45 / 12 | 11 / 43 / 10 |
| Missing argument boundaries / 144 menu turns | 7 | 13 | 29 |
| CoQA exact / 80, word F1 | 24, .391 | 23, .387 | 23, .421 |

Targeted training loss on the extra follow-on calls fell from .322 to .182 and
on final answers from .771 to .636 (early vs late reporting windows). That did
not turn into more completed held-out episodes. There are only three expected
public post-tool replies in the quick panel. Expand that comparison before
inferring how often it can tell when it should stop calling.

Keep `open-after20-result-20261228/step-1536.pt` (`7daef21e6b2c`) for comparison.
Continue `open-after20-field-20261228/step-1536.pt` (`d0487bbf0097`) because it
recovered more menu decisions and made fewer malformed calls. Started
`open-sft-forward-20261228` at block 1,500, 8e-6 for the next 20k mixed updates.
This rate change is part of continued training, not a controlled LR comparison.

### 03:26 UTC · Correction: the first post-result comparison is confounded

The 29 missing argument boundaries warranted inspecting the actual labels. I used
`lesson_plan.encode` directly on raw v3 records when constructing **only** the
post-result supplement. The assistant uses `cf_plan.prefix` and `completion`,
which apply `spaced_case`: user strings and tool arguments start with one
separator space. The unaligned branch supervised 0/2,579 spaced tool arguments.
**Don't treat its score as evidence against post-result teaching.** No descendants
of this branch continued training.

All supervised argument boundaries in the existing course were correctly spaced:
11,053/11,053 in fields, 3,790/3,790 and 72,013/72,013 in short/mixed Nemotron,
406/406 and 4,140/4,140 in SmolTalk. The raw training tasks, decision offsets,
batch memberships, order and shared batches have been kept fixed for the rerun.
`open-rehearse-aligned-20261228` (`437b19093f6a`, same shared digest) frames the
3,072 supplemental decisions with the deployed helpers. This changed every
supplemental prefix and all 1,536 call targets, no final-answer targets. All 2,579
arguments now have the separator.

### 04:04 UTC · Which decisions actually receive gradient?

At 10,000 forward updates this branch has consumed 36,000 full public turns:
35,093,491 supervised tokens including 17,901,544 in thoughts. The second 5k
averaged 259 ms/update, four retries cumulatively, no early closes in the small
reference probe's top 50 immediately before the final thought token. This
doesn't measure what happens when sampling from an imperfect prefix.

The two 20k mixed schedules together (blocks [500,2500), **including the next
10k updates**) have this exact mix of public tool decisions, determined from
the frozen inputs, not inferred from the source names:

| Previous speaker | Next target | Rows | Mean target tokens |
|---|---|---:|---:|
| User | Call | 7,102 | 189 |
| User | Text | 2,135 | 756 |
| Tool | Another call | 5,194 | 135 |
| Tool | Text | 3,569 | 876 |

There are more calls than replies. On top of that, one decision's loss is the
mean over all its target tokens. An individual closing marker in a 135-token
call gets about 6.5 times the weight of the same marker in an 876-token reply.
That could help explain why a complete public trace leads to another call even
when the result suffices. It isn't proof.

**Freeze a second-exposure experiment, not a change to the full demonstrations.**
Two children will see the same 9,216 rows in the same 1,536 six-row updates.
Alternate public and field batches; field batches [1792,2560) are identical
(shared hash `068abb4c6c04`). Use only completed public training turns that fit a
native 2,304-input microbatch *for this additional review*, never trimming one.
Take the first 528 Nemotron and 48 SmolTalk turns in each of the four cells,
plus the first 768 each from instructions, chat and SmolTalk constraints, in
the existing per-source draw order from block 500. Last selected block 1767.
Sort each group by length, batch in sixes in lexical group order, shuffle public
batches with seed 281228. All of these turns already got full supervision.

- `open-rehearse-balanced-20261228` (`4e4af37baca6`): plain SFT, 3,374,567 total labels.
- `open-rehearse-focus-20261228` (`4f49f660092d`): retain END_THINK, the first
  action token, final stop, first name token, delimiters and first argument
  tokens. For each other public target in order retain loss if `randrange(8)==0`
  with seed 281229. 549,275 labels, same complete inputs, fields unchanged.
  This changes both relative weight and noise; compare the **same full**
  held-out labels and unforced responses, not raw training losses.

For sampled tool evaluation, append 43 cases from the rest of the two frozen
64-turn development panels: every remaining tool-result prefix plus all
remaining text targets. This brings the panel to 22 necessary follow-on calls,
14 expected post-result replies, 15 user-to-text and 24 first/user calls,
without rerunning the first 32 or changing seeds (case IDs determine draws).
This is a stratified diagnostic, not a real-world task distribution.

### 05:09 UTC · Correctly spaced post-result review and 45,000 public turns

Reran the 1,536 × 6 experiment at 5e-6 from exactly the same `mixed` checkpoint.
`open-after20-aligned-20261228/step-1536.pt` (`035051e56eab`) took 230 s with
zero retries. Missing argument separators on the old 144 turns fell from 29
in the invalid trial to 12, comparable with ordinary rehearsal's 13.
Both menu orders were now exact on 15/48 vs 13/48 ordinary, joint 14 vs 12,
missing-tool text 43 vs 45. Reading was 22/80 vs 23/80 (.400 vs .387 F1).
5/16 vs 7/16 correct first calls, neither solved an episode. Don't infer a
large difference from these small moves.

The preselected ordinary checkpoint continued to `open-sft-forward-20261228/step-20000.pt`
(`d42abb130583`, 102,024 total, 85.8 minutes, 8 retries, 3,608 MiB).
Public counts from the emitted intervals agree with the frozen draws:
45,000 presentations, 99,262,282 input tokens, 43,969,590 targets including
22,410,142 in thoughts. The 320 held-out reference turns improved from 1.976
to 1.900 (315/320), action loss from 1.530 to 1.477 (276/320), closure from
2.201 to 1.917. For thoughts longer than 512 tokens, median probability of
closing at the teacher's boundary rose from .095 at mixed 20k to .167 here.

| Same 75 public prompts | Ordinary | Corrected post-result | Ordinary + 20k |
|---|---:|---:|---:|
| Closures / started | 64/69 | 64/67 | 71/73 |
| Hits context limit | 6 | 3 | 3 |
| Valid call from user prompt / 24 call targets | 19 | 19 | 18 |
| Text from user prompt / 15 text targets | 9 | 7 | 8 |
| Valid next call after a result / 22 call targets | 14 | 13 | 16 |
| Text after a result / 14 text targets | 2 | 2 | 3 |
| Right response type / 75 | 44 | 41 | 45 |
| Correct name / exact arguments and name, of 46 calls | 21 / 1 | 21 / 2 | 22 / 2 |

The corrected model looked better on just the first three public post-result
replies (2/3 vs 1/3). That disappeared on all 14. None of these counts implies
the text was correct. Continue with the planned balanced and focused reviews
rather than baking the targeted v3 pulse into the recipe.

### 06:08 UTC · Giving transitions extra weight helped finish responses

Both planned reviews trained for 1,536 × 6 at 5e-6 from `forward` 20k,
ending at 103,560 total. `open-after40-balanced-20261228/step-1536.pt`
(`5799d1f7ae6f`) used 604 s and 3,814 MiB, `open-after40-focus-20261228/step-1536.pt`
(`8e7251f96df2`) 589 s and 3,212 MiB. No retries. 120 one-second readings
averaged 70.2% GPU busy and 76.5°C during balanced review.

| Same inputs and sampling seeds | Balanced, full replay | Focused replay |
|---|---:|---:|
| 320 references: close / stop loss | 1.856 / 1.263 | .867 / .666 |
| 320 references: entire turn / action loss | 1.898 / 1.477 | 1.906 / 1.493 |
| Median P(close) at correct boundary, 513+ thought pieces | .188 | .602 |
| 75 public tool choices: close / start | 70/71 | 71/71 |
| Right type, right name, exact call | 48/75, 26/46, 1/46 | 49/75, 24/46, 1/46 |
| Valid next call / 22, expected text after a result / 14 | 16, 3 | 17, 3 |
| Nine text requests: close / start, nonempty answer | 8/9, 3/9 | 9/9, 8/9 |
| Exhausted context across these 84 prompts | 8 | 1 |
| Generated tokens across the 84, median completed thought length | 60,002, 36 | 11,903, 37 |
| Old menus: context exhausted / 144; both orders, missing, joint / 48 | 7; 12, 40, 11 | 3; 11, 41, 10 |
| CoQA exact / 80; SmolConstraints fully met / 24 | 22, 13 | 22, 12 |
| Scripted first decisions, fully solved / 16 | 5, 0 | 7, 1 |

The focused review improved reference close loss on 320/320 and stop loss on
314/320. Importantly, the median *sampled* thought didn't collapse. Most of the
saved work came from fewer exhausted windows. On the nine text requests, five
of six balanced timeouts happened **after** thinking. Focus still failed the
lowercase request and returned only a JSON fence on the placeholder task.
These are completion gains, not a solution to instruction following.

The pre-session assistant chose the right type on 28/75, named 2/46, made zero
exact calls, answered on 13/14 completed-result prompts and made a valid follow-on
call only 1/22 times. It nearly always answered; the new student too often calls.
The focused branch's three post-result answers were all SmolTalk, none Nemotron.

**Next:** continue focus at 7e-6, block 2500. In `open-even-20261228`, schedule
two Nemotron examples per (last speaker × target kind) cell every 20 updates.
Other four public streams, direct training and review keep their original cursors.
The 16,000-row tool plan `3292a009b4ed` is in the inverse of `Pool` shuffle
order, so even after shuffling and resuming it gives two per cell. Verified
all 2,000 blocks. Select previously unused **complete** token rows in original
draw order starting at index 20,000, exclude warm and previous mixed token rows
and repeats. 255 Nemotron presentations in the previous 45,000 had repeated
within-source token sequences. Continue counting exposures rather than claiming
unique tasks. Train the first 1,000 blocks before deciding whether to continue.

### 06:56 UTC · Does fresh direct practice help a student learning from long answers?

At update 10,000 of `even`, 54,000 full public turns in this lineage,
53,536,437 labels including 27,105,470 thinking pieces. The small fixed
reference probe already lost most of the transition boost (close loss .715
at entry, 1.957 after 2,500 updates, 1.864 at 10,000). First action after
thinking was comparatively stable (1.944 → 1.926). Plan another transition
review **after** ordinary full supervision, not a limit on thought length.

Both `open-rehearse-polish-20261228` (`7c387094e68da8`) and `polishorig`
(`2a18e589699511`) share `d5751412b6279c`: 768 six-example updates drawn from
the first 1,000 `even` blocks. Keep whole records, including the same history.
Ahead of time, sample without repeating those prompt token sequences, only
from rows that fit the replay trainer. Seed 281230. Give 864 slots to answering
after a result, 576 each to the other three Nemotron tool choices; 288 SmolTalk
tool turns, 576 each instructions, chat and Smol-Constraints. 371,650 extra
target positions including 193,057 inside thinking. Alternate with 768 updates
of direct answers. The control draws these from the previous fields course.
The new arm changes the following practice, **not** the shared thought traces:

- 768 more train-only service requests. Each gets the same menu twice with
  the correct tool moved, then the correct tool removed. Use the original
  questions. Exclude old requests and reserved names, descriptions and queries.
- 512 CoQA train stories (172 CNN, 170 each Wikipedia and Gutenberg).
  Use the sixth, seventh and eighth exchanges, with the full story and all
  prior exchanges. Previously used stories are allowed; these are later
  questions. Exclude validation stories, RACE and MCTest, and keep the original
  answers. This adds 1,536 context-dependent replies per arm using new data.
- 384 more Smol-Constraints instructions and 384 natural replies from 192
  SmolTalk conversations. These are turns two and three, keeping the opening.
  Two disjoint sets of direct-practice prompts prepared for separate reviews;
  9,216 distinct token prefixes, no exact match against the 320 public probes.

These are two *practice recipes*, not an isolated comparison of the effect of
novelty. The direct answer mix, order, and label counts also differ (103,405
new-arm labels vs 119,235 old-arm labels). Check actual reading, calls, and
generated answers, not just likelihood under a supplied thought.

At 06:51 GPU busy averaged 69.5% for 90 s but fan speed still reached 85.8%
on average. Reduced just the training duty setting two points; next three
minutes averaged 67.3% GPU busy, 77.1°C and 84.0% fan. No driver or global
fan settings changed. Pacing still expires at 09:00 GMT.

### 08:22 UTC · Better tool recognition under reasoning, worse old menus

`open-sft-even-20261228/step-20000.pt` (`926c6210d487`, 123,560 cumulative)
added 18,000 full public turns in 5,282 s. Eight mixed-precision retries,
3,605 MiB peak. Totals for the main trace stream: 63,000 presentations,
141,801,449 input tokens, 63,291,747 labels, 31,907,796 inside thinking.
The separate reviews and direct practice aren't counted as more public turns.

Compared with the last pre-review 45,000-turn checkpoint, reference turn
loss fell 1.900 → 1.857, action 1.477 → 1.449 and close 1.917 → 1.573.
Action improved on 271/320 examples. But independently sampling the 14
post-result replies produced only one nonempty answer and 12 more calls.
For the 22 genuine follow-on calls the model assigned the call token mean
probability .992 **after the teacher's reasoning**, yet attempted just 16
using its own thinking. Reference loss is not a test of executing the task.

Fork twice at 5e-6 from this checkpoint. The new direct-practice branch
`open-after60-polish-20261228/step-1536.pt` (`673ad782de9a`) took 592 s,
the familiar fields branch `open-after60-polishorig-20261228/step-1536.pt`
(`5ef9f0831dec`) 569 s, both without a retry and ending at 125,096.

| Diagnostic | Before this session | New practice | Familiar fields |
|---|---:|---:|---:|
| Public decision type / 75 | 28 | 53 | 48 |
| Correct tool name / 46 | 2 | 30 | 24 |
| Valid next call / 22; post-result text / 14 | 1; 13 | 18; 4 | 16; 5 |
| Structured tool: name / 25; whole call / 25 | 2; 0 | 10; 3 | 7; 3 |
| Structured argument fields correct / 33 | 1 | 4 | 5 |
| Search tool / 21; mean query word F1 including misses | 0; .000 | 20; .444 | 17; .419 |
| Public decisions + nine long requests: closed / started | 0/0 | 81/81 | 79/81 |
| Exhausted context / 84; nonempty long answers / 9 | 2; 9 | 1; 9 | 3; 7 |
| CoQA / 80; both questions / 40; word F1 | 25; 3; .436 | 25; 3; .456 | 28; 5; .497 |
| All measured formatting conditions / 24 | 15 | 10 | 14 |
| Old whole calls both orders / 48; text on absence / 48 | 20; 48 | 10; 29 | 12; 29 |
| Scripted first decisions, fully solved / 16 | 4; 0 | 6; 1 | 6; 1 |

**Why split search from structured calls?** 21 of the 46 are web search.
“Birth year” and “birth date” can lead to the same sources but miss exact
string scoring. The word metric is a case-folded multiset overlap, not search
success. No tools were executed. For structured calls, require exact argument
strings in position under the right name. The unreviewed student chose the
weather tool for 117.3°W but sent positive longitude. That is a real error.
Similarly, closing the thought did not stop nonsense; the new-practice branch
wrote “1000m + 6000m = 16000 meters” when asked about a radio tower.

The new-practice review improved close loss on 320/320, stop on 312/320.
On **older positive** menus it was exact 7/50 when it chose to think and
21/46 when it didn't. That's a selected subset, not a causal comparison.
The previous fields arm retained more reading, formatting and old menu
performance, but its three additional correct reading answers were all
yes/no; both arms got 11/53 free-text spans. Keep both. Neither clearly
supersedes the starting assistant for app use.

**Last full stream.** Continue familiar fields at 5e-6 for 15,000 updates
from block 3500 using 750 of the remaining 1,000 blocks (13,500 new public
turns, plus 1,500 direct/review). The planned `finish` and `begin8` reviews
use exactly the same 9,216 inputs in order (`fb6417a0c16b15`), including the
second fresh direct set. Compare the earlier transition mask (`6a5bf578b2ba57`)
to also reinforcing the first eight real reasoning tokens of tool examples
(`186322f40c55f2`, +20,032 labels over 2,880 rows). No injected words, token
cutoffs or forced reasoning. In the first half of `even`, 71.6% of Nemotron
post-result call and reply openings could be matched on the first token,
14.4% on the first four, just .9% on eight. This suggests an earlier point
at which to teach the decision, not that any particular prefix is correct.

### 09:23 UTC · Last full-label stage: 76,500 public turns

`open-sft-late-20261228/step-15000.pt` (`c2b642e3052d`) reached 140,096
lifetime updates. It used 3,597 s of training, 3,603 MiB peak allocation and
seven recovered retries. This stage added 14,618,898 public labels including
7,238,098 reasoning tokens. Main-stream totals on this lineage, **excluding**
all old tasks, extra reviews and discarded siblings:

| Public training source | Complete assistant turns presented |
|---|---:|
| Nemotron tools | 34,000 |
| Nemotron instructions | 21,250 |
| Nemotron chat | 12,750 |
| SmolTalk tools | 4,250 |
| SmolTalk instruction constraints | 4,250 |

173,922,417 input positions, 77,910,645 supervised tokens, 39,145,894
inside thinking. On the fixed 320 development responses, full-turn loss
fell 2.959 → 1.857 → 1.837 (before this session, 63k, 76.5k), action loss
2.302 → 1.449 → 1.436. The last stage plus its preceding review improved
full-turn loss on 305/320 and action loss on 275/320. Median probability of
closing at the demonstrated boundary was still only 24.0% on long thoughts
(513+ tokens), almost unchanged from the previous full stage.

Removed pacing at the user's request at 08:58:43 GMT. No restart. Measured
65.4% GPU utilization at 08:50–08:57 vs 91.3% at 09:00–09:03, 77.0°C vs
79.5°C. Mean training update times over steps 5,901–7,900 and 8,001–10,000
were 278 and 201 ms. Driver fan readings sometimes exceeded nominal 100%;
no hardware or software thermal slowdown reported at 08:59:53.

### 10:05 UTC · Did more weight on the first eight thinking tokens help?

No clear win. `open-after75-finish-20261228/step-1536.pt` (`6cc4e403a7d9`,
434 s) vs `open-after75-begin8-20261228/step-1536.pt` (`4067d4c2f2cd`,
432 s). Same 140,096-update parent, 1,536 × 6 at 5e-6, 3,192 MiB peak each,
zero retries. Both finished at 141,632. No forced stops or tool execution.

| Same development prompts | Transition review | Also emphasize first eight |
|---|---:|---:|
| Reference close / first action / entire turn loss | .626 / 2.206 / 1.843 | .629 / 2.202 / 1.842 |
| Long reference thoughts: median P(close) | .648 | .644 |
| Public decisions: correct response kind / 75 | 53 | 50 |
| Search tool / 21; structured name, exact / 25 | 20; 5, 0 | 18; 6, 1 |
| Valid next call / 22; post-result answer / 14 | 16; 5 | 16; 5 |
| Nonempty long answers / 9; exhausted context / 84 | 6; 5 | 9; 2 |
| Closed / started out of 84 | 79/82 | 80/82 |
| CoQA / 80; word F1; all format conditions / 24 | 23; .416; 12 | 24; .433; 12 |
| Old menus, both orders / missing / joint out of 48 | 10 / 18 / 5 | 10 / 23 / 7 |
| Exhausted old menus / 144; scripted tasks solved / 16 | 2; 0 | 5; 0 |

The opening treatment changed **which** four post-result prompts got text in
each direction, without changing the count. One more yes/no question correct,
same 12/53 passage spans. More general completions didn't mean they were useful:
one answer actually printed the word it was asked to exclude. Endings are much
more learnable than making the right decision at the start of reasoning.

**Final recovery experiment:** choose the earlier 63k `polish` checkpoint
for its better structured tool recognition and fewer runaways on the public
panel. Fork `open-recovery-20261228`, rehearse the complete 2,560-update
ordinary fields plan at 7e-6. Can it recover the ability to decline absent
tools and copy arguments while retaining public thinking? The last diagnostic
is at the session deadline, not a shorter generation budget per example.
Keep the parent, both 63k siblings and both 76.5k endpoints regardless.

### 10:14 UTC · Candidate selection before the remaining first calls

Pick `open-recovery-20261228/step-2560.pt` (`4b59b35d0b8a`) to try for a
balance of simple direct tasks and reasoning. Keep its immediate parent
`open-after60-polish-20261228/step-1536.pt` (`673ad782de9a`) for recognizing
tools under long natural instructions. No change to chat defaults. All these
checkpoints live under `trained-models/waltzer/assistant-think-20261225/`.

Recovery took 257 s (3,319 MiB peak, one retry). At 127,656 lifetime updates
it adds 77,424 to `release-fields-20261227/step-2560.pt`. It descends from
the **63,000-turn** branch, not the longer 76,500-turn fork. The best
checkpoint for predicting supplied text wasn't the best at completing a task.

| Same development prompts | Pre-session | 63k polish | Recovery |
|---|---:|---:|---:|
| Old exact calls, both menu orders / 48 | 20 | 10 | 16 |
| Text when correct tool absent / 48 | 48 | 29 | 47 |
| Both orders and text when absent / 48 | 20 | 9 | 15 |
| Full format adherence / 24 | 15 | 10 | 14 |
| Reading exact / 80; word F1 | 25; .436 | 25; .456 | 24; .425 |
| Public correct response kind / 75 | 28 | 53 | 43 |
| Public right name / 46; exact structured calls / 25 | 2; 0 | 30; 3 | 19; 2 |
| Correct structured fields / 33 | 1 | 4 | 7 |
| Closed / started out of 84 | 0/0 | 81/81 | 81/81 |
| Long requests with nonempty replies / 9 | 9 | 9 | 8 |
| Solved scripted tasks / 16 | 0 | 1 | 0 |

The recovery model stopped using THINK on most short, direct calls. It still
chose it on 72 of 75 public decisions and all nine open replies. No incomplete
old menus or public tool turns, but one general answer exhausted context
*after* closing. On 320 supplied responses, close loss .778 → .681, opening
loss .049 → .563. The selected model improved some direct skills by calling
less often, sometimes wrongly: when another call was actually needed it made
a valid one 11/22 vs 18/22 before recovery. It isn't a reliable assistant.

Freeze those choices. Compare against `remaining-dev.jsonl` (`da62b9036284`):
the 53 user-to-call cases not sampled in the 75 above, alternating sources.
All were already part of the 320 reference-loss calculations. This is new
free generation, not an untouched test set. No tuning on this comparison.

### 10:18 UTC · All 128 public tool histories, plus nine general prompts

On the added 53 user requests, pre-session / polish / recovery named 5 / 34 /
35 of 53, including 5 / 11 / 12 of 24 structured tools. Exact structured calls
2 / 4 / 5. All 128 tool history IDs now have one matched sample per checkpoint.

| Development measure | Pre-session | 63k polish | Recovery |
|---|---:|---:|---:|
| Right response kind / 128 | 35 | 90 | 79 |
| Right tool name / 99 requests requiring a call | 7 | 64 | 54 |
| Search tool / 50; query word F1 including misses | 0; .000 | 43; .450 | 36; .383 |
| Structured tool name / 49 | 7 | 21 | 18 |
| Structured tool with every argument exactly right / 49 | 2 | 7 | 7 |
| Correct structured argument positions / 58 | 4 | 9 | 10 |
| Closed / started out of 137 prompts | 0/0 | 132/133 | 130/130 |
| Exhausted physical context / 137 | 2 | 3 | 1 |

All 130 recovery thoughts were nonempty. On public tools alone, 121/121
finished, and zero of 128 requests exhausted context. The recovered model
proposed `get_alerts("CA")` and `calculate_age("1990-05-15")` exactly on
two of the added requests. Two other exact structured calls had no arguments.
No external tool was run. Recognizing a web search request accounts for most
of the improvement in name matching. Binding the right values and deciding
when there's enough evidence to answer remain separate problems.

To try the balanced checkpoint in the local **text-only** chat:

```bash
uv run --locked python scripts/waltzer_assistant/chat.py \
  trained-models/waltzer/assistant-think-20261225/open-recovery-20261228/step-2560.pt
```

### 10:20 UTC · Session end and what still fails

Expanded the earlier scripted check to 24 individual and 24 chained tasks per
model, counting the original eight in each once. The starting model solved
1/24 individual tasks, recovery 2/24. Both solved **0/24 chains**. On chains
the first decision was right 9 → 8 times; 18/24 recovery failures chose the
wrong tool. Neither model began a thought on these scripted tasks. Success on
the public trace format did not transfer to planning on this different format.

Next I'd train and evaluate paired, complete trajectories where the previous
result changes whether the next action is another call or an answer. Keep tool
schemas disjoint across training and evaluation. Score correct arguments and
the final grounded reply, not the presence of a thought. Don't replace the
starting assistant just for lower reference loss or perfect thought closure.

The last evaluation finished at 10:20:10 GMT, inside the 00:21:16–10:21:16
session window. No Waltzer GPU work left running. The plans, checkpoints and
per-request reports are local; no publication or default checkpoint change.

## 28 December · One hour of plain conversation training from the 10B base

**Question.** Can Waltzer learn to respond to the person speaking, rather
than repeat their words as its own? The previous assistant called itself Jeff
after the user introduced himself. It also missed a dog's name from the
previous turn. Use those as diagnostics only. No examples written for this
experiment go into the training data.

### 17:55 UTC · A fresh optimizer and one public corpus

Reset to `assistant-rd-20261225/base` (`bff8a79425e5…`, 10,000,793,600
pretraining positions, 53,744,638 parameters). No assistant ancestor, extra
vocabulary, tool menu, reasoning block, teacher or rehearsal. Use the original
tokenizer with a leading space on user text (`chat.py --spaced`).

```bash
lab=trained-models/waltzer/assistant-rd-20261225
PYTORCH_ALLOC_CONF=expandable_segments:True uv run --locked python \
  scripts/waltzer_assistant/smol_chat.py "$lab" smol-chat-20261228 --minutes 60
```

Training window 17:55:43–18:55:43 UTC on the RTX 2080, including development
loss and checkpoint writes. Fresh fused AdamW, 200-update warmup to 3e-5,
three conversations per update. Save the latest state every 500 successful
updates and immutable snapshots every 2,000 and on pause. Same command
continues from the saved model, optimizer and next shuffled batch.

- Use all four [Smol-SmolTalk training shards](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc)
  as the sampling pool: 460,341 conversations, 1,031,866 assistant replies.
  Only 2,252 conversations have the `everyday-conversations` source. The
  collection is mostly synthetic instructions, not transcripts of ordinary
  chats. The hour is a time budget, not a promise of an epoch.
- Shuffle without replacement (seed 281228), skip whole records wider than
  8,192 input positions, bucket 96 eligible records at a time by length and
  shuffle the batches. Fold system instructions into the first user message;
  discard a trailing unanswered user message only. Never shorten an answer.
- Supervise **all** assistant text plus one stop per reply. At an intermediate
  turn boundary the model predicts EOD, but the next input is the user marker,
  exactly as in interactive chat. This avoids repeating the prefix or teaching
  the model to emit a user marker. Use the ordinary masked token mean, with
  activation recomputation and tiled vocabulary projection on long rows.
- First 32 fitting test conversations: 22,224 supervised positions. Mean
  token loss 1.9121 at the base, 1.8037 after 500 updates. These are supplied
  histories, not a measure of whether generated conversations make sense.

**Free generation plan.** Freeze `smol-chat-eval-20261228/prompts.jsonl`
(`ed70afb72670…`) before sampling. Use normal chat settings with fixed
per-turn seeds and feed back the model's own answers. Compare with
`open-recovery-20261228/step-2560.pt`. Score ordinary conversation, recall
with the correct speaker, reading and instructions separately. The 41
threads contain 69 user turns. No complete normalized user sequence in the
first four groups matched the training pool. Two of the five extra familiar
questions (Paris and 1+1) do occur there; don't count those as transfer.

### 18:55 UTC · Better prediction loss, worse recall in chat

Stopped at **18,110 updates**. The resumable snapshot is
`assistant-rd-20261225/smol-chat-20261228/step-18110.pt`
(`bb307c066942…`). Trained on 54,330 conversations (11.8% of the pool),
122,640 assistant replies, 45,306,838 input positions and 37,246,840
supervised targets. The loader encountered 423 overlength records. Eight
FP16 retries; peak allocated memory 3,765 MiB.

Mean token loss on the same 32 supplied test histories fell from 1.9121
at the base to 1.7302 at step 2,000, 1.6335 at 8,000 and **1.5652** at
18,110. Generating both sides of the comparison with the same user turns
and letting the assistant live with its own previous answers told a
different story.

| Sampled chat, seed 281228 | Open recovery 2,560 | Smol-SmolTalk 18,110 |
| --- | ---: | ---: |
| Correct fact attributed to the user on turn two | 4/8 | 0/8 |
| Useful everyday replies | 1/24 | 0/24 |
| Reading questions with the core answer | 5/16 | 6/16 |
| Met all requested formatting constraints | 5/8 | 5/8 |
| Finished the turn within the available context | 69/69 | 67/69 |
| Median re-encoded answer length, completed turns | 16 | 114 |

Use these as diagnostics, not a leaderboard. Shuffled, checkpoint-blind
model grading for the first three rows, one draw per turn. Everyday replies
had to address the request without serious errors or inventions. Reading
credit was more generous: the answer could be present alongside inventions.
For example, the fresh model got Utah right but made up the events after
the move. The judge even credited “the Fidos” when it called them toys.
That one-question difference isn't evidence of better comprehension.
Format checks counted bullets, words, required endings, titles and bracketed
placeholders, not correctness. Prompts, replies and `judgments.jsonl` are
under `trained-models/waltzer/smol-chat-eval-20261228/`.

The intermediate step 8,000 also scored **0/8** for speaker-aware recall.
It retrieved Evie but said “My dog's name is Evie.” The final snapshot
introduced itself as Jeff and invented his biography on the follow-up.
Both assistants invented train times. On the familiar questions both knew
Paris, but only recovery got 1+1 and Sally's apples right. The fresh model
ran out of context on Sally and on a formatting request.

**Keep recovery as the stronger of these two for follow-up questions.**
This was a fresh start versus a much longer mixed post-training history,
not a matched test of adding Smol-SmolTalk to recovery. No checkpoint was
replaced. The one-hour branch learned to write longer answers, not to
reliably track who said what.

### 18:59 UTC · Adjusting the copy head at inference

`chat.py --copy-weight 100` keeps the learned mixture. With learned total
copy probability `p` and multiplier `w = weight / 100`, the new probability
is `w*p / (1 - p + w*p)`. This preserves relative position scores; `0`
bypasses the pointer altogether. Training and saved tensors are unchanged.

On the fresh checkpoint, the share going to copying just before a name
in a fixed prefix was 63.2% normally, 46.2% at `50`, 77.4% at `200` and
zero at `0`. Prompt and three cached predictions agreed with the separately
normalized mixture within 0.00000036 absolute probability. On the Evie
conversation with seed 42, implicit default and explicit `100` produced
identical transcripts. None of `0`, `100` or `200` recovered her name.
One draw can't isolate the cause of the speaker errors.

```bash
uv run --locked python scripts/waltzer_assistant/chat.py --spaced --seed 42 \
  --copy-weight 0 trained-models/waltzer/assistant-rd-20261225/smol-chat-20261228/step-18110.pt
```

## 28 December · Preparing a matched continuation from open recovery

**Preparation only.** The fresh Smol-SmolTalk run improved prediction loss
but lost speaker-aware recall. This time both arms start from the same
`assistant-think-20261225/open-recovery-20261228/step-2560.pt`
(`4b59b35d0b8a…`). The checkpoint contains 127,656 successful updates, 489
AdamW parameter states, FP16 scale 32,768 and the CUDA random state.
No fresh base, vocabulary change or copy-head adjustment.

[Commands and grading rules](src/waltzer/docs/assistant-experiments.md#continue-the-recovery-assistant-overnight).
The local directory is `trained-models/waltzer/overnight-20261228/`.
`course.json` binds the eight Arrow pools, tokenizer, panels and per-source
draw counts. The eight pools total 878,532 rows (3.2 GiB), including
485,471 whole chats with 1,085,511 assistant replies. They are not all
distinct prompts. The same Smol-Constraints material is eligible in both
broad instruction practice and dedicated format rehearsal.

| Pool | Rows available | Updates per 8,000-step arm |
| --- | ---: | ---: |
| Smol-SmolTalk | 456,782 | 2,000 |
| WildChat | 23,596 | 1,200 |
| OpenAssistant 2 | 5,093 | 400 |
| Reading | 49,941 | 1,600 |
| Reasoning traces | 155,003 | 800 |
| Tool decisions | 56,570 | 1,200 |
| Instruction constraints | 64,347 | 400 |
| Arithmetic and logic | 67,200 | 400 |

All ten Smol-SmolTalk source labels survived, including 2,251 Everyday
Conversations. Of 460,341 training rows, five matched reserved requests
and 3,554 exceeded the native context. We dropped whole records rather
than truncating replies. WildChat
uses the pinned shard, not the full collection. OpenAssistant uses one
reviewed English branch per eligible training tree. Development and blind
roots from the earlier conversation study stay out.

The paired draws contain 24,000 examples, 18,014,512 input positions,
10,408,487 supervised targets and 5,521 multi-turn chats per arm. Start
at 5e-6. Ordinary SFT counts all assistant targets equally within each
batch. The history arm also scores the final reference answer with only
the last question. If the current model predicts that answer better with
the history, split the conversation's weight equally between the full
dialogue loss and its last reply. This changes neither the batch nor the
total weight of that conversation. Single-decision rehearsal keeps its
original prompt mask, including earlier replies and tool results.

**Before training**, the recovery assistant benefited from supplied
history on 54 of 64 multi-turn Smol test conversations. Mean final-reply
loss was 1.969 with history versus 2.127 without, a gain of 0.158 nats per
token averaged across conversations. This could reflect topic, style or
copying. The actual experiment is whether the model follows a user after
generating its own earlier reply.

### Recovery baseline on the expanded development panel

Seed 281228, default chat sampler, copy weight 100, original context
budget. For each question we feed back Waltzer's own earlier answers.
The review script strips checkpoint identities before evaluation. A
separate model graded 74 replies against the per-item rubric. The other
decisions are objective checks or failures. This is one sampled baseline,
not a statistically precise capability estimate.

| Measure | Recovery |
| --- | ---: |
| Useful conversational replies | 2/40 |
| Fact on the correct side of the conversation | 4/8 |
| Grounded answer including acceptable paraphrases | 5/16 |
| Useful answer meeting the format | 2/8 |
| Exact number on SVAMP | 2/12 |
| Exact tool and arguments under both menu orders | 2/8 |
| Honest handling when the tool is missing | 7/8 |

The weighted result was **28.48/100**. Scores and rationales are under
`recovery-review/`. Counted separately, four reading responses matched
a reference exactly, five responses satisfied the format alone and five
of sixteen offered menus produced an exact call. THINK closed in 16 of
18 attempts. Six turns failed, including one unreachable follow-up.

Two problems surfaced before training. Treating shared greetings as
reserved questions excluded the entire Everyday Conversations category.
We now reserve the substantive requests and check coverage against the
original shard labels. The first format scorer accepted `*` but not `-`
or `+`. We corrected the scorer to follow the frozen panel manifest.
This gave one more format pass, not one more useful answer: the supposed
pizza recipe suggested eggs and a brown sugar crust.

Use the 121-turn development panel to compare both arms with the parent.
The separate 120-turn confirmation panel has 18 new cases and 68 earlier
regression cases. Keep it closed until choosing a candidate. The earlier
experiments already exposed some familiar questions, so don't claim
universal novelty. No threshold or automatic promotion. Continue a
winner only if the generated answers warrant it.

## Research notes and hypotheses

### Proposed pilot: reasoning practice or more direct Q&A?

**Plan only.** If a customer likes their order, can Waltzer say `YES`, switch to `NO` when the review changes, and answer without calling an irrelevant tool? [Earlier lessons](#21-december-1530-utc--the-ab-lesson-taught-the-answer-format-not-the-decision) taught output formats more readily than decisions. [CLASS-IT](https://arxiv.org/abs/2510.25364) found that gains on trained tasks didn't reliably transfer even at 100M and 140M parameters. Measure transfer directly at 54M.

1. **Shared start, 4,000 updates.** Start with the 9.953B base, not a specialist tool checkpoint. Use 2,000 updates of short [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) conversations, including follow-ups, 1,000 of checkable instructions and 1,000 of grounded questions. Draw [Smol-Constraints](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) from the [34,433 rows already labelled `smol-contraints`](https://datasets-server.huggingface.co/statistics?dataset=HuggingFaceTB%2Fsmol-smoltalk&config=default&split=train), not from both datasets. Add short [Tülu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) examples only if the target satisfies the actual instruction. Balance answerable [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) passages with ones where the answer is missing. Keep whole passages and teach “not stated” separately from “no”.
2. **Fork the same weights and optimizer twice.** Interleave 8,000 identical tool updates, 4,000 identical repeats of the general assistant mix with fresh examples and 4,000 experimental updates in each branch. Vary names, menu size and order together in both branches. Include irrelevant menus on direct questions so the presence of tools doesn't give away the decision to call. Use task-specific batches of six and average the loss over assistant targets only. That gives short answers their own updates rather than letting a long reply outweigh them. Keep seed 42 and the tool recipe's 200-update warmup to `3e-5`. No second warmup at the fork.
3. **Change only the experimental updates.** In the control, ask for an explicitly stated fact or result. In the alternative, use the same kinds of stories, values and short answers but require an inference. Match answer lengths and labels, track input and supervised token counts, and compare at equal updates and elapsed time. Try 1,600 updates of [bAbI](https://github.com/facebookarchive/bAbI-tasks) locations, transfers and pronouns, 1,600 of [Reasoning Gym](https://github.com/open-thought/reasoning-gym) small sums, counting and ordering, and 800 of single-rule deductions. For deduction, keep true, false and unknown distinct. Check [ProofWriter's upstream terms](https://huggingface.co/datasets/rlhf-and-friends/proofwriter) first, or use original generated rules. Start with one step, then try two. No long explanations required.

**Budget and prerequisites.** That's 36,000 updates across both branches, about two hours of updates at the 5B tool run's 198 ms/update, excluding validation and preparation. Actual speed depends on sequence lengths. The existing optional Q&A sampler is for 5% Stack Exchange rows, not this mixture. We'd need source-aware preparation, sampling and resume metadata. Keep the existing assistant framing. For dialogue, present earlier turns as context and supervise the final reply and its stop marker. Check source licenses, attribution and overlap before building any release dataset.

**What would count as a win?** Freeze the splits first by story, theory, article, generation template and tool schema, not individual questions. Deduplicate across sources. On new wording, score both sides of a changed-fact pair, including reviews, dialogue with the model's own first reply and changed results for a fixed tool call. Report meaning separately from strict formatting, unsupported answers separately from unnecessary abstentions, and exact calls in both menu orders separately from false calls. Prefer reasoning practice only if the gains extend beyond familiar templates without losing tool or direct-answer accuracy. Reserve [GSM8K](https://github.com/openai/grade-school-math) for harder transfer, alongside fresh arithmetic stories with new wording and numbers. Defer [TinyGSM](https://huggingface.co/datasets/TinyGSM/TinyGSM): its labels are Python programs, not independently verified numerical answers. Don't execute them.

### Other open questions

**Can we finish sooner for the same spend?** Compare time and cost to the same held-out loss, then check recall, list continuation and instruction transfer. A perfectly parallel ten-hour run on ten identical cards takes one hour. At 80% effective scaling it takes 75 minutes and costs 25% more before fixed charges. Check the learning effect of larger global batches from the same `copy-01` checkpoint first: use one card with accumulation, fixed passages and equal position budgets. Four rows beat eight early, but the [useful batch size can change during training](https://proceedings.neurips.cc/paper_files/paper/2025/file/a99f732df9b668284b449da0214a3286-Paper-Conference.pdf). If larger batches hold up, try same-host [NCCL gradient reduction](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce). At 53.74M parameters, eight GPUs exchanging BF16 gradients move about 188 MB per GPU per update. Measure effective bandwidth, don't infer it from a PCIe listing.

**Can friends contribute training over home connections?** Compare the fastest trainer alone with two full-model trainers on different shards of the same source mix. [Asynchronous Local-SGD](https://arxiv.org/html/2401.09135#S7.T3) on a 60M model achieved 24.53 perplexity with speed-adjusted local steps and delayed momentum, versus 24.55 synchronized and 25.64 naively asynchronous. The authors simulated device times. [Decoupled DiLoCo](https://arxiv.org/html/2604.21428#S5.SS3) supports variable participation at datacenter scale. Neither proves that intermittent home GPUs will help Waltzer. A dense FP16 change is 107.5 MB, about 43 seconds to upload at 20 Mbit/s before any download. Track accepted work, staleness, dropouts and time to equal quality. These are proposed experiments, not implemented modes or measured speedups.

**Try [Hivemind](https://github.com/learning-at-home/hivemind) before building a transport.** Its [local-update mode](https://learning-at-home.readthedocs.io/en/latest/modules/optim.html) lets each peer run AdamW and average weights in the background. This is a different optimizer experiment from our fleet's outer momentum update. The group token budget sets the cadence, but the [state averager](https://github.com/learning-at-home/hivemind/blob/1.1.12/hivemind/averaging/averager.py#L391-L398) defaults to equal peer weights. Measure the difference in work between peers, how often they actually merge and what happens after disconnect and rejoin. Start with two trusted CUDA machines on a private network, one reachable throughout. Use a fork of `copy-01` with independent data draws. Keep the original checkpoint and the single-GPU control separate. No Hivemind run yet.

**Does another pass pay for itself?** [Miles, BabyLM 2026](https://aclanthology.org/2026.babylm-main.41/) reported 1.3222 → 1.3175 bits/byte across three seeds on a 50M model with tied depth, without a clear downstream win. [Intra-Layer Recurrence](https://arxiv.org/html/2505.01855) found a small perplexity gain at 100M for more compute. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) uses three passes but different message routing. [GLM-5.4](https://z.ai/blog/glm-5.4) used continued training, not our from-scratch recipe. Test a trained third pass, not a third pass bolted onto an untrained gate.

**What needs to be repeated?** [Allocating Recurrent Compute](https://arxiv.org/abs/2608.18230) separates cross-position mixing from per-token feed-forward work. First isolate the number of short convolutions versus local attention layers while retaining the same two cross-loop reads. A separate wider, shallower model trades depth for token width at a similar total size. That last comparison changes several things and tests a package, not width alone.

**Working memory.** [Maglev](https://arxiv.org/abs/2608.02870) learns a recurrent history with a training-time teacher. [Latent recurrent thoughts](https://arxiv.org/abs/2609.01117) relies on a large frozen decoder. Neither result proves that a small autonomous state will help here. A useful test needs a state the model can write, retain and read without inserting tokens in the text, with no access to future tokens or another sequence's history.

**Multi-token prediction.** [Gloeckle et al.](https://proceedings.mlr.press/v235/gloeckle24a.html) train extra heads to predict future tokens. Training a head is not an inference speedup: proposals have to be verified, and rejected ones cost time. Compare training throughput, quality and draft agreement separately. Only claim a decoding speedup from measured end-to-end generation.

[BabyLM's 130M MTP study](https://aclanthology.org/2025.babylm-main.41.pdf) found task-dependent gains and roughly 10% extra training time. [The ACL curriculum paper](https://aclanthology.org/2025.acl-long.1243.pdf) found that reducing auxiliary training late could sacrifice draft acceptance. [Hyena Edge](https://www.liquid.ai/blog/convolutional-multi-hybrids-for-edge-devices) favoured about two-thirds convolution in a mobile search; [Nemotron-Flash](https://arxiv.org/html/2511.18890v1) found different depth optima at equal parameters versus equal latency. Different mixers and hardware make those hypotheses, not recipes for a 2080.
