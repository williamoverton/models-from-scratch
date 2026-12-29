# Train an assistant from a new Waltzer base

[Waltzer guides](README.md) · [Experiment comparisons](assistant-experiments.md) · [Schema-only fine-tuning](tool-calling.md)

Use this recipe to teach a compatible pretrained model to answer directly, calculate, ask for a missing field or propose a tool call. It reuses **lessons, not model weights**. A new base still has to learn the skills. It doesn't need to repeat the search over datasets, prompts, strategies or rejected checkpoints.

[Start a run](#start-a-run) · [Choose a stopping point](#choose-a-stopping-point) · [Check transfer](#check-transfer) · [Resume](#resume-or-change-the-run) · [Preserve the lessons](#preserve-the-lessons)

## Start a run

Run from the workspace root on Linux with the [CUDA environment](getting-started.md). You need:

- A [new FP32 Waltzer release](release.md#build-a-standalone-bundle) with `config.json`, `tokenizer.json` and `model.safetensors`. A pretraining `.pt`, a post-training `.pt`, INT8 and FP16 exports aren't training bases.
- The **same** 32,768-token vocabulary and tool control IDs as v1.1. The input check uses the tokenizer file's SHA-256, not just its size. Different weights are expected. The architecture must load in this checkout and its context must fit each complete example.
- The local [lesson pack](#preserve-the-lessons), not just this repository. Leave it at a stable path. Allow about 26 GiB per full v1.1 run for two checkpoint snapshots per stage and both base copies, plus space for temporary saves. The pack is shared between runs.

```sh
scripts=scripts/waltzer_assistant
recipe="$scripts/recipe.py"
pack=trained-models/waltzer/assistant-recipes/2026-12-26
base=trained-models/releases/waltzer-v1.1-54M-base-1215000
work=trained-models/waltzer/runs/assistant-replay-01
uv run --locked python "$recipe" verify "$pack" --through route-shuffle
```

Set `base` to the new release and `work` to a new directory. The example uses the best-loss v1.1 base. To reproduce the [original assistant starting point](../../../EXPERIMENTS_LOG.md#29-december--waltzer-v11-closeout), use `base=trained-models/waltzer/assistant-rd-20261225/base` instead. The recipe ends before the later evidence experiments.

`verify` checks the schedule and data hashes, prints the ordered stages, update counts and rates, and doesn't train. `run` requires an explicit endpoint. Start with the shared conversation stage:

```sh
uv run --locked python "$recipe" run "$pack" "$base" "$work" --through warm
```

Look for `READY .../plain/warm/step-4000.pt`. Inspect a few ordinary replies and stop if turns fail to terminate. This stage hasn't trained positive tool calls yet. To continue through the first general reasoning and tool-use checkpoint:

```sh
uv run --locked python "$recipe" run "$pack" "$base" "$work" --through route-shuffle
fork="$work/think"
checkpoint="$fork/route-shuffle/step-6000.pt"
uv run --locked python "$scripts/reply.py" "$checkpoint" \
  --ask 'Mia has 8 pencils. She gives away 3 and then gets 2 more. How many does she have now? Just the number.'
```

The expected answer is `7`. One example isn't a score. For JSON requests, tool declarations and supplying a result on the next turn, see [the offline runner](assistant-experiments.md#try-the-selected-local-checkpoint). It returns text or an inert proposal. Never dispatch proposals automatically.

## Choose a stopping point

The stages below follow one actual lineage. These are **additional successful updates**, six conversations at a time. Some rows recur as rehearsal. `verify` prints the individual plan names if you want to stop earlier.

| Endpoint | Updates in this block | Peak rate | What changes |
| --- | ---: | ---: | --- |
| `warm` | 4,000 | 3e-5 | Short answers and dialogue, balanced YES/NO, format constraints, grounded spans and `UNKNOWN`. Include irrelevant menus. |
| `dispatch-words` | 68,000 | 3e-5 | Mix general practice with simulated calls, variable menus, argument ordering and counterexamples where the tool is missing or unnecessary. |
| `neighbour-words` | 54,000 | 3e-5 | Contrast similar tools, field names, ordinary requests and worked arithmetic. Vary facts while keeping prose similar. |
| `combined-words` | 38,000 | 3e-5 then 1.5e-5 | School problems, requests in context and multi-turn routing. Consolidate with earlier examples. End of the 32K phase. |
| `broad-direct` | 8,000 | 2e-5 | Start the expanded assistant with broad, direct answers. The pack contains 20,000 batches for rehearsal; consume only the first 8,000 here. |
| `balance-subtotal` | 6,000 | 2e-5 | Teach a short operation carrying the first calculation into the next one. Don't require working for every question. |
| `ledger-subtotal` | 3,000 | 2e-5 | Request a record, use a supplied record, or compute from it. Changing the returned fact should change the answer. |
| `route-shuffle` | 6,000 | 2e-5 | Vary whether the necessary evidence is in the request, a result or neither. Separate related variants across batches. |
| `focus-many` then `focus-manual` | 4,800 each | 1.5e-5 then 1e-5 | Ask different questions about the same facts. Change the story wording and requested person or time. Keep verified subtotals for two-event endings. |

**Branch after `focus-manual`.** Use `--through focus-contracts` to teach variable JSON keys, or `--through focus-format` for fixed `count` and `Count: N` forms. Each adds 6,000 updates at 1e-5. The variable-key branch is particularly useful for testing transfer to unseen field names. Neither route guarantees the value is correct.

**Optional branches after `focus-format`.** Each adds 6,000 updates at 1e-5. Use `focus-role-sparse` for mirrored owner/recipient stories. For services, compare `focus-tool-direct` (public target only), `focus-tool-mode` (short action label) or `focus-tool-map` (ordered fields and unknowns). Run a sibling with the same `work` and a different `--through`: it reuses the common parent, never the other sibling's weights. These are alternatives, not evidence that stacking every lesson helps.

**Keep `route-shuffle` as the reference.** Stop there if you only need to establish a baseline. To investigate tool use, train `focus-tool-direct` as a challenger. The 10B experiment completed both paths in 33 of 96 development dialogues, versus 23 for the label and 9 for the field map. But it lost 26 complete arithmetic groups relative to `focus-format`.

On independently written questions the challenger beat `route-shuffle` on numbers and text (164 vs 127 of 432) but did worse on the service turns (166 vs 210 of 432). In particular, it asked tools for information the user had already supplied. The two checkpoints tied on the 630 public dialogue pairs left after removing two overlapping histories. **Don't adopt the last stage just because it has the highest development score.**

```sh
uv run --locked python "$recipe" run "$pack" "$base" "$work" --through focus-tool-direct
```

The model learns from the assistant's target tokens. Menu descriptions, user text, observations and the runtime-supplied assistant boundary are inputs, not answers. Word boundaries matter: one space before a copied argument can make it match the prompt's tokens. Don't silently strip spaces from strict YES/NO, JSON or label answers to improve the score.

The trainer carries fused AdamW state, loss scaling and CUDA RNG across stages in each phase. It warms up for 200 updates per phase. After `combined-words`, it expands a copy of **this run's** checkpoint with two planning controls and 62 reserved IDs. Original IDs and EOD stay fixed. Only weights cross that boundary. The first planning stage starts fresh optimizer state. [Why the fork is separate](../../../design-log/2026-12-25-waltzer-assistant-thinking.md).

For a separate experiment on top of a saved planning checkpoint, see [Continue an assistant with LFM3 feedback](assistant-distillation.md). This isn't a required recipe stage.

## Check transfer

Compare checkpoints on the same questions with normal greedy generation, without a supplied operation, forced call, correct first reply or output repair. After the direct branch finishes:

```sh
route="$work/think/route-shuffle/step-6000.pt"
prior="$work/think/focus-format/step-6000.pt"
choice="$work/think/focus-tool-direct/step-6000.pt"
uv run --locked python "$recipe" compare "$route" "$prior" "$choice"
```

`compare` generates missing development reports on CUDA and reuses a saved report only when its checkpoint and panel hashes match. Read `think/reports/` for individual replies.

| `COMPARE` field | What to check |
| --- | --- |
| `exact`, `invalid` | Correct turns and malformed replies. A valid reply can still be wrong. |
| `both_paths` | Same request completed directly and after asking for a missing field, including the answer after a simulated result. |
| `premature`, `redundant` | Calls before all required inputs are present, and calls when the user has already supplied the answer. Both should fall. |
| `evidence_trios` | Correct action in **all three** versions: call normally, answer from a supplied fact, and call despite a supplied but irrelevant fact. |
| `all_orders` | Correct name and ordered arguments under all four menu and signature permutations. |
| `balance_groups` | All variants of an arithmetic story correct. |

Before choosing a candidate, check:

- **Tool use:** count exact name **and ordered arguments**, unnecessary attempts when a field is missing, and both complete dialogue paths. Reverse the menu and the parameter order independently. A correct tool name doesn't compensate for a wrong recipient.
- **Reasoning:** ask for the start, intermediate state and end separately. Swap who gave an item to whom. Require both versions right. Score the final answer whether or not THINK was used.
- **Instructions and evidence:** score literal syntax separately from the value. Withhold an answer in some passages. Report correct abstentions and missed answerable questions separately. On a second turn feed back the model's actual first reply.

If arithmetic drops, distinguish a missing skill from choosing not to use it. After `compare`, run this diagnostic once per checkpoint:

```sh
for path in "$prior" "$choice"; do
    uv run --locked python "$scripts/focus_strategy.py" "$path" --audit-subtotal
done
```

The diagnostic changes only whether the first token starts a THINK block. It doesn't give the model the calculation. Inspect `subtotal-opening-*.json` by task. `underuse` counts cases where only working succeeded but the model answered directly. `neither` means both greedy continuations missed. Don't report a forced-mode score as normal model accuracy.

Freeze one checkpoint path and SHA-256 before running `focus_panel.py "$work/think" confirm "$choice"`. Don't pick another model using that report. A previously inspected panel is a regression set for future development, not new independent evidence. Reserve new domains, wording and simulated results for a new claim of generalization. [More diagnostics and their limits](assistant-experiments.md#does-the-model-answer-the-question-you-asked).

## Resume or change the run

Repeat the same `run` command after an interruption. Every 500 successful updates the trainer saves `latest.pt` with the next plan byte, optimizer, random state and step. A retried overflow doesn't consume another batch. The midpoint and endpoint also have stable `step-N.pt` names. `progress.jsonl` records throughput, memory and losses. Compare task accuracy, not losses between branches with different target lengths.

Keep `work/plain`, `work/think` and the pack together. The work directories link to the pack's plans. If a release, schedule, data file or tokenizer changes, use a new workspace instead of editing the recorded identity. If token IDs change, regenerate examples from their structured sources and reserve new panels. Don't transplant old token arrays, even if the vocabulary length matches.

## Preserve the lessons

Back up the **entire** `assistant-recipes/2026-12-26` directory privately. It contains tokenized training plans, their sidecars, an evaluation exclusion lock and `recipe.json`. It contains no pretrained or assistant weights, optimizer state, credentials or evaluation replies. The token arrays can be decoded into source text. They include local research subsets of Smol-SmolTalk, Tülu instruction following, BoolQ and SQuAD v2 alongside simulated tools and generated problems. Don't publish the pack as a dataset. See the [experiment log](../../../EXPERIMENTS_LOG.md) for source revisions and limitations.

Only the person assembling a pack needs the original **prepared** labs. To reconstruct this one, choose an unused destination and run:

```sh
root=trained-models/waltzer
uv run --locked python "$recipe" pack "$root/assistant-rd-20261225" \
  "$root/assistant-think-20261225" "$root/assistant-recipes/rebuilt"
```

The reference `recipe.json` SHA-256 is `1ecaf348b975ca1ae323a9cd58a3e505cc20a2653f663a0064bdb139f6ab873c`. `verify` checks the corresponding plan and sidecar hashes. The archive is local, not in Git. Neither the old checkpoints nor access to the original dataset downloads is needed to **run** a preserved pack.
