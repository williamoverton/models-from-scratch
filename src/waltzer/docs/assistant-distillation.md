# Continue an assistant with demonstrations or LFM3 feedback

[Waltzer guides](README.md) · [Assistant recipe](assistant-recipe.md) · [Experiment log](../../../EXPERIMENTS_LOG.md#26-december--can-lfm3-teach-the-existing-assistant)

For **[supervised training on public traces](#learn-from-public-reasoning-traces)**, use recorded Nemotron and SmolTalk2 demonstrations. This needs only Waltzer on the GPU. It learns the text of the demonstration, not the teacher's probability distribution.

For **[complete demonstrations](#learn-from-complete-lfm3-turns)**, LFM3 writes both its reasoning and its answer to a real user request. Waltzer learns the sampled text and the teacher's next-token probabilities. Use this path to teach a conversational assistant from examples of how a larger model responds.

For **[on-policy conversations](#learn-from-waltzers-own-thinking-and-answers)**, Waltzer writes its own thoughts and answers. LFM3 scores the states Waltzer actually reaches, including unfinished thoughts. No answer key or judge is needed. The earlier [answer-only experiment](#learn-from-waltzers-own-replies) mixes shorter rollouts with supervised rehearsal.

The separate **[offline experiment](#choose-offline-conversations)** compares training on supplied answers with and without cached teacher probabilities. It needs less peak memory but never shows LFM3 the student's mistakes. For labeled examples with a few explicit alternatives, you can also [transfer one decision](#transfer-one-decision) without copying a different model's tool syntax. None of these studies changes the chat default.

For tool use, [teach the assistant to finish a task](tool-rl.md). LFM3 demonstrates how to reason about the next recorded decision. Waltzer then samples its own attempts and learns from their outcomes.

## Start from a saved assistant

Use the [CUDA environment](getting-started.md) from the workspace root. The following example uses local research artifacts, not just the published base:

```sh
scripts=scripts/waltzer_assistant
root=trained-models/waltzer
lab="$root/assistant-think-20261225"
parent="$lab/focus-tool-direct/step-6000.pt"
pool="$root/assistant-rd-20261225/pool"
work="$root/distillation/study-01"
seeds="$work/lessons.jsonl"
cache="$work/scores"
```

- Use a frozen `step-N.pt` from a [planning fork](assistant-experiments.md#compare-direct-answers-and-planning). Its lab needs `base/`, `focus-lock.json`, the `route-shuffle` and `focus-tool-direct` JSONL plans and both plan sidecars. Keep the parent and its optimizer. Don't pass a base release, an averaged weights file or `latest.pt`.
- For live training, use a training-only JSONL file or directory. The old `pool/` is only needed for the separate reading evaluation and offline seed export. Keep its manifest, `validation-{span,missing,yes,no}.jsonl` and `train-{chat,format,dialogue}.jsonl`. The [assistant recipe](assistant-recipe.md) doesn't contain these text datasets.
- Leave generated files private. A cache contains decodable training text. Check the [Liquid licence](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/LICENSE), including its commercial-use threshold, and the original datasets' terms before redistribution or commercial use.

## Learn from public reasoning traces

Start with the saved THINK assistant above and a prepared [tool course](tool-rl.md). The course supplies rehearsal examples and separate evaluation tasks. No live tools or teacher are involved. These are large downloads (89.9 GB before preparing plans and checkpoints). Check the terms for [Nemotron Agentic](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4), [Nemotron Instruction Following Chat](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4) and [SmolTalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) before reusing or publishing artifacts.

```sh
course="$root/tool-rl-20261227"
parent="$lab/release-fields-20261227/step-2560.pt"
data="$root/open-traces-20261228"
warm="$lab/open-sft-short-20261228"
mixed="$lab/open-sft-mixed-20261228"
export HF_HUB_OFFLINE=0
hf download --type dataset nvidia/Nemotron-SFT-Agentic-v4 \
  --revision 18b60c5a9925a85b6c45a6b6ca53e57a18701a51 \
  --local-dir "$data/sources/Nemotron-SFT-Agentic-v4" data/tool_calling.jsonl README.md
hf download --type dataset nvidia/Nemotron-SFT-Instruction-Following-Chat-v4 \
  --revision 53cb67a8ecb33dc445f9f3a2d23460d02ec7c3c6 \
  --local-dir "$data/sources/Nemotron-SFT-Instruction-Following-Chat-v4" \
  data/chat.jsonl data/multi_turn_instruction_following.jsonl README.md
hf download --type dataset HuggingFaceTB/smoltalk2 \
  --revision fc6cc2103c066455aade5d7fbb346039ae36ca5e \
  --local-dir "$data/sources/smoltalk2" \
  SFT/smolagents_toolcalling_traces_think-00000-of-00001.parquet \
  SFT/multi_turn_reasoning_if_think-00000-of-00001.parquet README.md
```

Prepare each source once. Use a fresh data directory name for a new set of plans. The converter verifies the five files and splits by opening user request before choosing a turn. In the first phase it prefers the shortest available thought per conversation. In the second it samples other conversations and can teach several decisions from each. Neither phase trims a thought or invents its ending. The whole prefix and target must fit the model. The adapter skips unsupported actions such as parallel calls or nested arguments.

```sh
for source in tools instructions chat smol_tools smol_if; do
  uv run --locked python "$scripts/open_trace_pack.py" "$lab" "$data" "$source" --phase short --blocks 500
  uv run --locked python "$scripts/open_trace_pack.py" "$lab" "$data" "$source" --phase mixed --blocks 9000
done
```

Each block shuffles 20 updates: eight Nemotron tool decisions, five multi-turn instructions, three chat responses, one from each SmolTalk2 split, one original tool decision and one earlier reading, logic, dialogue or no-tool example. These are **turn proportions**, not token proportions. A small pool cycles. Each public update averages next-token loss over one complete thought and its following action, including both markers and the final stop. Previous answers, prompts and tool observations supply context only.

```sh
uv run --locked python "$scripts/open_trace_train.py" "$parent" "$data" "$course" "$warm" \
  --phase short --steps 10000 --rate 1e-5
uv run --locked python "$scripts/open_trace_train.py" "$warm/step-10000.pt" "$data" "$course" "$mixed" \
  --phase mixed --steps 25000 --rate 1e-5
```

Ctrl+C or SIGTERM pauses after the current update. Repeat the command with the **original parent** and the same output directory to resume. `--steps` is cumulative in that directory. Use `--until` with an ISO timestamp including a UTC offset to stop at a particular time. To change the rate or phase, start a separate child from a frozen step. `--start-block` can skip previously seen blocks within the same phase. Long inputs use activation checkpointing and vocabulary tiles, not a shorter context.

```sh
tail -f "$warm/progress.jsonl"
# In another terminal, with an immutable snapshot:
uv run --locked python "$scripts/open_trace_score.py" "$warm/step-10000.pt" \
  "$data" "$data/reports/short-loss.json"
uv run --locked python "$scripts/open_trace_eval.py" "$warm/step-10000.pt" \
  "$data/tools-dev.jsonl" "$data/reports/short-tools.json" --rows 16
```

The training log probes four decisions per source. `dev_close_nll` and `dev_close_top50` use the supplied reasoning prefix. `dev_early_top50` checks **one token earlier**, not every premature stop. `open_trace_score.py` scores each region on all 320 supplied development turns, averaging by decision. `open_trace_eval.py` samples without those references. Use it to count natural starts, nonempty closures, correct calls and actual answers. Word overlap alone cannot grade open-ended chat. Compare with the same parent prompts and seeds, then run the separate [tool and reading evaluations](tool-rl.md) before choosing a checkpoint.

## Learn from complete LFM3 turns

Use the variables above. This is a separate continuation of the saved assistant. The teacher and student take turns on the GPU so each can use the memory for long conversations. Do not mix this cache with the earlier offline scores or student rollouts.

### Freeze the requests

The original experiment needs two public shards, the earlier local Dolly copy and the old OpenAssistant holdout. The last two live at `$root/lfm3-live-20261226/dolly/databricks-dolly-15k.jsonl` and `$root/lfm3-live-20261226/open-users/turns.jsonl`. Pass `--live` to the packer if that directory moved. Use a fresh `course` directory. The packer checks the pinned source hashes and refuses to replace an existing split.

```sh
course="$root/conversation-20261227"
mkdir -p "$course/raw"
hf download --type dataset allenai/WildChat-1M data/train-00000-of-00014.parquet \
  --revision f12f35c1a0a6084770f68fa40a6167d36b1984e1 --local-dir "$course"
hf download --type dataset OpenAssistant/oasst2 data/train-00000-of-00001-88ba0162028a73fc.parquet \
  --revision 179dd21fc55192153d94adb0e0ce8f69e222bf75 --local-dir "$course"
mv "$course/data/train-00000-of-00014.parquet" \
  "$course/data/train-00000-of-00001-88ba0162028a73fc.parquet" "$course/raw/"
uv run --locked python "$scripts/conversation_pack.py" "$lab" "$course"
```

The pack contains one request per conversation, including earlier messages when needed. It excludes the original answer to that request. The training mix is 80% WildChat, 15% OpenAssistant and 5% standalone Dolly. Of the 23,780 requests, 40% are follow-ups. This is an English sample, not the entire source corpus. The 100 development and 100 blind cases each include 50 follow-ups. Keep both out of training.

### Generate and learn

These commands teach the first 100 complete turns in 25 updates of four. Increase both cumulative targets for another wave. Use a different child directory to compare training settings on the same lessons.

```sh
lessons="$course/full-turns"
child="$lab/conversation-lfm3-20261227"
uv run --locked --group distillation python "$scripts/conversation_teacher.py" \
  "$lab" "$course/train.jsonl" "$lessons" --until 100 --batch-size 32 --lanes 8
uv run --locked python "$scripts/conversation_student.py" \
  "$parent" "$lessons" "$child" --steps 25 --rate 5e-6 --save-every 32
```

For exact comparisons, `--until 100` prepares 100 usable lessons. For sustained generation use `--source-rows 192 --batch-size 64` instead. Starting from an empty directory, that processes three full groups of requests without running extra small groups to replace over-context turns. Both counts are cumulative on resume. Use the actual number of **usable lessons** printed by `READY` when choosing how many student updates to run.

`--lanes` is the number of simultaneous generations. Lower it to save memory, or use `0` for unpadded Transformers generation. The batch size groups requests for scoring. For example, `--lanes 16 --lane-tokens 4096` starts with room for 16 separate contexts of 4,096 positions. For unfinished turns it switches to eight slots twice as long, then four, and so on. Each lane uses LFM3's native layers and its own position, convolution history and repetition state. At one slot, switch to the native generator so prefill and graph caches don't have to coexist. No setting shortens an answer.

Each expansion saves generated IDs and scores under `drawing/` before allocating the larger cache. Restart in the same lesson directory after an interruption. Completed draws await scoring; unfinished ones continue from their saved prefix. A partial draw never counts as a lesson. Sampling after an interruption need not reproduce the same suffix. If the machine cannot hold even one long context, resume on a larger card rather than cutting off the turn.

The teacher uses its own chat template, temperature 0.1, top-k 50 and repetition penalty 1.1. By default it receives no extra instruction or answer key. `journal.jsonl` records each request, including complete turns that exceed Waltzer's 8,192-position context. `over-context/` stores those native output IDs as little-endian 32-bit integers keyed by source row, not as usable lessons. Only an intact training example that fits advances the lesson count.

For a **low-effort prompt**, use a separate lesson directory. [LFM3-1.7B](https://docs.liquid.ai/lfm/key-concepts/thinking) has a thinking switch, not a native effort scale. A teacher-only instruction can encourage brevity without forcing a transition. Measure thinking and answer lengths separately: a shorter answer need not mean less reasoning.

```sh
effort='Use low reasoning effort. For straightforward requests, think briefly and answer immediately. For harder ones, use terse notes for just the essential steps. Do not rehearse the answer in your thoughts. Give the user a complete answer at the requested level of detail.'
uv run --locked --group distillation python "$scripts/conversation_teacher.py" \
  "$lab" "$course/train.jsonl" "$course/low-effort" \
  --instruction "$effort" --source-rows 32 --batch-size 32 --lanes 16 --lane-tokens 4096
```

The exact instruction is part of the lesson manifest. Repeat it on resume. It conditions both generation and distribution scoring. Waltzer still sees the original conversation and learns from the entire response, including thinking. Use the new lesson directory and a separate child when training.

Waltzer learns `<THINK>…<END_THINK>` followed by the answer and EOD. The supplied history is context, not a target. Score the sampled path again under the teacher's unmodified logits. Align each span by bytes and map the end of thinking and the end of the answer separately. One conversation contributes 30% mean hard cross-entropy over target tokens and 70% mean forward KL over aligned events. Only hard labels cover the initial THINK because LFM3's template inserts it. The top 128 candidates are a probability shortlist, **not** a generation limit. Unmatched alternatives share one remainder. `explicit_mass` measures how much the alignment distinguishes.

For a **boundary-weight comparison**, use a separate student directory with the same parent and examples. `--boundary-weight 0.06` adds 0.02 times each of the three marker losses (THINK, END_THINK, EOD) per turn, independent of how many text tokens it contains. The ordinary text losses still apply. The default is zero. This changes training, not the sampler. Check for early stops and runaway turns as well as whether THINK becomes more likely.

For a **stop versus continue comparison**, add `--distill-stops` with the same boundary weight in a new directory. Keep the extra hard label for THINK. Replace the two extra end-marker losses with the sum of binary cross-entropies against LFM3's probability of stopping, including at the many positions where the teacher wants to continue. Only compare matching single-token events and the actual stops. An absent stop entry on a split path does not mean LFM3 gave it zero probability. This leaves every original text and control target in place.

For a **response-start comparison**, add `--start-weight 0.25` to the marker run in a separate directory. Keep the complete losses above. Add another 0.125 times the teacher KL for each text span, weighted by inverse position and normalized within that span. The first aligned event gets twice the weight of the second, three times the third, and so on. Restart at the first event of the answer. Stops do not receive this bonus. This tests whether learning how to start a response helps when Waltzer has to supply its own history.

For a separate **tool-retention comparison**, `--menu-weight 0.05` adds a penalty for changing the first decision on four tool menus per update. It needs the frozen parent and the matching training plan, e.g. `$lab/focus-tool-direct.jsonl`. Only the original input up to the first assistant marker is used. Match the parent's probability distribution over text tokens, THINK and TOOL_CALL. No earlier answers or evaluation cases are used as targets. The original LFM3 lessons and their order are unchanged. This costs another copy of Waltzer on the training GPU, not at inference. The default weight is zero.

Interrupt either command with Ctrl+C. Rerun it with the same paths and settings. The teacher resumes from the first request not committed to its journal. The student finishes its current update and saves `latest.pt` with the optimizer, scaler, random state and digest of the consumed lessons. Use an immutable `step-N.pt` for comparisons. The teacher never runs during chat.

### Learn from Waltzer's own thinking and answers

Use the [frozen conversation split](#freeze-the-requests), the teacher-only `effort` instruction above and an immutable assistant checkpoint. You don't need a demonstration cache. This GPU command continues the 88-update low-effort experiment on fresh conversations, starting at training row 500 (zero-based):

```sh
student="$lab/conversation-low-steady-20261227/step-88.pt"
live_child="$lab/conversation-policy-20261227"
uv run --locked --group distillation python "$scripts/conversation_policy.py" \
  "$student" "$course" "$live_child" --start 500 --steps 48 --rate 1e-5 \
  --save-every 16 --instruction "$effort"
```

One successful update teaches one sampled assistant turn. Only user messages come from the dataset. At a follow-up, both models see Waltzer's previous answers, not the original author's replies or earlier thinking. A failed turn ends that conversation. A follow-up without enough room for a prediction after THINK cannot start. Neither model runs on the CPU: between scoring and backpropagation, the frozen teacher weights move to host memory to leave room for long student sequences.

The chat sampler decides whether to think. LFM3's template inserts THINK, so there's no corresponding teacher probability for that opening choice. A direct reply follows an empty thought in LFM3's template. Align reasoning and answer bytes separately, including actual END_THINK and EOD decisions. Match the teacher's distribution with forward KL on the shared events and a remainder. Add 0.25 times the mean weighted by inverse position, restarting in each span. No student token is a hard target. An unfinished thought gets feedback at the states visited, **not** a fabricated ending.

`DRAW` reports one attempt, including the number of student and teacher tokens, sampling and scoring time, and whether thinking closed. For thoughts, `teacher_path_start` and `teacher_path_tail` measure the mean probability LFM3 assigned to the observed teacher pieces over the first and last 128 pieces. These are measurements, not length limits. High agreement on a repeated tail can mean the teacher is following the loop. Check unforced completion, answer quality and tool retention on separate prompts.

Ctrl+C saves at an update boundary. Repeat the command with a larger `--steps` to continue. `latest.pt` includes the optimizer, the training row and the actual conversation so far. Compare frozen `step-N.pt` snapshots. Changing the parent, instruction, source, sampler or objective requires a new run directory.

### Measure transfer before the next update

After preparing more demonstrations but **before learning from them**, compare how two checkpoints predict exactly the same new examples. Here both are allowed to have seen the first 100 lessons but not lessons 100–115 (zero based). Use a new report path for each panel.

```sh
uv run --locked --group distillation python "$scripts/conversation_teacher.py" \
  "$lab" "$course/train.jsonl" "$lessons" --until 116
uv run --locked python "$scripts/conversation_probe.py" "$lessons" "$course/transfer-100.json" \
  "$parent" "$child/step-25.pt" --start 100 --count 16
```

Lower negative log likelihood (NLL) means Waltzer predicts more of the teacher's actual text given the correct prefix. The report separates reasoning, answer, probability of starting THINK, and probabilities at the two true stops. `thinking_start_nll` and `answer_start_nll` measure the first 16 text tokens of each span (all if shorter) alongside the full-span scores. This is a measurement window, not a training or sampling limit.

`thinking_survival` and `answer_survival` multiply the probabilities of **not** stopping before each span's end, given the correct prefix at each position. This catches a student that learns to stop everywhere. These are unpenalized probabilities, not sampled chat success. Once a student has trained on those examples, use a later untouched range.

### Check that the assistant can still read and propose calls

Run the same command for the parent and each candidate, with different output paths. `$old_lab` is the original assistant lab with `pool/` and `external/`, not the THINK fork. Use `--groups 32` for 32 cases per condition. Increase it to resume on more groups, up to 96.

```sh
uv run --locked python "$scripts/conversation_retention.py" \
  "$old_lab" "$parent" "$course/retention-parent.json" --groups 32
```

The sampled assistant sees the question and any supplied tool menu, never the answer. Count exact YES/NO on BoolQ, accepted SQuAD spans and missing answers, and exact APIGen calls in both menu orders. For the absent-tool condition, success means a complete text response instead of a call. It does **not** establish the text was useful. No tool runs. These are familiar regression tasks, not the blind chat comparison.

To diagnose a change in behavior before generating a whole panel, compare the first decision on the development conversations and 32 regression groups:

```sh
uv run --locked python "$scripts/conversation_openings.py" \
  "$old_lab" "$course/dev.jsonl" "$course/openings.json" "$parent" "$child/step-25.pt"
```

`top_think` and `top_call` count prompts where each marker outranks every other legal first token, before sampling. The remaining prompts favor text. A thought can still lead to a correct call or a wrong answer. Use these counts to explain behavior, **not** as a success rate.

### Diagnose a conversation that never answers

If a sampled turn runs out of context while thinking, trace the same one-based development case with the same seed. The diagnostic uses the normal chat sampler and records statistics on the GPU, not the thinking text.

```sh
uv run --locked python "$scripts/conversation_trace.py" \
  "$child/step-25.pt" "$course/dev.jsonl" "$course/stop.jsonl" --cases 2 4
```

Compare END_THINK probability before filtering, after temperature and top-k, and after nucleus sampling. `raw_excluded` sums the unfiltered probability at positions where the final sampler assigns zero. It is not a probability that the reply would have completed. A low raw value even before filtering points to the model rather than a missing candidate. `repeated_16` counts 16-token windows already seen in the same thought.

### Compare actual conversations

```sh
uv run --locked python "$scripts/conversation_eval.py" \
  "$parent" "$course/dev.jsonl" "$course/dev-parent.json" --rollout
uv run --locked python "$scripts/conversation_eval.py" \
  "$child/step-25.pt" "$course/dev.jsonl" "$course/dev-25.json" --rollout
uv run --locked python "$scripts/chat.py" "$child/step-25.pt"
```

`fixed` uses the supplied history. `rollouts` replays each user's turns with Waltzer's own earlier replies. A failed earlier turn counts as a failure, not a conversation to omit. The report records sampling settings, per-turn seeds, reasoning length and completion, and the actual answer. To isolate the effect of repetition penalties, repeat both evaluations with `--no-penalties` and **new** output files. Use `--limit` only for a smaller panel of requests. It never limits the response. Choose a checkpoint on development before opening the blind split. Don't judge thinking-enabled conversation with an evaluator that stops at the first control marker.

## Transfer one decision

Use this experiment when you have **labeled actions** and an unambiguous mapping of the choices. For example, an operation takes a town and a month. After each model has written the start of the field in its own format, ask how it divides its probability between those two values. Keep the same column order even though the token IDs are different. The application still decides how to present tools. Neither model executes them.

This is conditional distillation, not full-vocabulary feedback. Only compare distinct first pieces, not two names with the same opening token. The ordinary supervised loss still covers every answer token, including when to ask for a missing detail, when to call and how to stop. The extra term adds cross-entropy against LFM3's relative probabilities at the mapped positions. Both sums share the count of supervised Waltzer tokens in the update. A wrong candidate set can teach the wrong distinction.

### Prepared decision data

This runner replays **private, already encoded** JSONL, not a file of user prompts. For ordinary chat data use [live teaching](#learn-from-waltzers-own-replies). Use a training split only. Exclude evaluation messages before encoding either side. Each line contains six supervised rows in total:

- `tasks`: a list of objects containing `row`, `native` and `choices`. `row` holds Waltzer `tokens` and `loss_mask`, with the complete prompt masked through the final ASSISTANT marker and all reply tokens active. `native` is the separately rendered LFM3 prefix in native IDs. For an ordinary row without choices, use empty lists for `native` and `choices`.
- Each entry of `choices` is `[kind, answer_offset, student_ids, native_position, teacher_ids, correct_column]`. Indices start at zero. `kind` is `arg`, `symbol` or `answer`. `answer_offset` points to the target piece within the Waltzer reply. `native_position` points to the last teacher input token **before** its decision. Both lists contain two to four distinct IDs in matching order. `correct_column` points to the supervised alternative. Never transfer the decision to call or any private protocol marker.
- `review`: the remaining ordinary Waltzer rows, without a teacher prefix. Keep every row within 384 Waltzer tokens. Write a newline after each batch.

The adjacent `.json` file binds `sha256` of the JSONL, `steps`, `tokenizer` SHA-256, `teacher` from `distill_data.TEACHER` and `held` from `distill_data.exclusion_hash(policy_pack.reserved(lab, tokenizer))`. For histories generated by a particular student, include its checkpoint SHA-256 as `parent`. Keep these inputs private. The runner checks token positions and identities, not the semantic equivalence of hand-written alternatives.

### Run matched children

With the local field lesson pack and its equation parent, run from the workspace root. Choose a new `policy-` name for a new treatment.

```sh
course="$root/lfm3-live-20261226/field-views.jsonl"
source="$lab/focus-equation-live-20261227/step-1024.pt"
uv run --locked --group distillation python "$scripts/distill_decisions.py" \\
    "$source" "$course" policy-fields --steps 576 --rate 4e-6 --kd-weight 1.5
uv run --locked --group distillation python "$scripts/distill_decisions.py" \\
    "$source" "$course" policy-fields-labels --steps 576 --rate 4e-6 --kd-weight 0
```

Both children start with identical optimizer state and see the same labels and rehearsal in the same order. Zero weight skips LFM3 entirely. Compare `step-576.pt` in each child directory against the parent on the same held-out calls, shuffled menus, unnecessary calls and ordinary conversations. Track elapsed seconds and live `teacher_inputs` per update, not just training loss. Ctrl-C saves after the current update. Repeat the same command to resume, or raise `--steps` within the frozen plan. Never continue from a weights-only merge.

## Choose offline conversations

```sh
uv run --locked python "$scripts/distill_seeds.py" "$lab" "$pool" "$seeds" --rows 300
```

This creates the JSONL and an adjacent `lessons.json` with source hashes, counts and target lengths. Choose a new path for a different size. Each shuffled block has 60 distinct prompts. A larger export repeats the same prefix before appending more blocks. Inspect some full conversations before scoring.

| Examples per 60 | What the last user turn asks for |
| ---: | --- |
| 8 | Answer a short standalone request, without adopting a persona. |
| 7 | Respond to a follow-up from an existing conversation. |
| 5 | Respect an explicit surface constraint, such as a bullet count or valid JSON. |
| 3 | Move on to an unrelated request after completing the previous one. |
| 6 | Change part of a draft while preserving the other facts. |
| 6 | Reuse a suggestion that appeared only in the assistant's reply, often after a detour. |
| 5 each | Rank three people, track two exchanges, calculate two changes, choose under two constraints, apply an eligibility rule. |

The first four groups use filtered [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) and [Tülu](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) training turns. Some are rehearsal of material the parent has seen. Checking a format doesn't prove the prose true. The remaining lessons use generated facts and computed answers. Many split the information across turns. The generator excludes reserved user histories, including earlier turns, and rejects examples longer than 384 Waltzer tokens instead of truncating them.

To supply your own examples, make a JSONL file with a multiple of six rows. Use a unique `id`, a reporting `family`, alternating text messages ending with a user and the separate final `answer`:

```json
{"id":"draft:1","family":"edit","messages":[{"role":"user","content":"Suggest a title for my garden notes."},{"role":"assistant","content":"The Green Notebook"},{"role":"user","content":"Change just the last word to Journal. Title only."}],"answer":"The Green Journal","checked":true}
```

Set `checked` only for an independently checked target. An optional `plan` is a short two-change subtotal, such as `45-6=39;39+2` for answer `41`. The arithmetic and last number must agree. Don't include model markup, tool calls, results or free-form reasoning traces. Never put evaluation prompts in the input.

## Learn from Waltzer's own replies

Skip the offline seed export. Put one conversation per line in a `.jsonl` file. Here are three ways to supply a conversation:

```jsonl
{"prompt":"The bakery slip says I paid £4 towards a £9 order. How much is left to pay?"}
{"prompts":["I sent my neighbour this: 'I'll bring the ladder if you bring the paint.' Who is bringing what?","I'm making a note for myself. What do I need to bring?"]}
{"messages":[{"role":"user","content":"Our cafe closes at 5. Is 4:30 too late?"},{"role":"assistant","content":"No."},{"role":"user","content":"What if I arrive an hour later?"}]}
```

`prompts` lists the user's turns in order. For an existing `messages` dataset, use alternating user and assistant text starting with the user, without tools. The packer discards every assistant reply. Choose follow-ups that make sense even if Waltzer gave a different answer. Don't use validation or test rows.

```sh
prompts=datasets/waltzer-prompts
plan="$work/live.jsonl"
CUDA_VISIBLE_DEVICES="" uv run --locked python "$scripts/policy_pack.py" \
  "$lab" "$prompts" "$plan" --steps 36000
```

Pass one file or a directory containing **only training JSONL**. The packer shuffles the conversations, excludes repeated requests, reserved questions, markup and overlong conversations, and leaves room for 64 generated tokens per turn within 384 Waltzer tokens. `PREPARED` reports the source hashes, counts and exclusions. No model loads, generates prompts or grades replies. Keep the input files, plan and adjacent `.json` together for reproducibility.

Each update takes **four different conversations without replacement** and two supervised examples from earlier training. The example command needs 144,000 eligible conversations. For smaller datasets reduce `--steps` to at most the eligible count divided by four. A repeated opening with a different follow-up is a different conversation. Rehearsal draws one row from `route-shuffle` and one from `focus-tool-direct`, reshuffling each eligible pool when exhausted. These rows preserve practice at tool use, direct replies and arithmetic. No tool runs.

### First run on a GPU

Start with a short **real continuation** on a free GPU. The trainer loads the pinned [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) snapshot. Desktop applications can leave too little free memory on an 8 GiB card. The `systemd-run` wrapper below is for Linux with a user manager.

```sh
systemd-run --user --scope --collect --unit=waltzer-live \
  uv run --locked --group distillation python -Bu "$scripts/policy_train.py" \
  "$parent" "$plan" policy-live --steps 12
```

`Ctrl+C` or `systemctl --user stop waltzer-live.scope` requests a pause. Let the active update finish. `latest.pt` contains the next plan byte, model, AdamW, loss scaler and sampling RNG. The trainer refreshes it every 500 successful updates and on a clean pause. By default it freezes a checkpoint every 1,000 updates and at each requested endpoint. An abrupt kill can lose progress since the last save. Repeat the command with the **original parent** to resume. Increase `--steps` to extend the same child, not to start over. Never change the plan or loss weight in an existing run.

Read `$lab/policy-live/progress.jsonl`. The counts are **averages per update**, not cumulative totals.

| Question | What to check |
| --- | --- |
| Is there headroom? | `peak_mib` is peak allocation, `reserved_mib` is the peak PyTorch pool, `free_mib` is device-wide free space at report time. Watch overflow `retries`. |
| How much teaching fits? | `ms` is elapsed milliseconds per update. `rollout_ms` measures sampling and `teacher_ms` includes scoring and alignment. `generated_tokens` counts all sampled Waltzer tokens, including controls. `teacher_inputs` counts unpadded LFM3 input tokens. |
| What did Waltzer reach? | `turns` counts all sampled turns. `followups` counts draws reaching a later request. `blocked_followups` counts dialogues cut short. `valid` counts completed final public replies. `repeated` includes legitimate repeats. |
| What did the models learn? | `live_jsd` measures the gap between next-token distributions, not correctness. `replay_ce` measures supervised rehearsal. `teacher_events` and `explicit_mass` describe alignment coverage. Evaluate the student separately. |

### Compare at the same endpoint

If memory and speed look healthy, repeat the live command with `--steps 300`. After the teacher exits, compare the frozen child to its parent:

```sh
kd="$lab/policy-live/step-300.pt"
uv run --locked python "$scripts/distill_eval.py" "$parent" "$kd"
uv run --locked python "$scripts/recipe.py" compare "$parent" "$kd"
uv run --locked python "$scripts/policy_eval.py" "$pool" "$parent" "$kd"
```

Look for gains in dialogue, formatting, reading and arithmetic without losing tool selection, argument order or restraint. `policy_eval.py` reports 96 validation passages per group: answerable, unanswerable, YES and NO. It accepts all listed spans. Read the eight short `chats` in `reports/policy-dev-*.json` too. They use Waltzer's own previous answers.

Use development results to choose whether to continue. Include teacher time, evaluation and restart costs. A comparison with the parent measures the effect of this whole training stage, not the teacher's contribution in isolation.

### How live feedback works

Waltzer samples up to 64 tokens per turn. Only a completed public reply enters the next turn. The last reached request gets the training signal. Earlier exchanges are context, never targets. A private operation stays on Waltzer's side.

LFM3 sees the same public history and the text Waltzer actually wrote. Compare its [next-token distribution](#what-the-distributions-mean) with Waltzer's at every aligned decision, without a correctness filter, even after a mistake. Keep the original sampled Waltzer token IDs. At a length limit, compare the final decision to stop or continue, **without teaching a forced stop**. If no usable text remains, compare just the opening distribution. Never insert an example answer.

By default each live conversation contributes its mean Jensen–Shannon divergence times `--kd-weight` (default 2). Each rehearsal row contributes its mean cross-entropy. Average the six contributions. Overflow retries reuse the same conversations and scores. A zero weight runs the [rehearsal-only control](#separate-the-teachers-effect-from-rehearsal), not supervised training on unanswered prompts.

This is [on-policy distillation](https://arxiv.org/abs/2306.13649). The teacher can be wrong or continue a mistaken premise. Test Waltzer on separate conversations rather than treating closer agreement as proof of better answers.

### Separate the teacher's effect from rehearsal

Run the same `policy_train.py` command with a **new child name**, `--kd-weight 0` and no teacher instruction or opening weight. Use the same frozen parent, plan, learning rate and number of successful updates. This child skips both rollout and teacher loading. It trains only the same two supervised examples per step. Each still contributes one sixth of its per-row loss so removing the four teacher terms doesn't triple the rehearsal gradients.

Compare both children to each other as well as to the parent. The difference between the children estimates the effect of adding the live lessons to rehearsal at equal update count, not equal GPU time. Their losses have different terms, so compare replies, not the total loss.

### Test stronger feedback on the first choice

For a matched trial, run `policy_train.py` twice with the same parent, plan, learning rate and step count. Give the children different names. Leave `--opening-weight` at zero in the first, and try `--opening-weight 0.2` in the second. Resume with the same trainer version and weights for both losses. A changed objective needs a new child.

A long answer can dilute the first decision. An assistant that starts with the wrong name may learn a good continuation of that mistake. The extra term asks what LFM3 would predict **before any of the current answer is visible**. It uses every ordinary teacher piece and the stop probability, not a sampled answer or a chosen label.

At this one shared byte boundary, assign each teacher piece to its longest matching Waltzer prefix, adding probabilities when several pieces map to the same prefix. For instance, if a longer teacher piece starts with `garden` and Waltzer has no longer matching piece, that probability goes to `garden`. This [byte-prefix approximation](https://arxiv.org/abs/2607.22334) can't anticipate student pieces that would span multiple teacher tokens. The original alignment still teaches the full reply.

`opening_ce` is the soft cross-entropy against that distribution after Waltzer's copy head, conditioned on text or stop. Multiply it by `--opening-weight` and add it to the live row before averaging the six rows. This changes the loss scale. Compare actual held-out conversations, not total loss across trials.

### Teach a response style without changing the chat prompt

Give `policy_train.py` a short UTF-8 text file with `--teacher-instruction path/to/concise.txt`. Use one instruction for the whole run, such as “Answer the latest question directly. Use one short sentence unless the user asks for more.” Don't put example answers or evaluation facts in it.

Only LFM3 gets that system message. Waltzer still sees just the conversation, including its own previous replies. No instruction file is needed to chat with the trained model. This is a form of [context distillation](https://arxiv.org/abs/2602.12275). Keep the file unchanged for resume. To measure its effect, compare against a second child on the same plan without the flag.

### Compare a teacher-written reply prefix

In a separate child, try `--teacher-prefix 8`. With the default `0`, Waltzer writes every reply. With a positive limit (at most 64), Waltzer still writes the earlier turns. At the final question LFM3 starts a direct answer, greedily, using that actual conversation. Nothing is pre-generated. If Waltzer fails before the last question, the teacher still scores the student path at the failed turn.

Both models score the teacher's public bytes with their own tokens. The sampled path selects positions to compare; **only distributions** teach the live rows. Reaching the limit does not mean the answer should stop. A teacher-written answer never goes back into the student history. This tests whether showing a plausible start helps more than continuing a student mistake. It does not teach when to begin a private calculation.

`teacher_paths` counts reached final questions answered this way. `teacher_prefix_tokens` counts their retained LFM3 text pieces. `generated_tokens` still counts only Waltzer's draws. `rollout_ms` includes drawing prefixes, and `teacher_ms` measures scoring and alignment. Don't compare the completion rate of these short drafts with the student's full replies.

### Change how strongly a missed answer is penalized

The live trainer normally minimizes Jensen–Shannon divergence (`live_jsd`). In a new child, `--forward-kl` instead minimizes KL from LFM3 to Waltzer (`live_forward_kl`). A high-probability teacher choice that Waltzer nearly rules out can now give a much stronger correction. The available choices, public stop, unmatched bucket and rehearsal loss are unchanged. The two loss scales are **not comparable**. Compare answers on the same development conversations, including any regression on calls or calculations.

## Score once, then release the teacher

```sh
uv run --locked --group distillation python "$scripts/distill_cache.py" "$lab" "$seeds" "$cache"
```

The first run downloads the pinned [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) snapshot. The loader checks the implementation, template and weights before executing the release's Python model code. Scoring is local, with no sampling, tool execution or network inference. In the offline workflow only scoring needs the `distillation` dependency group.

Wait for `READY`. Each completed 240-row shard gets two digests in `progress.json`: the score file and the seed bytes consumed so far. The last shard can be shorter. Restart with the identical command to resume. Training requires `manifest.json` and checks the teacher identity and shards. `--batch-size 4` controls teacher prefills, not student updates. If memory is tight, choose a smaller batch and a fresh cache. Changing the teacher settings, `--top-k` (default 128), split or seeds also requires a fresh cache.

Check `matched_mass` and `split` per family. The first is the fraction of teacher probability explicitly compared, **not accuracy**. The second counts spans where the segmentations differ. Low `agreement` means the teacher preferred other continuations on the supplied path. Check those references rather than assuming either side is right.

## Compare two continuations

Run sequentially on one GPU. Choose unused names beginning with `distill-`. These commands train to 15 successful updates in each child, not 15 additional updates each time.

```sh
uv run --locked python "$scripts/distill_train.py" "$parent" "$cache" distill-study-01-kd --steps 15
uv run --locked python "$scripts/distill_train.py" "$parent" "$cache" distill-study-01-ce --steps 15 --kd-weight 0
kd="$lab/distill-study-01-kd/step-15.pt"
ce="$lab/distill-study-01-ce/step-15.pt"
uv run --locked python "$scripts/distill_eval.py" "$parent" "$kd" "$ce" --limit 4
```

Each cycle uses two batches of six scored replies, then six original lessons alternating between the two replay plans. One pass over 300 seeds allows 75 updates; 1,200 seeds allow 300. Training uses the parent's AdamW moments, loss scaler, CUDA random state and cumulative step. The new learning rate defaults to `5e-6`, with no warmup restart. A failed FP16 update retries the same batch. Rerun with the original parent, directory and settings to resume `latest.pt`. Raise `--steps` to extend within the same cache. `--save-every` defaults to 500; the requested endpoint also gets a frozen snapshot. Don't extend an existing study with a different seed file.

`progress.jsonl` separates hard seed loss, raw and weighted Jensen–Shannon divergence, and review losses. `dev_direct_nll` measures a fixed set of direct reference answers on correct histories, not free-running chat or a stopping rule. The combined training losses aren't comparable between arms.

Omit `--limit` for 24 pairs per family. Read `reports/distill-dev-*.json` for actual replies. Each pair changes a fact or instruction. **Both conversations must succeed on every turn.** The next request sees the model's real previous answer, never a corrected reply or private calculation. A malformed reply blocks later turns, which still count as misses. Check follow-ups, repeats and literal answer formatting separately. A sentence-initial capital can fail a literal comparison.

Before promoting a child, also run the [existing retention comparison](assistant-recipe.md#check-transfer):

```sh
uv run --locked python "$scripts/recipe.py" compare "$parent" "$kd" "$ce"
```

Require a gain over both the parent and the hard-label control, without losing tool arguments, restraint when data is missing, or previously learned arithmetic. Examine fresh conversations before making a generalization claim. Neither a smaller loss nor more THINK blocks wins the comparison.

## What the distributions mean

The models get the same public conversation but their own role markers, spacing and tokenizers. LFM3 uses its [chat template](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/chat_template.jinja). Waltzer uses its runtime assistant boundary. Only public text and the stop action have corresponding distributions. In the offline comparison, both models also see the supplied operation when present. Neither history nor the teacher's private control language is a target.

Following [Common-Support Distillation](https://arxiv.org/abs/2610.28895), align at shared **byte offsets**, not token indices. For example, if one side predicts `123` at once and the other predicts three digits, compare the first probability with `P(1) × P(2 | 1) × P(3 | 12)`. The same prefix also lets us compare `124`. We cannot price `983` this way: the model hasn't evaluated a continuation after `98`.

- For one token on each side, compare matching byte pieces and the stop action. For one-to-many or many-to-one, hold the observed prefixes fixed and compare compatible final pieces. For many-to-many, compare the observed path against everything else.
- Always include the observed path, even outside the teacher shortlist. Keep unrepresented probability on each side in an **other** event instead of making the shortlist sum to one. These are probabilities of particular token paths, not sums over every possible spelling of a byte string.
- Compare text-or-stop distributions at temperature one. Waltzer uses the mixture **after** the causal copy head. The hard loss still sees every native output class. The offline seed objective is mean hard cross-entropy plus `--kd-weight` (default 2) times mean weighted Jensen–Shannon divergence per aligned span.
- **Offline references only:** for a checked answer and every stop, scale the soft term by the product of reference-to-best probability ratios at the teacher's forced prefixes. This doesn't affect the hard target. Live teaching uses no reference weights.
