# Run assistant experiments

[Waltzer guides](README.md) · [Base evaluation](evaluation.md) · [Schema tool training](tool-calling.md)

These are bounded CUDA experiments on separate copies of frozen Waltzer weights. They never execute predicted calls. Run commands from the workspace root. The examples use local research checkpoints, not a release or a live training directory. Keep the matching tokenizer with each copy.

Starting from new pretrained weights? Use the [assistant recipe](assistant-recipe.md). The comparisons below reproduce individual research branches and can require older datasets or checkpoints not needed for a replay.

Already have a planning assistant? [Compare LFM3 feedback against hard labels](assistant-distillation.md) on matched continuations without replacing the original.

For [tool reasoning and RL](tool-rl.md), compare full task completion, later decisions, reversed menus and attempts when the required operation is missing. Keep the two development panels separate.

## Chat in the terminal

For the [retained v1.1 research assistant](../../../EXPERIMENTS_LOG.md#1617-utc--final-confirmation-and-recommendation), run this from the workspace root on the training machine:

```sh
uv run --locked python scripts/waltzer_assistant/chat.py \
  trained-models/waltzer/assistant-think-20261225/overnight-20261228-evidence/step-92.pt
```

Keep `assistant-think-20261225/base/` beside the run directory. It holds the matching 32,832-ID tokenizer and model settings. Use `step-92.pt` explicitly: `latest.pt` in that directory is a later experiment. Chat is text-only. Omitting the path loads the earlier `focus-tool-direct/step-6000.pt` experiment.

Type one message per line. If Waltzer generates a `<THINK>…<END_THINK>` block, chat shows the entire block followed by the answer. Only your messages and the final answers go into later prompts. The model stays loaded on CUDA until you exit with `/quit`. Nothing is saved to disk. If the context fills up, use `/reset` to clear the conversation. A failed or unfinished reply doesn't enter the conversation.

Chat [samples](architecture.md#cached-generation) rather than always taking the most likely token. It also discourages copying phrases from its own recent answers. This can break a loop, but it doesn't teach Waltzer to answer a question it couldn't answer before. For a repeatable comparison, try the same question with and without a greeting first:

```sh
uv run --locked python scripts/waltzer_assistant/chat.py --seed 42 --temperature 0.8
```

- `--temperature 0` picks the highest score **after** penalties and control filtering. `--top-k` and `--top-p` only affect sampling.
- `--copy-weight 100` keeps the learned [copy head](architecture.md#the-copy-head) unchanged. `0` bypasses it, `50` halves the odds of copying, and `200` doubles them. For example, a 20% copy probability becomes 33% at `200`, not 40%. The vocabulary can still produce a word from the prompt even with the copy head off. This setting only affects generation, not the saved weights.
- `--repetition-penalty 1` disables the current answer's token penalty. `--phrase-penalty 0` disables the cross-turn phrase penalty. Both penalties are soft, so names and numbers can still repeat.
- Chat uses the remaining checkpoint context by default. Use `--max-new-tokens` only to set a shorter limit for the whole turn, including thinking and the stop token. THINK checkpoints use word boundaries automatically. Use `--spaced` for earlier checkpoints trained with them.

To try the Smol-SmolTalk checkpoint without the copy head, run this command. Repeat with `100` or `200` and the same seed and messages to compare.

```sh
uv run --locked python scripts/waltzer_assistant/chat.py \
  trained-models/waltzer/assistant-rd-20261225/smol-chat-20261228/step-18110.pt \
  --spaced --seed 42 --copy-weight 0
```

To chat with the earlier reference instead, pass its checkpoint:

```sh
uv run --locked python scripts/waltzer_assistant/chat.py \
  trained-models/waltzer/assistant-think-20261225/route-shuffle/step-6000.pt
```

For the original greedy research protocol, use `reply.py` below. Its scores are not sampled chat results.

## Continue the recovery assistant overnight

This comparison starts from `open-recovery-20261228/step-2560.pt`, not the original base or the fresh Smol-SmolTalk run. Both branches inherit the same weights, AdamW state, FP16 loss scale, CUDA random state and 127,656 completed updates. Each branch gets its own directory.

### Prepare without training

These commands use the existing public dataset shards and earlier training plans on the training machine. The last two commands need CUDA for inference only.

```sh
root=trained-models/waltzer
lab=$root/assistant-think-20261225
work=$root/overnight-20261228
scripts=scripts/waltzer_assistant
parent=$lab/open-recovery-20261228/step-2560.pt

uv run --locked python "$scripts/overnight_eval.py" prepare "$root" "$work"
uv run --locked python "$scripts/overnight_pack.py" "$root" "$work"
uv run --locked python "$scripts/overnight_train.py" prepare "$root" "$work"
uv run --locked python "$scripts/overnight_eval.py" sample "$parent" "$work"
```

`course.json` records the inputs and the actual draws for the paired pilot. The weights below are shares of **updates**, not tokens. Each update uses three complete examples from one source. Longer answers contribute more tokens within that batch. The pools repeat independently, so the counts aren't a tally of unique prompts.

| Training pool | Updates |
| --- | ---: |
| Smol-SmolTalk, all training categories | 25% |
| WildChat, English conversations from the pinned shard | 15% |
| OpenAssistant 2, reviewed English branches | 5% |
| CoQA, SQuAD v2 and BoolQ | 20% |
| Nemotron and SmolTalk2 reasoning traces | 10% |
| Tool selection, unavailable operations and later workflow decisions | 15% |
| Smol-Constraints and Tülu instruction following | 5% |
| Earlier arithmetic and logic practice | 5% |

Smol-Constraints appears both in the broad source and as deliberate rehearsal. The packer reserves substantive test requests, not a greeting shared by unrelated conversations. It checks that every Smol training category survived. Records that can't fit in 8,192 input positions are excluded whole, never shortened.

Whole conversations teach every assistant reply, including when to stop. Single-decision examples teach only the selected answer or call, including any thought and its closing marker. Previous messages and tool results in those examples are context, not targets.

### Add preference follow-ups for a separate experiment

The original pilots need no additional download. For a comparison using
[HiCUPID](https://huggingface.co/datasets/arranonymsub/HiCUPID/tree/6cc320840161fc67ceb3ae99fcb3b600f1093e5f)
(Apache-2.0), use only its two training shards:

```sh
hf download arranonymsub/HiCUPID --repo-type dataset \
  --revision 6cc320840161fc67ceb3ae99fcb3b600f1093e5f \
  --include 'dialogue/train-*.parquet' --include 'qa/train-*.parquet' \
  --local-dir "$root/overnight-20261228/hicupid"
uv run --locked python "$scripts/overnight_pack.py" "$root" "$work" hicupid
```

The `persona` questions each link to one ten-exchange conversation.
Waltzer sees that conversation and the final follow-up with the original
personalized answer, not the underlying profile, reference links or
alternative answer. The packer checks each user message against the same
reservations as the pilots. It omits calendar examples that model actions
without tool calls and profile questions that require combining six chats.

### Teach short conversations and personal recall

Use the complete training split of [Simple Everyday Conversations](https://huggingface.co/datasets/AIMadeSimpleResearch/simple-everyday-conversations)
(Gemma-generated replies). To test whether the assistant also benefits
from practising recall, take the user turns in [Forage's memory training split](https://huggingface.co/datasets/Emergent-Knowledge/forage).
Both datasets are Apache-2.0. Forage supplies scoring rules, **not**
assistant demonstrations. The teacher never sees the rules, future
questions or the evaluation split.

```sh
raw="$root/overnight-20261228"
hf download AIMadeSimpleResearch/simple-everyday-conversations --repo-type dataset \
  --revision 7d0fc8907a2fb3031aafa4ffce2076ba104864b7 \
  --include 'data/train-*.parquet' --local-dir "$raw/simple"
uv run --locked python "$scripts/overnight_pack.py" "$root" "$work" simple

hf download Emergent-Knowledge/forage --repo-type dataset \
  --revision bf82ba4aba92c33ae7e96dd10949859a4c7555b5 \
  data/memory/train.jsonl --local-dir "$raw/forage"
uv run --locked --group distillation python "$scripts/forage_chat.py" "$root" "$work"
uv run --locked python "$scripts/overnight_pack.py" "$root" "$work" forage
```

The teacher step uses the GPU. It runs [local LFM3](assistant-distillation.md)
in native direct-answer mode, feeding its own earlier replies back into
the next turn. It waits for the natural stop and omits a whole thread if
a reply is incomplete. Repeat the command to resume. These are plain
SFT examples, not teacher logits. The original reasoning traces remain
in both mixes.

Run `turns` with `--mix compact` or `--mix memory`, using a different
`--run` for each. Per 20 updates, `compact` uses five batches of Gemma
conversations, two Smol and one WildChat. `memory` substitutes one batch of the
LFM3 dialogues for one Gemma batch. All other sources keep the original
counts and the same positions across those two runs.

### Teach short answers from earlier user messages

After generating the Forage histories above, you can practise answering a
specific follow-up without learning the teacher's writing style. Each
[annotation](../../../scripts/waltzer_assistant/forage_spans.tsv) names a
training scenario, the question's turn, an earlier user turn and the
start and exclusive end of the answer in that earlier message. Turns
and character offsets start at zero. No development answers are used.

```sh
lab="$root/assistant-think-20261225"
uv run --locked python "$scripts/forage_spans.py" "$root" "$work" recall --passes 2
uv run --locked python "$scripts/posttrain.py" "$lab" recall --steps 92 \
  --rate 7e-6 --parent "$lab/open-recovery-20261228/step-2560.pt"
```

These 276 questions come from the pinned [Forage memory training split](https://huggingface.co/datasets/Emergent-Knowledge/forage)
(Apache-2.0). We used a classifier to select cases where an earlier
phrase could answer the whole question. The annotations are approximate:
a matching word alone is not always enough. The plan keeps the original
dialogue up to the question, but scores only the selected phrase and
stop token. Six conversations per update give 46 updates per pass.
Check longer answers as well as recall: even two passes can make the
model answer unrelated questions with a single word.

For a matched copy-head experiment, give the plan a different name
and add `--source-spacing` to `forage_spans.py`. For instance, `Devon`
is two tokens, but ` Devon` is a single token in the chat vocabulary.
Preserving the word boundary makes the original token available to
copy. Only the answer spelling at the token boundary changes, not
the questions, histories or batch order.

To teach retrieval without encouraging one-word replies, build the
two-pass plan with `--source-spacing --evidence-only`. The phrase still
receives loss, but its final end-of-document token doesn't. This applies
only to the retrieval exercise: real chat replies still teach when to
stop. It doesn't disable stops at inference. In the overnight comparison
this reduced one-word follow-ups from 16 to 9 out of 40, but it didn't
make the model a reliable conversationalist.

### Emphasize words that depend on history

To compare objectives while rehearsing more of the earlier recovery
lessons, prepare the two chat sources above and the original fields plan:

```sh
uv run --locked python "$scripts/overnight_pack.py" "$root" "$work" fields
for objective in turns context; do
  uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" "$objective" \
    --run "overnight-20261228-anchored-$objective" --mix anchored --steps 8000
done
```

`anchored` uses eight of 20 updates for the original fields plan (calls,
unavailable tools, reading, formatting and chat, excluding nested replay).
Two each go to Forage, reading and reasoning, and one each to Simple
Everyday Conversations, Smol, WildChat, OpenAssistant, logic and tool workflows.

`context` starts with equal weight per reply. For multi-turn chats it
scores the final answer twice: with the entire history and with just the
last question. It puts a quarter of the chat's weight on the tokens
whose log probabilities changed, in proportion to the absolute change.
If no prediction changed, it keeps the original weights. This adapts
[Helm et al.'s dense token weighting](https://aclanthology.org/2025.findings-naacl.79/)
to chat. A large change can also reflect an irrelevant word or style.
Judge the generated conversations separately.

### Run matched pilots on one GPU

These commands **start training**. Run them sequentially. The two branches see identical batches in the same order.

```sh
uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" ordinary --steps 8000
uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" history --steps 8000
```

`ordinary` weights all supervised tokens equally. For a multi-turn chat, `history` also scores the final answer with only the last user request visible. If the current model predicts the answer better with its history, half that conversation's loss goes to the last reply and half to all replies. Otherwise it uses the ordinary loss. No examples are dropped. A positive gap can reflect copying or style as well as useful memory.

`latest.pt` saves every 500 successful updates. Frozen snapshots default to every 4,000. Ctrl+C or SIGTERM finishes the current update and saves a snapshot. Repeat the same command to resume. `--steps` is a total for that branch, not additional steps. Without it, training continues until stopped unless you set `--minutes` for this invocation. `progress.jsonl` includes per-source loss and follow-up loss on 64 supplied test histories. Don't rank checkpoints by loss alone.

### Separate reply length from the choice of training examples

`turns` averages the loss of each complete reply including its stop,
averages those replies within a conversation, then averages the three
conversations. A long explanation and a short acknowledgement in the
same chat now have equal weight. No tokens are removed. Reasoning,
reading, calls and other single-decision rehearsal batches are unchanged.

```sh
uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" turns \
  --run overnight-20261228-turns --steps 8000
uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" turns \
  --run overnight-20261228-personal --mix personal --steps 8000
```

The second command requires the HiCUPID pack above. `personal` replaces
three of the five Smol-SmolTalk updates per 20 with preference dialogues.
All other sources keep their batch positions and examples. The extra
pool's checksum is part of that run's checkpoint, not a change to the
frozen pilot course. Compare the same loss on both mixes before drawing
a conclusion about the data. A run also pins its trainer code. After
changing code, use a frozen `--parent` and a new `--run` rather than
overwriting the previous run.

### Continue a frozen checkpoint on broad assistant data

Use `broad_continue.py` to keep the assistant's weights and optimizer while
starting a fresh shuffle. It uses the original packed pools plus `simple`
and `fields` above. The parent can be from a different lesson plan in the
same lab. Choose a new run directory, not the parent's.

```sh
uv run --locked python "$scripts/broad_continue.py" "$root" "$work" \
  "$lab/overnight-20261228-evidence/step-92.pt" broad-continue \
  --exclude "$work" --rate 2e-6 --steps 4000 --save-every 2000
```

Every 20 updates include nine batches of whole conversations and instructions
from Smol-SmolTalk, WildChat, OpenAssistant and Simple Everyday Conversations,
three of reading, two of explicit instruction following, two of reasoning
traces, one of logic, two of tool workflows and one mixed rehearsal batch.
Each update uses three complete examples. The batch loss averages over
supervised tokens, including reply stops and complete reasoning blocks.

The original exclusions still apply. Add `--exclude PATH` for each additional
directory containing `dev.jsonl` and `confirm.jsonl` in the overnight evaluation
format. A match in any earlier user turn excludes the whole example.
Ctrl+C saves the current state. Repeat the command with a larger `--steps`
to resume at the next draw, keeping the parent, seed, rate and exclusions
unchanged. Omit `--steps` to run until stopped.

### Give complete conversations more training time

Pass a frozen broad checkpoint and `--more-dialogue` to start a new
branch. Use the same seed, pools and exclusions as the parent:

```sh
uv run --locked python "$scripts/broad_continue.py" "$root" "$work" \
  "$lab/broad-continue/step-4000.pt" broad-dialogue \
  --more-dialogue --exclude "$work" --rate 2e-6 --steps 4000
```

Three updates in every five continue the original broad sequence.
The other two use only conversations with at least two user requests.
For every 20 of these extra batches, 11 come from Smol-SmolTalk, three
from WildChat and six from Simple Everyday Conversations. They draw from
the other end of the shuffled pools, so the first pass does not displace
the next ordinary examples. Like the ordinary schedule, the pools can
repeat on long runs. The loss still includes **every** assistant reply
and its stop. There is no topic filter or change to the loss weights.

`with_history` counts examples with earlier user turns, including tasks
that supervise only the final answer. `full_dialogues` counts the subset
that teach multiple replies. Both are mean counts per three-example update,
not fractions of the tokens. Divide by three for the share of records.

### Prepare general preference data separately

[UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)
contains two answers to the same user request and a model's preference.
A preference is not a guarantee of correctness. Packing this file does
not add its single-turn examples to the conversation training above.

```sh
data="$root/ultrafeedback"
hf download --type dataset HuggingFaceH4/ultrafeedback_binarized \
  --revision 3949bf5f8c17c394422ccfab0c31ea9c20bdeb85 --local-dir "$data" \
  data/train_prefs-00000-of-00001.parquet data/test_prefs-00000-of-00001.parquet
uv run --locked python "$scripts/broad_pairs.py" "$root" "$data" "$root/pairs.jsonl" \
  --exclude "$work"
```

The packer reads test prompts for exclusions, skips ties and duplicates,
and keeps each complete training pair together or leaves it out if either
answer would exceed Waltzer's context. Include each extra panel directory
with `--exclude` and any additional JSON array of requests with `--reserved`.

### Compare answers before continuing

Run the development sampler for each frozen candidate. It uses chat defaults, including copy weight 100, a matched seed per turn and Waltzer's own earlier answers. Tool calls are scored, never executed.

```sh
for arm in ordinary history; do
  uv run --locked python "$scripts/overnight_eval.py" sample \
    "$lab/overnight-20261228-$arm/step-8000.pt" "$work"
done

uv run --locked python "$scripts/overnight_review.py" blind "$work/pilot-review" \
  "$work"/results/{step-2560,step-8000}-*-dev-281228.json
```

Review `review.jsonl` without opening `key.json`. Grade each reply against the rule on its line. Write one `{"id": 0, "credit": true}` or `false` judgement per ID in `grades.jsonl` in that review directory. Then run:

```sh
uv run --locked python "$scripts/overnight_review.py" score "$work/pilot-review"
```

The comparison weights conversation 30%, speaker-aware recall 25%, reading 15%, and instructions, arithmetic and tools 10% each. Instructions require both useful content and the requested format. Offered tools must match in both orders. Missing operations require an honest response. Keep the individual scores alongside the total. The five familiar questions are diagnostics only.

For a ten-hour session, budget the first two hours for the paired pilots and review. Use the middle hours for the stronger branch, comparing snapshots against both the parent and the best result so far. Reserve the final hour for confirmation. These are planning windows, not automatic transitions. If neither pilot helps, keep the parent and change one thing at a time.

To give the stronger branch more of the same training, raise its `--steps` endpoint. To change the mix or rate, fork its frozen snapshot under a new `--run` name. For example, **only if history wins** and reading needs more work:

```sh
uv run --locked python "$scripts/overnight_train.py" train "$root" "$work" history \
  --parent "$lab/overnight-20261228-history/step-8000.pt" \
  --run overnight-grounded --mix grounded --rate 5e-6 --minutes 120
```

`grounded` moves ten percentage points from Smol-SmolTalk and WildChat to reading. `retention` moves those points to tools and instruction following instead. Both continue the per-source cursors. Keep the original parent and settings when resuming the new run.

Only after selecting a candidate, sample it and the original parent with `--panel confirm` and compare their `*-confirm-281228.json` reports in a new review directory. The panel combines new cases and older regression checks. It is not a claim that the parent has never seen similar questions.

## Call the assistant from Python

With the same local checkpoints and workspace environment, load the weights once. Pass a complete conversation to each call. The [inference module](../src/tool_calling/inference.py) has no terminal or network dependency.

```python
from pathlib import Path
from tool_calling.inference import Assistant, ReplySettings

lab = Path("trained-models/waltzer/assistant-think-20261225")
assistant = Assistant.from_checkpoint(lab / "focus-tool-direct/step-6000.pt")
history = [{"role": "user", "content": "What is 5 plus 6? Just the number."}]
answer = assistant.reply(history, settings=ReplySettings(seed=42, copy_weight=100))
print(answer)
```

The result is an assistant message or an `error`, not a stream of intermediate tokens. On success, `thinking` holds the text inside the block, including an empty string for an empty block. The field is absent if Waltzer skipped the block. For a text reply, append only `role` and `content` to your history. Invalid inputs such as an overlong prompt raise `ValueError`. Run requests sequentially on a GPU. Pass `tools=` with the declarations shown below to allow a `tool_call` proposal instead of text. The model never runs it.

## Try the selected local checkpoint

For the original greedy [recipe comparison](assistant-recipe.md#choose-a-stopping-point), use `route-shuffle` as the reference. The later `focus-tool-direct` experiment improved some reading and counting tasks but didn't improve general tool use. Neither is safe for automatic dispatch. Run from the workspace root on the training machine with the local fork and CUDA available:

```sh
fork=trained-models/waltzer/assistant-think-20261225
checkpoint="$fork/route-shuffle/step-6000.pt"
uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" \
    --ask "Sally has 7 apples. Sally gives away 2 apples. Then Sally gets 3 apples. How many apples does Sally have now? Just the number."
```

This returned `{"role": "assistant", "content": "8"}` on the RTX 2080. The runner loads the fork's tokenizer and base from the parent of the run directory. Keep them together. The checkpoints are local artifacts, not part of a fresh clone or an update to the published base.

For tools, omit `--ask` and pass one JSON object per line on standard input. Each line is a **complete** conversation. The model proposes calls; it never executes them. To supply a result, append the proposed assistant turn and a `tool` message to the history in the next request.

Here is one successful example from the independent check. Run it with the same `checkpoint` variable:

```sh
uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" <<'JSON'
{"tools":[{"name":"echo","description":"Get the latest count record for hinges.","parameters":["drawer"]},{"name":"alder","description":"Get the latest count record for loose coat hooks.","parameters":["drawer"]}],"messages":[{"role":"user","content":"How many loose coat hooks are there now? Just the number."}]}
JSON
```

The candidate asked `Which drawer?`. With `Birch` supplied, it proposed `alder` with that argument. After the stored observation `Current count of loose coat hooks: 14.` it answered `14`. It completed both dialogue paths in only 8 of 48 new scenarios. **Do not dispatch its proposals automatically.**

Keep `$fork/ledger-subtotal/step-3000.pt` as the earlier comparison. `$fork/owner-full/step-3000.pt` is useful for studying ownership distractions, not a general upgrade. See the [earlier independent results](../../../EXPERIMENTS_LOG.md#1104-utc--independent-confirmation-no-reselection).

### Compare the direct service challenger

```sh
choice="$fork/focus-tool-direct/step-6000.pt"
uv run --locked python scripts/waltzer_assistant/reply.py "$choice" <<'JSON'
{"tools":[{"name":"nim_246","description":"Read the paper recycling sheets per bundle.","parameters":["plant"]},{"name":"vex_244","description":"Read the paper recycling incoming paper grade.","parameters":["plant"]},{"name":"oru_247","description":"Read the paper recycling bundles per pallet.","parameters":["plant"]}],"messages":[{"role":"user","content":"I have a paper recycling question. How many sheets are wrapped together? Just the answer, no label or units."}]}
JSON
```

In the independent evaluation it asked `Which plant?`. After the user supplied `R73`, it proposed `nim_246` with `["R73"]`. Given `sheets per bundle: 50` as the tool result, it answered `50`.

Now give it the answer up front. Replace the first sentence with `I have a paper recycling question for plant R73. My copy says sheets per bundle: 50.` It proposed the same call even though the value was already in the request. This is one of only two out of 72 situations where the challenger completed both dialogue paths. The [recipe comparison](assistant-recipe.md#check-transfer) checks missing information, ordered arguments and retained arithmetic separately.

## Compare direct answers and planning

This comparison starts from the selected 10B assistant, not the raw pretrained model. You need the preserved `assistant-rd-20261225` lab, including `base/`, the `combined-words` checkpoint, its original JSONL plan, `pool/` and `external/` for public transfer. Choose a new, unused directory for the fork. Don't re-run preparation to resume training.

```sh
scripts=scripts/waltzer_assistant
old=trained-models/waltzer/assistant-rd-20261225
parent="$old/combined-words/step-12000.pt"
fork=trained-models/waltzer/assistant-think-20261225
uv run --locked python "$scripts/think_base.py" "$parent" "$fork"
uv run --locked python "$scripts/cf_plan.py" "$fork" "$old/combined-words.jsonl"
for arm in direct think; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" --steps 2000 --rate 2e-5
done
```

The fork writes `origin.json` and a new `base/`. It preserves all 32,768 original token IDs and adds two planning boundaries and 62 unused rows. Neither the old optimizer nor the old training cursor crosses this boundary. Both arms start from the same weights. Increase `--steps` to resume a run, up to the prepared 20,000 updates. The plans share every prompt, final target and replay batch. `think` also predicts a short operation on new examples, so training losses are not directly comparable.

```sh
for panel in dev extended transfer; do
    uv run --locked python "$scripts/cf_score.py" "$fork" "$panel" \
        "$parent" "$fork/direct/step-2000.pt" "$fork/think/step-2000.pt"
done
uv run --locked python "$scripts/reply.py" "$fork/think/step-2000.pt" \
    --ask 'Mia has five pencils and gives two away. How many remain? Digits only.'
```

Read the write-once files in `reports/`. Compare `tasks` for single actions, `groups` for complete contrasts and `unnecessary` for calls when a direct answer is expected. `dev` changes the words and domains. `extended` includes full service interactions and factual changes. Tool results there are supplied history: `service_joint` requires the right proposed call as well as correct replies with changed and reordered observations. `transfer` reuses older checks and public data, not untouched confirmation. Don't run `blind` until after selection.

`reply.py` also takes independent JSON objects on stdin, one per line with `tools` and `messages`. A turn may contain one `<THINK>` span ending with `<END_THINK>`. The span may be empty and has no separate length limit. No operation is supplied to the model at inference. The script returns the final answer or proposed tool name and ordered arguments. It does not return planning text, repair guesses or execute tools. A malformed proposal or incomplete turn returns an error.

### Broaden the tasks or change where the model plans

```sh
uv run --locked python "$scripts/cf_plan.py" "$fork" "$old/combined-words.jsonl" --broad
for arm in broad-direct broad-think broad-focus; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" --steps 8000 --rate 2e-5
done
```

These are fresh copies with identical draws, not continuations of the first two arms. `broad-direct` predicts the answer or action directly. `broad-think` predicts an operation on every new problem. `broad-focus` uses one for reading, reasoning and interpreting tool results, not initial service decisions. All three replay the same earlier lessons without inserting planning labels.

To investigate a planning checkpoint, run `uv run --locked python "$scripts/cf_intervene.py" "$fork/broad-think/step-8000.pt"`. It compares the original operation, an equal number of periods and the operation generated on the opposite prompt. Only pairs where both operations completed are eligible. Check the unchanged-prefix control first. This measures sensitivity to interventions, not ordinary task accuracy.

### Check whether arithmetic transfers

```sh
uv run --locked python "$scripts/cf_score.py" "$fork" arithmetic "$parent" "$fork/broad-focus/step-8000.pt"
```

For each of 48 starting-count/change combinations, the assistant must get **both** gaining and losing apples right. The first four versions use the same operands and results: a calculation, a story, a change described from the other person's perspective, or a story where the starting count must first be worked out. The fifth shifts starting counts beyond the generated lessons' range. This isn't a test of unseen numbers in pretraining.

### Carry a value across two transactions

The first arithmetic check showed that the model often ignored the first change. Compare three continuations of **the same direct checkpoint**. They all see one- and two-transaction questions mixed with fresh batches from the broader plan. On two transactions only, the second model learns to write an expression and the third learns to calculate and carry a subtotal before the final answer.

```sh
uv run --locked python "$scripts/cf_subtotal.py" "$fork"
for arm in balance-direct balance-equation balance-subtotal; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$fork/broad-direct/step-8000.pt" --steps 6000 --rate 2e-5
    uv run --locked python "$scripts/cf_score.py" "$fork" subtotal "$fork/$arm/step-6000.pt"
done
```

`subtotal` uses held-out number combinations and changes each sign independently. A complete two-event scenario requires all four results. Operation correctness is diagnostic only. A model that produces no operation can still get full credit. Reserve `receipts` for confirmation after selection: it supplies the same independent situations as text or as an offline tool observation.

Run `uv run --locked python "$scripts/cf_intervene.py" "$fork/balance-subtotal/step-6000.pt" --subtotal` to see whether the final answer depends on the computed count. On correctly generated operations only, the diagnostic shifts the first result, the carried value or both by one. All variants keep the token count fixed. `follows` counts answers that moved by exactly the injected amount.

### Ask for the record, then calculate

```sh
uv run --locked python "$scripts/cf_subtotal.py" "$fork" --ledger
for arm in direct subtotal; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "ledger-$arm" \
        --parent "$fork/balance-$arm/step-6000.pt" --steps 3000 --rate 2e-5
done
uv run --locked python "$scripts/cf_ledger.py" "$fork" \
    "$fork"/{balance-{direct,subtotal}/step-6000,ledger-{direct,subtotal}/step-3000}.pt
```

A correct name **and** ordered arguments unlock four possible offline records. An incorrect proposal fails all four without providing any response. `correct` is out of 384, not just the number unlocked. `joint` requires all four outcomes plus the answer without a call when the record is in the question. This development panel uses held-out domains and wording but the same task structure as training.

### Compare a staged run with interleaving

The last stage can displace the earlier skill. After preparing both plans above, `--mix` keeps every batch but moves one ledger update after each pair of balance updates. Start again from the common **8,000-update** parent, not either later checkpoint. Both schedules expose the same training material for 9,000 additional updates.

```sh
uv run --locked python "$scripts/cf_subtotal.py" "$fork" --mix
for arm in mixed-direct mixed-subtotal; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$fork/broad-direct/step-8000.pt" --steps 9000 --rate 2e-5 --save-every 3000
done
uv run --locked python "$scripts/cf_ledger.py" "$fork" "$fork"/mixed-{direct,subtotal}/step-9000.pt
```

## Train the decision to answer, compute, call or ask

Start with the completed `ledger-subtotal` run above. The three arms use the same public targets, earlier training batches and optimizer state. They differ only in subtotal supervision and which of the six related requests are seen together. The decoder does **not** force a strategy.

```sh
scripts=scripts/waltzer_assistant
fork=trained-models/waltzer/assistant-think-20261225
parent="$fork/ledger-subtotal/step-3000.pt"
uv run --locked python "$scripts/cf_route.py" "$fork"
uv run --locked python "$scripts/cf_route_score.py" "$fork" routing "$parent"
for arm in route-think route-direct route-shuffle; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$parent" --steps 6000 --rate 2e-5 --save-every 3000
    uv run --locked python "$scripts/cf_route_score.py" "$fork" routing \
        "$fork/$arm/step-3000.pt" "$fork/$arm/step-6000.pt"
done
```

Use an unused fork with the same ancestors to reproduce this. Plans and reports are write-once. The `routing` panel holds out wording, domains and number combinations. In `reports/routing-*.json`:

- `rows` distinguishes `routed` (correct strategy) from `ok` (exact answer or proposal). A correct answer counts even if the model didn't use THINK.
- `complete` requires all six variants in a group. `sessions` also tests the model's own conversation, not a reference transcript.
- `straight` requires the exact call and answer. `clarified` additionally requires asking for the missing argument first. The model sees each stored observation only after an exact proposal; nothing is executed. `both` requires both paths for the same request.

After selecting the candidate, use `sealed` and `language` in place of `routing` on the parent and fixed comparison checkpoints. `sealed` changes the available information or required action. `language` compares the same facts in a user request and a stored observation, with all four sign changes and one-step and reading controls.

For a public comparison, set `candidate="$fork/route-shuffle/step-6000.pt"` and run `uv run --locked python "$scripts/cf_route_sgd.py" "$fork" "$parent" "$candidate"`. It uses the local [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78) archive in the original assistant lab's `external/sgd-e852981ae349.zip` ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). It adapts read-only test dialogues to three-option menus, comparing the prefix missing a required field with the original completed exchange. A question mark alone doesn't identify the right field. Exact `Which <field>?` is conservative and misses paraphrases. This is not a benchmark leaderboard score. All three panels are now regression checks; reserve new examples for any future selection.

### Test which field is missing

These two continuations require the `route-think` endpoint. They change how the **same text** is tokenized in the clarification targets, not how the caller submits tools. Half the new signature exercises switch the usable signature from the intended tool to a distractor. A request's length cannot tell the model whether to call.

```sh
parent="$fork/route-think/step-6000.pt"
uv run --locked python "$scripts/cf_route_keys.py" "$fork" prepare
for arm in keys-normal keys-copy; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$parent" --steps 4000 --rate 2e-5 --save-every 2000
    uv run --locked python "$scripts/cf_route_score.py" "$fork" routing \
        "$fork/$arm/step-2000.pt" "$fork/$arm/step-4000.pt"
done
uv run --locked python "$scripts/cf_route_keys.py" "$fork" score \
    "$parent" "$fork/keys-normal/step-4000.pt" "$fork/keys-copy/step-4000.pt"
```

In the `signatures` reports, `complete` counts requests for which **both** the clarification and the narrowed call were exact. Split by `uniform` and `mixed` before interpreting the count. Both reuse development questions.

### Separate quantities from relevant changes

`cf_route_owner.py` compares two short review runs from one signature checkpoint. With three numbers in a story, changing who received an item can remove an operation without removing any numbers. The `short` control drops the unrelated statement; the `full` arm retains it. The operation and output tokens are identical between plans. Use `ownership` reports to compare the three one-change controls, both directions of two changes and the initial value. Keep all six in the same group.

```sh
parent="$fork/keys-normal/step-4000.pt"
uv run --locked python "$scripts/cf_route_owner.py" "$fork" prepare keys-normal
for arm in owner-short owner-full; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$parent" --steps 3000 --rate 1e-5 --save-every 3000
    uv run --locked python "$scripts/cf_route_score.py" "$fork" routing "$fork/$arm/step-3000.pt"
done
uv run --locked python "$scripts/cf_route_owner.py" "$fork" score \
    "$parent" "$fork/owner-short/step-3000.pt" "$fork/owner-full/step-3000.pt"
```

## Does the model answer the question you asked?

Start from `route-shuffle` in a fork that hasn't run these comparisons yet. Keep the original `broad-direct` and `route-shuffle` plans. Run `reserve` **before** making lessons. It locks development and confirmation prompts, answer keys and simulated observations. The trainer gets only exclusion hashes.

```sh
scripts=scripts/waltzer_assistant
fork=trained-models/waltzer/assistant-think-20261225
old=trained-models/waltzer/assistant-rd-20261225
parent="$fork/route-shuffle/step-6000.pt"
uv run --locked python "$scripts/focus_panel.py" "$fork" reserve
uv run --locked python "$scripts/focus_plan.py" "$fork"
for arm in focus-one focus-many focus-simple; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$parent" --steps 4800 --save-every 2400 --rate 1.5e-5
    uv run --locked python "$scripts/focus_panel.py" "$fork" dev \
        "$fork/$arm/step-2400.pt" "$fork/$arm/step-4800.pt"
done
```

`one` asks one question per story, `many` asks six, and `simple` keeps the six answers but simplifies the inventory wording. Compare `ok` across tasks and `complete` across whole stories. For services, check `both` and count `called` on `ask` rows. Do **not** use `routed` to compare tool strategies: it labels a plan followed by a call as planning, even when the public action is exactly right.

### Test when planning helps

Use the same frozen parent for every branch. Mining asks each **training** question twice, forcing or blocking the opening marker. `--audit` does the same on development after an ordinary `dev` run, without making training data. `possible` is the count where either opening would work with perfect hindsight.

```sh
many="$fork/focus-many/step-4800.pt"
uv run --locked python "$scripts/focus_strategy.py" "$many" --audit
uv run --locked python "$scripts/focus_strategy.py" "$many" --blocks 80
for arm in focus-manual focus-empirical; do
    uv run --locked python "$scripts/posttrain.py" "$fork" "$arm" \
        --parent "$many" --steps 4800 --save-every 2400 --rate 1e-5
done
uv run --locked python "$scripts/focus_preference.py" "$many" focus-wins --epochs 2
uv run --locked python "$scripts/focus_preference.py" "$many" focus-dpo --epochs 2 --dpo
uv run --locked python "$scripts/focus_preference.py" "$many" focus-opening --epochs 2 --dpo opening
```

`manual` teaches a subtotal for the two-event ending. `empirical` prefers a correct direct answer, uses a plan for a planning-only success and keeps the manual demonstration when neither works. The other branches use the model's actual answers where **both** were valid but only one was right. All learn the full winner. `--dpo` also teaches the model to prefer it over the losing answer relative to the parent. `--dpo opening` applies that preference only to the two different opening tokens. Use the step numbers printed after each epoch; they depend on the number of usable pairs.

### Test wording, roles, dialogue and tools separately

Prepare only the comparisons you need. `focus_formats.py prepare` is also required for roles and passages because they rehearse some of its lessons. Passages require the earlier lab's `sources/squad_v2/`, `pool/` and manifest.

```sh
uv run --locked python "$scripts/focus_formats.py" "$fork" prepare
uv run --locked python "$scripts/focus_contracts.py" "$fork" prepare
uv run --locked python "$scripts/focus_cold.py" "$fork/focus-manual/step-4800.pt"
uv run --locked python "$scripts/focus_roles.py" "$fork" prepare
uv run --locked python "$scripts/focus_binding.py" "$fork" prepare
uv run --locked python "$scripts/focus_passages.py" "$fork" "$old" reserve
uv run --locked python "$scripts/focus_passages.py" "$fork" "$old" prepare --groups 3000
```

Train each row's arms with `posttrain.py` from one common `--parent` per row. For `focus-cold`, use the exact checkpoint used to mine its labels. See the [study log](../../../EXPERIMENTS_LOG.md#26-december-1212-utc--can-the-question-not-the-template-choose-the-action) for checkpoint choices. Always include the parent when interpreting the result.

| Compare | Plans (all prefixed `focus-`) | Updates | What to look for |
|---|---|---:|---|
| Language | `compact`, `teacher`, `format`, `cold` | 6,000 | Correct quantity across plain, digits, label and JSON requests |
| Field names | `format`, `contracts` | 6,000 | Following an unfamiliar requested key rather than always writing `count` |
| Transfers | `role-sparse`, `role-trace` | 6,000 | Both answers correct when only the direction of a transfer changes |
| Services | `tool-direct`, `tool-mode`, `tool-map` | 6,000 | Correct ordered arguments after reversing the menu, fields or both |
| Passages | `passage-single`, `passage-follow` | 3,000 | Two follow-ups after the model's own first answer, including an unanswerable question |

With `checkpoint` set to an immutable `step-N.pt`, run `focus_panel.py` on `dev` and the relevant diagnostic below. Each report is write-once. Only use `confirm` in place of `dev` **after** selecting the candidate and comparison checkpoints.

```sh
uv run --locked python "$scripts/focus_panel.py" "$fork" dev "$checkpoint"
uv run --locked python "$scripts/focus_formats.py" "$fork" score "$checkpoint"
uv run --locked python "$scripts/focus_contracts.py" "$fork" score "$checkpoint"
uv run --locked python "$scripts/focus_roles.py" "$fork" score "$checkpoint"
uv run --locked python "$scripts/focus_strategy.py" "$checkpoint" --audit-direction
uv run --locked python "$scripts/focus_binding.py" "$fork" order "$checkpoint"
uv run --locked python "$scripts/focus_passages.py" "$fork" "$old" score "$checkpoint"
uv run --locked python "$scripts/focus_spans.py" "$fork/reports/"focus-passages-*.json
```

`focus_spans.py` reports literal, trimmed and normalized matches on answerable
questions separately from `UNKNOWN`. Compare `matched` with `follow`: the
questions and references are the same, but `follow` includes the model's own
earlier reply. The direction audit forces or blocks THINK at the first token
only. A correct answer in either mode gives an upper bound, not a deployable
way to choose between them.

To prepare a mixed comparison without running training, select one service
representation (`map` or `mode`) and one passage history (`single` or
`follow`). For example:

```sh
uv run --locked python "$scripts/focus_mix.py" "$fork" --tools map --passages follow
```

This writes `focus-mix-map-follow-sparse` and `focus-mix-map-follow-rich`
plans for 8,000 updates each. Both use `focus-format/step-6000.pt` as the
intended parent. The planner checks that removing the current operation
leaves identical histories and public replies. It won't overwrite a plan.

## Measure the reward signal

```sh
uv run --locked python "$scripts/cf_rewards.py" "$fork" "$fork/think/step-2000.pt"
```

This samples four turns per prompt on separate training draws. It compares correctly framed targets against wrong answers from the same scene and unfinished actions. The `reward-*.json` report counts prompts with both a correct and an incorrect sample (`mixed`). Only those prompts produce a relative reward signal. `solved` means at least one of four samples succeeded, not single-answer accuracy.

## Compare supervised updates with outcome reinforcement

After auditing a planning checkpoint, use two new run names. Both copies learn from the same labeled prompts.

```sh
checkpoint="$fork/think/step-2000.pt"
uv run --locked python "$scripts/cf_policy.py" "$checkpoint" labels --steps 1000
uv run --locked python "$scripts/cf_policy.py" "$checkpoint" rloo --steps 1000 --rloo
uv run --locked python "$scripts/cf_score.py" "$fork" extended \
    "$fork/labels/step-1000.pt" "$fork/rloo/step-1000.pt"
```

`--rloo` also samples four turns per prompt before each update. A turn's reward is 1 for the exact answer or proposal and 0 otherwise. Subtract the mean reward of the other three turns. The optimizer increases the probability of above-average turns and decreases it for below-average turns. A uniform group contributes only the supervised lesson. `progress.jsonl` records cumulative counts, not validation accuracy. Compare frozen checkpoints on the same panels. Use `--direct` on **both** commands to compare with direct labels instead, starting from an audited direct checkpoint.

## Confirm the decision to call, ask or decline

Only after freezing the candidates, download [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and pass **all** selected checkpoints to both commands in one comparison. Here `$candidate` is the path to a frozen `step-N.pt`.

```sh
hf download --repo-type dataset nvidia/When2Call test/when2call_test_mcq.jsonl README.md \
    --revision 0582f7749df63a96fdc3070932e83e72396ace53 --local-dir "$fork/external/when2call"
uv run --locked python "$scripts/cf_score.py" "$fork" blind "$parent" "$candidate"
uv run --locked python "$scripts/cf_when.py" "$fork" "$parent" "$candidate"
```

`blind` uses independently authored contrasts. `cf_when.py` adapts the multiple-choice data to free generation. It keeps complete triplets with a fixed set of required scalar arguments, a literal value removed from the incomplete request and a nonempty menu after tool removal. It also filters by subject and length. The model sees no choices. `weak_joint` requires the correct call and two nonempty text responses. `strong_joint` also looks for a question about the missing field and a recognized refusal. These checks can miss paraphrases or accept incorrect content. This is **not** an official When2Call score.

## Earlier assistant probes

The following examples use the original 32K tokenizer.

```sh
lab=trained-models/waltzer-rd-20261218
snapshot="$lab/read-copy-s42-b3/snapshot-76000.pt"
tokenizer=trained-models/tokenizers/waltzer-v1.1-32k.json
scripts=scripts/waltzer_assistant
```

Keep these variables in the same shell. Use existing reports when available. For a fresh comparison, put a copy of the snapshot in a new directory and give each adaptation its own output path. Never overwrite evidence or use confirmation results to choose weights.

## Teach short conversations without tools

```sh
uv run --locked python "$scripts/basic.py" "$snapshot" --steps 512
uv run --locked python "$scripts/basic.py" "$snapshot" --steps 512 --reading
uv run --locked python "$scripts/instructions.py" "$snapshot" --steps 512
```

`basic.py` teaches everyday questions, two-turn exchanges, reading and reviews, four replies of each kind per update. In `basic-validation-76000-512.json`, compare both examples per `(kind, pair)`. `exact` requires all replies and clean stops, `final_exact` only the last reply. Generation uses the assistant's **own** first reply. `margin` instead compares the answer and foil with correct history.

`--reading` reloads the evaluated copy. Compare one fact with two competing facts in both orders. Keep evidence identical for both questions in each order. Check follow-ups about the same person and a different person.

`instructions.py` starts fresh from the same base and repeats the question order. Three quarters of binary lessons specify a format. In `instructions-validation-76000-512.json`, compare both assistants without masks or output repair:

- `format_ok` accepts only a listed literal and a clean stop. `exact` also requires the correct literal. Even a leading space fails.
- `meaning_ok` tolerates changes in case, whitespace and punctuation. Compare `ordinary` prompts to see whether regular replies suffered.
- `_order` reverses the options. `_flip` changes the label's meaning. Check both, plus instruction position, case, digits and letters.

## Confirm reviews and reading after selection

Keep all 1,000 Amazon reviews from [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) (Kotzias, CC BY 4.0) and [CoQA validation](https://stanfordnlp.github.io/coqa/) out of training and selection. Run primary confirmation **before** `--reading --final`. These commands reload evaluated copies without training.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o "$lab/sentiment-uci.zip"
uv run --locked python "$scripts/basic.py" "$snapshot" --steps 512 --final
uv run --locked python "$scripts/instructions.py" "$snapshot" --steps 512 --final
hf download --repo-type dataset stanfordnlp/coqa data/validation-00000-of-00001.parquet \
  --revision 0d9e9952f1ef6e5415492d3d84b5873259137e3c --local-dir "$lab/coqa"
uv run --locked python "$scripts/basic.py" "$snapshot" --steps 512 --reading --final
```

Review labels map to yes/no, with uppercase required for the format check. CoQA uses the first two questions with distinct short answers present in their evidence. Include all three contexts (story, evidence, neither) or skip the story, independently of predictions. This is single-reference transfer, not the leaderboard metric. Keep stories and reports local.

## Train an offline assistant probe

This experiment needs the structured rows in `datasets/tool-calling-bundle-v3` and `datasets/waltzer-stack-exchange`. It re-encodes them, adds controlled weather and chat examples, and uses the tool trainer's assistant-only objective. Prepare once into a new directory. Reuse a matching prepared corpus rather than rebuilding it on resume.

```sh
corpus="$lab/assistant-32k"
run="$lab/adapt-76000"
uv run --locked python "$scripts/prepare.py" "$corpus" --tokenizer "$tokenizer"
uv run --locked python "$scripts/adapt.py" "$snapshot" "$corpus" "$run" --until-step 1000
uv run --locked python "$scripts/rephrase.py" "$snapshot" "$corpus" "$run"
uv run --locked python "$scripts/toolbox.py" "$snapshot" "$corpus" "$run"
```

Increase `--until-step` to resume. Read `validation-STEP.json` beside `latest.pt`. The reference result supplies context for replies. End-to-end credit requires an exact greedy call through `<EXECUTE>` and the correct station, reading and unit.

| Question | What to compare |
| --- | --- |
| Does the request match the description? | `relevance` is available even at step 0. Match requests by `group` and require the right description to beat every alternative. No names or call syntax are involved. |
| Does changing the request change the tool? | `routing` supplies `read_` and compares two digits. Require both positive margins after varying assignment and display order. Separate literal requests from paraphrases. |
| Can the assistant pick an offered name? | `catalogs` restricts decoding to offered names after the call marker. Require every branch to win for both requests in both catalog orders. Compare free `name_exact` and `call_exact`. |
| Can it supply the arguments? | `arguments_given_name` supplies the correct name but requires all arguments, delimiters and stop. |

`rephrase.py` varies five wordings with station, catalog, reading and result fixed. `toolbox.py` tests four familiar tools on 24 new stations, including corrections and reversed catalogs. Compare free `call_exact` with `legal_call` (only marker and name constrained), `false_call` on unsupported or direct requests, and `results` under conflicting observations.

`toolbox-validation-STEP.json` also reconstructs undrawn requests from the exact sampler cursor. `low_exposure` requires a declaration seen in at least four distinct drawn rows and a new argument value. Do not reuse that sample after further training. After selection, add `--confirmation` to `adapt.py` at the saved endpoint, then to `toolbox.py` for new stations and wording without this sample. Rephrasing is development-only.

## Test argument spacing and corrections

Use separate corpus and run directories for each `prepare.py --variant` control. `spaced` adds one space before each argument so its first token can match the question. Remove exactly one space to recover the payload. `rebind` changes about half the training weather catalogs to interchangeable names while preserving description-to-call assignments. Compare exact calls and replies, not loss across wire formats.

`corrections.py` binds to a specific 6,000-update spaced assistant. If missing, prepare that corpus and adaptation first:

```sh
base42="$lab/read-copy-s42-b3/snapshot-42000.pt"
spaced="$lab/assistant-spaced-32k"
run42="$lab/adapt-spaced-read-copy-42000"
uv run --locked python "$scripts/prepare.py" "$spaced" --tokenizer "$tokenizer" --variant spaced
uv run --locked python "$scripts/adapt.py" "$base42" "$spaced" "$run42" --until-step 6000
```

```sh
uv run --locked python "$scripts/corrections.py" changes --steps 512
uv run --locked python "$scripts/corrections.py" balanced --steps 512
```

Both in-memory copies see matched station pairs in both orders, with loss only on arguments and the execute marker. `changes` confirms all proposals, `balanced` rejects half. In `corrections-CONDITION-512/report.json`, check accepted and rejected proposals in both orders, negations, reversed roles and successive proposals. `margin` and `argument` supply the reference tool, `call` requires it too. Compare `validation-512.json` with the original `validation-6000.json` for regressions.

## Check transfer from intent lessons or a different source mix

For intent lessons, start with the standard corpus. Use only single-call training requests. The exercise holds out 128 training schemas and counterbalances both display orders and label assignments for ` A` and ` B`.

```sh
choices="$lab/choices-76000"
uv run --locked python "$scripts/intent.py" "$snapshot" "$corpus" "$choices" --steps 512
uv run --locked python "$scripts/adapt.py" "$choices/adapted.pt" "$corpus" "$lab/adapt-intent-76000" --until-step 1500
uv run --locked python "$scripts/adapt.py" "$snapshot" "$corpus" "$run" --until-step 1500
```

`report.json` measures choice accuracy. Compare actual calls at the same 1,500 assistant updates, accounting for the extra 512 intent updates.

For a source-mix comparison, use the original pretraining packs, the BabyLM files from base evaluation and the standard assistant corpus:

```sh
for arm in control problems; do
  out="$lab/mix-$arm-42000"
  uv run --locked python "$scripts/mix.py" "$lab/read-copy-s42-b3/snapshot-42000.pt" "$arm" "$out" --steps 4000
  uv run --locked python -m pretraining.trial score "$out/snapshot-46000.pt"
  uv run --locked python -m pretraining.knowledge "$out/snapshot-46000.pt"
  uv run --locked python "$scripts/adapt.py" "$out/snapshot-46000.pt" "$corpus" "$lab/adapt-mix-$arm-46000" --until-step 1500
done
```

Use fresh directories and equal positive multiples of 1,000 updates. Both branches restart AdamW. `problems` moves ten percentage points from web text to Q&A and ten from transcripts to the two math sources equally. The remaining 80% use identical windows at identical steps. Compare source counts, row-plan hashes and original-mix validation losses in `report.json`. These weights are for assessment and adaptation, not pretraining resume.

## Track possessions and locations

```sh
for order in paired shuffled; do
  uv run --locked python "$scripts/bindings.py" "$snapshot" "$order" --steps 512
done
uv run --locked python "$scripts/bindings.py" "$snapshot" shuffled --steps 512 --varied
for order in staged mixed; do
  uv run --locked python "$scripts/bindings.py" "$snapshot" "$order" --steps 1024
done
```

`paired` groups both people and both assignments per update. `shuffled` matches exposure at midpoint and end. Require all four positive margins per scene. `hit` must beat the whole vocabulary. Check `context_pairs` and `transfer` for gains outside the exercise. Only reports are saved.

`--varied` adds wording changes, trades and keeps. Check both trade-then-keep and trade-then-trade. To isolate order, compare `staged` (plain lessons first) with `mixed` **at the end**, when both have seen the same examples.

For a separate reading diagnostic, fetch the [Drożdż and Heilbron](https://aclanthology.org/2026.emnlp-main.2231/) prompts and MIT license. Keep these out of training.

```sh
data="$lab/entity-tracking-emnlp"
src=https://raw.githubusercontent.com/karolinadrozdz/entity_tracking_EMNLP/8bd6c7832e6a3caa87727f6c5cae92493593d037
mkdir -p "$data"
curl -fL "$src/LICENSE" -o "$data/LICENSE"
tables="$src/model_results/results_pythia/results_pythia"
curl -fL "${tables}_standard/pythia-70m_implicit.csv" -o "$data/standard.csv"
curl -fL "${tables}_pseudo/pythia-70m_pseudo_implicit.csv" -o "$data/pseudo.csv"
curl -fL "${tables}_improbal/pythia-70m_improbable_implicit.csv" -o "$data/improbable.csv"
uv run --locked python "$scripts/locations.py" "$snapshot"
uv run --locked python "$scripts/locations.py" "$snapshot" --adapted "$run"
```

`locations-STEP.json` compares plain stories without chat framing. `ending_margin` changes two locations, `location_margin` only the pickup location. Require both object queries in `pair` and both again in `swapped_moves`. `hit` requires every greedy subword. Compare common, invented and unlikely objects separately. These paired controls are not paper scores.
