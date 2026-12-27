# Continue an assistant with LFM3 feedback

[Waltzer guides](README.md) · [Assistant recipe](assistant-recipe.md) · [Experiment log](../../../EXPERIMENTS_LOG.md#26-december--can-lfm3-teach-the-existing-assistant)

For **[live teaching](#learn-from-waltzers-own-replies)**, start with ordinary user prompts. Waltzer writes its own replies. LFM3 shows which tokens it would predict at each point in the reply, including whether to stop. Both models stay on the GPU during training. No answer key or judge is needed.

The separate **[offline experiment](#choose-offline-conversations)** compares training on supplied answers with and without cached teacher probabilities. It needs less peak memory but never shows LFM3 the student's mistakes. Neither workflow changes the chat default.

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

Each live conversation contributes its mean Jensen–Shannon divergence times `--kd-weight` (default 2). Each rehearsal row contributes its mean cross-entropy. Average the six contributions. Overflow retries reuse the same conversations and scores. The live weight must be positive: the prompts have no supervised answers.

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
