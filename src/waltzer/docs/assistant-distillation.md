# Continue an assistant with LFM3 feedback

[Waltzer guides](README.md) · [Assistant recipe](assistant-recipe.md) · [Experiment log](../../../EXPERIMENTS_LOG.md#26-december--can-lfm3-teach-the-existing-assistant)

Does an assistant learn more from seeing **which other answers LFM3 considered** than from seeing only the reference answer? Train two copies of the same assistant on the same examples. Give just one copy the extra probabilities. Neither becomes the chat default.

- [Live student conversations](#learn-from-waltzers-own-replies): Waltzer answers, then LFM3 scores the actual reply. Both models stay on the GPU. Use this to study mistakes that accumulate over several turns.
- [Offline reference scoring](#score-once-then-release-the-teacher): LFM3 scores a supplied answer at all positions in parallel, before training. This uses less peak memory and both runs can reuse the scores. The teacher never sees Waltzer's mistakes.

The difference is who wrote the conversation, not whether two CUDA kernels ran at once. For either comparison, include teacher time when measuring time to reach the same quality.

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
- Keep the original `pool/manifest.json` and `train-chat.jsonl` and `train-format.jsonl` files. Offline seeds also use `train-dialogue.jsonl`. Live plans need the `train-{span,missing,yes,no}.jsonl` files. For the reading comparison, keep the corresponding `validation-` files. The [assistant recipe](assistant-recipe.md) pack doesn't contain this text pool. A completed plan or score cache doesn't need the pool for training.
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

Skip the offline seed export. Build a plan directly from the training pool and local generators. On a new machine this also downloads and verifies [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5). Preparation renders both chat templates without running either model.

```sh
plan="$work/live.jsonl"
CUDA_VISIBLE_DEVICES="" uv run --locked --group distillation python "$scripts/policy_pack.py" \
  "$lab" "$pool" "$plan" --steps 36000
```

`PREPARED` reports a hash, family counts, dialogue lengths and rejected draws. Capacity is a multiple of 24 updates. The example above prepares **144,000 distinct sequences of user messages** for up to 36,000 updates. These include related variations and shared openings, not 144,000 independent skills. It doesn't train or schedule anything.

Each update gives Waltzer four conversations:

1. Follow an instruction, remember who said what, or calculate changes in a quantity.
2. Write or revise a message. Keep the date, speaker and recipient straight, including after a change of topic.
3. Resolve a decision from the facts. For instance, a borrower returns a bike and the owner then either lends it or sells it to someone else. Who owns it now?
4. Rotate through [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2), [BoolQ](https://huggingface.co/datasets/google/boolq), short chat and constrained requests, rankings, exchanges, choices, revisions and rules. Some conversations ask two different questions about the same passage without showing it again. The opening can also appear on its own.

For example, if Waltzer was asked to write `oak valley` but wrote `oak road`, the answer to “What was the last word of your reply?” is `road`. If asked what the **user requested**, the answer is still `valley`. The distinction matters when the student gets the first turn wrong.

Two further rows rehearse earlier skills. Alternate a pair of related service decisions with one lesson each from `route-shuffle` and `focus-tool-direct`. The service pairs contrast calling, asking, reading a supplied fact or result and declining when no suitable tool exists. No tool runs.

### First run on a GPU

Start with a short **real continuation** on a free GPU. An 8 GiB card does not guarantee both models fit alongside desktop applications. Start in the workspace shell. The `systemd-run` wrapper below is for Linux with a user manager.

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
| What did Waltzer reach? | `turns` counts all sampled turns over four draws. `followups` counts draws reaching a non-opening prompt, `blocked_followups` counts history or length exclusions. `valid` counts completed public answers. Compare `correct` only with `checked`. `repeated` includes legitimate repeats. |
| Did the teacher help? | `scored` includes `sampled_paths` and `demonstrations`. Check `cut_at_error`, `teacher_events`, `explicit_mass` and `teacher_trust`. `weighted_jsd` includes confidence but not the `--kd-weight` multiplier. Only a separate evaluation measures improvement. |

### Compare at the same endpoint

If memory and feedback look healthy, repeat the live command with `--steps 300`. Then run the control and evaluate the frozen copies with the teacher released:

```sh
systemd-run --user --scope --collect --unit=waltzer-live \
  uv run --locked --group distillation python -Bu "$scripts/policy_train.py" \
  "$parent" "$plan" policy-labels --steps 300 --kd-weight 0
kd="$lab/policy-live/step-300.pt"
ce="$lab/policy-labels/step-300.pt"
uv run --locked python "$scripts/distill_eval.py" "$parent" "$kd" "$ce"
uv run --locked python "$scripts/recipe.py" compare "$parent" "$kd" "$ce"
uv run --locked python "$scripts/policy_eval.py" "$pool" "$parent" "$kd" "$ce"
```

Both children sample their own replies with the runtime mask. They share the starting state, user requests and tool rehearsal, **not** necessarily later histories or quotation targets. Only the live arm loads LFM3 weights. Compare follow-ups, repeats, complete tool calls across orderings and arithmetic, not just average training loss. Use development panels only. Nothing here promotes a checkpoint.

`policy_eval.py` reports 96 validation passages per group: answerable, unanswerable, YES and NO. It accepts all listed spans, not just the first. Read the eight short `chats` in `reports/policy-dev-*.json` too. They use Waltzer's actual previous answers. There is no exact-wording score for natural prose.

Extend the live child in stages only while the results warrant it. Compare each frozen endpoint to the parent. Only equal-update siblings can tell you whether LFM3 improved on the same amount of hard-label training. Estimate capacity from elapsed time for complete stages, including evaluations and restarts. Don't extrapolate a full night from the first update.

### How live feedback works

Waltzer samples up to 64 tokens per turn, including controls and stop. Preparation checks that the full supervised operation and reply fit. A broken or unsafe-to-render reply ends the dialogue at that request. The student still gets its supervised correction there. Otherwise its public reply becomes history and the next user request follows. Only the last reached turn is trained. Earlier answers, including wrong ones, are context, not positive labels.

LFM3 scores the final public reply. Waltzer keeps the **actual token IDs it sampled**, even when encoding the same text again would split it differently. A private calculation must match a verified subtotal before sharing it. A skipped operation is never inserted on the sampled path. For a malformed reply, an inconsistent operation or a sample too long for LFM3, score the supplied answer as a separate demonstration at the same prompt. If that still exceeds 384 LFM3 tokens, only the hard label contributes. Never substitute a demonstration for the student's earlier replies.

Give all six supervised replies equal weight. A one-word answer counts as much as a long explanation. For a literal target, keep the extra [distribution loss](#what-the-distributions-mean) through the first shared byte span where the answer diverges, then stop. Weight that decision by LFM3's probability of the required token relative to its favourite. If the required alternative is outside the shortlist, its weight is zero. Stop is always available. Never train LFM3's continuation of a known mistake.

The answer contract belongs to the **current turn**. A request for a name can have one right answer even when a later explanation has many. For free prose and extractive spans with possible alternative answers, don't cut feedback just because the wording differs. Average the soft loss per reply, then over all four draws. Accumulate gradients one row at a time. Overflow retries reuse the same samples and scores.

This experiment adapts [on-policy distillation](https://arxiv.org/abs/2306.13649) and the [cross-tokenizer common-support objective](https://arxiv.org/abs/2610.28895). Short trajectories and independent labels address [unreliable guidance after mistakes](https://arxiv.org/abs/2603.25562) and [drift across turns](https://aclanthology.org/2026.emnlp-main.1424/). The confidence rule and lesson mix are our hypotheses, not established results for Waltzer.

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

The models get the same conversation but their own role markers, spacing and tokenizers. LFM3 uses its [chat template](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/chat_template.jinja). Waltzer uses its runtime assistant boundary. Both get the same supplied operation when present. Only the final visible answer and its stop have corresponding distributions. The hard loss also teaches Waltzer whether to begin and end an operation. Neither history nor the teacher's private control language is a target.

Following [Common-Support Distillation](https://arxiv.org/abs/2610.28895), align at shared **byte offsets**, not token indices. For example, if one side predicts `123` at once and the other predicts three digits, compare the first probability with `P(1) × P(2 | 1) × P(3 | 12)`. The same prefix also lets us compare `124`. We cannot price `983` this way: the model hasn't evaluated a continuation after `98`.

- For one token on each side, compare matching byte pieces and the stop action. For one-to-many or many-to-one, hold the observed prefixes fixed and compare compatible final pieces. For many-to-many, compare the observed path against everything else.
- Always include the observed path, even outside the teacher shortlist. Keep unrepresented probability on each side in an **other** event instead of making the shortlist sum to one. These are probabilities of particular token paths, not sums over every possible spelling of a byte string.
- Compare text-or-stop distributions at temperature one. Waltzer uses the mixture **after** the causal copy head. The hard loss still sees every native output class. The offline seed objective is mean hard cross-entropy plus `--kd-weight` (default 2) times mean weighted Jensen–Shannon divergence per aligned span.
- For a checked answer and every stop, scale the soft term by the product of reference-to-best probability ratios at the teacher's actual forced prefixes. A disagreement can reduce the teacher's influence but cannot weaken the hard target. Free prose keeps full weight for alternatives. This safeguard and the fixed loss weight are experimental, not claims about the paper's optimum.
