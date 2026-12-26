# Continue an assistant with LFM3 feedback

[Waltzer guides](README.md) · [Assistant recipe](assistant-recipe.md) · [Experiment log](../../../EXPERIMENTS_LOG.md#26-december--can-lfm3-teach-the-existing-assistant)

Does an assistant learn more from seeing **which other answers LFM3 considered** than from seeing only the reference answer? Train two copies of the same assistant on the same examples. Give just one copy the extra probabilities. Neither becomes the chat default.

This is an offline, reference-based experiment. The teacher scores the next token at every point in a supplied answer in parallel. It doesn't generate new answers or see Waltzer's mistakes. That avoids sequential teacher decoding and lets us reuse the scores. It still costs more than training on labels alone. Measure the time to reach the same quality, including scoring.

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
- To generate the curriculum, keep the original `pool/manifest.json` and `train-chat.jsonl`, `train-dialogue.jsonl`, `train-format.jsonl`. The data-only assistant recipe doesn't contain this raw text pool. An existing complete score cache needs neither the pool nor a loaded teacher for training.
- Leave generated files private. A cache contains decodable training text. Check the [Liquid licence](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/LICENSE), including its commercial-use threshold, and the original datasets' terms before redistribution or commercial use.

## Choose the conversations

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

## Score once, then release the teacher

```sh
uv run --locked --group distillation python "$scripts/distill_cache.py" "$lab" "$seeds" "$cache"
```

The first run downloads the pinned [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) snapshot. The loader checks the implementation, template and weights before executing the release's Python model code. Scoring is local, with no sampling, tool execution or network inference. Only this command needs the `distillation` dependency group.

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
- Compare text-or-stop distributions at temperature one. Waltzer uses the mixture **after** the causal copy head. The hard loss still sees every native output class. The seed objective is mean hard cross-entropy plus `--kd-weight` (default 2) times mean weighted Jensen–Shannon divergence per aligned span.
- For a checked answer and every stop, scale the soft term by the product of reference-to-best probability ratios at the teacher's actual forced prefixes. A disagreement can reduce the teacher's influence but cannot weaken the hard target. Free prose keeps full weight for alternatives. This safeguard and the fixed loss weight are experimental, not claims about the paper's optimum.
