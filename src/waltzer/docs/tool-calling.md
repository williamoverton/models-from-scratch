# Fine-tune Waltzer for tool calling

[Waltzer guides](README.md)

Train a copy of Waltzer v1.1 Base to propose calls, use supplied results and answer directly. The data generator runs trusted local simulations. The trainer and previews never execute model-generated calls.

For a staged mix of conversation, reasoning and schema-based tool use, follow the [assistant recipe](assistant-recipe.md) instead. This guide covers the separate, open-ended schema trainer.

Already have a THINK assistant? [Tool reasoning and RL](tool-rl.md) reuses the structured conversations to practise complete workflows with LFM3 feedback.

Run these commands from the workspace root after [setting up the environment](getting-started.md). You need a [Base release](release.md) at `trained-models/releases/waltzer-v1.1-54M-base`. Preparation reads `config.json` and `tokenizer.json`. Training also needs CUDA and the unquantized FP32 `model.safetensors`. For another location, pass `--base-dir` to both preparation commands and set `base_dir` in [ToolConfig](../src/tool_calling/config.py) to match.

The default path on the training machine holds the 5B comparison. To repeat the [10B tool experiment](../../../EXPERIMENTS_LOG.md#25-december--tool-calling-after-10b-tokens), use the [selected 1,215,000-update bundle](release.md#select-a-checkpoint) instead and set a fresh `run_dir`. Don't resume a 5B optimizer on 10B weights.

## Generate tool conversations

```sh
uv run --locked waltzer prepare-data --output-dir datasets/tool-calling-bundle-v3-32k
```

Use a new output directory. Inspect the conversations in `structured/train.jsonl` and `structured/validation.jsonl`. Keep `train.parquet`, `validation.parquet`, `manifest.json` and the tokenizer together. Each Parquet row contains `tokens`, `loss_mask` and `schema_id`. The selected Base release sets the default limit: 8,193 tokens for v1.1, including the last target, leaving up to 8,192 inputs. If any tool interaction is too long, preparation fails rather than truncating it.

The default seed is 42. Each training task defaults to 175 cases with six presentations each. Validation uses separate schemas and defaults to 100 cases with two presentations each. Tasks can override these budgets and invalid combinations can be skipped. Use the manifest for actual row counts.

To compare two Base versions on the **same conversations**, use this instead of generating a new corpus:

```sh
uv run --locked waltzer prepare-data --from-bundle datasets/tool-calling-bundle-v3 \
  --output-dir datasets/tool-calling-bundle-v3-32k --workers 12
```

This copies the v3 structured splits and re-encodes them with the selected Base tokenizer. It preserves the source seed and row order, checks both JSONL hashes and row counts before publishing, and leaves the old bundle untouched. Do not reuse the old Parquet files: identical IDs can mean different things after a tokenizer change.

### Add a task

Keep [training and validation schemas](../src/tool_calling/schemas/) separate. Define up to ten tasks per schema. Put alternative conversations in `Task.traces`. For example, a parcel task can reuse the same case fields for two requests:

```python
traces = (
    (
        User(("How long will a {size} parcel take by {service}?",)),
        Call("estimate_parcel_delivery_days", size="{size}", service="{service}", save_as="eta"),
        Assistant(("Expected delivery: {eta} days.",)),
        User(("And how much would that cost?",)),
        Call("shipping_quote", size="{size}", service="{service}", save_as="fee"),
        Assistant(("The fee is {fee}.",)),
    ),
)
```

A `Call` names a tool in `Schema.tools` and its offline implementation in `SIMULATIONS`. Omit argument templates to use the simulator's case preparation. A later call can use a saved result, including fields such as `{parcel.service}`. Keep lookup results out of the original request so the assistant has to use them.

Each presentation selects a trace and wording. The shuffled catalog includes all tools the trace needs and can include alternatives, up to five tools total. Set `Schema.offer_all_tools` if a changing catalog would give away the correct branch. Use overlapping inputs for different goals, such as checking availability and placing an order.

## Choose whether to include direct answers

Training defaults to **tools only** (`qa_dir = None`). To mix in direct answers, prepare a separate supplement from the raw Stack Exchange shards in [data preparation](data.md), set `qa_dir` in `ToolConfig` to the output directory and choose a fresh `run_dir`:

```sh
uv run --locked waltzer prepare-qa \
  --qa /mnt/StorageBox/datasets/stackexchange-title-best-voted-answer \
  --output-dir /mnt/StorageBox/datasets/waltzer-stack-exchange-full-32k
```

Preparation scans all shards and keeps repeated questions in the same split as pretraining. Roughly half the prompts offer unrelated tools, but all answers are direct. If a pair cannot fit even without tools, the manifest counts it as overlength. No answers are truncated or screened for missing context. The trainer draws **5% of rows** from this bundle in expectation, not 5% of supervised tokens.

## Start or resume training

```sh
uv run --locked waltzer train
```

Press **S** to start or resume, **D** to adjust the delay, **X** to save and stop, or **Q** to save and quit. Training has no step limit. Set `headless = True` in `ToolConfig` to start immediately and stop with SIGINT or SIGTERM. The delay starts at zero by default. Validation uses one third of the live delay, and delay edits last only for the session.

A fresh run evaluates Base at step 0 and updates all model weights with a new fused AdamW optimizer. The [training recipe](../src/tool_calling/settings.py) uses six rows per update, native BF16 where supported and scaled FP16 otherwise. The learning rate reaches `3e-5` at completed update 200 and stays there. An FP16 overflow retries the same conversations at a lower scale without advancing the schedule.

The model sees the entire causal prefix, including tools, user requests and results. The runtime supplies `<ASSISTANT>`. Only assistant targets contribute to loss: the choice of `<TOOL_CALL>` or text, the call through `<EXECUTE>`, answer text and `<END_OF_DOCUMENT>`. The copy head can still draw from earlier unsupervised inputs.

Each update draws rows from a bounded disk cache and pads to the longest row. To limit GPU memory, the trainer projects vocabulary logits only at supervised positions and splits the backward pass into groups of at most 2,304 padded inputs. Each token has the same weight across the whole update. A longer single conversation still runs intact and must fit on the GPU. If you mix in full 8K interactions, start with a batch size of one on a GPU that can fit the full row. The launcher enables expandable CUDA segments unless you set `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`.

The default run directory is `trained-models/waltzer/runs/w11-8k-01-tools`. It holds `training.log`, `metrics.sqlite3` and `checkpoint.pt`. The trainer saves every 200 updates and on a cooperative stop. Resume with the same Base, bundles, recipe and run directory. Checkpoints bind the FP32 weight hash as well as the data manifests, architecture and training settings. Use a fresh directory for a different Base checkpoint or data mix, and keep v1 runs separate.

## Interpret validation and previews

After the first successful update of each session and every 100 steps, compare against the step-0 baseline:

- **Assistant loss** averages over supervised tokens. Compare call and answer loss separately. Validation also breaks calls down by name and arguments. Held-out schemas can share operation patterns with training.
- **Greedy tool-name accuracy** checks the framing and name of the first reference call on a fixed sample. The multi-tool score restricts this to prompts offering at least two tools. Neither score checks argument correctness or task completion.
- **Exact tool-call accuracy** requires every greedy token from `<TOOL_CALL>` through `<EXECUTE>` to match the first reference call, including ordered arguments and separators. The trainer checks all positions along the reference path in parallel. A different tokenization of the same text fails this strict test. Both metrics exclude the supplied `<ASSISTANT>` marker from predictions. Neither tests later calls or whether the model completed the task.
- **Direct answers** use up to 128 fixed held-out Stack Exchange rows. Compare answer loss and the fraction of first tokens that incorrectly start a call, separately with and without tools.

The ticket-booth preview appears after the first update of each session and every 500 steps. Read the proposed call and the answer as separate attempts. The answer always receives a reference call and result, even when the model proposed the wrong call.
