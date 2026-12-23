# Fine-tune Waltzer for tool calling

[Waltzer guides](README.md)

Train a copy of Waltzer v1.1 Base to propose calls, use supplied results and answer directly. The data generator runs trusted local simulations. The trainer and previews never execute model-generated calls.

Run these commands from the workspace root after [setting up the environment](getting-started.md). You need a [Base release](release.md) at `trained-models/releases/waltzer-v1.1-54M-base`. Preparation reads `config.json` and `tokenizer.json`. Training also needs CUDA and the unquantized FP32 `model.safetensors`. For another location, pass `--base-dir` to both preparation commands and set `base_dir` in [ToolConfig](../src/tool_calling/config.py) to match.

## Generate tool conversations

```sh
uv run --locked waltzer prepare-data --output-dir datasets/tool-calling-bundle-v3-32k
```

Use a new output directory. Inspect the conversations in `structured/train.jsonl` and `structured/validation.jsonl`. Keep `train.parquet`, `validation.parquet`, `manifest.json` and the tokenizer together. Each Parquet row contains `tokens`, `loss_mask` and `schema_id`. The selected Base release sets the default limit: 8,193 tokens for v1.1, including the last target, leaving up to 8,192 inputs. If any tool interaction is too long, preparation fails rather than truncating it.

The default seed is 42. Each training task defaults to 175 cases with six presentations each. Validation uses separate schemas and defaults to 100 cases with two presentations each. Tasks can override these budgets and invalid combinations can be skipped. Use the manifest for actual row counts.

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

The default launch expects a separate Stack Exchange bundle. **For tools only**, set `qa_dir` to `None` in `ToolConfig`, choose a fresh `run_dir` and skip this command. Otherwise, use the raw question and answer shards from [data preparation](data.md):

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

A fresh run evaluates Base at step 0 and updates all model weights with a new fused AdamW optimizer. The [training recipe](../src/tool_calling/settings.py) uses six rows per batch, native BF16 where supported and scaled FP16 otherwise. The learning rate reaches `3e-5` at completed update 200 and stays there. Overflow skips do not advance the schedule.

The model sees the entire causal prefix, including tools, user requests and results. The runtime supplies `<ASSISTANT>`. Only assistant targets contribute to loss: the choice of `<TOOL_CALL>` or text, the call through `<EXECUTE>`, answer text and `<END_OF_DOCUMENT>`. The copy head can still draw from earlier unsupervised inputs.

Training rows are fetched from disk through a bounded cache. Each batch pads to its longest row. If your data includes full 8K interactions, start a fresh run with `ToolSettings.batch_size = 1` rather than padding six rows to 8K. The launcher enables expandable CUDA segments unless you set `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`.

The default run directory is `trained-models/waltzer-v1.1-54m-with-full-qa`. It holds `training.log`, `metrics.sqlite3` and `checkpoint.pt`. The trainer saves every 200 updates and on a cooperative stop. Resume with the same Base, bundles, recipe and run directory. Changing the supplement or its sampling rate requires a new run directory.

## Interpret validation and previews

After the first successful update of each session and every 100 steps, compare against the step-0 baseline:

- **Assistant loss** averages over supervised tokens. Compare call and answer loss separately. Validation also breaks calls down by name and arguments. Held-out schemas can share operation patterns with training.
- **Greedy tool-name accuracy** checks the framing and name of the first reference call on a fixed sample. The multi-tool score restricts this to prompts offering at least two tools. Neither score checks argument correctness or task completion.
- **Direct answers** use up to 128 fixed held-out Stack Exchange rows. Compare answer loss and the fraction of first tokens that incorrectly start a call, separately with and without tools.

The ticket-booth preview appears after the first update of each session and every 500 steps. Read the proposed call and the answer as separate attempts. The answer always receives a reference call and result, even when the model proposed the wrong call.
