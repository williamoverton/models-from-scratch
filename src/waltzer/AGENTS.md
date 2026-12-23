# Working on Waltzer

Waltzer v1.1 is one general-purpose looping base model. The causal copy head and attention residuals are part of the architecture. Tool calling is a separate fine-tuning task, not a different model or a fixed tool catalog in the base weights.

## Where changes belong

- **Architecture, decoding and shared runtime** → [`src/shared/`](src/shared/). Keep `ModelConfig` architecture-only. Both training paths and release code depend on shared code, not the reverse.
- **Text data, optimizer and checkpoints** → [`src/pretraining/`](src/pretraining/). Keep host provisioning and R2 in [`remote/`](src/pretraining/remote/), outside the model and ordinary training loop.
- **Tool data and fine-tuning** → [`src/tool_calling/`](src/tool_calling/). The [common CLI](src/tool_calling/__main__.py) connects the two tasks. Keep launch choices in `PretrainConfig` and `ToolConfig`, separate from checkpointed recipes. Neither `pretrain` nor `train` takes training arguments.
- **Weights and standalone code** → [release guide](release/AGENTS.md). Export from a selected checkpoint and copy shared source, never maintain a second model implementation. Keep generated bundles, tokenizers, logs and checkpoints out of Git.
- **Current behavior and instructions** → [living docs guide](docs/AGENTS.md). Update the owning guide in the same change. The README is a model card. Keep decisions in the [design log](../../design-log/) and trial evidence in the [experiment log](../../EXPERIMENTS_LOG.md).

## Model and inference

- Keep the trained tensor names, parameter order and complete checkpoint mapping. Require the same architecture, tokenizer and context for resume. Do not reconstruct missing settings from defaults, load an ablation as v1.1 or create a model switch.
- Run the shared eight-block core twice. Gate every mixer and feed-forward update after sandwich RMSNorm with separate token gates per pass. Learn the blend of original and previous state before re-entry LayerNorm. Keep both passes differentiable and use the same gates in decoding.
- Start depth history afresh each pass. Keep it distinct from cross-loop attention: apply per-head QK RMSNorm before interleaved RoPE, use absolute positions across cache wraps and blend separate reads of the first pass's global and second pass's latest 128 keys and values. Scope that memory to one loop invocation. Mirror it in ONNX.
- Use the token embedding table once, with a separate output bias. Use `model.loss` for shifted targets and `model.scores` for selected predictions. For training and validation, keep the exact 64-channel pointer tiled in both directions. Do not materialize a time-by-time score or match matrix. Preserve current-token eligibility, repeated IDs, the sink's vocabulary share and the visibility of ignored assistant inputs. Keep the training-only Triton import lazy and include its source in both deployment lists.
- Use the pinned Turing wheel in `.wheels/` only for FP16 local attention. On native BF16 GPUs use PyTorch windowed attention. Use causal SDPA globally, not dense local masks. Train with FP32 parameters and residuals, fused AdamW and gradient scaling only for FP16.
- Share `GraphDecode` between previews and generation. Attention and convolution history belongs to one sequence and mixer application. Copy keys and IDs span the causal prefix. Packed QKV may be shared across passes, never training updates. Keep the fused Triton residual specific to single-token CUDA decoding.
- Capture sampling with the sequence's generator. Apply repetition penalties on device before top-k, only to eligible generated tokens, not prompt, control or whitespace-only tokens. Check termination and numerical errors in token order. Keep local FP16 inference separate from FP32 training autocast and sample in FP32.

## Text data and training

- Split by document before packing. Fit the tokenizer on training excerpts only. Keep the C++ repacker equivalent to `Tokenizer.encode` for Unicode, leading spaces and single digits. Never merge across EOD or double-count row boundaries. Keep source readers out of the training loop.
- Keep the 32,768-position pack width separate from `ModelConfig.context_length`. Both splits expose complete model windows, sharing a boundary ID but no targets. Drop incomplete tails. Use the same window index for local, streamed and shared-host draws. Validate all shard paths and sizes. Only `PretrainConfig.verify_shards` adds a full local content hash and ID scan at startup.
- Remove bracketed 1–4 digit ASCII references once per Wikipedia training document before tokenization. Keep the raw packer and native repacker equivalent. Require `sources.wikipedia.train_cleanup` for training. Reject unmarked packs rather than cleaning or padding at runtime. Never edit validation or Q&A. Each committed step counts the full batch of targets.
- Keep the ordered mix and cursor rules together. Locally use seeded row permutations. Bind resume to the same packs, schedule, source order, batch, optimizer, random states and counters. Never restart silently after failed restore. A mix change requires a new run with compatible weights only.
- Keep pretraining's fixed forward and scaled backward in a CUDA Graph with stable parameter and gradient addresses. Update AdamW and the loss scale outside capture. Retry overflows without advancing progress. Ordinary training runs until stopped and holds the final learning rate after decay.
- Single-host pretraining uses one global batch and one source draw per update. `PretrainConfig.gpus` selects the device count, not the recipe. For multiple native BF16 GPUs, graph the local mean loss before wrapping it in PyTorch DDP. Equal-sized, fully supervised slices let NCCL average gradients on every backward. Rank zero alone owns the run lock, data stream, validation, previews, metrics and checkpoint. Restore AdamW state on every rank.
- Keep reports independent of validation. Weight combined validation by update share. Share `validation_windows` with passage selection: reserve the same sample regardless of batch size, up to 60 windows and 61,440 targets per source. Budget memory for validation and previews with the graph resident. Collect loop telemetry on fixed validation batches only. Remove hooks immediately, without synchronizing per layer or retaining states across batches.

## Dashboard and checkpoints

- Emit `TrainingStarted` once under the run lock after startup or restore and before reporting progress. Use the shared `model-training` history for dashboard and headless scalar metrics (`pretrain-metrics.sqlite3` or `metrics.sqlite3`). Keep log and preview text out of SQLite.
- Rotate the nonempty log on each start including **S** after Stop, not on Stop or Quit. Keep up to 1,000 numbered archives, `.1` newest. Preserve completed state on Stop or Quit and never publish a partial preview.
- Pace updates with the full live delay and validation batches with one third. Count only update delays in training timing. Keep Stop responsive. `step_delay_seconds` supplies the initial value, never checkpoint identity.
- Sample using the verified tokenizer. Keep prompt changes session-local and publish previews independently of metrics. Use live weights only after completed updates, or latest weights for display-only sampling while idle. The dashboard gets literal text, not tokens or model state.

## Tool calling

- Initialize from the FP32 base release, its architecture and tokenizer, with fresh optimizer state. Evaluate before the first update. Reject overlength interactions instead of truncating them. Keep schema splits separate, structured JSONL inspectable and typed Parquet rows bound to schema IDs and assistant-only masks.
- Define catalogs in `Schema.tools` and alternative conversations in `Task.traces`. A `Call` references a stable ID in the offline `SIMULATIONS` map. Include each called tool in the shuffled catalog. Keep tool sampling independent of case generation. **Never execute generated calls or connect simulations to live services.**
- The runtime supplies `<ASSISTANT>`, never a supervised target. Keep preparation, previews and greedy validation on identical framing. Bump the bundle version for framing changes. Show a generated call separately from an answer conditioned on the reference call and result.
- Open training Parquet by footer and fetch sampled rows through a bounded cache. Validate on access, preserve sampling order on resume, and don't materialize train splits or scan hashes on launch. Keep the small held-out schema split in memory.
- Keep the optional Stack Exchange supplement separate and uncapped, repeats in their pretraining split, and count pairs that cannot fit intact. Sample held-out QA rows before loading them. Never supervise supplied tools or role markers. Bind both bundles and the row-sampling rate on resume.

## Remote operations

- A lease requires explicit approval, market and cost limit. Keep credentials, rental actions and manifest publication on the workstation. Send only allowlisted code and a hash-pinned runtime, not the checkout or an SSH agent. Never log signed URLs.
- Keep the CUDA 13.2 minimum. Use approved verified UK/EU offers within caps. Never switch between interruptible and on-demand automatically. Check contract type, GPU count, machine and price against the quote. Keep the independent guard. Require confirmed exact-label deletion before replacement. Never retry a training failure as a rental.
- Publish only manifest-listed data under the ordered manifest digest. Use create-only writes and publish manifests last. Keep the publisher and credentials off rented hosts. Limit shards to about 16 MiB independent of row width. Keep the open mapping cache bounded.
- Shuffle shard downloads per host. Verify size and SHA-256 before exposing files. Fetch one shard per source and the complete validation sample before background downloads. Only the trainer thread extends its split. Sample available windows uniformly with replacement. Never change source weights or validation rows based on availability, or restore an individual remote row cursor.
- Pin atomic saves and freeze matching SQLite history before accepting later metrics. Keep one publication in flight. Serialize SSH messages, propagate failures, and drain pending and final saves before acknowledging Stop. Publish a conditional R2 pointer only to a complete generation. The stored run identity is not a user-selectable model.
- `run` rents exactly one host with the requested GPU count. The price ceilings apply to the whole host. Allow resume with a different device count only if it divides the unchanged global batch. Keep one worker channel and one recovery generation, not per-rank histories.
- `fleet` is separate from single-host DDP. Use one BF16 trainer per rented GPU, sharing only the verified shard journal per host. Combine equal-length rounds from the same initial model. Keep optimizer states and row draws independent. Preserve graph addresses. Count scored tokens across replicas and advance schedules in local updates.
- Exchange fixed-size FP16 changes via host-local files or checksum-bound R2 grants, not the workstation. Reduce once per host in FP32 rank order and compare digests. Never exchange serialized Python objects when merging.
- Use a single fleet budget and deadline. Publish all private optimizers, outer momentum and aggregate history together. Recover all ranks from one generation. Replace confirmed losses only. A visible sibling contract doesn't resolve an ambiguous create. Watching or detaching is read-only. Restore history in place for attached dashboards.

## Research boundaries

- Keep bounded trials separate from ordinary training. Preserve archived runs and match evaluation rows. Use development splits for selection and reserve confirmation data. Follow the root rules for verification and paid experiments.
- For new-item lists, retain a literal trailing space as a control. Constrain only the first token when healing. Never restrict generation to the candidate bank. Credit repeated prefixes through the first wrong token. For `list_transfer.py`, match line digests and targets. Neither intervention is for confirmation.
- Train `basic.py` on separate copies without tools. Use the model's own conversation history, not a corrected first reply. Keep UCI reviews out of selection. Run `--reading` only on evaluated copies and hold evidence fixed across both referent orders. Include entire CoQA story/evidence/neither triplets or skip them.
- Pair `instructions.py` with the ordinary assistant and match question order. Don't mask, trim, strip punctuation or add leading spaces to exact replies. Distinguish changing label meaning from reversing option order. For fixed-toolbox diagnostics split by station and wording, reverse catalogs and reconstruct exposure from the sampling cursor.
- Keep SciQ test and BLiMP for confirmation. Pair passages independently of predictions with equal-length answers absent from both questions. Match original row IDs. Compare whole BLiMP sentences after one EOD and match by paradigm and pair ID.
- Keep `scripts/waltzer_weight_budget.py` separate from exports. Start from the same FP16 values and score decoded payloads. Compressed bytes do not measure resident memory.
