# Waltzer

- Keep data preparation, framing, model, training, and checkpoint ownership in `tool_calling`. Use the shared `model-tokenizer` for ordinary byte BPE and `model-training` for the dashboard. Neither shared library should depend on this project.
- Keep bundled schema splits separate. Schema code is trusted local simulation; do not connect it to live services or execute model-generated calls. Tool fine-tuning uses the base model's tokenizer and initial weights. Keep structured JSONL inspectable and write typed Parquet with schema IDs and assistant-only loss masks.
- Pretraining prepares disk-backed next-token windows separately from tool-call data. Keep source readers out of the training loop; split by document before packing and bind resume to prepared manifests, the tokenizer, and the ordered source mix.
- Keep the current ordered pretraining source mix and cursor rules together. Resume only the current mix; use weights-only initialization in a separate run when the mix changes. Weight combined validation loss by current update shares.
- Always validate pretraining shard paths and sizes. Scan shard contents for hashes and token ID ranges only with `PretrainConfig.verify_shards`; it does not affect checkpoint compatibility.
- `Config.context_length` owns the model limit. Tile stored pretraining rows into complete, non-overlapping model-sized windows and discard incomplete tails. Tool training must reject overlength interactions rather than truncate them. Keep artifact identity checks and generated corpora, tokenizers, logs, and checkpoints in ignored local paths.
- Strip complete numeric brackets from fetched Wikipedia training windows only,
  without changing the bundle, row cursor, or validation data. Exclude padding
  left by the filter from next-token loss.
- Keep model and training settings shared in `config.py`. Both training modes use `Config.batch_size` directly; do not add CLI overrides for it.
- Keep pretraining launch settings in `PretrainConfig`, separate from checkpointed model settings. The `pretrain` command takes no training arguments.
- Keep `PretrainConfig.step_delay_seconds` out of checkpoint settings. Pace committed updates with the live delay and forward-only validation batches with one third of it. Include only update delays in training throughput, and keep Stop responsive in Textual and headless mode.
  The pretraining dashboard supplies a session-local delay to the worker; live edits never rewrite `config.py` or checkpoints.
- Keep window sizes and shared loops inline in `Config.block_schedule`. A `Loop` contains ordinary block specs, never other loops. Tool training requires an identical schedule on resume; pretraining accepts changes with matching parameter names and shapes while preserving the bundle, batch size, and seed.
- Use sandwich RMSNorm around the mixer and feed-forward branches: normalize branch inputs and updates, not the residual addition. Keep full backpropagation through shared-core passes.
- Use `"l2-norm"` for standalone, parameter-free per-token L2 normalization in a schedule. It follows the residual stream dtype.
- Use the pinned Turing FlashAttention fork for FP16 local attention and causal SDPA for global attention. Do not retain FlexAttention or a dense local-mask fallback. Keep the prebuilt wheel in the ignored workspace `.wheels/` directory and rebuild it if the pinned PyTorch ABI changes.
- Training is CUDA-only with FP16 autocast and gradient scaling. Pretraining uses fused AdamW; tool training uses Adam. Stop and Quit must preserve the latest completed state without publishing a partially generated preview.
- Replay the fixed-shape pretraining forward and scaled backward in a CUDA Graph. Keep model parameters and gradient buffer addresses stable across replays; keep the optimizer and loss scale updates outside capture.
- Pretraining and tool training run without a step ceiling. Pretraining holds its final learning rate after the decay endpoint; skipped updates do not advance the schedule. Keep periodic saves and previews independent of cooperative Stop and Quit.
- Emit `TrainingStarted` once under the run lock after successful startup or restore, before any progress reports. Use shared `model-training` history for scalar metrics; headless and dashboard starts use the same database for each training command (`pretrain-metrics.sqlite3` for pretraining, `metrics.sqlite3` for tool training). Keep text previews and logs out of the database.
- Use shared `model-training` log rotation for headless and dashboard launches, including **S** after Stop. Rotate a nonempty `training.log` before launch logging, retaining up to 1,000 numbered archives (`.1` newest, `.1000` oldest). Do not rotate on Stop or Quit.
- Keep the fixed preview's generated call separate from the answer conditioned on a reference call and result. The dashboard receives literal display text, not model state or token IDs.
- Pretraining samples use the verified bundle tokenizer and the same sampler as tool previews. Keep the preview prompt out of checkpoint settings and publish previews independently of training metrics.
- Interactive pretraining requests use live weights only at completed updates, or load the latest checkpoint for display-only sampling while idle.
- Keep the Waltzer release architecture and tokenizer identity frozen in `release/config.json`. Assemble byte-for-byte copies of the canonical model and tokenizer code in an ignored release output; don't maintain duplicate implementations. Export a selected checkpoint explicitly and keep its stats out of the source model card.
- Keep local FP16 exports separate from the default FP32 export. Run the FP16 bundle without autocast and keep token sampling in FP32; preserve the FP32 residual stream under training autocast.
- Keep the PyTorch decode cache per sequence and per block application, including each pass of the shared loop. The local FP16 generator uses CUDA Graph replay after prefill; other generators do not use this cache.
- Keep the README current with launch, preparation, and recovery commands. Follow the root policy on explicit test and smoke-run authorization.
