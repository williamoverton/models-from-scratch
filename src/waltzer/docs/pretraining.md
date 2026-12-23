# Pretrain Waltzer locally

Train Waltzer v1.1 on the [prepared text packs](data.md). The default is one CUDA GPU. For a paid Vast.ai run with R2 recovery, see [remote training](remote-training.md).

[Start](#start-the-dashboard) · [Multiple GPUs](#use-several-gpus-on-one-machine) · [Read the charts](#read-the-charts) · [Sample text](#sample-text) · [Resume](#resume-or-start-from-weights) · [Run headless](#run-without-the-dashboard)

## Start the dashboard

Use a GPU with room for an 8,192-token update and validation. The [RTX 4090 benchmark](remote-training.md#choose-a-context) peaked at 13.1 GiB without previews. **The default training recipe does not fit an 8 GiB RTX 2080.** For a smaller local experiment on that card, set `PretrainSettings.model` to `ModelConfig(context_length=2_048)`, keep `batch_size = 1` and use a separate `PretrainConfig.run_dir`. A shorter run cannot be exported as an 8K model.

From the repository root, after [setup](getting-started.md):

```sh
uv run --locked waltzer pretrain
```

Press **S** to start. Waltzer resumes the latest checkpoint in `trained-models/waltzer/runs/waltzer-v1.1-54M-base-ctx8192` if one exists. **X** requests a save and stop. **Q** stops and quits. Wait for the save to finish before closing the terminal.

`pretrain` takes no training arguments. [PretrainConfig](../src/pretraining/config.py) sets paths, the sample prompt and launch behavior. `PretrainSettings` in the same file sets the training recipe. Each [32K pack row](data.md#repack-the-streams) provides four independent 8K windows. The local loader shuffles windows reproducibly within each source and uses one per update by default.

Fused AdamW warms up to `3e-4` over four million window positions. Cosine decay reaches `3e-5` at 200 million positions, then holds. **Training continues until you stop it.** For an explicitly bounded experiment use [a trial](evaluation.md).

On one GPU the trainer captures the fixed-shape forward pass, loss and backward pass in a CUDA Graph. AdamW, loss scaling and overflow retries stay outside capture. The launcher enables expandable CUDA memory segments unless `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` is already set. Leave room for validation and previews while the graph is resident.

## Use several GPUs on one machine

For either the dashboard or headless training, edit the defaults in [config.py](../src/pretraining/config.py) and run the same command once. Set `PretrainConfig.gpus` to the GPU count and `PretrainSettings.batch_size` to the **global** number of rows per update. It must be positive and divisible by the GPU count. All participating GPUs must be NVIDIA devices with native BF16 support. Multi-GPU training is unbenchmarked.

For example, set `gpus = 2` and `batch_size = 2` for one window on each GPU. PyTorch DistributedDataParallel (DDP) splits the work across one process per GPU. Each gets a different slice of the same batch. NCCL synchronizes gradients before every optimizer update. Only the lead process (rank zero) runs validation, records metrics and saves checkpoints.

The learning-rate schedule advances by `batch_size × model.context_length` targets per update, regardless of GPU count. Increasing the context or global batch means fewer updates before decay ends. Reporting, validation and save intervals still count updates.

## Read the charts

- **Loss** reports the average over successful updates since the previous report. The first update reports immediately, then every 100 updates and at stop. An FP16 overflow retries the same batch and learning rate.
- **Loss by Dataset** shows each source separately. Validation runs after update one and every 500 updates. Each source contributes seven fixed 8K windows (57,344 targets). Other contexts use up to 60 windows within a 61,440-target budget. The combined score follows the [source mix](data.md#find-the-packs), not an unweighted mean. Compare like contexts and packs.
- **Training Progress** shows scored targets and throughput over active time. Each completed update counts every position, including repeated exposures. Overflow retries do not advance it. Estimates for 100M, 500M, 1B and 5B include recent validation and checkpoint time. They are not stop conditions.
- **Rates** plots learning rate and tokens per second by update. Press **R** to change the visible range.

For the most recent loop diagnostics, run:

```sh
run=trained-models/waltzer/runs/waltzer-v1.1-54M-base-ctx8192
sqlite3 "$run/pretrain-metrics.sqlite3" \
  "SELECT name, round(value, 4) FROM metrics WHERE name GLOB 'loop *'
   AND step = (SELECT max(step) FROM metrics WHERE name GLOB 'loop *') ORDER BY name;"
```

These measurements average the first validation batch from each source equally. The re-entry gate measures the share of pass one kept before LayerNorm. The cross-loop gates at core layers 4 and 8 measure the share taken from pass one's global attention. Mixer and feed-forward gates measure residual write strength. Hidden RMS measures activation size, cosine measures similarity between passes, and the read query norm measures the size of the learned depth queries. None measures coherence directly. See [inside the loop](architecture.md#inside-the-loop).

## Sample text

The dashboard samples after the first completed update of a session and every 500 updates. Press **E** to edit the prompt, **Enter** to insert a newline, then **Tab** and **Enter** to generate. **Esc** cancels. Press **G** for a fresh continuation. While training, requests wait for a completed update. While idle they read the latest local checkpoint without training or saving.

The editor changes the prompt for this session only. Set `PretrainConfig.sample_prompt` for future launches or `PretrainSettings.sample_temperature` to change the default temperature. Previews use the [release sampler](architecture.md#cached-generation) with a limit of 128 new tokens or the remaining context, whichever is shorter.

Press **D** to add a delay after each update. Enter seconds, for example `0.5`, or `0` to disable. Validation batches wait one third as long. Update delays count toward reported training throughput, validation time does not. This spaces out work without limiting peak power. The initial value comes from `PretrainConfig.step_delay_seconds`.

## Resume or start from weights

| File in the run directory | Use |
| --- | --- |
| `pretrain-latest.pt` | Resume the optimizer, model, random generators, scaler, source cursor and scored-target count. |
| `pretrain-best.pt` | Export or initialize from the weights with the lowest weighted validation loss. |
| `pretrain-metrics.sqlite3` | Reopen the charts. Resume removes points newer than the restored step. |
| `training.log` | Inspect messages and errors. Each new start rotates the previous nonempty log to `.1`, keeping up to 1,000 archives. |

The trainer saves every 200 updates, on validation improvements and at cooperative stop. To **resume**, keep the same run directory, model and context, tokenizer, manifests, source mix, global batch size, seed and learning-rate schedule. You can change the GPU count if it still divides the global batch. A failed restore does not silently start a new model.

To **reuse weights only**, choose a fresh `PretrainConfig.run_dir` and point `PretrainConfig.init_from` to a compatible latest or best checkpoint. The architecture, context and tokenizer must match. The optimizer, data cursor, counters and history start fresh. Set `init_from` back to `None` before resuming the new run. Use this route if the source mix changes.

On a non-finite loss the trainer replays the failed batch to locate the first non-finite operation it can observe, logs the module and loop pass where available, and stops without applying that update.

## Run without the dashboard

Set `PretrainConfig.headless = True` and use the same launch command. This starts immediately. Metrics, previews and errors go to stderr and the log. Press **Ctrl+C** or send `SIGTERM` to the printed training PID. Wait for `Training stopped.` A cooperative stop exits with status 0, a failure with status 1.

The [read-only dashboard](../../../libs/model-training/README.md#monitoring-a-saved-run) can follow the same SQLite and log files without starting another worker. Text previews and log messages stay out of SQLite.

[Waltzer guides](README.md)
