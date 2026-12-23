# Waltzer finalists and interruptible training

Keep two generalist base candidates: `read-base` and `read-copy`. Both run
the same eight-block core twice and read completed pairs of residual updates
at each token. The second adds a causal copy head. Its advantage on recall
is worth testing against the simpler model, not evidence of better reasoning.
Both fit below 60M parameters. Retire the other experimental implementations,
not the [measurements](../EXPERIMENTS_LOG.md), saved weights or frozen release.

This extends [cross-loop attention](2026-12-18-waltzer-cross-loop-attention.md)
and the [32K tokenizer](2026-12-18-waltzer-mixed-vocabulary.md). Use the full
1,024 positions per packed row. Keep the Turing FP16 protections from
[the mixer decision](2026-11-20-tool-calling-fp32-mixer-outputs.md). On
newer GPUs use native windowed attention, BF16 and FP32 residuals. Use four
rows and warm up to 6e-4 then hold on rented GPUs: the early comparisons
favoured frequent updates over maximum throughput. Reassess at longer horizons.
Count only scored targets for throughput and progress, but schedule by window
positions so citation filtering cannot shift an update's learning rate.

The workstation owns the bid, lease, signed object transfers and training
history. A single disposable GPU runs the same trainer as the local dashboard.
The [progress contract](2026-11-10-training-progress-and-ui.md) also supports
a read-only observer. Detaching must not end a lease or start a new one.

Only complete, conditionally published R2 generations are resumable. This
supersedes accepting shape-compatible schedule changes for pretraining in
[the checkpoint decision](2026-11-29-waltzer-current-checkpoints-and-base-finetuning.md).
Bind the recipe, source order, corpus and optimizer state to the recovered
step. A lost host costs the work after that step and another pack download.
A replacement requires explicit permission, money and time remaining, and
confirmed release of the old contract. The workstation must remain online.
