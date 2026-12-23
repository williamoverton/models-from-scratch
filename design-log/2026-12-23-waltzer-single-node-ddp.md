# One synchronized Waltzer update per host

Use [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) with NCCL for multiple native BF16 GPUs on one machine. Keep [independent replicas](2026-12-23-waltzer-independent-gpu-replicas.md) as a separate fleet experiment. This lets us measure how much time the extra GPUs save without also changing the optimizer or merge interval.

Split one global batch evenly. DDP averages gradients, so each rank multiplies its summed loss by the number of ranks divided by the number of scored targets **in the whole batch**. An average of rank means would give extra weight to rows with fewer targets. Capture only the local model computation in CUDA Graphs so PyTorch still runs its normal reduction hooks and detects communication failures.

Rank zero owns the [shard stream](2026-12-23-waltzer-progressive-shards.md), schedule, validation, previews, metrics and checkpoint. The other ranks restore the same AdamW moments and receive the live weights from rank zero. A replacement can use a different GPU count if the global batch still divides evenly. A different global batch changes the update and row cursor, so it needs a new run.

Every GPU needs the full model and optimizer. Synchronizing gradients every step makes the host interconnect a potential bottleneck. Compare wall time and rental cost to the same validation quality before scaling up.
