# Train and release Waltzer v1.1 with 8,192 positions

Use an 8,192-token context for new v1.1 runs and the release. This supersedes the 1,024-position choice in the [copy-head decision](2026-12-23-waltzer-v1-1-copy-head.md). Keep the same 53,744,638 parameters, RoPE, tokenizer and [32,768-target storage rows](2026-12-23-waltzer-long-context-packs.md). Each row yields four independent windows. Earlier checkpoints retain their original context and cannot resume or ship as 8K runs.

The aim is to fit longer inputs, not to claim better recall. In the [training benchmarks](../EXPERIMENTS_LOG.md), the standard tiled copy path trained and validated at 8K on both the RTX 4090 and 5090. On the 4090, one 8K window ran at 73,227 tokens/s. A single 16K window ran out of memory during validation without extra work. At 8K the 5090 sustained 110,562 tokens/s with two windows, about 11% below its 1K throughput at the same targets per update.

Default to one window per GPU on rented hosts. Use two per 5090 when the run can keep that global batch. This avoids adding vocabulary chunking or activation recomputation to the trainer. Use a separate, shorter experiment on an 8 GiB 2080.
