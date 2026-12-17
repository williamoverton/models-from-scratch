# Waltzer 46M: four sequences per update on the RTX 2080

After [packing attention projections](2026-12-17-waltzer-packed-attention-and-decoding.md), use four sequences rather than [three](2026-12-17-waltzer-gated-nano.md). Start in a separate directory because the sampler derives its cursor from the batch size. Keep expandable CUDA segments on unless the environment specifies an allocator.

At 800 tokens per sequence, four reached about 20,500 training tokens/s with about 1.6 GiB free through validation and generation. Five left less than 1 GiB for little extra throughput, and six failed in validation. Other GPU workloads can change that margin.

Validate every 500 updates rather than 100. Keep 60 windows per source, report every 100 updates and checkpoint every 200. This spends less time on validation at the cost of fewer chances to select best weights.
