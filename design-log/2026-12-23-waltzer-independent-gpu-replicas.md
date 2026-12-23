# Independent Waltzer replicas on rented GPUs

Extend [the remote trainer](2026-12-22-waltzer-finalists-and-interruptible-training.md) with a separate fleet mode. Each rented GPU trains a complete copy of the same model with its own AdamW state. The processes share [one verified pack download](2026-12-23-waltzer-progressive-shards.md) per machine, not row choices or gradients. Keep CUDA 13.2 as a hard minimum. Rank offers by total quoted TFLOPS per dollar to find candidates, then judge them by elapsed time and cost to learn, including transfers and interruptions.

Use [DiLoCo](https://arxiv.org/html/2311.08105) instead of per-update synchronization. Start with 500 local updates per round. Each machine averages FP16 changes in FP32, in rank order. Check that all machines obtained the same result before applying the shared Nesterov step. The slowest host still limits each round. The paper's settings are a starting point, not a measured optimum for Waltzer.

Keep SSH for coordination. Relaying the averages over the workstation uplink timed out during the first three-GPU trial. Use shared disk within a machine and short-lived, checksum-bound R2 transfers between machines instead. Each GPU uploads once, each other machine downloads once. This avoids a separate server, but transfer costs grow with the number of hosts.

Publish all replicas' latest checkpoints plus one history together. Keep individual optimizer states, the shared outer momentum and the replica count on resume. Replace an interrupted machine only within the approved market, limits and lease. Healthy hosts keep their data but roll back to that same round. Accept this loss of provisional work rather than combine contributions from different model versions.
