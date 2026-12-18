# Waltzer v1.1: cross-loop attention

Keep the [gated core](2026-12-17-waltzer-gated-nano.md) and [32K vocabulary](2026-12-18-waltzer-mixed-vocabulary.md). In blocks 7 and 11, let pass two query pass one's full causal keys and values and its own latest 128 positions. Blend the separately normalized attention outputs with one learned scalar per head, initially 50/50. This gives the second pass a direct route to earlier context without storing a second global cache. It adds a local attention read and a gradient path through pass one. Unlike a single joint softmax, each source has a learned share independent of its length.

Normalize queries and keys per head with RMSNorm before interleaved rotary positions. The aim is to control attention scores and encode relative position consistently across both passes. The learned absolute table goes away. Existing weights are incompatible; the 1,024-target packs are unchanged.

Measure gates, hidden RMS and pass similarity on fixed validation examples. These describe how the loop behaves, not whether it improves coherence. Compare generated continuations separately.
