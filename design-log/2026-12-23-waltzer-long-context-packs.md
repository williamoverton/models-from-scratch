# Separate Waltzer's storage width from its training context

Repack the [frozen 32K vocabulary streams](2026-12-18-waltzer-mixed-vocabulary.md) into rows of 32,768 targets. The default model still sees 1,024. Both splits use every complete model window in a row. At 16K the two windows share one boundary ID, but never a target. Only an incomplete tail is discarded. A longer row can span multiple documents and does not itself teach long-distance recall.

Require [document-level Wikipedia cleanup](2026-12-23-waltzer-wikipedia-packing.md) rather than maintaining a second, window-level filter. Every pretraining position now has a target, so averaging equal-sized [DDP](2026-12-23-waltzer-single-node-ddp.md) rank means gives the global mean. Assistant supervision still masks prompts. Changing pack or model context needs a new run.

Keep [progressive downloads](2026-12-23-waltzer-progressive-shards.md) independent of context and host topology. Cap shards near 16 MiB rather than keeping a fixed row count. This trades more R2 requests for a smaller initial download on every replacement. Share verified files per host and bound the number of open mappings per trainer.

Keep the [copy head](2026-12-23-waltzer-v1-1-copy-head.md) exact. Training only needs the correct token's copy probability and the sink probability. Accumulate them over causal tiles, then recompute those tiles for gradients. This removes quadratic saved copy state without restricting how far back Waltzer can copy. The work still grows quadratically. Bound routine validation by target count so long contexts leave held-out text for passage probes.
