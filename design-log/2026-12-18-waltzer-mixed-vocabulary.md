# Waltzer v1.1: mixed vocabulary and shared token weights

Keep the [gated two-pass core](2026-12-17-waltzer-gated-nano.md) and 800-token context. Replace the unpublished 46M run with `waltzer-v1.1-54M-base` (54,085,165 parameters). Start from scratch in a separate directory. Old token IDs, prediction weights and optimizer state are incompatible.

Instead of the [8K Wikipedia vocabulary](2026-11-20-tool-calling-pretraining.md), learn 32,768 IDs including 12 controls from 8,000 stratified excerpts across all eight training splits, weighted by update frequency. Keep the [shared byte BPE](2026-11-13-shared-byte-bpe-tokenizer.md) but allow one leading space to merge with a word. Keep digits separate. Repack the full frozen streams, retaining the document split and 1,024-target rows. Skipping 224 targets per row at context 800 lets future runs expand to 1,024 without repacking.

The aim is to fit more complete words into the context. Sharing the input table with the output projection saves 16,777,216 parameters versus two 32K matrices. The logits still cost more memory, so use three sequences per update and 20 validation batches per source. Compare models on identical text using bits per byte and generation quality, not per-token loss. Better compression alone does not establish less repetition.
