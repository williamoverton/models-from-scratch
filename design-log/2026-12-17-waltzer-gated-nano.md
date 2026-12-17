# Waltzer: gated two-pass nano model

Keep the 512-wide, 800-token model's eight-block core and add a block to each outer stack rather than shrinking the core to stay at 40M. Three blocks on each side and two passes give 14 distinct blocks and 22 applications. The gated model has about 46M parameters. A coherence comparison with the 40M model cannot isolate the effects of depth and gating.

Revise [loop re-entry](2026-11-20-tool-calling-looped-core.md) to learn a per-token blend of original input and first-pass output before LayerNorm. Start with about 12% first-pass output. Keep [sandwich RMSNorm and full backpropagation](2026-11-21-tool-calling-sandwich-rmsnorm.md), but gate each normalized residual update separately per token, branch and pass. This lets a pass make a small correction without duplicating the main projections. Gates are part of the architecture, not a setting.

Start fresh with the existing packed data. Use three sequences per update to fit the RTX 2080 and 20 validation batches to retain 60 windows per source. Keep the ungated release separate. Previews and standalone generation use temperature 0.8, top-k 50, then top-p 0.92 to limit unlikely continuations. Compare models under matched sampling before attributing better text to the architecture.
