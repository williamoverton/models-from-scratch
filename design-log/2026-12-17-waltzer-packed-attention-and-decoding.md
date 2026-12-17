# Pack attention weights and reuse per-sequence history

Keep the [gated nano model](2026-12-17-waltzer-gated-nano.md) and its optimizer layout. Concatenate the per-head Q/K/V weights for one projection instead of retaining a cast of the full activation for each projection. Sharing FP16 inputs also reduces saved activations in SwiGLU. Preserve the [FP32 output projections](2026-11-20-tool-calling-fp32-mixer-outputs.md): trading away their range risks overflow. The new operation order can change rounding.

Use one incremental CUDA decoder for previews and local releases. Keep packed projections for a single sequence, but give each loop pass separate attention and convolution history. A new preview after a training update must see the new weights. Capture adds startup cost but avoids recomputing the full prefix at every token.
