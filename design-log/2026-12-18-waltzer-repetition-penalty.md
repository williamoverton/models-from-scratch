# Waltzer: discourage repetition in native generation

Revise the [gated nano sampling defaults](2026-12-17-waltzer-gated-nano.md) for PyTorch previews and new standalone exports. Use temperature 0.9, top-k 50 and top-p 0.95 to give alternatives more probability. Before filtering, penalize each distinct token from the previous 128 generated tokens once by a factor of 1.15. Exempt whitespace and control IDs and leave the prompt out of the history.

Repeated phrases in sampled previews motivated this change. A soft penalty still permits necessary repetitions, but may discourage reusing names. Compare checkpoints with matching decoding settings. Training and greedy validation are unchanged.
