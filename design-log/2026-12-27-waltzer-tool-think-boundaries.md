# Teach when to end a tool reasoning block

In the [tool reasoning experiment](2026-12-27-waltzer-tool-reasoning.md), keep the recorded action and the full LFM3 reasoning distribution. Split the demonstration's boundary weight equally between opening THINK and deciding when to close it. The closing decision combines the observed end marker with the teacher's stop and continue probabilities where both tokenizers see the same prefix.

Averaging the only end marker into a long explanation made opening much easier to learn than closing. Rewarding only the end could encourage stopping too early. Sum the aligned stop decisions per demonstration instead: closing must matter even on a long trace, and the model must also learn when to continue.

The chat sampler remains unchanged. Evaluate actual generated answers and calls, not just correct endings on teacher text. Use a fresh child for comparisons so the earlier checkpoints and cached demonstrations stay intact.
