# Distil LFM3 distributions into a copy of the current assistant

Continue the [planning assistant](2026-12-25-waltzer-assistant-thinking.md), including optimizer and loss-scaling state. Leave the base, earlier post-training and chat default alone. Compare a new child with the unchanged parent and a second child trained on the same examples without teacher probabilities. Rehearse prior tool and reasoning lessons in both. This decides how to run the experiment, not which checkpoint to deploy.

Score supplied answers offline with [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B). Batched causal scoring avoids generating each answer in sequence, and the teacher and student don't have to fit in memory together. The tradeoff is that the teacher sees reference histories, not mistakes Waltzer makes while chatting. Evaluate with the student's own earlier replies.

Use [common-support distillation](https://arxiv.org/abs/2610.28895) on public answer bytes and the stop action. Unlike matching token IDs or comparing only the observed path, this preserves compatible alternatives without assuming a shared tokenizer. Keep unmatched probability in one other event. Each model retains its own template. Supervise Waltzer's optional short calculation directly, not the teacher's control tokens or free-form thoughts. Keep the hard target when LFM3 disagrees with a checked answer.
