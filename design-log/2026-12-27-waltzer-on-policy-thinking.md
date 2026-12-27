# Let LFM3 score Waltzer's own thinking and answers

Continue a [complete-demonstration child](2026-12-27-waltzer-full-turn-distillation.md) on new conversations. Unlike the [answer-only trial](2026-12-26-waltzer-on-policy-distillation.md), this experiment covers the reasoning that precedes the answer. Waltzer chooses whether to think and when to stop. Use the same sampler as chat and keep each sampled reply as history for the next user message. LFM3 scores the actual continuation, not a rewritten answer.

Match aligned byte paths and the two native stop actions with teacher-to-student KL. The sampled ID identifies an event, never a hard target. The template supplies THINK for LFM3, so we cannot compare the decision to start thinking directly. An unfinished path still teaches every reached state but has no invented closing action. Keep the whole loss and give extra weight to the beginnings of the spans: a long repetitive tail can otherwise outweigh the mistake that led to it.

[On-policy distillation](https://arxiv.org/abs/2306.13649) addresses the gap between a demonstration and the states the student visits. It can also reward a repetitive continuation once the history is repetitive. Measure agreement inside loops alongside natural thought closure, useful answers and retained tool calls. Keep the starting checkpoint and chat default unchanged.
