# Use recorded tool outcomes for reinforcement and LFM3 for demonstrations

Continue the [planning assistant](2026-12-25-waltzer-assistant-thinking.md) on a separate research branch. Keep tool use inert. A correct call unlocks its recorded result, not a live service. Train on whole attempts and on later decisions so a model that misses the first call can still practise interpreting results. Evaluate whole tasks from the original question.

Unlike [on-policy conversation distillation](2026-12-26-waltzer-on-policy-distillation.md), the teacher here sees the recorded next decision as guidance. Transfer LFM3's reasoning probabilities across shared byte paths, then teach the action using Waltzer's protocol. This avoids treating Liquid's tool syntax as a target. It can also teach a rationalization of a supplied decision, so evaluating independent attempts matters.

Waltzer chooses whether to think. Compare its sampled attempts against each other on outcomes, not reasoning length or a teacher's approval. Earlier progress can't reward a later mistake. Recorded traces can reject equivalent answers or alternative call orders, so report partial progress, missing-operation attempts and completed workflows separately. Compare against identical supervised practice without the policy gradient before attributing a gain to RL.
