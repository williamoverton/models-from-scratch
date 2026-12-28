# Teach Waltzer with complete public reasoning demonstrations

Continue the existing Waltzer v1.1 assistant in a separate run. Use supervised next-token learning on already-written Nemotron v4 and SmolTalk2 demonstrations. This tests whether many more examples of complete transitions help more than repeated exposure to the small LFM3 tool course. It does not replace the chat checkpoint.

Keep the [complete-turn convention](2026-12-27-waltzer-full-turn-distillation.md) and [native action boundaries](2026-12-27-waltzer-tool-think-boundaries.md). The loss covers the current thought, its two markers, then one action and its stop. Earlier messages and tool results are context. Do not truncate an ending, execute a proposal, or use reference arguments to choose a tool schema. Skip turns that cannot be represented faithfully in the 8,192-token model. This biases the tool sample towards simple signatures.

Begin with shorter intact demonstrations, then widen the length mix. Reserve one in ten updates for earlier assistant skills. Keep held-out opening requests separate from training and report natural sampled completions and task outcomes separately from likelihood on supplied text. A better probability for the closing marker is not evidence that the assistant solves more tasks.
