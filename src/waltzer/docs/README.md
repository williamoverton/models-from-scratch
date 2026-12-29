# Waltzer guides

Waltzer v1.1 is a small English language model trained from scratch. Start with the [model card](../README.md) for its intended use, results and limitations.

[Try the model](#try-the-model) · [Train it](#train-it) · [Evaluate and export](#evaluate-and-export)

## Try the model

- [Getting started](getting-started.md) covers the CUDA environment, a first continuation and the local training dashboard.
- [Architecture](architecture.md) follows a token through the two passes and shows how the model combines a vocabulary prediction with text it can copy.

## Train it

- [Training data](data.md) lists the sources and their shares, then shows how to fit the tokenizer and pack the corpus.
- [Local pretraining](pretraining.md) covers the dashboard, headless runs, previews, charts, checkpoints and recovery.
- [Remote training](remote-training.md) covers Vast.ai and R2, from checking prices to recovering an interrupted single-host or fleet run. Renting costs money.
- [Tool calling](tool-calling.md) explains how to prepare simulated conversations, fine-tune a copy of the base model and interpret held-out results.
- [Assistant recipe](assistant-recipe.md) replays the conversation, reasoning and tool-use curriculum on a new base, with checkpoints for comparing alternative lessons.
- [Assistant distillation](assistant-distillation.md) uses plain user prompts to teach Waltzer from LFM3's next-token predictions, then checks the student against its saved parent.
- [Tool reasoning and RL](tool-rl.md) combines LFM3 reasoning lessons with practice completing recorded workflows, without running proposed calls.

## Evaluate and export

- [Base evaluation](evaluation.md) measures recall, pattern completion, passage use, grammar and the cost of compressing weights.
- [Assistant experiments](assistant-experiments.md) tests what a short round of fine-tuning teaches about following instructions, tracking details and answering questions.
- [Release and export](release.md) turns a checkpoint into a standalone PyTorch bundle, a cached ONNX graph or native WebGPU weights.

The [v1.1 closeout](../../../EXPERIMENTS_LOG.md#29-december--waltzer-v11-closeout) identifies the retained weights and results. The [v1.2 experiment plan](v1.2-plan.md) lists proposals. Agreed decisions belong in the [design log](../../../design-log/).
