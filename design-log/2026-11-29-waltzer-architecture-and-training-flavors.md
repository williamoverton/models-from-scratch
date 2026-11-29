# Waltzer: separate architecture from training flavors

Put the architecture and shared runtime primitives in `src/waltzer/src/shared/`, and keep the pretraining and tool fine-tuning settings in their own packages. Tool fine-tuning reads the architecture and tokenizer from the base release, not the current pretraining defaults. Keep the pretraining recipe and v1 checkpoint layout unchanged.

For tool fine-tuning, build on the [base initialization decision](2026-11-29-waltzer-current-checkpoints-and-base-finetuning.md) with fresh fused AdamW, batch size six, and FP16 autocast with gradient scaling. Warm up to `3e-5` across 200 successful updates, then hold until stopped. The late `6e-5` pretraining branch had worse validation loss than the `3e-5` run at all 13 matched evaluations; this supports a conservative starting rate, not a tuned optimum for tools. Report held-out validation before the first update. Tool checkpoints bind the new recipe and do not resume old Adam runs.
