# Waltzer v1.1 uses the copy head

Promote `read-copy` to **`waltzer-v1.1-54M-base`**. This replaces the two selectable architectures in the [finalist decision](2026-12-22-waltzer-finalists-and-interruptible-training.md). Here `base` means next-token pretraining, not the experiment without a pointer. Keep the 32K vocabulary, tied embeddings, 1,024 positions, two shared passes, attention residuals and cross-loop attention.

The copy head costs 66,113 parameters, bringing the total to 53,744,638. At the [last matched validation](../EXPERIMENTS_LOG.md#23-december--base-and-copy-at-one-billion-positions), Copy scored 2.93185 against 2.97984 without the head. It won on all eight sources. Earlier trials also showed better recall but worse handling of competing evidence. This is a decision about the base model, not evidence that chat or tool use is solved.

Training, evaluation, cached generation and exports must use the same mixture of vocabulary and causal copy probabilities. Keep the trained tensor layout and the stored identity of `copy-01`. Reject incompatible settings instead of supplying random pointer weights. Archived alternatives and the published v1 bundle keep their own artifacts and code.
