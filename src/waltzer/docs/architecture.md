# How Waltzer predicts a token

Waltzer reads a prefix and predicts what comes next. It can produce a token from its vocabulary or point to a place in the prefix where that token already appeared. The two routes contribute to **one probability distribution**.

[Follow the blocks](#follow-the-blocks) · [Inside the loop](#inside-the-loop) · [The copy head](#the-copy-head) · [Cached generation](#cached-generation)

## Follow the blocks

Waltzer v1.1 has 8,192 positions. A 6,000-token prompt leaves room for up to 2,192 new tokens. Training uses four independent windows per [32K storage row](data.md#repack-the-streams). Attention and copying never cross from one window into the next.

The [model settings](../src/shared/config.py) describe 14 distinct blocks. The middle eight run twice with shared weights, for 22 block applications per token. Each token has 512 channels. Attention uses eight 64-channel heads. The SwiGLU feed-forward layer expands to 1,024 channels.

| Stage | Blocks | Token mixers, in order |
| --- | --- | --- |
| Input, once | 1–3 | Global → Conv → Global |
| Shared core, twice | 4–11 | Conv → Local 64 → Conv → Global → Conv → Local 128 → Conv → Global |
| Output, once | 12–14 | Conv → Global → Conv |

A gated depthwise convolution mixes the current token with up to six predecessors. Local attention counts the current token in its window. Global attention can see the entire prefix. None can see a future token. Each attention layer applies RMSNorm to queries and keys before rotating adjacent channel pairs with RoPE (base 10,000). Values aren't rotated. There is no learned position table.

Each [transformer block](../src/shared/model.py) applies its token mixer, then a feed-forward network. Both branches normalize their input and their update with RMSNorm. A learned sigmoid gate scales the update before adding it to the residual stream. The gates can differ between passes even though the large projections are shared.

## Inside the loop

Three mechanisms expose earlier information to the model. They operate on different axes.

- **Depth within a pass.** After each pair of core blocks, a token can reweight the input to this pass and the updates made by each completed pair at that same position. A learned query scores the normalized vectors. Uniform weights preserve the ordinary residual stream. Each pass starts a new history.
- **Re-entry between passes.** For every token, a learned gate blends the original core input with the first pass's output. LayerNorm prepares that blend for the second pass. At initialization the first pass contributes about 12%. Gradients flow through both passes.
- **Attention across passes.** At blocks 7 and 11, the second pass uses one query to read two histories: the first pass's full causal prefix and the second pass's most recent 128 tokens. Each head learns how much to take from each separately normalized result, starting at 50/50.

For an editable walkthrough, open the [two-page architecture and probability example](../../../diagrams/waltzer-read-copy.tldraw) in tldraw Offline.

## The copy head

Suppose a token appears twice in the prompt. It can receive probability from the vocabulary projection **and** from both positions. If the head assigns those positions 0.12 and 0.08, assigns 0.30 to other positions, and the vocabulary gives this token 0.02, its final probability is `0.12 + 0.08 + (1 − 0.50) × 0.02 = 0.21`. Those numbers are illustrative.

The vocabulary projection reuses the 32,768 × 512 input embedding table and adds one learned bias per token. The [copy head](../src/shared/copy_head.py) projects the final normalized state into a 64-channel query and key. It scores every position up to and including the current input, plus a learned *sink* that means “don't copy”. A sigmoid gate controls how much mass can go to the positions. The vocabulary receives everything left over, including the sink's share.

This helps with an unfamiliar name already in the prompt. It cannot tell the model which of two people owns a particular parcel. That requires choosing the right occurrence from context.

During training and validation, `model.loss(inputs, targets)` only needs the probability of the correct token. The [tiled copy calculation](../src/shared/copy_attention.py) scans the prefix in small blocks, keeping a running maximum, total weight and weight on matching IDs. It includes the sink in the total. Backward recomputes these blocks rather than keeping all the scores. Ignored assistant targets contribute no loss, but their input tokens remain visible to later predictions.

For a 32,768-token sequence, a single full FP32 score matrix would take 4 GiB. The tiled calculation saves state proportional to sequence length instead. It still compares every causal pair. Longer contexts also cost more in global attention, hidden states and vocabulary logits. A 32K pack does not mean a 32K training batch fits on every GPU.

For selected predictions, `model.scores(inputs, model.hidden(inputs), selection)` retains the prefix and computes the full vocabulary distribution. Given pairs of row and position indices, it evaluates only those queries and masks keys beyond each position. Tool training also skips the vocabulary projection for ignored targets, without removing those inputs from the copy head. Use the cached decoder for generation.

## Cached generation

The [decoder](../src/shared/decoding.py) processes the prompt once. Each mixer application has its own attention or convolution history, even when two passes share weights. The second pass reuses the first pass's global keys and values. A separate cache keeps one copy key and input ID per position. The head sees the prompt as well as the generated continuation.

The first token streams immediately after prompt processing. The next step warms up CUDA, then a graph replays one token and its sampling operations at a time. The host reads up to eight IDs per transfer and discards anything after the stop token. Reported end-to-end speed includes warmup and graph capture.

Sampling uses temperature 0.9 by default. It penalizes each distinct eligible token from the last 128 generated tokens once by a factor of 1.15. Prompt tokens, control IDs and whitespace-only tokens don't count. It keeps the 50 highest adjusted scores and samples from the shortest prefix covering 95% of their probability mass. This does not change the training objective.

[Assistant chat](assistant-experiments.md#chat-in-the-terminal) uses the same sampler with an extra check for repeated phrases. If the last three tokens match an earlier stretch of assistant text, the token that followed it loses 4 points from its score per occurrence before sampling. The check looks back over 256 positions of assistant text, with separators between replies. It ignores user text, tool calls, results and THINK blocks. The penalty makes copying less likely without banning it.

A control mask allows one optional `<THINK>…<END_THINK>` block at the start of a turn. It can be empty or use as much of the remaining context as the model chooses. Thinking and answering share one generation budget. A tool proposal is legal only when tools were offered. Once the model begins its answer, only text and its stop token are legal. Chat shows the whole completed turn but carries only the answer text into later turns. Research scoring still uses unconstrained greedy choices apart from runtime-owned tokens.

[Waltzer guides](README.md)
