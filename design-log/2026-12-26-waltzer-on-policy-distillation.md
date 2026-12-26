# Test LFM3 feedback on Waltzer's own conversations

Keep the [reference-scoring experiment](2026-12-26-waltzer-assistant-distillation.md) as a comparison. Neither of its longer children earned promotion: both improved at arithmetic, repeated recent answers more often and asked for clarification on complete tool requests. The next comparison starts from the same unmodified assistant, not either regression.

Use [on-policy distillation](https://arxiv.org/abs/2306.13649): let Waltzer produce the history and its current answer. Run a frozen LFM3 prefill on those public bytes. Keep the existing common-support loss and private operation boundary. The teacher never writes Waltzer's earlier turns. For questions about a previous reply, grade what the assistant actually said. For questions about the user's facts, keep the facts fixed.

Give every update three fresh conversations and three rehearsals, including a pair that changes whether to call a tool. Preserve hard labels even if the teacher disagrees. Compare against a child that samples its own conversations but gets only hard labels, and against the untouched parent. The two children can develop different histories. This is a comparison of learning procedures, not identical training tokens.

Keeping both models resident saves a reload between scoring and training but leaves less memory for the student. Accumulate one reply's gradients at a time and measure memory and end-to-end speed before extending the first short run. Save the next lesson and sampling RNG with the optimizer. This decision covers the experiment only, not the assistant recipe or chat default.
