# Sample chat without changing the research protocol

Use the [native sampler](2026-12-18-waltzer-repetition-penalty.md) for interactive replies. Keep greedy scoring separate so earlier results remain comparable. Callers supply the complete history. The loaded assistant shares weights and fixed masks, not conversation state or a random stream.

A single-token penalty within one answer cannot discourage repeating the previous answer. Apply a soft cost to repeated four-token phrases in recent assistant text as well. Exclude user input, tool fields and [private operations](2026-12-25-waltzer-assistant-thinking.md) so the model can still copy a supplied value. The cost can also discourage legitimate repetition, so it is adjustable rather than a ban.

Restrict control tokens to legal positions before drawing. The shared turn parser still checks the result, including the operation limit and the proposed tool's name and argument count. No generated call runs automatically. Changing the decoder does not establish that the model understands a follow-up.
