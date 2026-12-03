# Runtime-owned assistant turn boundary

Tool fine-tuning and inference insert `<ASSISTANT>` immediately before an assistant message, including a tool call. It tells Waltzer that the preceding user message or tool result is complete without choosing whether to call a tool or reply. The marker is visible as input but masked from loss and excluded from tool generation. The call, reply, and their existing terminators remain supervised.

This revises the [original framing decision](2026-11-19-tool-calling-data-and-previews.md). Reusing the existing marker preserves the Base vocabulary and weights; adding a token would change that contract. Forcing `<TOOL_CALL>` would remove the model’s choice to respond in text. The new framing requires a v3 prepared tool bundle and a fresh fine-tune; old tool checkpoints remain bound to their previous manifest. Pretraining is unchanged.
