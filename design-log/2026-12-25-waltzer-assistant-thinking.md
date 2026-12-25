# Add planning controls to a separate Waltzer assistant

Keep the 10B Waltzer v1.1 base and its [32K vocabulary](2026-12-18-waltzer-mixed-vocabulary.md) unchanged. Expand a copy of the selected assistant by 64 IDs. Use 32768 for `<THINK>`, 32769 for `<END_THINK>` and reserve 32770–32831 for future controls. Preserve every existing ID, including EOD. The tied 512-wide embedding and output bias gain 32,832 parameters. Start a new optimizer rather than loading moments with incompatible shapes.

The runtime still opens [each assistant turn](2026-12-03-waltzer-assistant-turn-boundary.md). The research assistant can generate one short operation before its answer or call, or reply directly. The caller receives the final answer or proposal, never the operation. An incomplete operation or malformed call is not an answer. Calls remain inert.

This lets us compare direct and planning supervision without repeating pretraining or tokenizing the corpus again. It does not assume that planning works, and it does not make the expanded weights compatible with a 32K runtime.
