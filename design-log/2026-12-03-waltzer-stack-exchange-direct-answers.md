# Stack Exchange direct answers in Waltzer post-training

Reuse raw Stack Exchange question/answer pairs instead of generating new pairs. Use the existing [assistant turn framing](2026-12-03-waltzer-assistant-turn-boundary.md) and treat the source pairs as self-contained. Offer unrelated tools on roughly half of these prompts so tool availability does not imply a tool call. Use the same question holdout as pretraining.

Sample the supplement for 5% of post-training rows to start. Appending it to the much larger tool corpus would make its share depend on corpus size. Keep it separate on disk, bind both manifests and the sampling rate to mixed checkpoints, and report held-out first-token tool-call rates with and without offered tools. Leave the tool-only run and its metrics unchanged.
