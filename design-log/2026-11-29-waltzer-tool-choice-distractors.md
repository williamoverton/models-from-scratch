# Waltzer: schema-local distractors for tool choice

Train on prompts with 1–5 offered tools instead of always offering only the reference tool. Each schema authors four plausible near-misses of its own, rather than borrowing definitions across schemas or splits. These definitions are inert and cannot satisfy the task. Only the reference tool is resolved or supervised.

Use a separate seeded stream to draw the rounded, bounded tool count around three, sample without replacement, and shuffle the tool order. This preserves the original cases and prevents tool position from identifying the answer. Report greedy tool-name accuracy for held-out multi-tool prompts separately so singleton prompts cannot inflate that score.

The schema-local approach gives authors control over ambiguous near-misses, but a distractor is never a positive example within its schema. A multi-tool score measures choice in this corpus, not generalization to arbitrary tool catalogs.
