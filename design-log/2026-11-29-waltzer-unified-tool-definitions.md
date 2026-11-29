# Waltzer: unified schema tool definitions

Put every tool in `Schema.tools` using the same `Tool` type. `Task.tool_id` identifies the reference tool independently of its display aliases and array position. This replaces the split between reference and distractor definitions in [the tool-choice design](2026-11-29-waltzer-tool-choice-distractors.md).

Keep the same single-call interactions and seeded sampling: include the referenced tool, draw the remaining tools without replacement, and shuffle the prompt catalog. A tool is an alternative relative to a task, not a separate type. Future multi-call tasks can reference multiple definitions without redesigning the catalog; execution and simulation remain single-call for now.
