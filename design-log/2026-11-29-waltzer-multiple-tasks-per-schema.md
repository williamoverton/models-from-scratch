# Waltzer: multiple independent tasks per schema

Grow the tool fine-tuning corpus by giving existing catalogs multiple callable tools and distinct tasks. This builds on the [unified tool definitions](2026-11-29-waltzer-unified-tool-definitions.md): `Task.tool_id` selects both the reference definition and its offline preparation/resolution functions. A catalog can contain prompt-only tools too. Keep each example single-call and preserve the held-out schema split.

Budget cases per task, not per schema. Use the existing independent 1–5-tool draw and shuffle, with the same alias and parameter-order policy for the reference tool and alternatives. Do not add matched examples, pair-specific metrics, or a tools execution runtime. Different requests in one setting should exercise different tools; adding independent tasks increases the number of cases without depending on repeated presentations of the same scenario.
