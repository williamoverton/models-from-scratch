# Use prompt datasets and trust LFM3 during live teaching

This replaces the live supervision rules in [on-policy distillation](2026-12-26-waltzer-on-policy-distillation.md) and [the overnight plan](2026-12-26-waltzer-overnight-teaching.md). The offline comparison with supplied answers remains a separate experiment.

Use ordinary training prompts. A conversation is a sequence of user messages, not a script containing the answers. People and agents can edit examples as JSONL without changing Python. Neither model is needed to prepare the plan.

Waltzer supplies its own history. Trust LFM3's next-token probabilities along the last reached public reply. Don't ask another model to grade them, look up an answer key, suppress disagreements or train Waltzer to imitate its own samples. Keep two previously supervised examples alongside four live conversations to rehearse skills such as the tool protocol.

This removes a source of awkward wording and conflicting labels. It also means the student can learn the teacher's mistakes. Compare the child to its frozen parent on separate development tasks, not by whether it agrees with LFM3. That comparison measures the combined effect of teaching and rehearsal, not the teacher alone.
