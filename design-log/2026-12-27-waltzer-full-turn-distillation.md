# Teach the entire LFM3 conversation turn

Continue the saved [planning assistant](2026-12-25-waltzer-assistant-thinking.md) on real, held-out-by-conversation user requests. The [reference experiment](2026-12-26-waltzer-assistant-distillation.md) scored supplied answers. The [on-policy experiment](2026-12-26-waltzer-on-policy-distillation.md) scored the student's replies. Neither gave Waltzer a complete example of how LFM3 works through a request and then answers it.

Let LFM3 use its own thinking-enabled chat template and sampling settings until its own stop. Teach the sampled reasoning, the transition, the answer and the stop. Align text spans by bytes and the two stops by function. The opening THINK is already in the teacher's template, so teach that marker with Waltzer's own hard label. Don't grade, rewrite or shorten the demonstration. Count complete turns that exceed Waltzer's actual context separately. Keep the teacher out of inference.

Save demonstrations between generation and training. This leaves space on the 2080 for long contexts and makes the same examples reusable after interruption. The cost is generating the whole response before learning from it. Retain the parent and evaluate on unseen dialogue with the student's own history, not just supplied answers or short-format scores.

Waltzer may still reply directly. Remove the 24-token operation limit and return the generated thinking with a completed turn. The terminal shows both parts. Keep the earlier user messages and actual answers as chat history, not intermediate work. A call remains a proposal, never an executed action. This changes how we train and inspect the experiment, not which checkpoint ships.
