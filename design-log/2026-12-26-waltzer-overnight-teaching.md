# Spend the overnight window on varied conversations, not repeated passes

The [first live plan](2026-12-26-waltzer-on-policy-distillation.md) allowed 1,200 updates. Keep the intact assistant as parent, but prepare enough distinct requests that we can measure the time per update before choosing how far to go. Don't loop over a small set or train to a count just because it fits.

Use four student conversations and two rehearsal examples per update. Include revisions, changes of subject, everyday decisions and follow-up questions about real passages alongside the shorter exercises. Alternate matched service decisions with old routing and tool lessons. This gives LFM3 more work per update but reduces rehearsal. Check whether tool use survives rather than assuming it will.

For literal answers, stop distribution matching at the first incorrect shared span. The next correct decision is defined there, but not after the student has gone off course. For prose or a passage with several valid answers, different wording isn't evidence of an error. When a reply cannot be scored safely, let LFM3 score a demonstration at the same request instead. Count these separately. Never replace earlier student replies.

Keep the hard-label comparison short and matched. Spend the rest of the available time on promising continuations and development evaluations. Don't promote a child from training loss alone.
