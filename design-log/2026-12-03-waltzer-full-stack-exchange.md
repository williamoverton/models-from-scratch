# Use the full Stack Exchange corpus in post-training

Remove the starter row caps and keep every complete pair that fits Waltzer's context. Preserve repeated questions in the same split rather than discarding alternate answers or duplicate rows. If the pair cannot fit even without offered tools, count it and skip it instead of truncating.

Keep the [5% sampling rate and prompt framing](2026-12-03-waltzer-stack-exchange-direct-answers.md). Store the full holdout on disk and use a fixed sample of up to 128 rows for routine diagnostics so validation cost does not grow with the corpus.
