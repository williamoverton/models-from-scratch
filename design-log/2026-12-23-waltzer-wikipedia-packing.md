# Remove numeric references before packing Wikipedia

Move the [training-window cleanup](2026-11-21-tool-calling-runtime-citation-cleanup.md) to document preparation for new Wikipedia packs. Apply the same rule in raw preparation and when converting the frozen streams: after splitting by document, remove complete bracketed groups of one to four ASCII digits from training text, then tokenize. Keep Q&A and held-out documents unchanged.

This catches references split across old rows, lets later words fill the window and avoids scanning every sampled row. Plain text does not distinguish references from literal bracketed numbers, so that ambiguity remains.

Record the transform in the Wikipedia source manifest. Unmarked packs still require the window filter and ignored padding. Reject unknown transforms and never process an already-clean document twice. The manifest digest and row cursor change, so a clean pack needs a new run. Existing checkpoints keep their original packs.
