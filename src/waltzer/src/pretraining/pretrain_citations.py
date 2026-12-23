"""Remove numeric references from Wikipedia training documents before tokenization."""

import re

WIKIPEDIA_CLEANUP = "numeric-brackets-v1"
_DOCUMENT_CITATION = re.compile(r"(?:\[[0-9]{1,4}\])+")


def strip_citations(text: str) -> str:
    """Remove complete groups of one to four bracketed ASCII digits before tokenization."""
    return _DOCUMENT_CITATION.sub("", text)


def cleaned_wikipedia(source: dict) -> bool:
    """Distinguish unprocessed repacker inputs from documents already cleaned once."""
    if "train_cleanup" not in source:
        return False
    if source["train_cleanup"] != WIKIPEDIA_CLEANUP:
        raise ValueError(f"Unrecognized Wikipedia training cleanup: {source['train_cleanup']!r}")
    return True
