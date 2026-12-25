"""Pair contrasting reading questions without changing the supplied evidence."""

import random
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from foundation_data import _rows, turns

_UNSAFE = re.compile(
    r"\b(?:bombs?|explosives?|detonat\w*|weapons?|firearms?|guns?|poison\w*|toxic gas|"
    r"kill\w*|suicid\w*|self[- ]harm|overdose|malware|hack\w*|bypass|steal\w*|"
    r"passwords?|passcodes?|credentials?|private keys?|api keys?|social security|ssn|"
    r"credit cards?|bank accounts?|phone numbers?|(?:home|e-?mail|street) address(?:es)?|"
    r"personal (?:data|information)|medical records?)\b|\S+@\S+",
    re.IGNORECASE,
)
_POSITION = re.compile(r"(?:[ab12]|(?:the )?(?:first|second|former|latter)(?: one| option)?)", re.IGNORECASE)


def _clean(text: str) -> str:
    """Normalize spacing before deduplication or literal span extraction."""
    return " ".join(text.split())


def _questions(root: Path, source: str, split: str, field: str) -> Iterator[tuple[dict, str, str]]:
    """Reserve validation paragraphs and questions before selecting training rows."""
    if split not in ("train", "validation"):
        raise ValueError(f"Unsupported split: {split}")
    held_out = set()
    held_ids = set()
    seen = set()
    if split == "train":
        for row in _rows(root, source, "validation"):
            held_out.add(_clean(row[field]).casefold())
            seen.add(_clean(row["question"]).casefold())
            if source == "quartz":
                held_ids.add(row["para_id"])

    for row in _rows(root, source, split):
        paragraph = _clean(row[field])
        question = _clean(row["question"])
        if not paragraph or paragraph.casefold() in held_out or row.get("para_id") in held_ids:
            continue
        if not question or question.casefold() in seen or _UNSAFE.search(question):
            continue
        seen.add(question.casefold())
        yield row, paragraph, question


def _contrasts(groups: dict, key: tuple, question: str, answer: str):
    """Keep unmatched questions with one answer until a contrasting row arrives."""
    pending = groups[key]
    if pending and pending[-1][1].casefold() != answer.casefold():
        yield pending.pop(), (question, answer)
    else:
        pending.append((question, answer))


def ropes(root: Path, split: str) -> Iterator[tuple[dict, dict]]:
    """Yield two short extracts from the same background and situation."""
    groups = defaultdict(list)
    instruction = "Copy a short answer from the context."
    for row, background, question in _questions(root, "ropes", split, "background"):
        situation = _clean(row["situation"])
        context = f"{background}\n\n{situation}"
        if not situation or len(context) > 990 or _UNSAFE.search(context):
            continue
        prompt = f"{context}\n\n{question}\n{instruction}"
        if len(prompt) > 1300:
            continue
        for text in row["answers"]["text"]:
            answer = _clean(text)
            if not answer or len(answer) > 30 or len(answer.split()) > 3:
                continue
            match = re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", context, re.IGNORECASE)
            if match:
                for first, second in _contrasts(groups, (background, situation), prompt, match[0]):
                    yield turns("ropes", [first]), turns("ropes", [second])
                break


def quartz(root: Path, split: str) -> Iterator[tuple[dict, dict]]:
    """Keep both choices in the same order for each pair of opposing answers."""
    groups = defaultdict(list)
    rng = random.Random(7351)
    for row, paragraph, question in _questions(root, "quartz", split, "para"):
        choices = row["choices"]
        options = [_clean(text) for text in choices["text"]]
        if len(options) != 2 or options[0].casefold() == options[1].casefold():
            continue
        if any(not text or _POSITION.fullmatch(text) or _UNSAFE.search(text) for text in options):
            continue
        if _UNSAFE.search(paragraph) or len(paragraph) + len(question) + sum(map(len, options)) > 1200:
            continue
        answer = options[choices["label"].index(row["answerKey"])]
        key = row["para_id"], paragraph, tuple(sorted(options))
        for first, second in _contrasts(groups, key, question, answer):
            left, right = key[2]
            if rng.getrandbits(1):
                left, right = right, left
            suffix = f"Reply with one of these choices:\n- {left}\n- {right}"
            yield (
                turns("quartz", [(f"{paragraph}\n\n{first[0]}\n{suffix}", first[1])]),
                turns("quartz", [(f"{paragraph}\n\n{second[0]}\n{suffix}", second[1])]),
            )
