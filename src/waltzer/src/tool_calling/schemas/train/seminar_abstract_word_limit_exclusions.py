"""Evaluate abstract word limits using a particular submission's counting policy."""

import re
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


PATTERNS = {
    "joined": re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*"),
    "split": re.compile(r"[A-Za-z]+"),
}


def _words(text, convention):
    return len(PATTERNS[convention].findall(text))


def _entries():
    rng = Random(9135)
    topics = (
        "river reeds",
        "clay tiles",
        "woven sails",
        "night gardens",
        "harbor stones",
        "loam beds",
    )
    for number in rng.sample(range(10000, 99999), 320):
        topic = rng.choice(topics)
        body = rng.choice(
            (
                "We compare hand-cut samples under soft light",
                "The field team's notes track surface shifts",
                "Low-cost scans reveal distinct layers",
                "We use hand-drawn maps across three sites",
            )
        )
        quote = rng.choice(
            (
                "Nothing's lost in re-use",
                "We learn by looking again",
                "An off-season walk tells more",
            )
        )
        appendix = rng.choice(
            (
                "Three guides and a roll-up map",
                "Source sketches with annotations",
                "Extra photos and raw marks",
            )
        )
        tail = rng.choice(
            (
                "Findings guide re-use",
                "Open questions concern timing",
                "See follow-up notes",
            )
        )
        sections = {
            "title": f"Reading {topic}",
            "body": body,
            "quote": quote,
            "appendix": appendix,
            "tail": tail,
        }
        # The import layout note lists all compatible labels when a separator is missing.
        labels = rng.choice(
            (
                ("body",),
                ("appendix",),
                ("body", "appendix"),
                ("body", "quote"),
                ("quote", "appendix"),
                ("body", "quote", "appendix"),
            )
        )
        scope = tuple(
            name
            for name in ("title", "body", "quote", "appendix")
            if name == "body" or rng.choice((False, True))
        )
        convention = rng.choice(("joined", "split"))
        estimate = sum(_words(sections[name], convention) for name in scope)
        if rng.choice(labels) in scope:
            estimate += _words(tail, convention)
        limit = estimate + rng.choice((-2, -1, 0, 0, 1, 2))
        reader = {
            name: rng.choice((text, text, f"{text} today", text.rsplit(" ", 1)[0]))
            for name, text in sections.items()
            if name in ("body", "quote")
        }
        yield f"A{number}", (sections, labels, scope, convention, limit, reader)


ENTRIES = dict(_entries())


def _policy(entry):
    _, _, scope, convention, limit, _ = ENTRIES[entry]
    return {"scope": "+".join(scope), "mode": convention, "limit": limit}


def _source(entry):
    sections, labels, _, _, _, _ = ENTRIES[entry]
    label = (
        labels[0]
        if len(labels) == 1
        else "unmarked; layout allows only " + "/".join(labels)
    )
    return {
        "sections": "; ".join(f"{name}: {text}" for name, text in sections.items()),
        "tail_label": label,
    }


def _section_count(entry, section, convention):
    sections = ENTRIES[entry][0]
    return {"words": _words(sections[section], convention)}


def _evaluate(entry, scope, convention, limit):
    sections, labels, _, _, _, _ = ENTRIES[entry]
    included = set(scope.split("+"))
    limit = int(limit)
    base = sum(_words(sections[name], convention) for name in included)
    tail = _words(sections["tail"], convention)
    low = base + (tail if all(label in included for label in labels) else 0)
    high = base + (tail if any(label in included for label in labels) else 0)
    if low != high:
        if high <= limit:
            finding = "within limit under every listed label"
        elif low > limit:
            finding = "over limit under every listed label"
        else:
            finding = "need the tail's section boundary to determine eligibility"
        return {
            "finding": f"{low}–{high}/{limit}: {finding} (tail: {'/'.join(labels)})"
        }
    status = (
        "at limit" if high == limit else "under limit" if high < limit else "over limit"
    )
    suffix = (
        ""
        if len(labels) == 1
        else f"; tail labels {'/'.join(labels)} give the same tally"
    )
    return {"finding": f"{high}/{limit}: {status}{suffix}"}


def _verify(entry, section, convention, counted_words):
    snapshot = ENTRIES[entry][5]
    observed = _words(snapshot[section], convention)
    status = "match" if observed == int(counted_words) else "differ"
    return {
        "finding": f"{section}: submission {counted_words}, reader copy {observed} ({status})"
    }


def _cases(rng, count):
    for entry in rng.sample(list(ENTRIES), count):
        yield {
            "entry": entry,
            "section": rng.choice(("body", "quote")),
            "mode": rng.choice(tuple(PATTERNS)),
            "trial_limit": str(rng.randint(7, 16)),
            "trial_scope": rng.choice(
                ("body+quote", "body+appendix", "body+quote+appendix")
            ),
        }


KEY = Parameter(("entry", "submission_id"))
SECTION = Parameter(("section", "section_name"))
MODE = Parameter(("convention", "counting_mode"))
POLICY = Call("policy", entry="{entry}", save_as="policy")
SOURCE = Call("source", entry="{entry}")
COUNT = Call(
    "count",
    entry="{entry}",
    section="{section}",
    convention="{mode}",
    save_as="counted",
)

SCHEMA = Schema(
    "seminar_abstract_word_limit_exclusions",
    (
        Tool(
            "policy",
            ("read_submission_word_policy", "get_abstract_scope_rules"),
            (
                "Read included sections, limit and word convention for one submission.",
                "Fetch the abstract's filed counting policy.",
            ),
            (KEY,),
        ),
        Tool(
            "source",
            ("inspect_abstract_sections", "read_submitted_boundaries"),
            (
                "Read submission sections and the tail boundary label without tallying.",
                "Inspect section text and whether the tail has a section label.",
            ),
            (KEY,),
        ),
        Tool(
            "count",
            ("count_labeled_section_words", "tally_abstract_section"),
            (
                "Count one labeled section, excluding the tail. joined keeps hyphens/apostrophes; split breaks them.",
                "Tally a labeled block; joined counts hyphenated words and contractions intact, split counts their parts.",
            ),
            (KEY, SECTION, MODE),
        ),
        Tool(
            "evaluate",
            ("evaluate_abstract_limit", "check_scoped_word_allowance"),
            (
                "Test a limit with plus-separated sections; joined keeps hyphens and apostrophes, split breaks them.",
                "Count only the supplied scope, flag uncertain tails. joined keeps internal hyphens/apostrophes; split separates them.",
            ),
            (
                KEY,
                Parameter(("scope", "included_sections")),
                MODE,
                Parameter(("limit", "max_words")),
            ),
        ),
        Tool(
            "verify",
            ("verify_reader_copy_word_total", "compare_reader_section_tally"),
            (
                "Compare supplied section total against a separate reader copy using the same convention.",
                "Reconcile a labeled body or quote count against the independent reader snapshot.",
            ),
            (KEY, SECTION, MODE, Parameter(("counted_words", "submission_words"))),
        ),
    ),
    (
        Task(
            "filed_policy_only",
            (
                (
                    User(
                        (
                            "Read {entry}'s word policy: included sections, convention and limit. Don't count it yet.",
                            "What counts toward the maximum for {entry}? I only need the rules on file.",
                            "Before counting {entry}, tell me the filed scope, word convention and ceiling.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "Included: {policy.scope}. Convention: {policy.mode}; joined keeps internal hyphens and apostrophes intact, split separates the parts. Limit: {policy.limit} words.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_ambiguous_boundary",
            (
                (
                    User(
                        (
                            "For {entry}, check the section labels, especially the tail. Don't infer a boundary or submit anything.",
                            "Which abstract section owns the tail of {entry}, if labeled? Show the sections without counting.",
                            "Inspect how {entry} separates its text, and tell me what label the ending block actually has.",
                        )
                    ),
                    SOURCE,
                    Assistant(("{result.sections}. Tail label: {result.tail_label}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "labeled_block_only",
            (
                (
                    User(
                        (
                            "Count the labeled {section} block of {entry}, excluding the tail, using the {mode} convention.",
                            "How many words in {entry}'s labeled {section} only? Use {mode}, no tail or overall policy.",
                            "Give me just the {mode} tally for {entry}'s {section} block, without appending the tail.",
                        )
                    ),
                    COUNT,
                    Assistant(
                        (
                            "The labeled {section} has {counted.words} words with {mode} counting, excluding the tail.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_eligibility",
            (
                (
                    User(
                        (
                            "Does {entry} satisfy its own abstract word policy? Report a range if the tail boundary affects the number.",
                            "Check {entry} against the scope, limit and convention on file. Don't assign an unmarked tail by guesswork.",
                            "Evaluate {entry} under its filed word rule; account for both readings if the tail could affect counted words.",
                        )
                    ),
                    POLICY,
                    Call(
                        "evaluate",
                        entry="{entry}",
                        scope="{policy.scope}",
                        convention="{policy.mode}",
                        limit="{policy.limit}",
                    ),
                    Assistant(("Under the filed policy, {result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "trial_scope",
            (
                (
                    User(
                        (
                            "Preview {entry} at {trial_limit} words with {mode} counting and only {trial_scope} included.",
                            "For {entry}, test my hypothetical rule: {trial_scope} only, {mode}, at most {trial_limit} words.",
                            "How would {entry} fare counting only {trial_scope}, convention {mode}, limit {trial_limit}? Don't update its actual policy.",
                        )
                    ),
                    Call(
                        "evaluate",
                        entry="{entry}",
                        scope="{trial_scope}",
                        convention="{mode}",
                        limit="{trial_limit}",
                    ),
                    Assistant(
                        ("Trial result: {result.finding}. Filed policy unchanged.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reader_verification",
            (
                (
                    User(
                        (
                            "Does {entry}'s labeled {section} count (without the tail) agree with the reader copy under {mode} counting?",
                            "Cross-check {entry}'s labeled {section} tally against the separate reader snapshot. Use {mode} on both.",
                            "Compare submitted and reader-copy word totals for {entry}'s {section} block only, convention {mode}.",
                        )
                    ),
                    COUNT,
                    Call(
                        "verify",
                        entry="{entry}",
                        section="{section}",
                        convention="{mode}",
                        counted_words="{counted.words}",
                    ),
                    Assistant(("{result.finding}. Neither copy changed.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("policy", _policy),
        ("source", _source),
        ("count", _section_count),
        ("evaluate", _evaluate),
        ("verify", _verify),
    )
}
