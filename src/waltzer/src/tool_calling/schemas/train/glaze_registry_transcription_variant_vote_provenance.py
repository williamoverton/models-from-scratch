"""Count fictional label readings by independent source, not copy count."""

from collections import Counter
from functools import partial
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

_UNREADABLE = "?"
_VARIANTS = ("mira", "mina", "nera", "nira", "lina", "lira", "sena", "sera")


def _tables():
    rng = Random(20227)
    entries = rng.sample(range(1000, 9999), 800)
    bundles = rng.sample(range(1000, 9999), 800)
    for i, (entry, bundle) in enumerate(zip(entries, bundles)):
        branch = i % 4
        a, b = rng.sample(_VARIANTS, 2)
        r, s, t, copy, relay = rng.sample(tuple("abcdefghjkmnpqstuvwxyz"), 5)
        copy_parent = r if branch in (2, 3) else s
        copy_reading = a if branch == 2 else b
        lineage = ((r, None), (s, None), (t, None), (copy, copy_parent), (relay, copy))
        original = _UNREADABLE if branch == 2 else a

        def transcribe(third):
            sheet = [
                (node, parent, reading)
                for (node, parent), reading in zip(
                    lineage, (a, b, third, copy_reading, copy_reading)
                )
            ]
            rng.shuffle(sheet)
            return sheet

        source = transcribe(original)
        # A separate reading pass has its own transcription for the disputed original.
        audit = transcribe(b if branch == 1 else original)
        previous = rng.choice((a, b, "none"))
        yield f"T{entry}", (f"A{bundle}", source, audit, previous)


_ENTRIES = dict(_tables())
_AUDITS = {bundle: audit for bundle, _, audit, _ in _ENTRIES.values()}


def _votes(sheet):
    parents = {node: parent for node, parent, _ in sheet}
    groups = {node: set() for node, parent, _ in sheet if parent is None}
    for node, _, reading in sheet:
        while parents[node] is not None:
            node = parents[node]
        if reading != _UNREADABLE:
            groups[node].add(reading)
    votes = Counter(
        next(iter(readings)) for readings in groups.values() if len(readings) == 1
    )
    peak = max(votes.values(), default=0)
    top = sorted(variant for variant, count in votes.items() if count == peak)
    return groups, votes, top


def _sheet(entry):
    return {
        "readings": "; ".join(
            f"{node}<{parent or '-'}:{reading}"
            for node, parent, reading in _ENTRIES[entry][1]
        )
    }


def _tally(entry):
    bundle, sheet, _, _ = _ENTRIES[entry]
    groups, votes, top = _votes(sheet)
    roots = "; ".join(
        f"{root}={'/'.join(sorted(readings)) or '?'}"
        for root, readings in sorted(groups.items())
    )
    counts = (
        ", ".join(f"{variant} {votes[variant]}" for variant in sorted(votes)) or "none"
    )
    return {
        "roots": roots,
        "votes": counts,
        "leader": "/".join(top) or "none",
        "audit": bundle,
    }


def _audit(bundle):
    _, votes, top = _votes(_AUDITS[bundle])
    return {"leader": "/".join(top) or "none", "votes": dict(votes)}


def _file(entry, variant):
    _, source, audit, _ = _ENTRIES[entry]
    if _votes(source)[2] != [variant] or _votes(audit)[2] != [variant]:
        return {"status": "not filed"}
    return {"status": "filed"}


def _history(entry):
    return {"previous": _ENTRIES[entry][-1]}


def _cases(rng, count, *, outcome=None):
    pool = []
    for entry, (bundle, source, audit, _) in _ENTRIES.items():
        top, second = _votes(source)[2], _votes(audit)[2]
        branch = "tie" if len(top) != 1 else "agrees" if top == second else "differs"
        if outcome is None or branch == outcome:
            pool.append({"entry": entry, "bundle": bundle})
    return rng.sample(pool, count)


ENTRY = Parameter(("entry", "transcript_id"))
BUNDLE = Parameter(("bundle", "audit_ref"))
TALLY = Call("tally", entry="{entry}", save_as="tally")
AUDIT = Call("audit", bundle="{tally.audit}", save_as="check")
SETTLE = User(
    (
        "For {entry}, file a variant only if it leads on independent source votes and the separate audit has the same sole leader.",
        "Settle {entry} only if counting sources instead of copies gives one winner and the audit confirms it.",
        "Record the unique top reading for {entry} if the independent audit also picks it; otherwise leave it unchanged.",
    )
)

SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "tally": (direct_case, _tally),
    "audit": (direct_case, _audit),
    "file": (direct_case, _file),
    "history": (direct_case, _history),
}

SCHEMA = Schema(
    "glaze_registry_transcription_variant_vote_provenance",
    (
        Tool(
            "sheet",
            ("reading_lineage", "transcription_sheet"),
            (
                "List readings and copy parents; dash marks a root.",
                "Read uncollapsed readings as source<parent:value.",
            ),
            (ENTRY,),
        ),
        Tool(
            "tally",
            ("root_votes", "count_independent_readings"),
            (
                "Count one vote per agreeing root; show conflicts and audit ref.",
                "Collapse copies to vote by source; exclude conflicting roots.",
            ),
            (ENTRY,),
        ),
        Tool(
            "audit",
            ("audit_root_votes", "second_reader_tally"),
            (
                "Read the second reader's independent root tally.",
                "Get the audit's leader and counts by root.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "file",
            ("file_reading", "set_registry_variant"),
            (
                "File the confirmed sole winning variant.",
                "Record an independently verified leading reading.",
            ),
            (ENTRY, Parameter(("variant", "reading"))),
        ),
        Tool(
            "history",
            ("old_variant", "read_filed_history"),
            ("Read the previously filed variant.", "Show historical reading by entry."),
            (ENTRY,),
        ),
    ),
    (
        Task(
            "read_lineage",
            (
                (
                    User(
                        (
                            "Show all readings and copy parents for {entry}; no consolidation.",
                            "Give me the original source and copy chain behind {entry}.",
                            "For {entry}, I need the uncollapsed readings, including who copied whom.",
                        )
                    ),
                    Call("sheet", entry="{entry}"),
                    Assistant(
                        (
                            "Source < parent: reading (dash means root): {result.readings}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_votes",
            (
                (
                    User(
                        (
                            "Tally independent readings for {entry}; include conflicts and ties. Don't file anything.",
                            "What does {entry}'s vote look like after collapsing copies into roots?",
                            "For {entry}, count each source once and call out conflicting provenance.",
                        )
                    ),
                    TALLY,
                    Assistant(
                        (
                            "Roots (slash means conflict, ? unreadable): {tally.roots}. Votes: {tally.votes}; top: {tally.leader}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_audit",
            (
                (
                    User(
                        (
                            "Read the second-reader tally on audit {bundle} only.",
                            "What's the independent vote count in audit bundle {bundle}?",
                            "For {bundle}, list the vote totals and leading variant(s) from the separate audit.",
                        )
                    ),
                    Call("audit", bundle="{bundle}"),
                    Assistant(("Audit votes: {result.votes}; top: {result.leader}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_history",
            (
                (
                    User(
                        (
                            "What variant was previously filed for {entry}? Don't retally.",
                            "Pull the old reading from the archive for {entry}.",
                            "Show {entry}'s previous registry spelling, if one was filed.",
                        )
                    ),
                    Call("history", entry="{entry}"),
                    Assistant(("Previous filed variant: {result.previous}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_agreement",
            (
                (
                    SETTLE,
                    TALLY,
                    AUDIT,
                    Call("file", entry="{entry}", variant="{tally.leader}"),
                    Assistant(
                        (
                            "Both independent tallies put {tally.leader} alone on top. It was {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "hold_audit_disagreement",
            (
                (
                    SETTLE,
                    TALLY,
                    AUDIT,
                    Assistant(
                        (
                            "No variant filed: the registry tally favors {tally.leader}, but the separate audit favors {check.leader}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="differs"),
        ),
        Task(
            "hold_tie",
            (
                (
                    SETTLE,
                    TALLY,
                    Assistant(
                        (
                            "No variant filed: the independent votes tie at {tally.votes}. Root readings: {tally.roots} (slash marks conflict).",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="tie"),
        ),
    ),
    offer_all_tools=True,
)
