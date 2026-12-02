"""Replay scoped stamp reversals on fictional physical copies of one bookmark."""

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


def _replay(rows, selected, slot):
    active = {}
    for seq, action, copy, mark, void_id in sorted(set(rows)):
        scope = (copy, mark)
        if action == "void":
            active[scope] = void_id
        elif active.get(scope) == void_id:
            del active[scope]
    return "void" if (selected, slot) in active else "valid"


def _catalog():
    rng = Random(44102)
    records = {}
    pools = {
        kind: []
        for kind in (
            "exact",
            "wrong_copy",
            "wrong_slot",
            "wrong_void",
            "revoid",
            "early_restore",
            "disagree",
            "gap",
        )
    }
    outcomes = list(pools) * 192
    rng.shuffle(outcomes)
    refs = rng.sample(range(10000, 99000), len(outcomes))
    for ref, kind in zip(refs, outcomes, strict=True):
        selected, twin = rng.sample(("blue", "cream", "green", "gray"), 2)
        slot, other = rng.sample(("sun", "leaf", "star", "moon"), 2)
        first, second, third, later = (f"V{i}" for i in rng.sample(range(10, 99), 4))
        first_seq = rng.randrange(10, 30)
        restore_scope = {
            "wrong_copy": (twin, slot, first),
            "wrong_slot": (selected, other, first),
            "wrong_void": (selected, slot, second),
        }.get(kind, (selected, slot, first))
        void = (first_seq, "void", selected, slot, first)
        rows = [
            void,
            (first_seq + 1, "void", twin, slot, second),
            (first_seq + 2, "void", selected, other, third),
            (first_seq + 3, "restore", *restore_scope),
        ]
        if kind == "revoid":
            rows.append((first_seq + 4, "void", selected, slot, later))
        elif kind == "early_restore":
            rows[-1] = (first_seq - 1, "restore", *restore_scope)
        # The register models a separate observation of the two physical copies.
        observed = {
            selected: {slot: "valid", other: "void"},
            twin: {slot: "void", other: "valid"},
        }
        if kind in (
            "wrong_copy",
            "wrong_slot",
            "wrong_void",
            "revoid",
            "early_restore",
            "disagree",
        ):
            observed[selected][slot] = "void"
        if kind == "gap":
            del rows[0]
        elif rng.randrange(4):
            rows.append(rng.choice(rows))
        rng.shuffle(rows)
        book = f"S{ref}"
        records[book] = (selected, slot, rows, observed, kind != "gap", first)
        pools[kind].append(book)
    return records, pools


RECORDS, POOLS = _catalog()
RULE = "Start valid; replay by sequence, dedupe identical rows. Restore only the active void with matching copy, slot and void ID."


def _events(book):
    _, _, rows, _, complete, _ = RECORDS[book]
    return {
        "complete": complete,
        "rule": RULE,
        "seq | act | copy | slot | void": [" ".join(map(str, row)) for row in rows],
    }


def _register(book, copy, slot):
    return {"status": RECORDS[book][3][copy][slot]}


def _copies(book):
    return {"copies": ", ".join(sorted(RECORDS[book][3]))}


def _policy(book):
    return {"rule": RULE}


def _coverage(book):
    return {
        "coverage": "complete, with retransmissions possible"
        if RECORDS[book][4]
        else "sequence gap"
    }


def _cases(rng, count, *, kind=None):
    if kind == "wrong_scope":
        scopes = ("wrong_copy", "wrong_slot", "wrong_void")
        refs = [
            book
            for i, scope in enumerate(scopes)
            for book in rng.sample(POOLS[scope], (count + i) // len(scopes))
        ]
        rng.shuffle(refs)
    else:
        refs = rng.sample(POOLS[kind] if kind else tuple(RECORDS), count)
    for book in refs:
        copy, slot, rows, _, complete, void = RECORDS[book]
        latest = (
            max(
                (seq, void_id)
                for seq, action, physical, mark, void_id in rows
                if action == "void" and physical == copy and mark == slot
            )[1]
            if complete
            else None
        )
        restore = next(row[2:] for row in rows if row[1] == "restore")
        mismatch = next(
            (
                field
                for field, actual, expected in zip(
                    ("physical copy", "slot", "void ID"),
                    restore,
                    (copy, slot, void),
                    strict=True,
                )
                if actual != expected
            ),
            "",
        )
        yield dict(
            book=book,
            copy=copy,
            slot=slot,
            void=void,
            latest=latest,
            mismatch=mismatch,
            replay=_replay(rows, copy, slot) if complete else "unknown",
        )


AUDIT = User(
    (
        "Replay the {slot} stamp on {book}, {copy} copy. If the log is complete, compare with the independent register. Read only.",
        "For {book}'s {copy} copy, is {slot} valid after scoped voids and reinstatements? Cross-check its register only if replay is complete.",
        "Audit {book} / {copy} / {slot}: reconstruct from stamp events and verify against the register if the event export is complete.",
    )
)
FINDINGS = {
    "exact": "Replay is {replay}: the restoration names active void {void} on this exact copy and slot. The independent register agrees.",
    "wrong_scope": "Replay is {replay}: the restoration names a different {mismatch}, so {void} is still active here. The independent register agrees.",
    "revoid": "The restoration clears {void}, but the later void {latest} puts this stamp back in the {replay} state. The independent register agrees.",
    "early_restore": "Replay is {replay}: the restoration came before the matching void {void}, so there was nothing active to clear at that point. The independent register agrees.",
    "disagree": "The restoration matches {void} on this copy and slot, so replay is {replay}. The independent register says {register.status}; they disagree. Nothing changed.",
    "gap": "The event export has a gap, so I can't determine the current stamp state by replay or verify it against the register. Nothing changed.",
}


def _audit(kind):
    check = (
        ()
        if kind == "gap"
        else (
            Call(
                "register",
                save_as="register",
                book="{book}",
                copy="{copy}",
                slot="{slot}",
            ),
        )
    )
    return Task(
        kind,
        ((AUDIT, Call("events", book="{book}"), *check, Assistant((FINDINGS[kind],))),),
        partial(_cases, kind=kind),
    )


def _lookup(tool, prompts, reply, **args):
    return Task(
        tool,
        ((User(prompts), Call(tool, book="{book}", **args), Assistant((reply,))),),
        _cases,
    )


BOOK = Parameter(("book", "bookmark_ref"))
COPY = Parameter(("copy", "physical_copy"))
SLOT = Parameter(("slot", "mark"))
SCHEMA = Schema(
    "library_bookmark_challenge_stamp_void_reinstatement",
    (
        Tool(
            "events",
            ("stamp_events", "read_reversal_log"),
            (
                "Read scoped stamp events with replay rules and completeness.",
                "Fetch sequenced void and restore records, including retransmissions.",
            ),
            (BOOK,),
        ),
        Tool(
            "register",
            ("read_stamp_register", "counter_state"),
            (
                "Read independently recorded state of one copy and slot.",
                "Get the register's claim for one physical stamp, without replay.",
            ),
            (BOOK, COPY, SLOT),
        ),
        Tool(
            "copies",
            ("physical_copies", "list_bookmark_copies"),
            (
                "List physical copies sharing a bookmark reference.",
                "Find copy labels for the bookmark, without stamp status.",
            ),
            (BOOK,),
        ),
        Tool(
            "policy",
            ("stamp_scope_policy", "reversal_rules"),
            (
                "Read stamp restoration and deduplication rules.",
                "Check when a restoration can reverse a void.",
            ),
            (BOOK,),
        ),
        Tool(
            "coverage",
            ("stamp_log_coverage", "sequence_health"),
            (
                "Check event-export continuity without reading individual events.",
                "Find whether the sequence has gaps.",
            ),
            (BOOK,),
        ),
    ),
    (
        *(_audit(kind) for kind in FINDINGS),
        _lookup(
            "register",
            (
                "What does the register alone say for {book} / {copy} / {slot}?",
                "Read the independent status of {slot} on {book}'s {copy} copy, no replay.",
                "What did the counter record for {book}, copy {copy}, mark {slot}?",
            ),
            "The register says {result.status}.",
            copy="{copy}",
            slot="{slot}",
        ),
        _lookup(
            "copies",
            (
                "Which physical copies share {book}?",
                "List the copy labels for {book} without checking stamps.",
                "What copies exist under bookmark {book}?",
            ),
            "Copies: {result.copies}.",
        ),
        _lookup(
            "policy",
            (
                "What are the reinstatement rules for {book}?",
                "When can a restore reverse a void under {book}'s policy?",
                "Read {book}'s rules for scoped reversals and retransmission.",
            ),
            "{result.rule}",
        ),
        _lookup(
            "coverage",
            (
                "Does the event export for {book} have gaps?",
                "Check sequence coverage for {book}, without replaying stamps.",
                "Is {book}'s reversal log complete?",
            ),
            "Export coverage: {result.coverage}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "events": (direct_case, _events),
    "register": (direct_case, _register),
    "copies": (direct_case, _copies),
    "policy": (direct_case, _policy),
    "coverage": (direct_case, _coverage),
}
