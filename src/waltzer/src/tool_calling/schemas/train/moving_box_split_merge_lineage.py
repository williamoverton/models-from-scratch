"""Reconstruct split and merge lineage from independent offline records."""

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


def _fixtures():
    rng = Random(7301)
    modes = [
        mode for mode in ("agree", "ambiguous", "gap", "conflict") for _ in range(512)
    ]
    rng.shuffle(modes)
    box_ids = iter(rng.sample(range(10000, 99999), len(modes) * 7))
    labels = rng.sample(range(1000, 9999), len(modes))
    events = rng.sample(range(10000, 99999), len(modes))
    by_label, by_box, by_event = {}, {}, {}
    for mode, label_number, event_number in zip(modes, labels, events, strict=True):
        label = f"Tab-{label_number}"
        root, box, sibling, partner, child, other, alt = (
            f"B{next(box_ids)}" for _ in range(7)
        )
        event = f"J{event_number}"
        split = f"{root} > {box}+{sibling}"
        merge = f"{box}+{partner} > {child}"
        journal = {"split": split, "merge": "page missing" if mode == "gap" else merge}
        # The stock register lists each named participant separately, not journal rows.
        register = {
            "parent": root,
            "sibling": sibling,
            "co_source": partner,
            "product": alt if mode == "conflict" else child,
        }
        # Exactly one independent witness field disagrees in the conflict branch.
        matches = [box, other] if mode == "ambiguous" else [box]
        rng.shuffle(matches)
        by_label[label] = (
            mode,
            box,
            matches,
            rng.choice(("white tape", "blue ink", "card tag")),
        )
        by_box[box] = (journal, register, event, child)
        take_split = rng.choice((True, False)) or mode == "gap"
        by_event[event] = {
            "event": "split" if take_split else "merge",
            "entry": split if take_split else merge,
        }
    return by_label, by_box, by_event


LABELS, BOXES, EVENTS = _fixtures()


def _lookup(label):
    matches = LABELS[label][2]
    return {"box": matches[0]} if len(matches) == 1 else {"candidates": matches}


def _journal(box):
    record = BOXES.get(box)
    return {"status": "no journal record for this box"} if record is None else record[0]


def _register(box):
    record = BOXES.get(box)
    return (
        {"status": "no stock register record for this box"}
        if record is None
        else record[1]
    )


def _entry(event):
    return EVENTS[event]


def _tag_note(label):
    return {"medium": LABELS[label][3]}


def _cases(rng, count, mode=None):
    pool = [label for label, row in LABELS.items() if mode is None or row[0] == mode]
    for label in rng.sample(pool, count):
        _, box, matches, _ = LABELS[label]
        _, _, event, child = BOXES[box]
        yield {
            "label": label,
            "box": box,
            "event": event,
            "child": child,
            "matches": " and ".join(matches),
        }


LABEL = Parameter(("label", "tag_text"))
BOX = Parameter(("box", "box_key"))
LOOKUP = Call("lookup", label="{label}", save_as="ids")
JOURNAL = Call("journal", box="{ids.box}", save_as="log")
REGISTER = Call("register", box="{ids.box}", save_as="stock")
LINEAGE = User(
    (
        "Reconstruct the split and merge for {label}. Only for a unique box, compare its journal with the stock register.",
        "For tag {label}, tell me where the box came from and what it merged into. Check both records if its ID is unique.",
        "Trace {label} through the split and merge. Use the journal and register only once the tag resolves to one box.",
    )
)

SCHEMA = Schema(
    "moving_box_split_merge_lineage",
    (
        Tool(
            "lookup",
            ("box_ids_for_tag", "find_box_keys"),
            (
                "List candidate box IDs for a tag.",
                "Resolve a display tag to possible box keys.",
            ),
            (LABEL,),
        ),
        Tool(
            "journal",
            ("transformation_journal", "box_event_log"),
            (
                "Read local split and merge rows by box.",
                "Look up split/merge journal evidence for a box ID.",
            ),
            (BOX,),
        ),
        Tool(
            "register",
            ("stock_lineage_register", "read_lineage_roster"),
            (
                "Read independently filed lineage participants.",
                "Get the stock register's parent, sibling, co-source and product.",
            ),
            (BOX,),
        ),
        Tool(
            "entry",
            ("exact_journal_entry", "fetch_event_row"),
            (
                "Read one archived event by event ID.",
                "Fetch a single split or merge entry by its row key.",
            ),
            (Parameter(("event", "entry_key")),),
        ),
        Tool(
            "tag_note",
            ("tag_medium_note", "label_material"),
            (
                "Read what medium a tag was written on.",
                "Get the display tag's material note.",
            ),
            (LABEL,),
        ),
    ),
    (
        Task(
            "resolve_tag",
            (
                (
                    User(
                        (
                            "Which box IDs use {label}?",
                            "List box keys for {label}, without tracing them.",
                            "Look up the candidate IDs on tag {label}.",
                        )
                    ),
                    LOOKUP,
                    Assistant(("The tag index lists {matches}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_journal",
            (
                (
                    User(
                        (
                            "Show the journal edges for box {box}.",
                            "What's in the split/merge log for {box}?",
                            "Read the two journal entries for {box}, not the stock register.",
                        )
                    ),
                    Call("journal", box="{box}", save_as="log"),
                    Assistant(("Split: {log.split}. Merge: {log.merge}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_event",
            (
                (
                    User(
                        (
                            "Read event {event} as filed.",
                            "What's in journal entry {event}?",
                            "Show only the archived row {event}.",
                        )
                    ),
                    Call("entry", event="{event}"),
                    Assistant(("The {result.event} row reads {result.entry}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "tag_medium",
            (
                (
                    User(
                        (
                            "What was tag {label} written on?",
                            "Read the label material note for {label}.",
                            "Which medium was used for {label}, not which box carried it?",
                        )
                    ),
                    Call("tag_note", label="{label}"),
                    Assistant(("The tag note says {result.medium}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "trace_agreement",
            (
                (
                    LINEAGE,
                    LOOKUP,
                    JOURNAL,
                    REGISTER,
                    Assistant(
                        ("Both records agree: split {log.split}; merge {log.merge}.",)
                    ),
                ),
            ),
            partial(_cases, mode="agree"),
        ),
        Task(
            "trace_ambiguous",
            (
                (
                    LINEAGE,
                    LOOKUP,
                    Assistant(
                        (
                            "{label} could be {matches}. I did not trace either box without a unique ID.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="ambiguous"),
        ),
        Task(
            "trace_gap",
            (
                (
                    LINEAGE,
                    LOOKUP,
                    JOURNAL,
                    REGISTER,
                    Assistant(
                        (
                            "The split agrees: {log.split}. The register names {stock.product} as the merge product, but its journal page is missing; the merge is unverified.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="gap"),
        ),
        Task(
            "trace_conflict",
            (
                (
                    LINEAGE,
                    LOOKUP,
                    JOURNAL,
                    REGISTER,
                    Assistant(
                        (
                            "The split agrees: {log.split}. The journal names {child} as product, but the stock register names {stock.product}; I can't confirm the merge.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="conflict"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "lookup": (direct_case, _lookup),
    "journal": (direct_case, _journal),
    "register": (direct_case, _register),
    "entry": (direct_case, _entry),
    "tag_note": (direct_case, _tag_note),
}
