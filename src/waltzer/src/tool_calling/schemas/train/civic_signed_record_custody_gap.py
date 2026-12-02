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


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _build_logs():
    rng = Random(6214)
    releases, receipts, checks = {}, {}, {}
    kinds = [
        "receipt",
        "shelf",
        "folder",
        "no_release",
        "no_item",
        "same_minute",
        "out_of_order",
    ]
    for item in range(100, 580):
        rng.shuffle(kinds)
        for occurrence, kind in enumerate(kinds, 1):
            # One signed item can appear in several independent transfer logs.
            record = f"CR-{item}/{occurrence}"
            start = rng.randrange(8 * 60, 16 * 60)
            received = start + rng.randint(1, 45)
            checked = received + rng.randint(1, 40)
            names_item = True
            if kind == "receipt":
                if rng.randrange(2):
                    checked = None
            elif kind == "shelf":
                received, checked = checked, received
            elif kind == "folder":
                names_item = False
                received = start + rng.randint(-10, 60)
            elif kind == "no_item":
                names_item, checked = False, None
            elif kind in ("same_minute", "out_of_order"):
                first = start if kind == "same_minute" else start - rng.randint(1, 20)
                if rng.randrange(2):
                    received = first
                else:
                    checked = first
                    names_item = bool(rng.randrange(2))
            else:  # no_release
                start = None
                if rng.randrange(2):
                    names_item = False
                if rng.randrange(2):
                    checked = None
            releases[record] = _clock(start) if start is not None else None
            receipts[record] = (_clock(received), names_item)
            checks[record] = _clock(checked) if checked is not None else None
    return releases, receipts, checks


# Item-specific origin sighting, scoped desk receipt, and independent shelf identification.
RELEASES, RECEIPTS, ITEM_CHECKS = _build_logs()


def _release(record):
    time = RELEASES[record]
    return (
        f"The origin desk last saw the signed item at {time}."
        if time
        else "The origin log has no item-specific release time."
    )


def _receipt(record):
    time, item = RECEIPTS[record]
    return f"At {time} the receiving log acknowledges {'the signed item' if item else 'the folder only'}."


def _item_check(record):
    time = ITEM_CHECKS[record]
    return (
        f"The shelf examiner identified the signed item at {time}."
        if time
        else "There is no positive item identification in the shelf log."
    )


def _minutes(time):
    hour, minute = map(int, time.split(":"))
    return hour * 60 + minute


def _compare(record):
    start = RELEASES[record]
    received, names_item = RECEIPTS[record]
    checked = ITEM_CHECKS[record]
    observations = []
    if names_item:
        observations.append((received, "item receipt"))
    if checked:
        observations.append((checked, "shelf identification"))
    folder = (
        ""
        if names_item
        else f" The {received} folder receipt does not identify the item."
    )
    if start is None:
        return {
            "finding": "The origin log has no item-specific release time, so the interval can't be bounded."
        }
    if not observations:
        return {
            "finding": f"Last item sighting: {start}. No receiving item time.{folder}"
        }
    end, source = min(observations)
    elapsed = _minutes(end) - _minutes(start)
    endpoints = f"Origin release {start}; first receiving observation {end} ({source})."
    if elapsed < 0:
        return {
            "finding": f"{endpoints} The records are out of sequence; no interval can be logged.{folder}"
        }
    if elapsed == 0:
        return {
            "finding": f"{endpoints} No positive gap at the recorded minute resolution.{folder}"
        }
    return {
        "finding": f"{endpoints} The interval without item-specific custody evidence is {elapsed} minutes.{folder}",
        "start": start,
        "end": end,
    }


def _log_gap(record, start, end):
    evidence = _compare(record)
    if (start, end) != (evidence.get("start"), evidence.get("end")):
        return "No gap logged: the item observations do not support those endpoints."
    return f"Logged the evidence gap for {record}, {start}–{end}, in the local review ledger. No loss finding was entered."


def _cases(rng, count, bounded=None):
    options = [
        record
        for record in RELEASES
        if bounded is None or ("start" in _compare(record)) == bounded
    ]
    for offset in range(0, count, len(options)):
        for record in rng.sample(options, min(count - offset, len(options))):
            yield {"record": record}


RECORD = Parameter(("record", "transfer_ref"))
START = Parameter(("start", "from_local_time"))
END = Parameter(("end", "to_local_time"))
COMPARE = Call("compare", save_as="custody", record="{record}")
LOG_IF_BOUNDED = User(
    (
        "Reconcile the custody times for {record}. Log a gap locally only if item-specific evidence gives both ends of a positive interval.",
        "For {record}, enter a positive evidence gap only if the origin release and first receiving proof of the signed item bound it. Don't use folder receipt as item proof.",
        "Can you trace {record} across the transfer? If there is a positive gap bounded by observations of the item itself, record those times in the review ledger.",
    )
)

SCHEMA = Schema(
    id="civic_signed_record_custody_gap",
    tools=(
        Tool(
            "release",
            ("read_origin_release", "lookup_dispatch_sighting"),
            (
                "Read the origin desk's last item-specific release sighting.",
                "Get the origin log time for the signed item.",
            ),
            (RECORD,),
        ),
        Tool(
            "receipt",
            ("read_receiving_receipt", "lookup_desk_acknowledgment"),
            (
                "Read receiving time and whether the receipt names the item or only the folder.",
                "Get the receiving desk's receipt scope and time.",
            ),
            (RECORD,),
        ),
        Tool(
            "item_check",
            ("read_shelf_item_check", "lookup_first_item_sighting"),
            (
                "Read the shelf examiner's first positive item identification.",
                "Find the first signed-item sighting in the shelf log.",
            ),
            (RECORD,),
        ),
        Tool(
            "compare",
            ("reconcile_item_custody", "compare_transfer_observations"),
            (
                "Compare origin and receiving observations; exclude folder-only receipts from gap endpoints.",
                "Bound an item evidence gap, if possible, from the independent local logs.",
            ),
            (RECORD,),
        ),
        Tool(
            "log_gap",
            ("log_item_evidence_gap", "add_custody_review_interval"),
            (
                "Log a supported positive gap in the local review ledger.",
                "Enter a gap with its two item-specific times, without marking the item lost.",
            ),
            (RECORD, START, END),
        ),
    ),
    tasks=(
        Task(
            "read_release",
            (
                (
                    User(
                        (
                            "When did the origin desk last see the signed item for {record}?",
                            "Look up the item-specific release time for {record}.",
                            "Read just the dispatch sighting for {record}.",
                        )
                    ),
                    Call("release", record="{record}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_receipt",
            (
                (
                    User(
                        (
                            "For {record}, what did the receiving desk acknowledge, and when?",
                            "Check the receipt for {record}: does it name the signed item or just the folder?",
                            "Read me the time and scope of the receiving receipt on {record}.",
                        )
                    ),
                    Call("receipt", record="{record}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_shelf",
            (
                (
                    User(
                        (
                            "Did the shelf examiner see the signed item for {record}?",
                            "What is the first shelf-log sighting for {record}?",
                            "Read the examiner's item identification for {record}, not the desk receipt.",
                        )
                    ),
                    Call("item_check", record="{record}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_times",
            (
                (
                    User(
                        (
                            "How long is the item evidence gap for {record}, if it can be bounded?",
                            "Compare the two ends of the transfer for {record}; does the evidence support a gap?",
                            "Check custody of the signed item on {record}, not just when its folder arrived. Don't log anything.",
                        )
                    ),
                    COMPARE,
                    Assistant(("{custody.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "log_bounded_gap",
            (
                (
                    LOG_IF_BOUNDED,
                    COMPARE,
                    Call(
                        "log_gap",
                        record="{record}",
                        start="{custody.start}",
                        end="{custody.end}",
                    ),
                    Assistant(("{custody.finding} {result}",)),
                ),
            ),
            partial(_cases, bounded=True),
        ),
        Task(
            "withhold_gap_entry",
            (
                (
                    LOG_IF_BOUNDED,
                    COMPARE,
                    Assistant(("{custody.finding} No review entry was added.",)),
                ),
            ),
            partial(_cases, bounded=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "release": (direct_case, _release),
    "receipt": (direct_case, _receipt),
    "item_check": (direct_case, _item_check),
    "compare": (direct_case, _compare),
    "log_gap": (direct_case, _log_gap),
}
