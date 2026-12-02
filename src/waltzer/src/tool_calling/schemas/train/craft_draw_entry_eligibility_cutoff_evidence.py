"""Interpret cutoff evidence for fictional free events; never enter or select anyone."""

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
    rng = Random(431703)
    codes = iter(rng.sample(range(1000, 10000), 1600))
    for _ in range(400):
        event, cutoff, log, board = (str(next(codes)) for _ in range(4))
        deadline = rng.randrange(10 * 60, 19 * 60) * 60 + rng.choice(
            (0, 0, 15, 30, 45, 59)
        )
        inclusive = rng.choice((True, False))
        labels = rng.sample(tuple("ABCDEFGH"), 5)
        actual = [
            deadline - rng.randint(61, 180),
            deadline,
            deadline + rng.randint(61, 180),
            deadline + rng.randint(-20, 20),
            deadline + rng.randint(-55, 55),
        ]
        precision = (
            rng.choice((1, 60)),
            rng.choice((1, 60)),
            rng.choice((1, 60)),
            60,
            1,
        )
        rows = {row: (t // p * p, p) for row, t, p in zip(labels, actual, precision)}
        # The desk board was prepared with a separate clock, not from the log's display.
        desk_clock = [t + rng.choice((-4, -1, 0, 0, 1, 4)) for t in actual]
        posted = {
            row
            for row, t in zip(labels, desk_clock)
            if t < deadline or (inclusive and t == deadline)
        }
        yield event, cutoff, log, board, deadline, inclusive, rows, posted


_EVENTS = {}
_RULES = {}
_LOGS = {}
_BOARDS = {}
for _event, _cutoff, _log, _board, _deadline, _inclusive, _rows, _posted in _fixtures():
    _EVENTS[_event] = {"cutoff": _cutoff, "log": _log, "board": _board}
    _RULES[_cutoff] = _deadline, _inclusive
    _LOGS[_log] = _rows
    _BOARDS[_board] = _log, _cutoff, _posted


def _clock(seconds, precision=1):
    minutes, second = divmod(seconds, 60)
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}" + (f":{second:02}" if precision == 1 else "")


def _labels(rows):
    return ", ".join(sorted(rows)) or "none"


def _index(event):
    return _EVENTS[event]


def _rule(cutoff):
    deadline, inclusive = _RULES[cutoff]
    return {
        "comparison": "at or before" if inclusive else "strictly before",
        "time": _clock(deadline),
        "minute_display": "rounded down to the minute; seconds 00–59 are possible",
    }


def _last_allowed(cutoff):
    deadline, inclusive = _RULES[cutoff]
    return deadline if inclusive else deadline - 1


def _sets(log, cutoff):
    last = _last_allowed(cutoff)
    rows = _LOGS[log]
    certain = {
        row for row, (start, precision) in rows.items() if start + precision - 1 <= last
    }
    possible = {row for row, (start, _) in rows.items() if start <= last}
    return certain, possible, rows.keys() - possible


def _classify(log, cutoff):
    certain, possible, late = _sets(log, cutoff)
    return {
        "certain": _labels(certain),
        "possible_only": _labels(possible - certain),
        "late": _labels(late),
    }


def _boundary(log, cutoff, row):
    start, p = _LOGS[log][row]
    end = start + p - 1
    last = _last_allowed(cutoff)
    return {
        "display": _clock(start, p),
        "earliest": _clock(start),
        "latest": _clock(end),
        "last_allowed": _clock(last),
        "status": "certainly timely"
        if end <= last
        else "possibly timely"
        if start <= last
        else "certainly late",
    }


def _compare(board):
    log, cutoff, posted = _BOARDS[board]
    certain, possible, _ = _sets(log, cutoff)
    missed, extra = certain - posted, posted - possible
    verdict = (
        "conflicts with the log bounds"
        if missed or extra
        else "fits the bounds; this does not resolve coarse times"
    )
    return {
        "missed_certain": _labels(missed),
        "included_late": _labels(extra),
        "verdict": verdict,
    }


def _cases(rng, count):
    for event in rng.sample(tuple(_EVENTS), count):
        refs = _EVENTS[event]
        rows = _LOGS[refs["log"]]
        deadline = _RULES[refs["cutoff"]][0]
        near = [
            row
            for row, (start, precision) in rows.items()
            if abs(start + precision // 2 - deadline) < 60
        ]
        yield {"event": event, **refs, "row": rng.choice(near or tuple(rows))}


EVENT = Parameter(("event", "fair_ref"))
CUTOFF = Parameter(("cutoff", "rule_ref"))
LOG = Parameter(("log", "time_register"))
INDEX = Call("index", event="{event}", save_as="files")

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("index", _index),
        ("rule", _rule),
        ("classify", _classify),
        ("boundary", _boundary),
        ("compare", _compare),
    )
}
SCHEMA = Schema(
    "craft_draw_entry_eligibility_cutoff_evidence",
    (
        Tool(
            "index",
            ("find_free_fair_cutoff_files", "lookup_entry_file_refs"),
            (
                "Find cutoff, timestamp log, and desk board refs.",
                "Read the toy event's file index.",
            ),
            (EVENT,),
        ),
        Tool(
            "rule",
            ("read_deadline_instruction", "inspect_cutoff_policy"),
            (
                "Read the local deadline, comparison rule, and display precision.",
                "Look up strict versus inclusive cutoff and the minute-display convention.",
            ),
            (CUTOFF,),
        ),
        Tool(
            "classify",
            ("classify_timely_entries", "bound_entry_cutoff_groups"),
            (
                "Classify all log rows as certain, possible only, or late.",
                "Apply a cutoff to a timestamp log without adding entries.",
            ),
            (LOG, CUTOFF),
        ),
        Tool(
            "boundary",
            ("explain_timestamp_interval", "check_one_entry_boundary"),
            (
                "Compute one row's possible times and eligibility at the cutoff.",
                "Show exact endpoints and timing status for a row.",
            ),
            (LOG, CUTOFF, Parameter(("row", "entry_label"))),
        ),
        Tool(
            "compare",
            ("audit_desk_eligibility_list", "compare_posted_cutoff_groups"),
            (
                "Compare the desk board with independent timestamp and cutoff evidence.",
                "Flag missing certainly timely rows and included certainly late rows.",
            ),
            (Parameter(("board", "desk_list")),),
        ),
    ),
    (
        Task(
            "locate_missing_sources",
            (
                (
                    User(
                        (
                            "I heard a row should be added at free fair {event}, but I have no row or supporting time. Locate the official cutoff and log only.",
                            "For free event {event}, give me the deadline and timestamp file references, not a ruling on an unnamed entry.",
                            "Someone may have missed the free-fair cutoff at {event}. We don't know which row. Find the two records we'd need, and leave entries alone.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "Cutoff rule: {files.cutoff}. Timestamp log: {files.log}. No entry was added or changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_policy",
            (
                (
                    User(
                        (
                            "What does cutoff sheet {cutoff} actually say about the deadline, equality, and minute timestamps?",
                            "Read the rule in {cutoff}. Is the exact deadline allowed, and how should I read a time displayed without seconds?",
                            "Give me the local cutoff rule and timestamp convention from {cutoff}; don't classify any entries.",
                        )
                    ),
                    Call("rule", cutoff="{cutoff}"),
                    Assistant(
                        (
                            "Timely means {result.comparison} {result.time} local. Minute display: {result.minute_display}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "classify_register",
            (
                (
                    User(
                        (
                            "Using the linked rule and timestamp log for free fair {event}, group rows into definitely timely, possibly timely only, and late.",
                            "For {event}, apply the filed cutoff to the whole register, allowing for coarse timestamps. Give three groups; don't enter anyone.",
                            "Which labels in free event {event}'s log certainly meet the cutoff, might meet it, or are definitely too late? Use its official rule.",
                        )
                    ),
                    INDEX,
                    Call("classify", log="{files.log}", cutoff="{files.cutoff}"),
                    Assistant(
                        (
                            "Certainly timely: {result.certain}. Possibly timely only: {result.possible_only}. Certainly late: {result.late}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "explain_boundary_row",
            (
                (
                    User(
                        (
                            "For row {row} in log {log}, which seconds could it represent and what does rule {cutoff} mean for it?",
                            "Explain just row {row} of {log} against cutoff {cutoff}: earliest and latest times, last allowed instant, and timing status.",
                            "Don't treat row {row}'s display in {log} as any more precise than recorded. Show its interval and whether it met rule {cutoff}.",
                        )
                    ),
                    Call("boundary", log="{log}", cutoff="{cutoff}", row="{row}"),
                    Assistant(
                        (
                            "Display {result.display} permits {result.earliest}–{result.latest}; last allowed second {result.last_allowed}. The row is {result.status}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_board",
            (
                (
                    User(
                        (
                            "Check the eligibility list on board {board} against the independent official time evidence. Which certain rows are missing or certainly late ones listed?",
                            "Audit local desk list {board} using its linked cutoff and register, without treating ambiguous times as errors.",
                            "Does board {board} fit the timestamp bounds? Name any missed definitely timely rows and included definitely late ones.",
                        )
                    ),
                    Call("compare", board="{board}"),
                    Assistant(
                        (
                            "Board {result.verdict}. Missing certainly timely: {result.missed_certain}. Included certainly late: {result.included_late}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
