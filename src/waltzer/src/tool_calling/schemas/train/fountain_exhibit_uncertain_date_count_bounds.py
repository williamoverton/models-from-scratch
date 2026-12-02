"""Bound distinct installations with in-window archival sightings across date and ID uncertainty."""

from calendar import monthrange
from datetime import date, timedelta
from functools import partial
from itertools import product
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


def _date_range(mark):
    parts = tuple(map(int, mark.split("-")))
    year = parts[0]
    if len(parts) == 1:
        return date(year, 1, 1), date(year, 12, 31)
    month = parts[1]
    if len(parts) == 2:
        return date(year, month, 1), date(year, month, monthrange(year, month)[1])
    day = date(*parts)
    return day, day


def _bounds(rows, start, end, inclusive):
    # Normalize the counting window to inclusive days. Each accession has an
    # independently possible date and identity; duplicate sightings count once.
    last = end if inclusive else end - timedelta(days=1)
    choices = []
    for mark, identities in rows:
        lo, hi = _date_range(mark)
        if hi < start or lo > last:
            continue
        choices.append(
            identities if start <= lo and hi <= last else (*identities, None)
        )
    totals = {len(set(world) - {None}) for world in product(*choices)}
    return min(totals), max(totals)


def _fixtures():
    rng = Random(966431)
    outcomes = [True, False] * 235
    rng.shuffle(outcomes)
    for key, agrees in zip(rng.sample(range(1 << 36), len(outcomes)), outcomes):
        year = rng.randrange(1959, 2021)
        month = rng.randrange(1, 13)
        start, end = rng.choice(
            (
                (date(year, month, 1), date(year, month, monthrange(year, month)[1])),
                (date(year, month, 7), date(year, month, 18)),
                (date(year, 1, 1), date(year, 12, 31)),
                (date(year, month, 21), date(year, month, 21) + timedelta(days=11)),
            )
        )
        inclusive = rng.choice((True, False))
        a, b, c, fourth, extra = (f"I{x}" for x in rng.sample(range(10, 99), 5))
        rows = [
            (start.isoformat(), (a,)),
            (end.isoformat(), rng.choice(((a,), (b,), (b, c)))),
            (f"{year}-{month:02d}", rng.choice(((a,), (c,), (a, c)))),
            (str(year), rng.choice(((a,), (a, b), (c, fourth)))),
        ]
        # The duplicate catalog has its own sightings and adopted endpoint rule.
        desk_rows = [*rows, ((start - timedelta(days=1)).isoformat(), (extra,))]
        if rng.randrange(2):
            desk_rows.append(((start + timedelta(days=1)).isoformat(), (a,)))
        desk_inclusive = inclusive
        if not agrees:
            if rng.randrange(2):
                desk_rows.append((start.isoformat(), (extra,)))
            else:
                desk_inclusive = not inclusive
        desk_lo, desk_hi = _bounds(desk_rows, start, end, desk_inclusive)
        rng.shuffle(rows)
        ref = f"{rng.getrandbits(45):012x}"
        yield (
            f"{key:09x}",
            (
                start,
                end,
                inclusive,
                tuple(rows),
                (desk_inclusive, desk_lo, desk_hi),
                ref,
            ),
        )


_PACKETS = dict(_fixtures())


def _notation(start, end, inclusive):
    return f"[{start}, {end}{']' if inclusive else ')'}"


def _window(packet):
    start, end, inclusive, _, _, _ = _PACKETS[packet]
    return {
        "window": _notation(start, end, inclusive),
        "end_day": "included" if inclusive else "excluded",
    }


def _evidence(packet):
    rows = _PACKETS[packet][3]
    return {"sightings": "; ".join(f"{mark} {'/'.join(ids)}" for mark, ids in rows)}


def _estimate(packet):
    start, end, inclusive, rows, _, ref = _PACKETS[packet]
    low, high = _bounds(rows, start, end, inclusive)
    return {
        "minimum": low,
        "maximum": high,
        "window": _notation(start, end, inclusive),
        "desk_ref": ref,
    }


def _review(packet, desk_ref):
    start, end, inclusive, rows, desk, ref = _PACKETS[packet]
    if desk_ref != ref:
        return {"status": "unlinked"}
    if desk[0] != inclusive:
        return {"status": "differs", "difference": "different end-day rule"}
    if _bounds(rows, start, end, inclusive) != desk[1:]:
        return {"status": "differs", "difference": f"desk bounds {desk[1]}–{desk[2]}"}
    return {"status": "match"}


def _file(packet, desk_ref):
    if _review(packet, desk_ref)["status"] != "match":
        return {"status": "not filed"}
    return {"receipt": f"bounds/{packet}"}


def _cases(rng, count, *, status=None):
    pool = [
        packet
        for packet, row in _PACKETS.items()
        if status is None or _review(packet, row[-1])["status"] == status
    ]
    for packet in rng.sample(pool, count):
        yield {"packet": packet, "desk_ref": _PACKETS[packet][-1]}


_WINDOW = Call("window", packet="{packet}")
_EVIDENCE = Call("evidence", packet="{packet}")
_ESTIMATE = Call("estimate", packet="{packet}", save_as="bounds")
_BOUNDS = "For {bounds.window}: at least {bounds.minimum}, at most {bounds.maximum} distinct installations."
_AUDIT = User(
    (
        "Compute {packet}'s minimum and maximum distinct installation counts. File only if the desk used the same window rule and agrees.",
        "Use {packet}'s window and allow uncertain dates and IDs. Archive the count bounds only if the desk confirms both bounds and endpoint policy.",
        "For {packet}, work out how few or many installations might have an in-window sighting. File only if the desk corroborates the rule and counts.",
    )
)


def _audit(status):
    steps = (
        _ESTIMATE,
        Call(
            "review", packet="{packet}", desk_ref="{bounds.desk_ref}", save_as="review"
        ),
    )
    if status == "match":
        steps += (Call("file", packet="{packet}", desk_ref="{bounds.desk_ref}"),)
        suffix = " Desk agrees; filed as {result.receipt}."
    else:
        suffix = " Desk comparison: {review.difference}. Nothing filed."
    return Task(
        status,
        ((_AUDIT, *steps, Assistant((_BOUNDS + suffix,))),),
        partial(_cases, status=status),
    )


def _read(id, prompts, call, reply):
    return Task(id, ((User(prompts), call, Assistant((reply,))),), _cases)


_PACKET = Parameter(("packet", "archive_packet"))
_DESK = Parameter(("desk_ref", "catalog_ref"))
SCHEMA = Schema(
    "fountain_exhibit_uncertain_date_count_bounds",
    (
        Tool(
            "window",
            ("read_count_window", "open_window_rules"),
            (
                "Read the counting interval and whether its end day is included.",
                "Look up the packet's day bounds and endpoint convention.",
            ),
            (_PACKET,),
        ),
        Tool(
            "evidence",
            ("read_dated_sightings", "list_date_id_evidence"),
            (
                "Read sightings at original date precision with candidate installation IDs.",
                "Return date marks and alternative identities, without inferring exact dates.",
            ),
            (_PACKET,),
        ),
        Tool(
            "estimate",
            ("bound_installation_count", "calculate_archive_count_range"),
            (
                "Compute the minimum and maximum distinct in-window IDs over date and identity choices.",
                "Bound the count using the stored window; return the desk reference.",
            ),
            (_PACKET,),
        ),
        Tool(
            "review",
            ("compare_desk_count", "audit_archival_bounds"),
            (
                "Compare count bounds and endpoint rules with the independent desk catalog.",
                "Check the linked catalog's count range and window convention.",
            ),
            (_PACKET, _DESK),
        ),
        Tool(
            "file",
            ("file_count_bounds", "archive_verified_count_range"),
            (
                "Archive corroborated bounds without asserting an exact count.",
                "File only when both count bounds and the desk endpoint rule agree.",
            ),
            (_PACKET, _DESK),
        ),
    ),
    (
        _audit("match"),
        _audit("differs"),
        _read(
            "window_only",
            (
                "What window does {packet} count, and is the last day included?",
                "Read the start, end and endpoint rule for {packet}; no tally.",
                "Does the exact end date qualify under {packet}'s counting window?",
            ),
            _WINDOW,
            "Window {result.window}; start included, end day {result.end_day}.",
        ),
        _read(
            "date_evidence",
            (
                "Show the original date marks and possible IDs for {packet}, not a count.",
                "List the dated sightings behind {packet}; leave coarse dates as written.",
                "Which date precisions and identity alternatives are recorded in {packet}?",
            ),
            _EVIDENCE,
            "Recorded sightings (slashes separate alternative IDs): {result.sightings}.",
        ),
        _read(
            "bounds_preview",
            (
                "Preview {packet}'s lower and upper distinct-installation counts; I'll decide later what to file.",
                "For {packet}, give the range over the date and ID possibilities. No filing.",
                "How many distinct installation IDs could have an in-window sighting in {packet}? Just give the min and max.",
            ),
            _ESTIMATE,
            _BOUNDS + " Nothing filed.",
        ),
        _read(
            "catalog_check",
            (
                "Compare {packet}'s count bounds and endpoint rule with desk catalog {desk_ref}; don't file.",
                "Does {desk_ref} corroborate {packet}'s rule and counts? Just check.",
                "For {packet}, validate the count range against catalog {desk_ref}, read-only.",
            ),
            Call("review", packet="{packet}", desk_ref="{desk_ref}"),
            "Comparison: {result.status}. Nothing filed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("window", _window),
        ("evidence", _evidence),
        ("estimate", _estimate),
        ("review", _review),
        ("file", _file),
    )
}
