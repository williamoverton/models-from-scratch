"""Intersect fictional grant terms without treating partial files as clearance."""

import random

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


_BOOKINGS = {}
_TERMS = {}
_EXCEPTIONS = {}
_RECEIPTS = {}


def _populate():
    rng = random.Random(3511)
    keys = iter(map(str, rng.sample(range(1000, 9999), 2048)))
    for _ in range(512):
        booking, primary, rider, exception = (next(keys) for _ in range(4))
        first = rng.randint(4, 17)
        venue = rng.choice(("Orchard", "Beacon", "Pavilion", "Courtyard"))
        format_ = rng.choice(("DCP", "35mm", "Blu-ray"))
        _BOOKINGS[booking] = (first, venue, format_, primary, rider)
        base_formats = rng.choice(
            ((format_,), ("DCP", "35mm", "Blu-ray"), ("DCP", "35mm"))
        )
        _TERMS[primary] = (
            first - rng.randint(0, 2),
            first + rng.randint(2, 4),
            base_formats,
            "none",
        )
        formats = rng.choice(((format_,), (format_, "DCP"), ("stream",), ()))
        start = first + rng.randint(-1, 2)
        end = first + rng.randint(2, 5)
        _TERMS[rider] = (start, end, tuple(dict.fromkeys(formats)), exception)
        exception_venue = rng.choice((venue, "Planetarium", venue, "unknown"))
        _EXCEPTIONS[exception] = (exception_venue, first + 1, first + 2)
        filed = rng.choice((start, start, start - 1, start + 1, None))
        _RECEIPTS[rider] = filed


_populate()


def _booking(booking):
    first, venue, format_, primary, rider = _BOOKINGS[booking]
    return {
        "days": f"June {first}–{first + 4}",
        "venue": venue,
        "format": format_,
        "grant": primary,
        "rider": rider,
    }


def _terms(document):
    start, end, formats, exception = _TERMS[document]
    return {
        "start": start,
        "end": end,
        "formats": ", ".join(formats) or "unknown",
        "exception": exception,
    }


def _exception(schedule):
    venue, start, end = _EXCEPTIONS[schedule]
    return {"venue": venue, "days": f"June {start}–{end}"}


def _receipt(document):
    filed = _RECEIPTS.get(document)
    return {"start": filed if filed is not None else "unrecorded"}


def _intersect(booking, grant, rider):
    first, venue, format_, _, _ = _BOOKINGS[booking]
    primary_start, primary_end, primary_formats, _ = _TERMS[grant]
    rider_start, rider_end, rider_formats, schedule = _TERMS[rider]
    excluded_venue, excluded_start, excluded_end = _EXCEPTIONS[schedule]
    groups = {"covered": [], "excluded": [], "unknown": []}
    for day in range(first, first + 5):
        in_exception = excluded_start <= day <= excluded_end
        if (
            not max(primary_start, rider_start) <= day <= min(primary_end, rider_end)
            or format_ not in primary_formats
            or (rider_formats and format_ not in rider_formats)
            or (in_exception and excluded_venue == venue)
        ):
            groups["excluded"].append(day)
        elif not rider_formats or (in_exception and excluded_venue == "unknown"):
            groups["unknown"].append(day)
        else:
            groups["covered"].append(day)
    return {
        status: ", ".join(map(str, days)) or "none" for status, days in groups.items()
    }


def _cases(rng, count):
    for booking in rng.sample(tuple(_BOOKINGS), count):
        _, _, _, grant, rider = _BOOKINGS[booking]
        document = rng.choice((grant, rider, rider, rider))
        actual = _TERMS[document][0]
        schedule = _TERMS[rider][3]
        filed = _RECEIPTS.get(document)
        finding = (
            "not verified"
            if filed is None
            else "match"
            if filed == actual
            else "disagree"
        )
        yield {
            "booking": booking,
            "rider": rider,
            "schedule": schedule,
            "document": document,
            "finding": finding,
        }


BOOK = Parameter(("booking", "request"))
DOC = Parameter(("document", "terms_ref"))
SCHEDULE = Parameter(("schedule", "exception_ref"))
READ_BOOK = Call("booking", booking="{booking}", save_as="request")
READ_TERMS = Call("terms", document="{rider}", save_as="clause")

SIMULATIONS = {
    "booking": (direct_case, _booking),
    "terms": (direct_case, _terms),
    "exception": (direct_case, _exception),
    "receipt": (direct_case, _receipt),
    "intersect": (direct_case, _intersect),
}

SCHEMA = Schema(
    id="cinema_rights_grant_exclusion_intersection",
    offer_all_tools=True,
    tools=(
        Tool(
            "booking",
            ("read_cinema_request", "booking_scope"),
            (
                "Read the requested dates, venue, format and document refs.",
                "Find screening terms requested by a booking.",
            ),
            (BOOK,),
        ),
        Tool(
            "terms",
            ("read_scope_clause", "grant_document_terms"),
            (
                "Read inclusive June dates, formats and exception ref from one document.",
                "Inspect the scope written in one grant or rider.",
            ),
            (DOC,),
        ),
        Tool(
            "exception",
            ("read_venue_exclusion", "exception_schedule_entry"),
            (
                "Read a venue carve-out and its June dates.",
                "Inspect the venue exclusion in an exception schedule.",
            ),
            (SCHEDULE,),
        ),
        Tool(
            "receipt",
            ("read_counterparty_receipt", "receipt_start_day"),
            (
                "Read the independently received start day for a document.",
                "Look up the intake ledger's start day for a grant document.",
            ),
            (DOC,),
        ),
        Tool(
            "intersect",
            ("intersect_screening_scope", "calculate_booking_coverage"),
            (
                "Classify booked days using the base grant, rider and linked venue exception.",
                "Intersect both documents' date and format limits, less venue exclusions.",
            ),
            (BOOK, Parameter(("grant", "base_ref")), Parameter(("rider", "rider_ref"))),
        ),
    ),
    tasks=(
        Task(
            "assess_scope",
            (
                (
                    User(
                        (
                            "For booking {booking}, classify each requested day against both grant documents and the venue carve-out. Internal review only.",
                            "Which requested days in {booking} are covered, excluded or unresolved after intersecting grant and rider? Include venue exceptions.",
                            "Check fictional evidence for {booking}: intersect the base and rider, apply venue exclusions, and split June days by outcome.",
                        )
                    ),
                    READ_BOOK,
                    Call(
                        "intersect",
                        booking="{booking}",
                        grant="{request.grant}",
                        rider="{request.rider}",
                    ),
                    Assistant(
                        (
                            "June days: covered {result.covered}; excluded {result.excluded}; unresolved {result.unknown}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_request",
            (
                (
                    User(
                        (
                            "What was requested in booking {booking}? No grant review yet.",
                            "Pull the screening specs and document refs for {booking}; don't evaluate coverage.",
                            "Read booking {booking} only. I need dates, venue, format and linked documents.",
                        )
                    ),
                    READ_BOOK,
                    Assistant(
                        (
                            "{request.days}, {request.venue}, {request.format}; grant {request.grant}, rider {request.rider}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_rider",
            (
                (
                    User(
                        (
                            "Read rider {rider} as written; don't assess a booking.",
                            "What dates, formats and schedule ref are recorded on {rider}?",
                            "Show the scope clause of {rider}, keeping missing fields unknown.",
                        )
                    ),
                    READ_TERMS,
                    Assistant(
                        (
                            "June {clause.start}–{clause.end}; formats: {clause.formats}; exception ref {clause.exception}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_carveout",
            (
                (
                    User(
                        (
                            "Read venue carve-out {schedule} only. What does the schedule say?",
                            "What venue and dates are excluded in schedule {schedule}?",
                            "Pull the exception line from {schedule}; don't apply it to a request.",
                        )
                    ),
                    Call("exception", schedule="{schedule}"),
                    Assistant(
                        ("Excluded venue: {result.venue}; dates: {result.days}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_start",
            (
                (
                    User(
                        (
                            "Verify the start day on document {document} against the separate counterparty receipt.",
                            "Compare the clause and intake ledger for {document}. Do their start days agree?",
                            "Check whether the received start day independently confirms document {document}. Don't revise either record.",
                        )
                    ),
                    Call("receipt", document="{document}"),
                    Call("terms", document="{document}", save_as="clause"),
                    Assistant(
                        (
                            "June start day: clause {clause.start}, receipt {result.start}; {finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
