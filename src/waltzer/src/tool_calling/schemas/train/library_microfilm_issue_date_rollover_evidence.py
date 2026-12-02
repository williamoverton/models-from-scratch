"""Determine possible newspaper years from bounded, sometimes incomplete reel chronology."""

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
    rng = Random(14721)
    records, ledgers = {}, {}
    ids = iter(rng.sample(range(10000, 99999), 1800))
    for _ in range(900):
        reel, item = f"R{next(ids)}", f"D{next(ids)}"
        frame = str(rng.randrange(9, 499))
        start = rng.randrange(1870, 1971)
        month_day = (rng.randint(1, 12), rng.randint(1, 28))
        lower_year = start + rng.randrange(2)
        upper_year = rng.randint(lower_year, start + 2)
        before, after = sorted(
            (
                (lower_year, rng.randint(1, 12), rng.randint(1, 28)),
                (upper_year, rng.randint(1, 12), rng.randint(1, 28)),
            )
        )
        before = rng.choice((before, before, None))
        after = rng.choice((after, after, None))
        records[reel] = (frame, item, month_day, start, before, after)
        candidates = _possible(records[reel])
        if candidates:
            observed = rng.choice(candidates)
        else:
            observed = start, *month_day
        disagreement = observed[0] + rng.choice((-1, 1)), *month_day
        ledgers[item] = rng.choice((observed, observed, disagreement, None))
    return records, ledgers


def _possible(record):
    _, _, month_day, start, before, after = record
    return [
        (year, *month_day)
        for year in range(start, start + 3)
        if (before is None or before <= (year, *month_day))
        and (after is None or (year, *month_day) <= after)
    ]


REELS, LEDGERS = _fixtures()


def _date(value):
    return f"{value[0]}-{value[1]:02d}-{value[2]:02d}" if value else "missing"


def _header(reel, frame):
    recorded_frame, item, (month, day), _, _, _ = REELS[reel]
    if frame != recorded_frame:
        return {"month_day": "missing", "item": "unknown"}
    return {"month_day": f"{month:02d}-{day:02d}", "item": item}


def _dividers(reel, frame):
    recorded_frame, _, _, start, before, after = REELS[reel]
    if frame != recorded_frame:
        before = after = None
    return {
        "catalog_years": f"{start}–{start + 2}",
        "before": _date(before),
        "after": _date(after),
    }


def _ledger(item):
    return {"date": _date(LEDGERS.get(item))}


def _filing(reel, frame, year):
    record = REELS[reel]
    candidates = _possible(record)
    accepted = (
        frame == record[0]
        and len(candidates) == 1
        and candidates[0] == LEDGERS[record[1]]
        and str(candidates[0][0]) == year
    )
    return {"status": "filed" if accepted else "not filed"}


def _catalog(reel):
    _, _, _, start, before, after = REELS[reel]
    return {
        "first_year": start,
        "last_year": start + 2,
        "order": "nondecreasing",
        "dated_dividers": sum(value is not None for value in (before, after)),
    }


def _state(reel):
    record = REELS[reel]
    candidates = _possible(record)
    if not candidates:
        return "inconsistent"
    if len(candidates) > 1:
        return "ambiguous"
    observed = LEDGERS[record[1]]
    if observed is None:
        return "missing"
    return "verified" if observed == candidates[0] else "disagrees"


def _cases(rng, count, *, state=None):
    pool = [reel for reel in REELS if state is None or _state(reel) == state]
    for reel in rng.choices(pool, k=count):
        candidates = _possible(REELS[reel])
        yield {
            "reel": reel,
            "frame": REELS[reel][0],
            "item": REELS[reel][1],
            "years": ", ".join(str(date[0]) for date in candidates),
            "year": candidates[0][0] if len(candidates) == 1 else None,
        }


DATE = User(
    (
        "Infer the year at {reel} frame {frame} from reel order, header and dividers. Keep every possible year; file only a unique date confirmed by the ledger.",
        "What publication years fit frame {frame} on {reel}? Use divider bounds and catalogue years. Only update the year if one date fits and the accession ledger agrees.",
        "Date {reel}/{frame} without guessing across a missing divider. Report the candidates; save the year only if the chronology leaves one date and the separate ledger confirms it.",
    )
)


def _date_task(state, reply):
    trace = (
        DATE,
        Call("header", reel="{reel}", frame="{frame}", save_as="print"),
        Call("dividers", reel="{reel}", frame="{frame}", save_as="limits"),
    )
    if state not in ("inconsistent", "ambiguous"):
        trace += (Call("ledger", item="{print.item}", save_as="accession"),)
    if state == "verified":
        trace += (Call("filing", reel="{reel}", frame="{frame}", year="{year}"),)
    return Task(state, (trace + (Assistant((reply,)),),), partial(_cases, state=state))


def _read(name, variants, answer, **args):
    return Task(
        name, ((User(variants), Call(name, **args), Assistant((answer,))),), _cases
    )


REEL = Parameter(("reel", "reel_ref"))
FRAME = Parameter(("frame", "frame_no"))
SCHEMA = Schema(
    "library_microfilm_issue_date_rollover_evidence",
    (
        Tool(
            "header",
            ("printed_day", "read_issue_header"),
            (
                "Read the printed month-day and accession ID.",
                "Transcribe the frame's header date fragment and item key.",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "dividers",
            ("divider_dates", "frame_date_bounds"),
            (
                "Get catalog years and inclusive dates bracketing a frame in chronological reel order.",
                "Read year coverage and dated dividers before and after a frame; missing gives no bound.",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "ledger",
            ("accession_date", "ledger_issue_date"),
            (
                "Read the independently transcribed date for an accession ID.",
                "Fetch the date from the separate accession ledger.",
            ),
            (Parameter(("item", "accession_id")),),
        ),
        Tool(
            "catalog",
            ("reel_year_scope", "catalogue_chronology"),
            (
                "Describe this reel's year range, ordering rule and dated divider coverage.",
                "Read reel-wide chronology and recorded divider count.",
            ),
            (REEL,),
        ),
        Tool(
            "filing",
            ("file_issue_year", "record_frame_year"),
            (
                "Set the index year only for a corroborated frame date.",
                "File a confirmed publication year for one frame.",
            ),
            (REEL, FRAME, Parameter(("year", "issue_year"))),
        ),
    ),
    (
        _date_task(
            "verified",
            "Only {year} fits the dated bounds and printed day. The accession ledger agrees ({accession.date}); year {result.status}.",
        ),
        _date_task(
            "disagrees",
            "The reel chronology permits only {year}, but the accession ledger says {accession.date}. I didn't file a year.",
        ),
        _date_task(
            "missing",
            "Only {year} fits the reel evidence, but the accession date is missing. I didn't file it.",
        ),
        _date_task(
            "ambiguous",
            "Possible years: {years}. The order and surviving dates don't settle the year, so I didn't file one.",
        ),
        _date_task(
            "inconsistent",
            "No year in the catalog range puts the printed day between the dated dividers. I didn't file a year.",
        ),
        _read(
            "header",
            (
                "Read the printed date fragment on {reel} frame {frame} without inferring a year.",
                "What month and day are actually printed at {reel}/{frame}?",
                "Transcribe the header date as it appears on {reel}, frame {frame}.",
            ),
            "Month-day: {result.month_day}.",
            reel="{reel}",
            frame="{frame}",
        ),
        _read(
            "dividers",
            (
                "Give me the dated divider bounds around frame {frame} on {reel}.",
                "Read the dates of the dividers on either side of {reel}/{frame}; no inferred date.",
                "What before and after divider dates are available at {reel} frame {frame}?",
            ),
            "Before: {result.before}; after: {result.after}; catalog years: {result.catalog_years}.",
            reel="{reel}",
            frame="{frame}",
        ),
        _read(
            "ledger",
            (
                "Look up the independently transcribed publication date for accession {item}.",
                "Transcribe the accession ledger entry for {item}; don't infer the date from the reel.",
                "Is a publication date recorded in the separate ledger for item {item}? Tell me what it says.",
            ),
            "Accession date: {result.date}.",
            item="{item}",
        ),
        _read(
            "catalog",
            (
                "What overall year coverage and ordering does the catalog give for {reel}?",
                "Show the catalog's chronology summary for reel {reel}, not an inferred issue date.",
                "Give me the listed year range, order rule and number of dated dividers on {reel}.",
            ),
            "{result.first_year}–{result.last_year}; {result.order} date order, {result.dated_dividers} dated dividers.",
            reel="{reel}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("header", _header),
        ("dividers", _dividers),
        ("ledger", _ledger),
        ("catalog", _catalog),
        ("filing", _filing),
    )
}
