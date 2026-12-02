"""Calculate documented area-days in a fictional seven-day clerk packet."""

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


DAYS = range(7)


def _records():
    rng = Random(441889)
    for ref in rng.sample(range(1000, 9900), 384):
        height = rng.randint(1, 4)
        x = rng.randrange(7)
        end = rng.randint(3, 7)
        y = x + rng.randint(-1, 6)
        z = y + rng.randint(-3, 5)
        rows = (
            (x, x + rng.randint(3, 8), rng.randrange(3), end),
            (y, y + rng.randint(2, 7), rng.randint(1, 4), rng.randint(5, 7)),
            (z, z + rng.randint(2, 6), rng.randrange(4), rng.randint(4, 7)),
        )
        receipt_end = min(7, max(3, end + rng.choice((0, 0, 0, -1, 1))))
        receipt = ((*rows[0][:3], receipt_end), rows[1], rows[2])
        if rng.randrange(3) != 0:
            # Omit one edge or day bound while retaining the other evidence.
            field = rng.choice((0, 1, 2, 3))
            last = rows[2]
            rows = (*rows[:2], (*last[:field], None, *last[field + 1 :]))
            if rng.randrange(5) != 0:
                receipt = (*receipt[:2], rows[2])
        yield str(ref), (height, rows, receipt)


RECORDS = dict(_records())


def _documented_area(height, rows, day):
    spans = sorted((x0, x1) for x0, x1, first, end in rows if first <= day < end)
    width = 0
    covered_to = None
    for left, right in spans:
        start = left if covered_to is None else max(left, covered_to)
        if right > start:
            width += right - start
            covered_to = right
    return height * width


def _totals(height, rows):
    complete = [row for row in rows if None not in row]
    return sum(_documented_area(height, complete, day) for day in DAYS), len(
        rows
    ) - len(complete)


def source(packet):
    height, rows, _ = RECORDS[packet]
    lines = []
    for row in rows:
        a, b, first, end = ("?" if bound is None else str(bound) for bound in row)
        lines.append(f"{a}:{b} @ {first}:{end}")
    return {"height": height, "rows": "; ".join(lines)}


def total(packet):
    height, rows, _ = RECORDS[packet]
    area, missing = _totals(height, rows)
    return {"area_days": area, "missing": missing}


def slice_area(packet, day):
    height, rows, _ = RECORDS[packet]
    day = int(day)
    complete = [row for row in rows if None not in row]
    possibly_active = sum(
        None in row
        and (row[2] is None or row[2] <= day)
        and (row[3] is None or day < row[3])
        for row in rows
    )
    return {
        "area": _documented_area(height, complete, day),
        "possibly_active": possibly_active,
    }


def compare(packet, area_days, missing):
    height, _, receipt = RECORDS[packet]
    copy_area, copy_missing = _totals(height, receipt)
    agrees = (str(copy_area), str(copy_missing)) == (area_days, missing)
    return {
        "copy_area_days": copy_area,
        "copy_missing": copy_missing,
        "finding": "match" if agrees else "mismatch",
    }


def preview(packet, area_days, missing):
    reading = total(packet)
    if (area_days, missing) != (str(reading["area_days"]), str(reading["missing"])):
        return {"note": "withheld: stale figures"}
    return {
        "note": f"{packet}: {area_days} documented area-days; incomplete rows omitted: {missing}"
    }


def cases(rng, count):
    for packet in rng.choices(tuple(RECORDS), k=count):
        yield {"packet": packet, "day": str(rng.choice(DAYS))}


PACKET = Parameter(("packet", "weekly_ref"))
TOTAL_ARGS = (
    PACKET,
    Parameter(("area_days", "documented_total")),
    Parameter(("missing", "incomplete_count")),
)
TOTAL_REQUEST = User(
    (
        "For packet {packet}, total the documented weekly area-days. Don't guess omitted bounds.",
        "How much area-time does {packet} actually document? Count same-day overlap once and flag incomplete rows.",
        "Give me the area-days from complete entries in {packet}, net of duplicate coverage on each day.",
    )
)
TOTAL = Call("total", save_as="weekly", packet="{packet}")
TOTAL_REPLY = Assistant(
    (
        "Documented area-days: {weekly.area_days}. Incomplete rows omitted: {weekly.missing}.",
    )
)
SCHEMA = Schema(
    id="campus_poster_corridor_permission_time_slice_area",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_permission_rows", "raw_weekly_bounds"),
            (
                "Read raw strip bounds and half-open day ranges.",
                "Read filed spatial and day limits, including blanks.",
            ),
            (PACKET,),
        ),
        Tool(
            "total",
            ("weekly_area_days", "documented_area_time"),
            (
                "Sum daily union areas from complete rows only.",
                "Return documented area-days and incomplete row count.",
            ),
            (PACKET,),
        ),
        Tool(
            "slice_area",
            ("area_on_day", "daily_permission_slice"),
            (
                "Compute documented union area and count possibly active incomplete rows (day 0–6).",
                "Return a day's documented area and the count of incomplete rows that could be active.",
            ),
            (PACKET, Parameter(("day", "day_index"))),
        ),
        Tool(
            "compare",
            ("compare_area_receipt", "audit_week_total"),
            (
                "Compare documented total and incomplete count to a separate receipt.",
                "Audit the weekly figures against an independent transcription.",
            ),
            TOTAL_ARGS,
        ),
        Tool(
            "preview",
            ("preview_week_note", "render_area_days_draft"),
            (
                "Render an unfiled note with the documented figures.",
                "Preview a clerk note; never publish.",
            ),
            TOTAL_ARGS,
        ),
    ),
    tasks=(
        Task("documented_total", ((TOTAL_REQUEST, TOTAL, TOTAL_REPLY),), cases),
        Task(
            "on_one_day",
            (
                (
                    User(
                        (
                            "For {packet}, what's the documented area on day {day} alone? Count incomplete rows that could be active that day.",
                            "Give me the day {day} union area in {packet} and the number of incomplete rows that might be in effect that day.",
                            "On day {day} in packet {packet}, report documented coverage and how many incomplete entries might be active, even if they overlap.",
                        )
                    ),
                    Call("slice_area", packet="{packet}", day="{day}"),
                    Assistant(
                        (
                            "Day {day}: {result.area} documented square units. Possibly active incomplete rows: {result.possibly_active}. This count doesn't measure added area.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "receipt_check",
            (
                (
                    User(
                        (
                            "Do the documented area-days and incomplete-row count in {packet} agree with the separate receipt?",
                            "Audit packet {packet}: compare the weekly total and number of omitted rows to the independent transcription.",
                            "Check the other clerk's receipt for {packet} against our documented area-days and blank-row count.",
                        )
                    ),
                    TOTAL,
                    Call(
                        "compare",
                        packet="{packet}",
                        area_days="{weekly.area_days}",
                        missing="{weekly.missing}",
                    ),
                    Assistant(
                        (
                            "{result.finding}: packet {weekly.area_days} area-days / {weekly.missing} incomplete; receipt {result.copy_area_days} / {result.copy_missing}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "authorized_preview",
            (
                (
                    TOTAL_REQUEST,
                    TOTAL,
                    TOTAL_REPLY,
                    User(
                        (
                            "Now preview a clerk note with both figures. Don't file it.",
                            "Show those figures as an unfiled draft for the same packet.",
                            "I'd like a preview using the total and omitted count you found. No changes to the packet.",
                        )
                    ),
                    Call(
                        "preview",
                        packet="{packet}",
                        area_days="{weekly.area_days}",
                        missing="{weekly.missing}",
                    ),
                    Assistant(("Unfiled preview: {result.note}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_not_fill",
            (
                (
                    User(
                        (
                            "Pull the filed bounds on {packet}. The missing limits haven't been signed off, so leave the rows alone.",
                            "Read the original strips and days for {packet}; don't complete any blanks.",
                            "Show the recorded height and ranges in {packet}, with no corrections while signoff is pending.",
                        )
                    ),
                    Call("source", packet="{packet}"),
                    Assistant(
                        (
                            "Height {result.height}; x-range @ day-range (ends excluded): {result.rows}. No edits.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, source),
    "total": (direct_case, total),
    "slice_area": (direct_case, slice_area),
    "compare": (direct_case, compare),
    "preview": (direct_case, preview),
}
