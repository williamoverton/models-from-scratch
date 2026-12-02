"""Resolve fictional postmark dates without turning visible digits into certainty."""

from datetime import date, timedelta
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


SCANS = {}
ISSUES = {}
TRANSCRIPTS = {}
LEGENDS = {}


def _populate():
    rng = Random(5094)
    numbers = rng.sample(range(1000, 9999), 256)
    issue_ids, readings = (
        rng.sample(range(10**8, 10**9), len(numbers)) for _ in range(2)
    )
    windows = rng.sample(range(34 * 13 * 36), len(numbers))
    for n, issue_id, reading, window in zip(
        numbers, issue_ids, readings, windows, strict=True
    ):
        scan, issue, transcript = f"P{n}", f"I{issue_id}", f"T{reading}"
        month_index, duration = divmod(window, 36)
        year_index, day_index = divmod(month_index, 13)
        first = date(1936 + year_index, 2, 7 + day_index)
        last = first + timedelta(days=9 + duration)
        event = first + timedelta(days=rng.randrange(-3, (last - first).days + 1))
        printed = event.isoformat()
        pattern = rng.choice(
            (
                printed[:-1] + "?",
                printed[:-2] + "?" + printed[-1],
                printed[:3] + "?" + printed[4:],
                printed[:8] + "30" if event.month == 2 else printed,
                printed,
            )
        )
        secondary = list(printed)
        if rng.random() < 0.45:
            index = rng.choice(
                tuple(i for i, digit in enumerate(printed) if digit.isdigit())
            )
            secondary[index] = str((int(secondary[index]) + 1) % 10)
        secondary[rng.choice((3, 6, 8, 9))] = "?"
        SCANS[scan] = {"mask": pattern, "issue": issue, "transcript": transcript}
        ISSUES[issue] = {"issued": first.isoformat(), "sealed_on": last.isoformat()}
        TRANSCRIPTS[transcript] = "".join(secondary)
        office = rng.choice(
            ("Otter", "Lime", "Hollow", "Cedar", "Oriole", "Stag", "Fern", "Copper")
        )
        district = rng.choice(
            ("Quay", "Pier", "Bay", "Junction", "Point", "Yard", "Bridge", "North")
        )
        counter = str(rng.randint(1, 24))
        LEGENDS[scan] = {
            "office": f"{office} {district}"
            if rng.random() < 0.85
            else f"… {district}",
            "counter": counter if rng.random() < 0.8 else "obscured",
        }


_populate()


def _read(scan):
    return SCANS[scan]


def _chronology(issue):
    return ISSUES[issue]


def _transcribe(transcript):
    return TRANSCRIPTS[transcript]


def _calendar(mask, earliest, latest):
    start, end = date.fromisoformat(earliest), date.fromisoformat(latest)
    dates = []
    for offset in range((end - start).days + 1):
        candidate = (start + timedelta(days=offset)).isoformat()
        if all(
            wanted == "?" or wanted == actual
            for wanted, actual in zip(mask, candidate, strict=True)
        ):
            dates.append(candidate)
    return {
        "dates": ", ".join(dates) or "none",
        "finding": (
            "No calendar date fits both bounds and visible digits."
            if not dates
            else "One date fits this evidence."
            if len(dates) == 1
            else "The date is unresolved; do not pick one."
        ),
    }


def _cases(rng, count):
    for scan in rng.sample(tuple(SCANS), count):
        row = SCANS[scan]
        bounds = ISSUES[row["issue"]]
        other = TRANSCRIPTS[row["transcript"]]
        positions = [
            pos
            for pos, (left, right) in enumerate(zip(row["mask"], other), 1)
            if left.isdigit() and right.isdigit() and left != right
        ]
        yield {
            "scan": scan,
            **row,
            **bounds,
            "check": "Visible digits conflict at character "
            + ", ".join(map(str, positions))
            + "."
            if positions
            else "Digits visible in both readings agree; obscured digits are not verified.",
        }


SCAN = Parameter(("scan", "strike_ref"))
ISSUE = Parameter(("issue", "issue_ref"))
MASK = Parameter(("mask", "visible_date"))
READ = Call("read", scan="{scan}", save_as="strike")
SOLVE = User(
    (
        "Use {scan}'s visible date digits and its stamp issue and sealed-packet bounds. Which calendar dates remain? Keep ties and don't assign a date if none or several fit.",
        "For postmark {scan}, narrow the date using the actual calendar and the linked chronology. Leave nonunique dates unresolved.",
        "List every surviving date for {scan} from the visible digits and the archive window, not just the likeliest one.",
    )
)
SCHEMA = Schema(
    id="stamp_album_postmark_partial_date_candidates",
    tools=(
        Tool(
            "read",
            ("read_strike_digits", "inspect_cancel_date"),
            (
                "Read visible date digits and evidence links.",
                "Retrieve the image mask and linked archive references.",
            ),
            (SCAN,),
        ),
        Tool(
            "chronology",
            ("read_issue_window", "get_packet_chronology"),
            (
                "Read issue and packet sealing dates for a stamp issue.",
                "Retrieve inclusive archive limits: issue day to packet sealing.",
            ),
            (ISSUE,),
        ),
        Tool(
            "calendar",
            ("intersect_calendar", "list_mask_dates"),
            (
                "List real dates matching a YYYY-MM-DD mask with ? wildcards within inclusive bounds.",
                "Intersect visible ISO date digits with the real calendar and supplied date window.",
            ),
            (
                MASK,
                Parameter(("earliest", "from_day")),
                Parameter(("latest", "through_day")),
            ),
        ),
        Tool(
            "transcribe",
            ("read_second_transcript", "get_blind_date_read"),
            (
                "Read the date mask from a second observer.",
                "Fetch the independently recorded visible date digits.",
            ),
            (Parameter(("transcript", "reading_ref")),),
        ),
        Tool(
            "legend",
            ("read_cancel_legend", "inspect_office_ring"),
            (
                "Read the outer-ring office and counter text without decoding the date.",
                "Get readable office and counter markings on a postmark scan.",
            ),
            (SCAN,),
        ),
    ),
    tasks=(
        Task(
            "date_candidates",
            (
                (
                    SOLVE,
                    READ,
                    Call("chronology", issue="{strike.issue}", save_as="window"),
                    Call(
                        "calendar",
                        mask="{strike.mask}",
                        earliest="{window.issued}",
                        latest="{window.sealed_on}",
                    ),
                    Assistant(("Surviving dates: {result.dates}. {result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_digits",
            (
                (
                    User(
                        (
                            "Read the date mask from {scan} without trying to fill it in.",
                            "Which date digits can you see in {scan}?",
                            "Please transcribe the visible date in {scan}; preserve gaps.",
                        )
                    ),
                    READ,
                    Assistant(
                        ("Visible date mask: {strike.mask} (? means obscured).",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "chronology_only",
            (
                (
                    User(
                        (
                            "What are the archive date bounds for issue {issue}?",
                            "Get {issue}'s first issue day and packet sealing day.",
                            "Look up the chronology attached to stamp issue {issue}, not the cancel date.",
                        )
                    ),
                    Call("chronology", issue="{issue}"),
                    Assistant(
                        (
                            "Issued {result.issued}; the packet was sealed {result.sealed_on}. Both days are included in the archive window.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_digits",
            (
                (
                    User(
                        (
                            "Check whether {scan}'s visible date digits contradict the blind transcription.",
                            "Compare the two readings of {scan}, without treating an obscured digit as a mismatch.",
                            "Do the independent date readings for {scan} disagree on any shared visible digit?",
                        )
                    ),
                    READ,
                    Call("transcribe", transcript="{strike.transcript}"),
                    Assistant(
                        (
                            "Image: {strike.mask}. Independent reading: {result}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "legend_only",
            (
                (
                    User(
                        (
                            "Read the outer-ring office and counter markings of {scan}, not the date.",
                            "Which office and counter can be read from {scan}'s ring?",
                            "For {scan}, report just the office legend and counter, noting anything obscured.",
                        )
                    ),
                    Call("legend", scan="{scan}"),
                    Assistant(
                        (
                            "Outer-ring office: {result.office}. Counter: {result.counter}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)


def _legend(scan):
    return LEGENDS[scan]


SIMULATIONS = {
    "read": (direct_case, _read),
    "chronology": (direct_case, _chronology),
    "calendar": (direct_case, _calendar),
    "transcribe": (direct_case, _transcribe),
    "legend": (direct_case, _legend),
}
