"""Follow a meeting's archived agenda crosswalk without guessing final item IDs."""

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


STATES = ("unique", "split", "absent", "stale_sheet", "stale_id")
TOPICS = (
    "Bike racks",
    "Library hours",
    "Garden tools",
    "Mural plan",
    "Park benches",
    "Market layout",
    "Trail signs",
    "Studio fees",
    "Rain tanks",
    "Music permits",
)


def _fixtures():
    rng = Random(48071)
    states = list(STATES) * 192
    rng.shuffle(states)
    ids = iter(rng.sample(range(0x10000, 0x100000), 7 * len(states)))
    meetings, sheets, filings = {}, {}, {}
    pools = {state: [] for state in STATES}
    for state in states:
        meeting, sheet, revision, older, ref_a, ref_b, retired = (
            f"{next(ids):x}" for _ in range(7)
        )
        heading_a, heading_b = rng.sample(TOPICS, 2)
        draft = f"{rng.randrange(2, 18)}{rng.choice(('', '', 'a', 'b'))}"
        numbers = rng.sample(range(2, 30), 2)
        final = {ref_a: (numbers[0], heading_a), ref_b: (numbers[1], heading_b)}
        marker = {ref: rng.randrange(70, 2800) for ref in final}
        primary, secondary = rng.sample(tuple(final), 2)
        refs = {
            "unique": primary,
            "split": f"{primary},{secondary}",
            "absent": "",
            "stale_sheet": rng.choice(
                (primary, retired, f"{primary},{secondary}", f"{primary},{retired}")
            ),
            "stale_id": retired,
        }[state]
        sheets[sheet] = (draft, older if state == "stale_sheet" else revision, refs)
        filings[revision] = final
        meetings[meeting] = dict(
            sheet=sheet,
            revision=revision,
            draft=draft,
            final=final,
            marker=marker,
            item=ref_a,
            heading=heading_a,
        )
        pools[state].append(meeting)
    return meetings, sheets, filings, pools


MEETINGS, SHEETS, FILINGS, POOLS = _fixtures()


def _cases(rng, count, *, state=None):
    for meeting in rng.sample(POOLS[state] if state else tuple(MEETINGS), count):
        yield {"meeting": meeting, **MEETINGS[meeting]}


def _index(meeting):
    row = MEETINGS[meeting]
    return {"sheet": row["sheet"], "final": row["revision"]}


def _crosswalk(sheet, draft):
    label, edition, refs = SHEETS[sheet]
    return {"edition": edition, "ids": (refs or "none") if label == draft else "none"}


def _final(revision, items):
    final = FILINGS[revision]
    found = []
    missing = []
    for ref in items.split(","):
        if ref in final:
            number, heading = final[ref]
            found.append(f"{number}: {heading} ({ref})")
        else:
            missing.append(ref)
    return {
        "recorded": "; ".join(found) or "none",
        "missing": ",".join(missing) or "none",
    }


def _title(meeting, heading):
    return next(
        (
            ref
            for ref, (_, title) in MEETINGS[meeting]["final"].items()
            if title == heading
        ),
        "none",
    )


def _marker(meeting, item):
    offset = MEETINGS[meeting]["marker"].get(item)
    return (
        {"seconds": offset}
        if offset is not None
        else "No recording marker for that item."
    )


RESOLVE = User(
    (
        "What final recorded item or items did draft item {draft} become in meeting {meeting}? Use that meeting's own crosswalk.",
        "Trace draft {draft} in {meeting} to the recorded agenda. Tell me if the mapping can't be verified.",
        "Follow the index and renumbering for draft item {draft} in meeting {meeting}. Which final items are actually on record?",
    )
)
FINDINGS = {
    "unique": "Draft {draft} maps to one recorded item: {filed.recorded}.",
    "split": "Draft {draft} split into two recorded items: {filed.recorded}.",
    "absent": "The crosswalk for the final edition has no mapping for draft {draft}. I can't name a final item.",
    "stale_sheet": "The sheet targets edition {cross.edition}, not the recorded edition {index.final}. I can't verify its mapping for draft {draft}.",
    "stale_id": "The sheet matches the active edition, but mapped ID {filed.missing} isn't on record in it. Draft {draft} has no verified final item.",
}


def _resolve(state):
    calls = (
        Call("index", meeting="{meeting}", save_as="index"),
        Call("crosswalk", sheet="{index.sheet}", draft="{draft}", save_as="cross"),
    )
    if state in ("unique", "split", "stale_id"):
        calls += (
            Call(
                "final", revision="{index.final}", items="{cross.ids}", save_as="filed"
            ),
        )
    return Task(
        f"trace_{state}",
        ((RESOLVE, *calls, Assistant((FINDINGS[state],))),),
        partial(_cases, state=state),
    )


def _read(tool, prompts, reply, **arguments):
    return Task(
        f"lookup_{tool}",
        ((User(prompts), Call(tool, **arguments), Assistant((reply,))),),
        _cases,
    )


MEETING = Parameter(("meeting", "meeting_id"))
SCHEMA = Schema(
    "meeting_record_agenda_renumber_crosswalk",
    (
        Tool(
            "index",
            ("meeting_archive_index", "read_agenda_packet_refs"),
            (
                "Find the renumbering sheet and recorded agenda edition for a meeting.",
                "Read a meeting's crosswalk and final-edition references.",
            ),
            (MEETING,),
        ),
        Tool(
            "crosswalk",
            ("agenda_renumber_sheet", "read_draft_item_mapping"),
            (
                "Read a draft label's mapped IDs and the edition the sheet targets.",
                "Find final item refs for a draft number on an exact sheet.",
            ),
            (
                Parameter(("sheet", "crosswalk_ref")),
                Parameter(("draft", "draft_number")),
            ),
        ),
        Tool(
            "final",
            ("read_recorded_agenda_items", "lookup_final_item_ids"),
            (
                "Check comma-separated item IDs in a recorded agenda edition.",
                "Read final item numbers and headings by exact IDs, comma separated.",
            ),
            (
                Parameter(("revision", "agenda_edition")),
                Parameter(("items", "item_ids")),
            ),
        ),
        Tool(
            "title",
            ("find_recorded_item_by_title", "lookup_final_heading"),
            (
                "Find an exact heading's item ID in the meeting's final agenda.",
                "Look up a recorded item by its heading, not its draft number.",
            ),
            (MEETING, Parameter(("heading", "exact_title"))),
        ),
        Tool(
            "marker",
            ("recording_item_offset", "read_item_audio_marker"),
            (
                "Read a final item's recording offset in seconds.",
                "Find the audio cue offset for a recorded item.",
            ),
            (MEETING, Parameter(("item", "item_id"))),
        ),
    ),
    (
        *(_resolve(state) for state in STATES),
        _read(
            "index",
            (
                "Give me the final-edition and crosswalk references for meeting {meeting}.",
                "Which renumbering sheet and recorded edition are indexed for {meeting}?",
                "Read just the agenda packet pointers from {meeting}'s archive index.",
            ),
            "Crosswalk sheet {result.sheet}; recorded edition {result.final}.",
            meeting="{meeting}",
        ),
        _read(
            "final",
            (
                "In recorded edition {revision}, what number and heading go with ID {item}?",
                "Read final item {item} straight from edition {revision}; no draft lookup.",
                "Check the recorded entry {item} in final agenda edition {revision}.",
            ),
            "Recorded item: {result.recorded}.",
            revision="{revision}",
            items="{item}",
        ),
        _read(
            "title",
            (
                "Which final item ID in meeting {meeting} is titled {heading}?",
                "Find {heading} by exact recorded heading in {meeting}.",
                "Look up the final agenda ID for the heading {heading} in {meeting}.",
            ),
            "The final item ID for {heading} is {result}.",
            meeting="{meeting}",
            heading="{heading}",
        ),
        _read(
            "marker",
            (
                "Where in meeting {meeting}'s recording does final item {item} start?",
                "Get the audio marker for final item {item} in {meeting}.",
                "Read the recording offset in seconds for {item} in {meeting}.",
            ),
            "Item {item} has a marker at {result.seconds} seconds.",
            meeting="{meeting}",
            item="{item}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "crosswalk": (direct_case, _crosswalk),
    "final": (direct_case, _final),
    "title": (direct_case, _title),
    "marker": (direct_case, _marker),
}
