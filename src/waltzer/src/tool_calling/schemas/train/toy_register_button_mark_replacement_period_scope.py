"""Scope toy-button attribution to the photographed component and evidence period."""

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

SLOTS = ("drawer cap", "tally cap", "bell cap", "side key", "top key")
REVISIONS = ("A", "B", "C", "D")
MARKS = ("sunburst", "open ring", "plain dot", "fork", "three bars", "small crown")
OUTCOMES = ("original", "replacement", "partial", "conflict", "outside_scope")


def _fixtures():
    rng = Random(50677)
    keys = iter(rng.sample(range(10000, 99000), 6400))
    outcomes = list(OUTCOMES) * 320
    rng.shuffle(outcomes)
    photos, entries, cards = {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in outcomes:
        photo, entry, toy, alternate = (f"{prefix}{next(keys)}" for prefix in "PETP")
        slot, revision, mark = (
            rng.choice(SLOTS),
            rng.choice(REVISIONS),
            rng.choice(MARKS),
        )
        year = rng.randrange(1958, 1998)
        first, last = year - rng.randrange(3), year + rng.randrange(3)
        altered_mark = rng.choice([value for value in MARKS if value != mark])
        status = (
            rng.choice(("original", "replacement"))
            if outcome in ("conflict", "outside_scope")
            else outcome
        )
        basis = "replacement" if status == "partial" else status
        original = mark if basis == "original" else altered_mark
        logged_slot, logged_rev, linked_photo = slot, revision, photo
        if outcome == "outside_scope":
            mismatch = rng.choice(("slot", "revision", "period", "photo"))
            if mismatch == "slot":
                logged_slot = rng.choice([value for value in SLOTS if value != slot])
            elif mismatch == "revision":
                logged_rev = rng.choice(
                    [value for value in REVISIONS if value != revision]
                )
            elif mismatch == "period":
                first, last = first - 5, last - 5
            else:
                linked_photo = alternate
        if outcome == "conflict" and basis == "original":
            original = altered_mark
        photos[photo] = (slot, revision, year, mark, entry)
        entries[entry] = (
            linked_photo,
            logged_slot,
            logged_rev,
            first,
            last,
            altered_mark if outcome == "conflict" else mark,
            basis,
            "not documented" if outcome == "partial" else original,
        )
        cards[toy] = (
            slot,
            rng.choice(("riveted cap", "snap-fit cap", "one-piece key")),
        )
        pools[outcome].append((photo, toy))
    return photos, entries, cards, pools


PHOTOS, ENTRIES, CARDS, POOLS = _fixtures()


def _image(photo):
    slot, revision, year, mark, entry = PHOTOS[photo]
    return {"slot": slot, "rev": revision, "year": year, "mark": mark, "entry": entry}


def _archive(entry):
    photo, slot, rev, start, end, mark, status, original = ENTRIES[entry]
    return {
        "photo": photo,
        "slot": slot,
        "rev": rev,
        "period": f"{start}–{end}",
        "mark": mark,
        "status": status,
        "original_mark": original,
    }


def _save(photo, entry):
    slot, rev, year, mark, linked_entry = PHOTOS[photo]
    witness, logged_slot, logged_rev, start, end, logged_mark, status, _ = ENTRIES[
        entry
    ]
    if (
        entry != linked_entry
        or (witness, logged_slot, logged_rev, logged_mark) != (photo, slot, rev, mark)
        or not start <= year <= end
    ):
        return {"status": "not recorded"}
    return {"recorded": status}


def _component(toy):
    slot, build = CARDS[toy]
    return {"component": slot, "build": build}


def _date(photo):
    return {"capture_year": PHOTOS[photo][2]}


def _cases(rng, count, *, outcome=None):
    pool = (
        POOLS[outcome]
        if outcome
        else tuple(item for group in POOLS.values() for item in group)
    )
    for photo, toy in rng.sample(pool, count):
        slot, revision, year, _, entry = PHOTOS[photo]
        witness, logged_slot, logged_rev, start, end, *_ = ENTRIES[entry]
        gap = (
            "different photo"
            if witness != photo
            else "different component"
            if slot != logged_slot
            else "different revision"
            if revision != logged_rev
            else "different period"
            if not start <= year <= end
            else "none"
        )
        yield {"photo": photo, "toy": toy, "entry": entry, "gap": gap}


ATTRIBUTE = User(
    (
        "Was the button mark in {photo} original or a replacement? File only an attribution the component archive supports for that image. What was the original mark?",
        "Trace {photo}'s toy mark to the original or a replacement. File that attribution only with matching dated evidence; tell me what we know of the original mark.",
        "Use the service record and photo {photo} to identify the mark's origin. Save it only when both agree on that component and period. Is the original design known?",
    )
)


def _attribute(outcome):
    steps = [
        ATTRIBUTE,
        Call("image", photo="{photo}", save_as="image"),
        Call("archive", entry="{image.entry}", save_as="logged"),
    ]
    if outcome in ("original", "replacement", "partial"):
        steps.append(Call("save", photo="{photo}", entry="{image.entry}"))
    reply = {
        "original": "Recorded the {image.mark} as {result.recorded} for the rev {image.rev} {image.slot} in the {image.year} photo.",
        "replacement": "Recorded the {image.mark} as a {result.recorded} in the {image.year} photo. The original mark was {logged.original_mark}.",
        "partial": "Recorded the {image.mark} as a {result.recorded} in the {image.year} photo. The original design isn't documented.",
        "conflict": "The photo shows {image.mark}, but its service entry says {logged.mark}. I didn't file an attribution or infer the original mark from this conflict.",
        "outside_scope": "The photo shows {image.mark}, but the archive entry covers a {gap}. Attribution and original design remain unconfirmed; nothing recorded.",
    }[outcome]
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


PHOTO = Parameter(("photo", "image_ref"))
ENTRY = Parameter(("entry", "log_ref"))
SCHEMA = Schema(
    id="toy_register_button_mark_replacement_period_scope",
    tools=(
        Tool(
            "image",
            ("read_button_photo", "photo_mark_evidence"),
            (
                "Read a photo's component, revision, and mark.",
                "Inspect the documented toy cap in a photo.",
            ),
            (PHOTO,),
        ),
        Tool(
            "archive",
            ("service_entry", "read_component_history"),
            (
                "Read an independent dated cap entry.",
                "Look up the service record's covered mark and scope.",
            ),
            (ENTRY,),
        ),
        Tool(
            "save",
            ("record_attribution", "file_mark_origin"),
            (
                "Save a photo mark attribution backed by a matching log.",
                "File a toy-only attribution tied to image and entry.",
            ),
            (PHOTO, ENTRY),
        ),
        Tool(
            "component",
            ("toy_part_card", "component_construction"),
            (
                "Read the toy component's construction card.",
                "Look up the button build, not its mark history.",
            ),
            (Parameter(("toy", "object_ref")),),
        ),
        Tool(
            "date",
            ("photo_capture_year", "image_date_only"),
            (
                "Return only the recorded capture year.",
                "Read the image date without inferring part history.",
            ),
            (PHOTO,),
        ),
    ),
    tasks=(
        *(_attribute(outcome) for outcome in OUTCOMES),
        Task(
            "date_only",
            (
                (
                    User(
                        (
                            "What's the capture year for {photo}?",
                            "Date the photo {photo}, not the button.",
                            "Show only the year written in the metadata for {photo}.",
                        )
                    ),
                    Call("date", photo="{photo}"),
                    Assistant(("The recorded capture year is {result.capture_year}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "construction_only",
            (
                (
                    User(
                        (
                            "How is the cap on toy {toy} built?",
                            "What construction is listed for {toy}'s component?",
                            "Read the part card for {toy} without attributing a mark.",
                        )
                    ),
                    Call("component", toy="{toy}"),
                    Assistant(("{result.component}: {result.build}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "entry_only",
            (
                (
                    User(
                        (
                            "What dates does service entry {entry} cover?",
                            "Read the period on {entry} without making a photo attribution.",
                            "Show the date span and revision from {entry}.",
                        )
                    ),
                    Call("archive", entry="{entry}"),
                    Assistant(("Rev {result.rev}, {result.period}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "image": (direct_case, _image),
    "archive": (direct_case, _archive),
    "save": (direct_case, _save),
    "component": (direct_case, _component),
    "date": (direct_case, _date),
}
