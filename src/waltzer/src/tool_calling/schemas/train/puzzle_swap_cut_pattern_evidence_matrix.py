"""Compare loose jigsaw lots using documents, not the picture on the box."""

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
    """Seed intake cards, manufacturer records, and image indexes independently of their IDs."""
    rng = Random(28463)
    refs = iter(rng.sample(range(10000, 99000), 800))
    cards, dockets, cases = {}, {}, []
    for _ in range(400):
        intake, docket = (f"{next(refs):05}" for _ in range(2))
        title = rng.choice(
            ("Glass Bay", "Blue Orchard", "High Ferry", "Salt Garden", "June Parade")
        )
        columns = (
            ("Plover", "Bracken", "Sunmill", "Harbor"),
            ("linen", "studio", "archive", "travel"),
            ("grid K", "ribbon R", "grid Q", "wave V"),
        )
        target = tuple(rng.choice(values) for values in columns)
        maker, edition, _ = target
        alternate = tuple(
            rng.choice(tuple(other for other in values if other != value))
            for value, values in zip(target, columns, strict=True)
        )
        changes = rng.choice(((), (), (0,), (1,), (2,), (0, 2), (1,), (2,)))
        factory = tuple(alternate[i] if i in changes else target[i] for i in range(3))
        if rng.random() < 0.22:
            missing = rng.randrange(3)
            factory = tuple(
                None if i == missing else value for i, value in enumerate(factory)
            )
        # The art archive and the handwritten carton note are not maker records.
        same_art = rng.random() < 0.8
        print_id, other_print = (f"P{n}" for n in rng.sample(range(100, 1000), 2))
        donor_print = print_id if same_art else other_print
        carton = rng.choice((target, alternate, (maker, None, None)))
        shelves = rng.sample(("North", "East", "West", "Loft", "Annex", "Hall"), 3)
        shelf_docs = list(
            zip(
                shelves,
                (
                    factory,
                    target if rng.random() < 0.6 else alternate,
                    (maker, edition, None),
                ),
                strict=True,
            )
        )
        rng.shuffle(shelf_docs)
        cards[intake] = (
            docket,
            title,
            print_id,
            donor_print,
            carton,
            target,
            shelf_docs,
        )
        dockets[docket] = (target, factory)
        cases.append({"intake": intake, "docket": docket})
    return cards, dockets, cases


CARDS, DOCKETS, CASES = _fixtures()


def _describe(fields):
    """Render the same document columns in the same order."""
    return " / ".join(value or "unlisted" for value in fields)


def _status(target, factory):
    """A known disagreement rules out compatibility; missing data cannot establish it."""
    conflicts = [
        name
        for name, expected, actual in zip(
            ("maker", "edition", "cut"), target, factory, strict=True
        )
        if actual is not None and expected != actual
    ]
    if conflicts:
        verb = "differs" if len(conflicts) == 1 else "differ"
        return f"Incompatible on paper: {', '.join(conflicts)} {verb}"
    if None in factory:
        return "Unresolved: maker documentation is incomplete"
    return "Compatible on paper: maker, edition and cut agree; no fit test"


def _intake(intake):
    """Find the maker docket and the separate box-art comparison on the card."""
    docket, _, target_print, donor_print, *_ = CARDS[intake]
    return {
        "docket": docket,
        "box_art": "same image" if target_print == donor_print else "different images",
    }


def _compare(docket):
    """Compare the recipient's archived spec against the donor's factory record."""
    target, factory = DOCKETS[docket]
    return {
        "target": _describe(target),
        "maker_record": _describe(factory),
        "finding": _status(target, factory),
    }


def _art(intake):
    """Compare artwork archive identifiers without making a fit claim."""
    _, title, target, donor, *_ = CARDS[intake]
    comparison = "same image" if target == donor else "different images"
    return {"art": f"{title}: target {target}, donor {donor} ({comparison})"}


def _carton(intake):
    """Transcribe the carton note without elevating it to factory evidence."""
    return {"label": _describe(CARDS[intake][4])}


def _alternatives(intake):
    """Filter shelf stock by the recipient spec and independent factory records."""
    _, _, _, _, _, target, records = CARDS[intake]
    return {
        "eligible": ", ".join(shelf for shelf, factory in records if factory == target)
        or "none"
    }


def _cases(rng, count):
    """Draw overlapping intake records regardless of the requested source."""
    return rng.sample(CASES, count)


def _task(task_id, prompts, reply, *calls):
    """Create a task with a distinct document request."""
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


INTAKE = Parameter(("intake", "card_ref"))
DOCKET = Parameter(("docket", "file_ref"))
SCHEMA = Schema(
    id="puzzle_swap_cut_pattern_evidence_matrix",
    tools=(
        Tool(
            "intake",
            ("open_piece_intake", "find_cut_docket"),
            (
                "Find the maker comparison file for an intake card.",
                "Locate the sizing docket linked to an intake.",
            ),
            (INTAKE,),
        ),
        Tool(
            "compare",
            ("compare_factory_specs", "read_cut_matrix"),
            (
                "Compare archived target and donor factory maker, edition and cut.",
                "Read the docket's documentary compatibility evidence.",
            ),
            (DOCKET,),
        ),
        Tool(
            "art",
            ("compare_box_images", "read_art_prints"),
            (
                "Compare the two archived box prints.",
                "Read title and artwork IDs, not cut specifications.",
            ),
            (INTAKE,),
        ),
        Tool(
            "carton",
            ("read_carton_note", "transcribe_donor_label"),
            (
                "Read what the donor carton label says.",
                "Transcribe the intake label, which is not a factory spec.",
            ),
            (INTAKE,),
        ),
        Tool(
            "alternatives",
            ("find_matching_shelves", "list_cut_candidates"),
            (
                "List shelf lots matching the target's documented spec.",
                "Find shelf stock with matching maker, edition and cut records.",
            ),
            (INTAKE,),
        ),
    ),
    tasks=(
        _task(
            "decide_from_intake",
            (
                "For intake {intake}, could the donor lot replace pieces on paper? Judge maker, edition and cut, not the picture.",
                "Follow intake {intake} to the maker paperwork. Are the lots documented as compatible? Don't arrange a swap.",
                "For card {intake}, compare the target spec with the donor's factory record. Is compatibility established?",
            ),
            "{matrix.finding}. Target: {matrix.target}; maker record: {matrix.maker_record}. Box art does not establish fit.",
            Call("intake", intake="{intake}"),
            Call("compare", save_as="matrix", docket="{result.docket}"),
        ),
        _task(
            "inspect_factory_file",
            (
                "I already have maker docket {docket}. Give me both spec rows in maker, edition, cut order.",
                "Read the documented target and donor specs straight from file {docket}.",
                "What are the two factory comparison rows on docket {docket}? I need the source values.",
            ),
            "Target: {result.target}. Donor maker record: {result.maker_record}.",
            Call("compare", docket="{docket}"),
        ),
        _task(
            "identify_artwork",
            (
                "Do both boxes in intake {intake} use the same archived print? Artwork only.",
                "Compare the artwork IDs for card {intake}. This is for the photo index, not a fit check.",
                "Pull the target and donor print references for intake {intake}; leave the cut question open.",
            ),
            "{result.art}. Artwork does not establish fit.",
            Call("art", intake="{intake}"),
        ),
        _task(
            "transcribe_before_listing",
            (
                "I'm missing the edition. For {intake} read the carton note, but don't change or post a listing.",
                "Before I draft a listing for card {intake}, tell me exactly what the donor label records. Don't fill in gaps.",
                "Just transcribe the donor's carton specs for {intake}. I haven't authorized any listing changes.",
            ),
            "Carton note (maker / edition / cut): {result.label}. No listing changed.",
            Call("carton", intake="{intake}"),
        ),
        _task(
            "find_documented_shelf_stock",
            (
                "Which shelf lots could serve as alternatives for intake {intake}, based on all three documented specs?",
                "Find shelf stock with the target maker, edition and cut for {intake}. No reservations.",
                "For intake {intake}, shortlist paper matches from the shelves, not picture matches.",
            ),
            "Documented shelf candidates: {result.eligible}.",
            Call("alternatives", intake="{intake}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "intake": (direct_case, _intake),
    "compare": (direct_case, _compare),
    "art": (direct_case, _art),
    "carton": (direct_case, _carton),
    "alternatives": (direct_case, _alternatives),
}
