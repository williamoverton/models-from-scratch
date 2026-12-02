"""Assess a scoped content-note claim without turning tentative notes into facts."""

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

SCOPES = ("reading", "discussion", "slides")
ELEMENTS = (
    "raised voices",
    "pet loss",
    "a river rescue",
    "flashing images",
    "a storm",
    "bereavement",
    "a house fire",
    "hospital scenes",
)


def _row(scope, direction, element):
    return f"{scope}/{direction}/{element}"


def _evidence_files():
    rng = Random(27031)
    records = {}
    for serial in rng.sample(range(1000, 9999), 600):
        scope, other_scope = rng.sample(SCOPES, 2)
        element, other_element = rng.sample(ELEMENTS, 2)
        direction = rng.choice(("yes", "no"))
        opposite = "no" if direction == "yes" else "yes"
        claim, contrary = (
            _row(scope, direction, element),
            _row(scope, opposite, element),
        )
        mismatch = _row(other_scope, rng.choice(("yes", "no")), element)
        mode = rng.randrange(11)
        synopsis = {
            0: claim,
            1: claim,
            2: contrary,
            3: contrary,
            5: mismatch,
            9: claim,
            10: claim,
        }.get(mode)
        note = {
            1: contrary,
            2: claim,
            4: claim,
            6: contrary,
            7: mismatch,
            9: claim,
            10: mismatch,
        }.get(mode)
        statements = [synopsis] if synopsis else []
        annotations = [note] if note else []
        for rows in (statements, annotations):
            if rng.random() < 0.58:
                rows.append(
                    _row(rng.choice(SCOPES), rng.choice(("yes", "no")), other_element)
                )
            rng.shuffle(rows)
        records[f"P{serial}"] = (
            claim,
            ";".join(statements) or "-",
            ";".join(annotations) or "-",
        )
    return records


FILES = _evidence_files()
KEY = "scope/yes or no/element; - = no entries"


def _cases(rng, count):
    for ref in rng.sample(list(FILES), count):
        yield {"ref": ref}


def _flip(claim):
    scope, direction, element = claim.split("/")
    return _row(scope, "no" if direction == "yes" else "yes", element)


def _claim_cases(rng, count):
    # Two supplied claims can share a program and evidence but differ on one field.
    refs = rng.sample(list(FILES), (count + 1) // 2)
    for index, ref in enumerate(refs):
        filed, synopsis, tentative = FILES[ref]
        explicit = set(synopsis.split(";")) - {"-"}
        notes = set(tentative.split(";")) - {"-"}
        supported = sorted(row for row in explicit - {filed} if _flip(row) not in notes)
        observed = sorted((explicit | notes) - {filed})
        pool = supported or observed
        if pool and rng.random() < 0.85:
            anchor = rng.choice(pool)
        else:
            anchor = rng.choice(
                [
                    _row(part, polarity, subject)
                    for part in SCOPES
                    for polarity in ("yes", "no")
                    for subject in ELEMENTS
                    if _row(part, polarity, subject) != filed
                ]
            )
        scope, direction, element = anchor.split("/")
        one_field_changes = (
            [_flip(anchor)],
            [_row(part, direction, element) for part in SCOPES if part != scope],
            [
                _row(scope, direction, subject)
                for subject in ELEMENTS
                if subject != element
            ],
        )
        contrasts = [
            [row for row in group if row != filed and row not in explicit]
            for group in one_field_changes
        ]
        contrast = rng.choice(rng.choice([group for group in contrasts if group]))
        for claim in (anchor, contrast)[: count - 2 * index]:
            scope, direction, element = claim.split("/")
            yield {
                "ref": ref,
                "claim": claim,
                "scope": scope,
                "verb": "include" if direction == "yes" else "omit",
                "element": element,
            }


def _filed_claim(ref):
    return {"claim": FILES[ref][0], "key": KEY}


def _synopsis(ref):
    return {"synopsis": FILES[ref][1], "key": KEY}


def _notes(ref):
    return {"tentative": FILES[ref][2], "key": KEY}


def _sources(ref):
    return {"synopsis": FILES[ref][1], "tentative": FILES[ref][2], "key": KEY}


def _observations(text, scope, element):
    directions = set()
    elsewhere = set()
    for row in text.split(";"):
        if row == "-":
            continue
        part, direction, subject = row.split("/")
        if subject == element:
            if part == scope:
                directions.add(direction)
            else:
                elsewhere.add(part)
    return directions, elsewhere


def _evaluate(claim, synopsis, tentative):
    scope, direction, element = claim.split("/")
    explicit, other_synopsis = _observations(synopsis, scope, element)
    tentative_directions, other_notes = _observations(tentative, scope, element)
    if len(explicit | tentative_directions) > 1:
        finding = f"The sources conflict about {element} in the {scope}; don't state the claim as settled."
    elif explicit:
        finding = (
            f"The synopsis explicitly supports the claim for the {scope}."
            if direction in explicit
            else f"The synopsis explicitly contradicts the claim for the {scope}."
        )
    elif tentative_directions:
        finding = (
            f"Only a tentative note supports the claim for the {scope}."
            if direction in tentative_directions
            else f"A tentative note points the other way for the {scope}."
        )
        finding += " The synopsis doesn't settle it."
    elif other_synopsis or other_notes:
        other = " or ".join(sorted(other_synopsis | other_notes))
        finding = f"Evidence about {element} concerns the {other}, not the {scope}."
    else:
        finding = f"Neither source addresses {element} in the {scope}; silence doesn't establish presence or absence."
    return {"finding": finding}


REF = Parameter(("ref", "program_code"))
TOOLS = (
    Tool(
        "claim",
        ("read_filed_content_claim", "draft_note_candidate"),
        (
            "Read the filed claim, not its evidence.",
            "Get the proposed content note without evaluating it.",
        ),
        (REF,),
    ),
    Tool(
        "synopsis",
        ("read_program_synopsis", "synopsis_content_evidence"),
        (
            "Read explicit scoped synopsis statements.",
            "Get what the synopsis says, excluding planner notes.",
        ),
        (REF,),
    ),
    Tool(
        "notes",
        ("read_tentative_notes", "planner_content_flags"),
        (
            "Read tentative planner observations.",
            "Get unconfirmed notes by program part.",
        ),
        (REF,),
    ),
    Tool(
        "sources",
        ("read_content_sources", "synopsis_and_tentative_notes"),
        (
            "Get the synopsis and tentative notes as separate sources.",
            "Retrieve both scoped evidence lists.",
        ),
        (REF,),
    ),
    Tool(
        "evaluate",
        ("evaluate_content_claim", "assess_content_note_support"),
        (
            "Compare scope/yes-or-no/element claim with synopsis and tentative notes.",
            "Check support and conflicts for a scope/yes-or-no/element claim using both evidence lists.",
        ),
        (
            Parameter(("claim", "scoped_claim")),
            Parameter(("synopsis", "explicit_evidence")),
            Parameter(("tentative", "planner_notes")),
        ),
    ),
)


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


def _assessment(task, prompts, claim, cases, *prefix):
    return Task(
        task,
        (
            (
                User(prompts),
                *prefix,
                Call("sources", ref="{ref}", save_as="sources"),
                Call(
                    "evaluate",
                    claim=claim,
                    synopsis="{sources.synopsis}",
                    tentative="{sources.tentative}",
                ),
                Assistant(("{result.finding}",)),
            ),
        ),
        cases,
    )


SCHEMA = Schema(
    "reading_room_program_content_note_evidence",
    TOOLS,
    (
        _assessment(
            "review_filed",
            (
                "Is the filed content-note claim for {ref} supported? Compare the synopsis with the tentative notes.",
                "Assess the draft claim for {ref} against both sources and flag any conflict. Don't publish.",
                "Check whether the proposed note already filed for {ref} has evidence in the right part of the program.",
            ),
            "{filed.claim}",
            _cases,
            Call("claim", ref="{ref}", save_as="filed"),
        ),
        _assessment(
            "review_supplied",
            (
                "For {ref}, check this claim against the synopsis and planner notes: the {scope} will {verb} {element}.",
                "Is it supported that the {scope} in {ref} will {verb} {element}? Flag conflicts between the two sources.",
                "Does the evidence for {ref} justify saying its {scope} will {verb} {element}? No publication.",
            ),
            "{claim}",
            _claim_cases,
        ),
        _read(
            "synopsis",
            (
                "What does the synopsis explicitly say for {ref}, by program part? Leave planner notes out.",
                "Show recorded synopsis statements for {ref}; don't infer what's not stated.",
                "Read the synopsis evidence only for {ref}.",
            ),
            "Synopsis (scope/yes or no/element): {result.synopsis}.",
        ),
        _read(
            "notes",
            (
                "What observations are still tentative in the planner notes for {ref}?",
                "Read the unconfirmed notes for {ref}, not the synopsis.",
                "Pull the tentative flags by program part for {ref}.",
            ),
            "Tentative only (scope/yes or no/element): {result.tentative}.",
        ),
        _read(
            "claim",
            (
                "We haven't approved a note for {ref}. What claim has been filed so far?",
                "Read the proposed content claim for {ref}; don't review or publish it yet.",
                "Which wording is being considered for {ref}? I only need the filed claim.",
            ),
            "The proposed claim (scope/yes or no/element) is {result.claim}. It hasn't been evaluated here.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "claim": (direct_case, _filed_claim),
    "synopsis": (direct_case, _synopsis),
    "notes": (direct_case, _notes),
    "sources": (direct_case, _sources),
    "evaluate": (direct_case, _evaluate),
}
