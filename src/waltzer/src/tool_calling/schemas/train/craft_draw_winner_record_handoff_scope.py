"""Compare already recorded free-event results and preview a private anonymized handoff."""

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

_CATEGORIES = ("paper", "fiber", "clay", "print")
_AUDIENCES = ("floor crew", "desk leads", "display team")


def _fixtures():
    rng = Random(431704)
    codes = iter(rng.sample(range(1000, 10000), 2000))
    for _ in range(400):
        event, signed, witness, scope, review = (str(next(codes)) for _ in range(5))
        categories = rng.sample(_CATEGORIES, 3)
        first_codes = rng.sample(range(10, 100), len(categories) * 2)
        signed_rows = {}
        witness_rows = {}
        for i, cat in enumerate(categories):
            original, amendment = f"X{first_codes[2 * i]}", f"X{first_codes[2 * i + 1]}"
            submitted = (amendment, 2) if rng.randrange(3) == 0 else (original, 1)
            seen = rng.choice(
                (
                    submitted,
                    submitted,
                    submitted,
                    (original, 1),
                    (submitted[0], 3),
                    None,
                )
            )
            signed_rows[cat] = submitted
            if seen is not None:
                witness_rows[cat] = seen
        allowed_audience = rng.choice((*_AUDIENCES, *_AUDIENCES, "none"))
        allowed_categories = tuple(rng.sample(categories, rng.randint(1, 3)))
        yield (
            event,
            signed,
            witness,
            scope,
            review,
            signed_rows,
            witness_rows,
            allowed_audience,
            allowed_categories,
        )


_EVENTS = {}
_SIGNED = {}
_WITNESSES = {}
_SCOPES = {}
_REVIEWS = {}
_REVIEW_REFS = {}
for (
    _event,
    _signed,
    _witness,
    _scope,
    _review,
    _signed_rows,
    _witness_rows,
    _audience,
    _categories,
) in _fixtures():
    _EVENTS[_event] = {"signed": _signed, "witness": _witness, "scope": _scope}
    _SIGNED[_signed] = _signed_rows
    _WITNESSES[_witness] = _witness_rows
    _SCOPES[_scope] = _signed, _witness, _audience, _categories
    _REVIEWS[_review] = _signed, _witness
    _REVIEW_REFS[_signed, _witness] = _review


def _labels(labels):
    return ", ".join(sorted(labels)) or "none"


def _lines(rows):
    return (
        "; ".join(
            f"{cat} {recipient} r{revision}"
            for cat, (recipient, revision) in rows.items()
        )
        or "none"
    )


def _index(event):
    refs = _EVENTS[event]
    _, _, audience, categories = _SCOPES[refs["scope"]]
    return {
        **refs,
        "audience": audience,
        "categories": _labels(categories) if audience != "none" else "none",
    }


def _signed(signed):
    return _lines(_SIGNED[signed])


def _witness(witness):
    return _lines(_WITNESSES[witness])


def _separate(signed, witness):
    signed_rows, observed = _SIGNED[signed], _WITNESSES[witness]
    agreed = {cat for cat, line in signed_rows.items() if observed.get(cat) == line}
    return agreed, (signed_rows.keys() | observed.keys()) - agreed


def _reconcile(signed, witness):
    agreed, unsettled = _separate(signed, witness)
    return {
        "review": _REVIEW_REFS[signed, witness],
        "agreed": _labels(agreed),
        "unsettled": _labels(unsettled),
    }


def _preview(scope, review, audience):
    signed, witness, allowed, categories = _SCOPES[scope]
    if (
        audience == "none"
        or audience != allowed
        or _REVIEWS[review] != (signed, witness)
    ):
        return "Scope does not authorize this preview."
    agreed, _ = _separate(signed, witness)
    eligible = agreed.intersection(categories)
    if not eligible:
        return "No confirmed results in the approved categories."
    return f"Confirmed results in scope: {_labels(eligible)} ({len(eligible)} total)."


def _cases(rng, count, *, cleared=None):
    events = [
        event
        for event, refs in _EVENTS.items()
        if cleared is not True or _SCOPES[refs["scope"]][2] != "none"
    ]
    for event in rng.sample(events, count):
        refs = _EVENTS[event]
        allowed = _SCOPES[refs["scope"]][2]
        audience = (
            allowed
            if cleared is True
            else rng.choice(tuple(a for a in _AUDIENCES if a != allowed))
        )
        yield {"event": event, **refs, "audience": audience}


EVENT = Parameter(("event", "fair_ref"))
SIGNED = Parameter(("signed", "result_sheet"))
WITNESS = Parameter(("witness", "witness_log"))
INDEX = Call("index", event="{event}", save_as="files")
DRAFT = User(
    (
        "For free fair {event}, if the scope clears {audience}, make a mock handoff with only confirmed categories in scope. No IDs or publication. Otherwise tell me it's blocked.",
        "I'd like a private draft preview for {audience} at free event {event}, only if the scope allows them. Include corroborated categories only, no identifiers or posting.",
        "Check free fair {event}'s scope for {audience}. Only if cleared, preview the handoff from agreed in-scope results without identifiers. Don't publish anything.",
    )
)
RECONCILE = Call(
    "reconcile", signed="{files.signed}", witness="{files.witness}", save_as="checked"
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("index", _index),
        ("signed", _signed),
        ("witness", _witness),
        ("reconcile", _reconcile),
        ("preview", _preview),
    )
}
SCHEMA = Schema(
    "craft_draw_winner_record_handoff_scope",
    (
        Tool(
            "index",
            ("read_handoff_scope", "find_free_event_result_files"),
            (
                "Find the two result sources and read the approved audience and categories.",
                "Inspect a free event's private handoff scope and linked result refs.",
            ),
            (EVENT,),
        ),
        Tool(
            "signed",
            ("read_signed_results", "transcribe_result_sheet"),
            (
                "Read category, synthetic recipient code, and revision on the signed sheet.",
                "Show recorded signed claims without corroborating them.",
            ),
            (SIGNED,),
        ),
        Tool(
            "witness",
            ("read_witness_record", "transcribe_observed_results"),
            (
                "Read the independent witness's category, recipient code, and revision.",
                "Show what the separate witness log actually recorded.",
            ),
            (WITNESS,),
        ),
        Tool(
            "reconcile",
            ("reconcile_documented_results", "compare_signed_and_witness"),
            (
                "Compare recipient and revision across the two sources; return a review ref.",
                "Identify agreed and unsettled categories from both result sources.",
            ),
            (SIGNED, WITNESS),
        ),
        Tool(
            "preview",
            ("preview_private_handoff", "draft_anonymous_result_summary"),
            (
                "Mock a private draft from a matching review and scope; never publish.",
                "Preview only authorized categories that agree in both files, with no IDs.",
            ),
            (
                Parameter(("scope", "clearance_ref")),
                Parameter(("review", "comparison_ref")),
                Parameter(("audience", "recipient_group")),
            ),
        ),
    ),
    (
        Task(
            "inspect_scope_without_audience",
            (
                (
                    User(
                        (
                            "There's talk of a result handoff for free fair {event}, but no named audience. What scope is on file? Don't draft yet.",
                            "Read the audience and category limits for {event}. I haven't picked who this is for; don't make a handoff.",
                            "For free event {event}, just look up the filed handoff scope. We don't have a recipient or approval to draft.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "Approved audience: {files.audience}. Categories: {files.categories}. No draft was made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe_signed_claims",
            (
                (
                    User(
                        (
                            "For internal checking, transcribe signed sheet {signed}, with category, synthetic code and revision. Don't treat it as verified.",
                            "Read exactly what's on signed free-event results sheet {signed}. I need the codes and revisions, not the witness comparison.",
                            "Which claims are recorded on signed sheet {signed}? List the category, local placeholder code, and revision as written.",
                        )
                    ),
                    Call("signed", signed="{signed}"),
                    Assistant(("Signed sheet: {result}. Not cross-checked.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "transcribe_witness_claims",
            (
                (
                    User(
                        (
                            "What did witness log {witness} record on its own? Give me the category, placeholder code and revision for internal review.",
                            "Read the free-event witness notes in {witness}; I want its actual codes and revisions, without filling gaps from the signed sheet.",
                            "Transcribe just the witness record {witness}, category, synthetic code and revision. No handoff.",
                        )
                    ),
                    Call("witness", witness="{witness}"),
                    Assistant(("Witness log: {result}. Not cross-checked.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_sources",
            (
                (
                    User(
                        (
                            "Compare signed sheet {signed} with witness log {witness}. Which categories agree on code and revision, and which are unsettled? No draft.",
                            "Reconcile the existing free-event records {signed} (signed) and {witness} (witness). Flag missing or differing claims by category.",
                            "Do signed results {signed} and witness notes {witness} corroborate each other? Give agreed and unsettled categories, not codes.",
                        )
                    ),
                    Call("reconcile", signed="{signed}", witness="{witness}"),
                    Assistant(
                        (
                            "Agreed: {result.agreed}. Unsettled: {result.unsettled}. No results were changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_cleared_handoff",
            (
                (
                    DRAFT,
                    INDEX,
                    RECONCILE,
                    Call(
                        "preview",
                        scope="{files.scope}",
                        review="{checked.review}",
                        audience="{audience}",
                    ),
                    Assistant(("Mock handoff: {result} Nothing was published.",)),
                ),
            ),
            partial(_cases, cleared=True),
        ),
        Task(
            "withhold_uncleared_handoff",
            (
                (
                    DRAFT,
                    INDEX,
                    Assistant(
                        (
                            "The filed audience is {files.audience}, not {audience}. I did not draft or publish a handoff.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
