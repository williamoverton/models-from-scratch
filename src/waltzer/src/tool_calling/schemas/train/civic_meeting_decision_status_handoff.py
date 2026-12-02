"""Summarize fictional meeting dispositions without making decisions."""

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


LABELS = ("adopted", "deferred", "withdrawn")
DATES = ("June 8", "June 15", "June 22")
JOURNAL_UNAVAILABLE = "Journal entry unavailable."


def _reference(meeting, item):
    rng = Random(f"handoff/reference/{meeting}/{item}")
    return f"J{rng.randrange(1000, 9999)}"


def _event(meeting, entry):
    rng = Random(f"handoff/event/{meeting}/{entry}")
    return rng.choice((*LABELS, "unresolved")), rng.choice(DATES)


def _minutes(meeting, item):
    entry = _reference(meeting, item)
    label, date = _event(meeting, entry)
    rng = Random(f"handoff/minutes/{meeting}/{item}")
    roll = rng.random()
    if roll < 0.15:
        label = "unresolved"
    elif roll < 0.27:
        label = rng.choice(LABELS)
        date = rng.choice(DATES)
    return {
        "entry": entry,
        "label": label,
        "to": date if label == "deferred" else "none",
    }


def _evidence(meeting, entry):
    label, date = _event(meeting, entry)
    rng = Random(f"handoff/journal/{meeting}/{entry}")
    if rng.random() < 0.1:
        label = "unresolved"
    if label == "adopted":
        yes = rng.choice((4, 5, 6, 7))
        note = f"Final main motion carried {yes}–{7 - yes}."
    elif label == "deferred":
        note = f"Motion to defer carried; return {date}."
    elif label == "withdrawn":
        note = "Mover withdrew before a vote; chair accepted."
    else:
        note = rng.choice(
            (
                "Discussion only; no disposition entered.",
                "Final main motion failed; no tracked disposition entered.",
                JOURNAL_UNAVAILABLE,
            )
        )
    return label, date if label == "deferred" else "none", note


def _journal(meeting, entry):
    return {"record": _evidence(meeting, entry)[2]}


def _agenda(meeting, item):
    rng = Random(f"handoff/agenda/{meeting}/{item}")
    return {
        "memo": rng.choice(
            (
                "Recommend adoption",
                "Recommend deferral",
                "Withdrawal requested in advance",
                "Discussion proposed",
            )
        )
    }


def _draft(meeting, item):
    minutes = _minutes(meeting, item)
    label, date, note = _evidence(meeting, minutes["entry"])
    if note == JOURNAL_UNAVAILABLE:
        return {"label": "unresolved", "detail": JOURNAL_UNAVAILABLE}
    if minutes["label"] != label or minutes["to"] != date:
        return {
            "label": "unresolved",
            "detail": "Signed minutes and journal do not agree.",
        }
    if label == "unresolved":
        return {"label": label, "detail": "No supported disposition in the records."}
    detail = {
        "adopted": "Signed action and final passage agree.",
        "deferred": f"Deferral recorded in both sources; return {date}.",
        "withdrawn": "Accepted pre-vote withdrawal recorded in both sources.",
    }
    return {"label": label, "detail": detail[label]}


def _check_handoff(meeting, item, expected):
    # The outgoing desk copy is neither source used by the draft.
    desk = Random(f"handoff/outgoing-copy/{meeting}/{item}").choice(
        (*LABELS, "unresolved", "blank")
    )
    return {"outgoing": desk, "comparison": "match" if desk == expected else "mismatch"}


def _cases(rng, count):
    for _ in range(count):
        yield {
            "meeting": f"M{rng.randrange(10000, 99999)}",
            "item": f"A{rng.randrange(2, 10)}",
        }


MEETING = Parameter(("meeting", "session"))
ITEM = Parameter(("item", "agenda_entry"))
SCOPE = (MEETING, ITEM)
READ_AGENDA = Call("agenda", meeting="{meeting}", item="{item}")
READ_MINUTES = Call("minutes", save_as="minutes", meeting="{meeting}", item="{item}")
DRAFT = Call("draft", save_as="draft", meeting="{meeting}", item="{item}")

SCHEMA = Schema(
    id="civic_meeting_decision_status_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "agenda",
            ("read_agenda_memo", "get_premeeting_recommendation"),
            (
                "Read the agenda recommendation, not an outcome.",
                "Get the premeeting memo for one item.",
            ),
            SCOPE,
        ),
        Tool(
            "minutes",
            ("read_signed_action", "get_minutes_disposition"),
            (
                "Read signed minutes label and cited journal entry.",
                "Get signed action, return date and journal reference.",
            ),
            SCOPE,
        ),
        Tool(
            "journal",
            ("read_motion_journal", "get_procedural_entry"),
            (
                "Read vote or withdrawal evidence at a journal reference.",
                "Inspect the clerk's motion record by cited entry.",
            ),
            (MEETING, Parameter(("entry", "journal_ref"))),
        ),
        Tool(
            "draft",
            ("draft_disposition_label", "assess_handoff_status"),
            (
                "Summarize the supported disposition from signed minutes and journal.",
                "Draft an item status when both records agree; never issue a decision.",
            ),
            SCOPE,
        ),
        Tool(
            "outgoing",
            ("compare_outgoing_status", "check_desk_copy_label"),
            (
                "Compare the independent outgoing label with the expected status.",
                "Read the desk copy's label and report whether it matches.",
            ),
            (*SCOPE, Parameter(("expected", "evidence_label"))),
        ),
    ),
    tasks=(
        Task(
            "read_agenda_recommendation",
            (
                (
                    User(
                        (
                            "What was recommended before {meeting} on {item}? I don't want the decision.",
                            "Fetch the agenda memo for {meeting}/{item}, without looking at outcomes.",
                            "For {item} in {meeting}, read the premeeting recommendation only.",
                        )
                    ),
                    READ_AGENDA,
                    Assistant(
                        (
                            "The agenda memo says: {result.memo}. That's not a recorded disposition.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signed_action",
            (
                (
                    User(
                        (
                            "Show exactly what the signed minutes say for {meeting} item {item} and their citation.",
                            "Read the signed disposition and journal reference at {meeting}/{item}; no synthesis.",
                            "For {item} of {meeting}, I need the minutes label, return date, and cited entry.",
                        )
                    ),
                    READ_MINUTES,
                    Assistant(
                        (
                            "Signed label: {minutes.label}; return date: {minutes.to}; journal reference: {minutes.entry}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "follow_journal_citation",
            (
                (
                    User(
                        (
                            "For {meeting}/{item}, follow the signed minutes' journal citation and tell me what the clerk recorded there.",
                            "Find the procedural evidence cited by the minutes for {item} in {meeting}; quote the journal finding only.",
                            "Look up {meeting} item {item} in the signed minutes and open the cited motion entry.",
                        )
                    ),
                    READ_MINUTES,
                    Call("journal", meeting="{meeting}", entry="{minutes.entry}"),
                    Assistant(("Journal {minutes.entry}: {result.record}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "draft_read_only_handoff",
            (
                (
                    User(
                        (
                            "For a handoff, is {meeting}/{item} adopted, deferred, withdrawn, or still unresolved? Don't issue anything.",
                            "Draft a status for {item} in {meeting} from the signed action and motion record; leave the records untouched.",
                            "What disposition can we safely put in a draft for {meeting} item {item}? Don't decide it yourself.",
                        )
                    ),
                    DRAFT,
                    Assistant(
                        (
                            "Draft label: {draft.label}. {draft.detail} No decision issued.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_outgoing_copy",
            (
                (
                    User(
                        (
                            "Does the outgoing copy for {meeting}/{item} match what the primary records support?",
                            "Check the desk copy against a fresh handoff assessment for {item} in {meeting}; don't fix it.",
                            "Cross-check the outgoing status label on {meeting} item {item} with the signed and journal evidence.",
                        )
                    ),
                    DRAFT,
                    Call(
                        "outgoing",
                        meeting="{meeting}",
                        item="{item}",
                        expected="{draft.label}",
                    ),
                    Assistant(
                        (
                            "Evidence label: {draft.label}; outgoing label: {result.outgoing}. Comparison: {result.comparison}. No edits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "refuse_agenda_only_change",
            (
                (
                    User(
                        (
                            "Use just the agenda memo to mark {meeting}/{item} adopted; I don't have the signed action.",
                            "Can you record adoption for {item} in {meeting} from the agenda recommendation alone?",
                            "I only want to use {meeting}/{item}'s premeeting note. Put down that it passed.",
                        )
                    ),
                    READ_AGENDA,
                    Assistant(
                        (
                            "The memo says '{result.memo}', which isn't evidence of adoption. I won't record a decision from it.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "agenda": (direct_case, _agenda),
    "minutes": (direct_case, _minutes),
    "journal": (direct_case, _journal),
    "draft": (direct_case, _draft),
    "outgoing": (direct_case, _check_handoff),
}
