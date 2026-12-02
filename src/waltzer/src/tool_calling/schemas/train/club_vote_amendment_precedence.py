"""Resolve fictional club ballot stages without casting or deciding a vote."""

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


STAGES = (
    "wait for quorum",
    "substitute ballot",
    "wording ballot",
    "main ballot",
    "no ballot",
)


def _next_stage(state, first):
    floor, substitute, wording = state.split("/")
    if floor == "closed":
        return "no ballot"
    if floor == "inquorate":
        return "wait for quorum"
    if first == "substitute" and substitute == "pending":
        return "substitute ballot"
    if wording == "pending":
        return "wording ballot"
    if substitute == "pending":
        return "substitute ballot"
    return "main ballot"


def _meetings():
    rng = Random(37826)
    for number in rng.sample(range(10000, 99000), 360):
        floor = rng.choice(("open", "open", "open", "open", "inquorate", "closed"))
        substitute = rng.choice(("pending", "pending", "resolved", "absent"))
        wording = rng.choice(("pending", "pending", "resolved", "absent"))
        state = f"{floor}/{substitute}/{wording}"
        first = rng.choice(("substitute", "wording"))
        # The printed plan is an independent observation, not computed from live minutes.
        draft = rng.choice(STAGES)
        yield f"V{number}", (state, first, draft)


MEETINGS = dict(_meetings())
RULE = "Closed: no ballot. Inquorate: wait. Otherwise pending amendments before main; if both pending, {first} first."


def _minutes(meeting):
    return {"state": MEETINGS[meeting][0]}


def _rule(meeting):
    return {"first": MEETINGS[meeting][1]}


def _stage(state, first):
    return {"stage": _next_stage(state, first)}


def _agenda(meeting):
    return {"draft": MEETINGS[meeting][2]}


def _compare(draft, live):
    return {"finding": "matches" if draft == live else "does not match"}


def _cases(rng, count):
    for meeting in rng.sample(tuple(MEETINGS), count):
        state, first, _ = MEETINGS[meeting]
        yield {
            "meeting": meeting,
            "state": state,
            "first": first,
            "rule": RULE.format(first=first),
        }


MEETING = Parameter(("meeting", "docket_ref"))
STATE = Parameter(("state", "floor_substitute_wording"))
FIRST = Parameter(("first", "priority_amendment"))
MINUTES = Call("minutes", save_as="minutes", meeting="{meeting}")
RULES = Call("rules", save_as="rulecard", meeting="{meeting}")
STAGE = Call("stage", save_as="live", state="{minutes.state}", first="{rulecard.first}")
MINUTE_SUMMARY = "Minutes (floor/substitute/wording): {minutes.state}."

SCHEMA = Schema(
    id="club_vote_amendment_precedence",
    offer_all_tools=True,
    tools=(
        Tool(
            "minutes",
            ("read_ballot_minutes", "recorded_floor_state"),
            (
                "Read floor/substitute/wording statuses from the live minutes.",
                "Get actual floor and amendment statuses; not the printed agenda.",
            ),
            (MEETING,),
        ),
        Tool(
            "rules",
            ("read_ballot_precedence", "procedure_card"),
            (
                "Get which pending amendment goes first. Closed: no ballot; inquorate: wait; amendments before main.",
                "Read the local amendment priority. No ballot if closed, wait if inquorate, then amendments before main.",
            ),
            (MEETING,),
        ),
        Tool(
            "stage",
            ("classify_ballot_stage", "next_procedural_ballot"),
            (
                "Use floor/substitute/wording and first amendment. Closed stops; no quorum waits; pending amendments precede main.",
                "Find next stage, not result. With an open floor, use pending amendments in priority order, then main.",
            ),
            (STATE, FIRST),
        ),
        Tool(
            "agenda",
            ("read_draft_ballot_agenda", "posted_stage_plan"),
            (
                "Read the planned stage on the printed draft.",
                "Get the posted agenda entry, not the live floor state.",
            ),
            (MEETING,),
        ),
        Tool(
            "compare",
            ("compare_draft_to_live", "check_agenda_stage"),
            (
                "Flag a mismatch between the draft and independently derived live stage.",
                "Compare draft and live stage labels without editing the agenda.",
            ),
            (Parameter(("draft", "posted_stage")), Parameter(("live", "actual_stage"))),
        ),
    ),
    tasks=(
        Task(
            "minutes_only",
            (
                (
                    User(
                        (
                            "Read the floor and amendment states in {meeting}'s minutes. Don't tell me how to vote.",
                            "For {meeting}, what do the latest minutes say about the floor and the two amendments? Just those states.",
                            "Give me the live floor, substitute and wording statuses for {meeting}; skip the printed agenda.",
                        )
                    ),
                    MINUTES,
                    Assistant((MINUTE_SUMMARY,)),
                ),
            ),
            _cases,
        ),
        Task(
            "procedure_only",
            (
                (
                    User(
                        (
                            "Read the procedure card for {meeting}. Which amendment takes priority when both are pending?",
                            "What's {meeting}'s rule for ordering the substitute and wording amendments? Just the rule, not the current stage.",
                            "Which of the two pending amendments goes first under {meeting}'s own rules?",
                        )
                    ),
                    RULES,
                    Assistant(
                        (
                            "If both amendments are pending, {rulecard.first} goes first.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_plan",
            (
                (
                    User(
                        (
                            "What stage is printed on the draft agenda for {meeting}? I don't need the live minutes.",
                            "Read the posted stage on {meeting}'s draft, without correcting it.",
                            "For {meeting}, tell me what's pencilled in on the ballot agenda, not what's actually next.",
                        )
                    ),
                    Call("agenda", meeting="{meeting}"),
                    Assistant(("Printed draft: {result.draft}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "classify_supplied_state",
            (
                (
                    User(
                        (
                            "Floor/substitute/wording: {state}. Procedure: {rule} Which stage follows? No vote result.",
                            "Given {state} (floor/substitute/wording), identify the next stage only. {rule}",
                            "What stage should the chair announce? States, floor/substitute/wording: {state}. {rule} Don't decide the vote.",
                        )
                    ),
                    Call("stage", state="{state}", first="{first}"),
                    Assistant(("Next stage: {result.stage}. No outcome determined.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_agenda",
            (
                (
                    User(
                        (
                            "For {meeting}, check whether the printed draft matches the stage implied by the minutes and procedure card. Don't change it.",
                            "Audit {meeting}'s posted stage against the floor and amendment records under the local rules; report a mismatch only if there is one.",
                            "Read {meeting}'s draft, then use the live minutes and precedence rule to check which stage belongs there. No edits or vote decisions.",
                        )
                    ),
                    Call("agenda", save_as="plan", meeting="{meeting}"),
                    MINUTES,
                    RULES,
                    STAGE,
                    Call("compare", draft="{plan.draft}", live="{live.stage}"),
                    Assistant(
                        (
                            "Draft: {plan.draft}. Under the live minutes and rule: {live.stage}. Draft {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "await_floor_report",
            (
                (
                    User(
                        (
                            "The minutes for {meeting} aren't available to us yet. Read the precedence card, but don't announce a stage from it alone.",
                            "We haven't confirmed quorum or amendment status for {meeting}. What's the local priority rule? Hold off on a stage call.",
                            "Look up {meeting}'s amendment priority for my notes. Until the chair confirms the floor and amendments, don't say what's next.",
                        )
                    ),
                    RULES,
                    Assistant(
                        (
                            "If both are pending, {rulecard.first} goes first. Confirm the floor and amendment statuses before announcing a stage.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "minutes": (direct_case, _minutes),
    "rules": (direct_case, _rule),
    "stage": (direct_case, _stage),
    "agenda": (direct_case, _agenda),
    "compare": (direct_case, _compare),
}
