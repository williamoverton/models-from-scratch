"""Record only the tools both offered and explicitly accepted for donation."""

from functools import partial
from itertools import product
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


LOTS = {
    "pruning": ("bypass pruner", "folding saw", "long loppers", "pole saw"),
    "bed prep": ("hand fork", "soil rake", "border spade", "broadfork"),
    "watering": ("watering can", "hose lance", "drip punch", "spray wand"),
    "planting": ("dibber", "bulb planter", "transplant trowel", "seed scoop"),
    "cleanup": ("leaf rake", "yard broom", "debris fork", "litter grabber"),
    "weeding": ("stirrup hoe", "dandelion puller", "crack knife", "grub hoe"),
}
SHEDS = ("Alder", "Birch", "Cedar", "Hazel", "Maple", "Rowan")
DRIVES = (
    "open day",
    "allotment swap",
    "spring appeal",
    "school drive",
    "Sunday drop",
    "autumn appeal",
)
WINDOWS = ("Tue 10–12", "Wed 15–17", "Thu 9–11", "Fri 14–16", "Sat 8–10", "Sun 11–13")
OUTCOMES = (
    "recorded",
    "mismatch",
    "ambiguous",
    "unsigned",
    "not_offered",
    "none_accepted",
)


def _fixtures():
    rng = Random(21063)
    combinations = tuple(product(LOTS, SHEDS, DRIVES))
    refs = iter(rng.sample(range(1 << 40), len(combinations) * len(OUTCOMES) * 2))
    donations, intake, pools = {}, {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for group, shed, drive in combinations:
            offer, receipt = (f"{next(refs):010x}" for _ in range(2))
            *offered, absent = rng.sample(LOTS[group], 4)
            selected = rng.sample(offered, rng.choice((1, 2)))
            if outcome == "not_offered":
                selected[rng.randrange(len(selected))] = absent
            wording = ", ".join(selected)
            if outcome == "ambiguous":
                wording = rng.choice(
                    (
                        "the good ones",
                        "up to two",
                        "whichever fit the rack",
                        "one of these",
                    )
                )
            elif outcome == "none_accepted":
                wording = "none"
            signed = outcome != "unsigned"
            donations[offer] = (offered, wording, signed, receipt, rng.choice(WINDOWS))
            if outcome in ("recorded", "mismatch"):
                observed = list(selected)
                if outcome == "mismatch":
                    observed.append(
                        rng.choice([item for item in offered if item not in selected])
                    )
                rng.shuffle(observed)
                intake[receipt] = {"in_intake": ", ".join(observed)}
            pools[outcome].append(
                {"offer": offer, "context": f"{shed} shed / {drive} / {group}"}
            )
    return donations, intake, pools


DONATIONS, INTAKE, POOLS = _fixtures()


def _offer(offer):
    return {"offered": ", ".join(DONATIONS[offer][0])}


def _approval(offer):
    _, wording, signed, _, _ = DONATIONS[offer]
    return {"accepted": wording, "signature": "signed" if signed else "draft"}


def _window(offer):
    return {"window": DONATIONS[offer][4]}


def _record(offer, accepted):
    offered, wording, signed, receipt, _ = DONATIONS[offer]
    approved = set(wording.split(", "))
    if (
        not signed
        or set(accepted.split(", ")) != approved
        or not approved.issubset(offered)
    ):
        return {"status": "refused"}
    return {"receipt": receipt}


def _intake(receipt):
    return INTAKE[receipt]


def _cases(rng, count, *, outcomes):
    if len(outcomes) == 1:
        return rng.sample(POOLS[outcomes[0]], count)
    per_outcome, remainder = divmod(count, len(outcomes))
    cases = [
        case
        for index, outcome in enumerate(outcomes)
        for case in rng.sample(POOLS[outcome], per_outcome + (index < remainder))
    ]
    rng.shuffle(cases)
    return cases


INTAKE_REQUEST = User(
    (
        "{context}: For offer {offer}, record intake only for the exact offered tools on the signed acceptance. If that subset is unclear or invalid, record nothing. Check any posting.",
        "Match offer {offer} ({context}) to the signed decision. Take in only the specifically accepted offered items, or none if the decision is missing or unclear. Verify the intake list.",
        "{context} / {offer}: The offer isn't approval. Log only a clear signed list drawn from the offer and check what reached intake; leave it alone if they don't line up.",
    )
)
REPLIES = {
    "recorded": "Intake {write.receipt} lists exactly the signed subset: {approval.accepted}. The remaining offered tools weren't included.",
    "mismatch": "Intake {write.receipt} shows {result.in_intake}, not just the signed subset ({approval.accepted}). I can't confirm the intake is correct.",
    "ambiguous": "The signed note says “{approval.accepted}” without naming the exact items. I recorded no intake.",
    "unsigned": "The item list is still a draft. Without signed acceptance I recorded no intake.",
    "not_offered": "The signed list includes a tool absent from the offer. I left intake unchanged pending a corrected decision.",
    "none_accepted": "The signed decision accepts none of the tools. I recorded no intake.",
}


def _review(outcome):
    trace = (
        INTAKE_REQUEST,
        Call("offer", offer="{offer}", save_as="lot"),
        Call("approval", offer="{offer}", save_as="approval"),
    )
    if outcome in ("recorded", "mismatch"):
        trace += (
            Call(
                "record",
                offer="{offer}",
                accepted="{approval.accepted}",
                save_as="write",
            ),
            Call("intake", receipt="{write.receipt}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcomes=(outcome,)),
    )


def _lookup(tool, prompts, reply, *outcomes):
    return Task(
        tool,
        ((User(prompts), Call(tool, offer="{offer}"), Assistant((reply,))),),
        partial(_cases, outcomes=outcomes),
    )


OFFER = Parameter(("offer", "donation_ref"))
SCHEMA = Schema(
    id="garden_shed_donation_acceptance_boundary",
    tools=(
        Tool(
            "offer",
            ("read_offered_tools", "lookup_donation_manifest"),
            (
                "List the donor's offered tools, not the acceptance.",
                "Get the items on the original offer.",
            ),
            (OFFER,),
        ),
        Tool(
            "approval",
            ("read_acceptance_note", "lookup_intake_decision"),
            (
                "Read the acceptance wording and signature status.",
                "Get the reviewer decision, separate from what was offered.",
            ),
            (OFFER,),
        ),
        Tool(
            "window",
            ("read_dropoff_window", "lookup_donation_slot"),
            (
                "Read the scheduled drop-off window for an offer.",
                "Get the delivery slot; it does not imply acceptance.",
            ),
            (OFFER,),
        ),
        Tool(
            "record",
            ("record_accepted_tools", "post_donation_subset"),
            (
                "Log intake for the exact comma-separated approved items.",
                "Post only the specific tools accepted from an offer.",
            ),
            (OFFER, Parameter(("accepted", "item_list"))),
        ),
        Tool(
            "intake",
            ("read_intake_register", "check_donation_projection"),
            (
                "Read what the intake register shows for a posting receipt.",
                "Look up independently recorded intake items by receipt.",
            ),
            (Parameter(("receipt", "intake_ref")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "offer",
            (
                "What did the donor offer in {offer} ({context})? Don't record anything.",
                "{context}: Read the original offer list for {offer}, not the acceptance.",
                "List everything proposed by the donor under {offer} for {context}.",
            ),
            "The donor offered {result.offered}. This is not an acceptance list.",
            "recorded",
        ),
        _lookup(
            "approval",
            (
                "Read the decision on {offer} ({context}) and say if it's signed.",
                "{context}: What does the acceptance note for {offer} say? Don't log intake.",
                "Show the reviewer wording and signature status for {offer} in {context}.",
            ),
            "Decision ({result.signature}): {result.accepted}.",
            "recorded",
            "unsigned",
        ),
        _lookup(
            "window",
            (
                "When is offer {offer} scheduled to be dropped off ({context})?",
                "{context}: Look up the booked delivery slot for {offer}.",
                "Read the drop-off window for {offer} in {context}; no intake changes.",
            ),
            "The scheduled window is {result.window}.",
            "ambiguous",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in {
        "offer": _offer,
        "approval": _approval,
        "window": _window,
        "record": _record,
        "intake": _intake,
    }.items()
}
