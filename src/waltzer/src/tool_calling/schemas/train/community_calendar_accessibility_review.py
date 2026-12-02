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


ENTRANCES = ("courtyard door", "east ramp door", "garden gate", "south lobby")
CONTACTS = ("event desk", "inclusion desk", "calendar office")


def _venue(booking):
    rng = Random(booking)
    return {
        "entrance": rng.choice(ENTRANCES),
        "door_width_cm": rng.randrange(85, 111, 5),
        "source": f"{booking}-access-sheet",
    }


def _checklist(entrance, contact):
    missing = [
        label
        for label, value in (
            ("step-free entrance", entrance),
            ("accommodation contact", contact),
        )
        if value == "not stated"
    ]
    return {
        "ask_for": " and ".join(missing) or "nothing; both required fields are present"
    }


def _compare(draft_entrance, venue_entrance):
    return {
        "finding": "matches the venue sheet"
        if draft_entrance == venue_entrance
        else "conflicts with the venue sheet",
        "official": venue_entrance,
    }


def _amendment(amendment):
    rng = Random(amendment)
    return {
        "approved_contact": rng.choice(CONTACTS),
        "scope": "accommodation contact only",
    }


def _verify(
    previous_entrance, previous_contact, draft_entrance, draft_contact, approved_contact
):
    findings = []
    if draft_contact != approved_contact:
        findings.append(
            "contact still unchanged"
            if draft_contact == previous_contact
            else "different unapproved contact"
        )
    if draft_entrance != previous_entrance:
        findings.append("entrance changed outside amendment scope")
    return {
        "finding": "; ".join(findings)
        or "approved contact present; entrance unchanged",
        "approved_contact": approved_contact,
    }


def _cases(rng, count, mode):
    for _ in range(count):
        booking = f"BK-{rng.randrange(10000, 99999)}"
        amendment = f"AM-{rng.randrange(10000, 99999)}"
        original_entrance = _venue(booking)["entrance"]
        other_entrance = rng.choice(
            tuple(door for door in ENTRANCES if door != original_entrance)
        )
        approved_contact = _amendment(amendment)["approved_contact"]
        old_contact = rng.choice(
            tuple(contact for contact in CONTACTS if contact != approved_contact)
        )
        entrance = original_entrance if rng.random() < 0.55 else other_entrance
        contact = approved_contact
        if mode == "incomplete":
            if rng.choice((True, False)):
                entrance = "not stated"
            else:
                contact = "not stated"
        elif mode == "amended":
            entrance = other_entrance if rng.random() < 0.3 else original_entrance
            contact = rng.choices(
                (
                    approved_contact,
                    old_contact,
                    next(
                        entry
                        for entry in CONTACTS
                        if entry not in (approved_contact, old_contact)
                    ),
                ),
                weights=(6, 3, 1),
            )[0]
        yield {
            "booking": booking,
            "amendment": amendment,
            "entrance": entrance,
            "contact": contact,
            "original_entrance": original_entrance,
            "old_contact": old_contact,
        }


PREFLIGHT = User(
    (
        "Preflight the draft for booking {booking}: step-free entrance = {entrance}; accommodation contact = {contact}. Both must be stated. If either is absent, tell me what evidence to ask for; otherwise check the entrance against the venue sheet. Leave the draft alone.",
        "Does {booking}'s calendar draft have enough access information? Entrance: {entrance}. Accommodation contact: {contact}. Ask for whichever of those two facts is missing; when both are present, compare the entrance to the venue record. Make no changes.",
        "Review the notice tied to {booking} without editing. It lists step-free entrance '{entrance}' and access contact '{contact}'. Require both fields before checking the entrance against the official venue sheet; say what to request if the notice is incomplete.",
    )
)
BOOKING = Parameter(("booking", "venue_booking"))
AMENDMENT = Parameter(("amendment", "change_ref"))
DRAFT_ENTRANCE = Parameter(("draft_entrance", "current_route"))
DRAFT_CONTACT = Parameter(("draft_contact", "current_accommodation_contact"))

SCHEMA = Schema(
    id="community_calendar_accessibility_review",
    offer_all_tools=True,
    tools=(
        Tool(
            "venue",
            ("read_venue_access_sheet", "lookup_booking_access"),
            (
                "Read the official step-free entrance and measured door width in cm for a venue booking.",
                "Find the booking's venue access sheet, including its route and clear door width.",
            ),
            (BOOKING,),
        ),
        Tool(
            "checklist",
            ("check_notice_completeness", "list_missing_access_fields"),
            (
                "Check entrance and accommodation contact for absence; return the evidence to request. Does not send a message.",
                "Identify which required notice fields are 'not stated' without checking their accuracy or editing.",
            ),
            (
                Parameter(("entrance", "stated_entrance")),
                Parameter(("contact", "stated_contact")),
            ),
        ),
        Tool(
            "compare",
            ("compare_notice_entrance", "reconcile_step_free_route"),
            (
                "Compare an entrance stated in a draft against a known official entrance. Report only.",
                "Check the draft and venue entrance labels for equality; assumes both are supplied.",
            ),
            (DRAFT_ENTRANCE, Parameter(("venue_entrance", "official_route"))),
        ),
        Tool(
            "amendment",
            ("read_access_amendment", "lookup_approved_notice_change"),
            (
                "Read the approved accommodation contact and amendment scope by change reference.",
                "Look up a recorded accessibility amendment without checking or rewriting the notice.",
            ),
            (AMENDMENT,),
        ),
        Tool(
            "verify",
            ("verify_amended_notice", "audit_contact_change_scope"),
            (
                "Check previous and current access fields against a contact-only amendment; confirm the entrance was preserved.",
                "Audit an amended draft against the approved new contact and the previous draft's entrance and contact.",
            ),
            (
                Parameter(("previous_entrance", "prior_route")),
                Parameter(("previous_contact", "prior_contact")),
                DRAFT_ENTRANCE,
                DRAFT_CONTACT,
                Parameter(("approved_contact", "authorized_contact")),
            ),
        ),
    ),
    tasks=(
        Task(
            "preflight_a",
            (
                (
                    PREFLIGHT,
                    Call("checklist", entrance="{entrance}", contact="{contact}"),
                    Assistant(
                        (
                            "Ask the organizer for the {result.ask_for} before clearing the notice. I did not change the draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="incomplete"),
        ),
        Task(
            "preflight_b",
            (
                (
                    PREFLIGHT,
                    Call("venue", save_as="sheet", booking="{booking}"),
                    Call(
                        "compare",
                        draft_entrance="{entrance}",
                        venue_entrance="{sheet.entrance}",
                    ),
                    Assistant(
                        (
                            "Both required fields are present. The entrance {result.finding}; {sheet.source} lists '{result.official}'. I did not verify the contact or edit the draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="complete"),
        ),
        Task(
            "measure_access",
            (
                (
                    User(
                        (
                            "For booking {booking}, what clear door width does the venue record for its step-free entrance? Use cm.",
                            "I need the official step-free doorway measurement in centimeters for {booking}. Read the sheet only.",
                            "Look up {booking}'s official step-free entrance and clear width in cm. Don't review or edit the notice.",
                        )
                    ),
                    Call("venue", booking="{booking}"),
                    Assistant(
                        (
                            "The {result.entrance} is listed at {result.door_width_cm} cm clear width in {result.source}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="complete"),
        ),
        Task(
            "read_scope",
            (
                (
                    User(
                        (
                            "What accommodation contact did amendment {amendment} approve? Don't inspect or edit the draft.",
                            "Read {amendment} and tell me which access field it changes and to what value.",
                            "Before I open the notice, check the approval record {amendment}. What contact and change scope does it authorize?",
                        )
                    ),
                    Call("amendment", amendment="{amendment}"),
                    Assistant(
                        (
                            "{amendment} authorizes '{result.approved_contact}' and covers {result.scope}.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="amended"),
        ),
        Task(
            "review_revision",
            (
                (
                    User(
                        (
                            "Check the revision against contact-only amendment {amendment}. Before: entrance {original_entrance}, contact {old_contact}. Draft: entrance {entrance}, contact {contact}. Verify both fields; don't edit.",
                            "Did the draft apply {amendment} without touching the step-free route? Old route/contact: {original_entrance} / {old_contact}. Current route/contact: {entrance} / {contact}. The approval is for contact only.",
                            "Audit the accessibility amendment {amendment}. Previous notice says {original_entrance} with {old_contact}; current notice says {entrance} with {contact}. Read the approved contact and check that the route stayed put.",
                        )
                    ),
                    Call("amendment", save_as="approval", amendment="{amendment}"),
                    Call(
                        "verify",
                        previous_entrance="{original_entrance}",
                        previous_contact="{old_contact}",
                        draft_entrance="{entrance}",
                        draft_contact="{contact}",
                        approved_contact="{approval.approved_contact}",
                    ),
                    Assistant(
                        (
                            "Audit: {result.finding}. The approved contact is '{result.approved_contact}'. No edits made.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="amended"),
        ),
    ),
)

SIMULATIONS = {
    "venue": (direct_case, _venue),
    "checklist": (direct_case, _checklist),
    "compare": (direct_case, _compare),
    "amendment": (direct_case, _amendment),
    "verify": (direct_case, _verify),
}
