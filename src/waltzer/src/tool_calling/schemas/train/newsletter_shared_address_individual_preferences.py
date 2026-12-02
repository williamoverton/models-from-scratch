"""Match people individually before combining local previews at a fictional slot."""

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

TOPICS = ("film", "parks", "craft", "markets")


def _people(slot):
    rng = Random(f"demo slot roster:{slot}")
    return tuple(f"p{key}" for key in rng.sample(range(100, 999), 2))


def residents(slot):
    left, right = _people(slot)
    return {"first": left, "second": right}


def matches(slot, topic):
    left, right = _people(slot)
    rng = Random(f"individual preferences:{slot}:{topic}")
    choices = ("yes", "yes", "no", "unknown")
    first, second = (rng.choice(choices) for _ in range(2))
    return {
        "summary": f"{left}: {first}; {right}: {second}",
        "both": first == second == "yes",
    }


def specifications(slot):
    rng = Random(f"preview specifications:{slot}")
    first, second = (rng.choice(("plain", "plain", "large")) for _ in range(2))
    sharing = tuple(rng.choice((True, True, True, False)) for _ in range(2))
    shared = all(sharing)
    compatible = first == second and shared
    result = {
        "formats": f"{first}/{second}",
        "shared": shared,
        "compatible": compatible,
    }
    if compatible:
        result["format"] = first
    return result


def proof(slot, topic, layout):
    rng = Random(f"separate proof desk:{slot}:{topic}")
    reading = rng.choice(("plain", "plain", "plain", "large", "not cleared"))
    return {"observed": reading, "matches": reading == layout}


def combine(slot, topic, layout):
    spec = specifications(slot)
    if (
        not matches(slot, topic)["both"]
        or spec.get("format") != layout
        or not proof(slot, topic, layout)["matches"]
    ):
        return {"status": "not combined"}
    return {"status": "one unsent preview"}


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            slot = f"box-{rng.randrange(16**6):06x}"
            topic = rng.choice(TOPICS)
            if branch is not None:
                spec = specifications(slot)
                if not matches(slot, topic)["both"]:
                    outcome = "individual_mismatch"
                elif not spec["compatible"]:
                    outcome = "incompatible"
                elif not proof(slot, topic, spec["format"])["matches"]:
                    outcome = "proof_mismatch"
                else:
                    outcome = "combined"
                if branch != outcome:
                    continue
            yield {
                "slot": slot,
                "topic": topic,
                "layout": rng.choice(("plain", "large")),
            }
            break


SLOT = Parameter(("slot", "address_placeholder"))
TOPIC = Parameter(("topic", "subject"))
LAYOUT = Parameter(("layout", "preview_format"))
MATCH = Call("matches", slot="{slot}", topic="{topic}", save_as="people")
SPEC = Call("specs", slot="{slot}", save_as="spec")
LAYOUT_ARGS = {"slot": "{slot}", "topic": "{topic}", "layout": "{spec.format}"}
PROOF = Call("proof", **LAYOUT_ARGS, save_as="proof")
COMBINE = User(
    (
        "Summarize individual {topic} matches at {slot}. Combine unsent previews only if both match, specs permit sharing, and the proof agrees.",
        "At {slot}, report each person's {topic} choice. Merge previews only with two yeses, compatible shared specs, and matching proof. Don't send.",
        "Who matches {topic} at {slot}? Deduplicate the local previews only if both opted in, explicitly compatible specs allow it, and proof agrees.",
    )
)


def branch(name, answer, *steps):
    return Task(
        name,
        ((COMBINE, MATCH, *steps, Assistant(("{people.summary}. " + answer,))),),
        partial(cases, branch=name),
    )


SCHEMA = Schema(
    id="newsletter_shared_address_individual_preferences",
    tools=(
        Tool(
            "residents",
            ("read_address_roster", "list_slot_members"),
            (
                "Find people listed at a fictional slot.",
                "Read a slot's individual profile IDs.",
            ),
            (SLOT,),
        ),
        Tool(
            "matches",
            ("match_individual_topics", "read_topic_by_person"),
            (
                "Check topic permission independently per person.",
                "Read each resident's choice for a topic.",
            ),
            (SLOT, TOPIC),
        ),
        Tool(
            "specs",
            ("read_preview_specs", "check_shared_preview_rules"),
            (
                "Read formats and explicit sharing preferences.",
                "Check if the residents permit one shared format.",
            ),
            (SLOT,),
        ),
        Tool(
            "proof",
            ("verify_share_proof", "compare_desk_proof"),
            (
                "Compare the proposed format against the independent desk proof.",
                "Check the separate proof for this shared topic preview.",
            ),
            (SLOT, TOPIC, LAYOUT),
        ),
        Tool(
            "combine",
            ("combine_local_previews", "deduplicate_unsent_drafts"),
            (
                "Combine approved compatible previews locally; no send.",
                "Create one unsent preview for a verified pair.",
            ),
            (SLOT, TOPIC, LAYOUT),
        ),
    ),
    tasks=(
        Task(
            "read_roster",
            (
                (
                    User(
                        (
                            "Who is listed at fictional slot {slot}?",
                            "Show both individual profile IDs for {slot}, not their permissions.",
                            "List the people on the roster for {slot}.",
                        )
                    ),
                    Call("residents", slot="{slot}"),
                    Assistant(("{slot} lists {result.first} and {result.second}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "individual_matches",
            (
                (
                    User(
                        (
                            "What's each person's {topic} permission at {slot}? Don't combine previews.",
                            "For {slot}, report individual opt-ins to {topic}, including uncertainty.",
                            "Check {topic} for each person at {slot}; I only need the choices.",
                        )
                    ),
                    MATCH,
                    Assistant(("{people.summary}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_formats",
            (
                (
                    User(
                        (
                            "What formats and sharing preferences are on file at {slot}?",
                            "Read the two preview formats and whether both allow sharing at {slot}.",
                            "Inspect {slot}'s preview compatibility rules, without making a preview.",
                        )
                    ),
                    SPEC,
                    Assistant(
                        (
                            "Formats: {spec.formats}. Both allow sharing: {spec.shared}. Compatible: {spec.compatible}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "compare_proposed_format",
            (
                (
                    User(
                        (
                            "Does the desk proof for {topic} at {slot} show the proposed {layout} layout? No merge.",
                            "Compare {slot}'s independent {topic} proof with my {layout} proposal, without making a draft.",
                            "For {slot} and {topic}, check whether the desk observed {layout}. Read only.",
                        )
                    ),
                    Call("proof", slot="{slot}", topic="{topic}", layout="{layout}"),
                    Assistant(
                        (
                            "Desk proof: {result.observed}. Matches {layout}: {result.matches}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        branch("individual_mismatch", "Two opt-ins aren't on record; no combination."),
        branch(
            "incompatible",
            "Formats: {spec.formats}; both allow sharing: {spec.shared}. Preview specs aren't compatible.",
            SPEC,
        ),
        branch(
            "proof_mismatch",
            "Specs propose {spec.format}; the desk proof says {proof.observed}. Kept separate.",
            SPEC,
            PROOF,
        ),
        branch(
            "combined",
            "Prepared {result.status} at {slot}.",
            SPEC,
            PROOF,
            Call("combine", **LAYOUT_ARGS),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "residents": (direct_case, residents),
    "matches": (direct_case, matches),
    "specs": (direct_case, specifications),
    "proof": (direct_case, proof),
    "combine": (direct_case, combine),
}
