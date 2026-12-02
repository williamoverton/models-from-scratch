"""Reconcile a detached strap's tag with a separately written custody slip."""

from functools import partial
from itertools import product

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


COLORS = ("plum", "rust", "moss", "navy", "ochre", "cream", "gray", "teal")
WEAVES = ("twill", "herringbone", "ribbed", "plain", "striped", "basketweave")
BINS = (
    "cedar tray",
    "blue drawer",
    "top tote",
    "linen cubby",
    "mesh basket",
    "lower shelf",
)
SEALS = ("intact", "torn", "loose", "not seen")


def _cases(rng, count, *, issue="agree"):
    inventory = list(product(COLORS, WEAVES, BINS))
    for color, weave, bin_name in rng.sample(inventory, count):
        component, other_component = rng.sample(range(100, 999), 2)
        ticket, other_ticket = rng.sample(range(1000, 9999), 2)
        tagged_component = slip_component = f"S{component}"
        tagged_ticket = slip_ticket = f"R{ticket}"
        if issue == "component_conflict":
            slip_component = f"S{other_component}"
        elif issue == "ticket_conflict":
            slip_ticket = f"R{other_ticket}"
        elif issue == "tag_component_blank":
            tagged_component = "blank"
        elif issue == "tag_ticket_blank":
            tagged_ticket = "blank"
        elif issue == "slip_component_blank":
            slip_component = "blank"
        elif issue == "slip_ticket_blank":
            slip_ticket = "blank"
        yield {
            "tag": f"{tagged_component}/{tagged_ticket}/{color} {weave}",
            "slip": f"{slip_component}/{slip_ticket}/{bin_name}/{color} {weave}",
            "shelf": f"{bin_name}/{color} {weave} strap",
            "wrapper": f"{color} {weave} strap/{bin_name}/{rng.choice(SEALS)}",
        }


def _tag(tag):
    component, ticket, fabric = tag.split("/")
    return {"component": component, "ticket": ticket, "fabric": fabric}


def _slip(slip):
    component, ticket, bin_name, fabric = slip.split("/")
    return {"component": component, "ticket": ticket, "bin": bin_name, "fabric": fabric}


def _compare(component, ticket, slip):
    observed = _slip(slip)
    issues = []
    for field, tag_value in (("component", component), ("ticket", ticket)):
        slip_value = observed[field]
        if "blank" in (tag_value, slip_value):
            side = (
                "both records"
                if tag_value == slip_value
                else "the tag"
                if tag_value == "blank"
                else "the slip"
            )
            issues.append(f"{field} missing on {side}")
        elif tag_value != slip_value:
            issues.append(f"{field} differs (tag {tag_value}, slip {slip_value})")
    if issues:
        return (
            "Custody unconfirmed: "
            + "; ".join(issues)
            + ". Check the original records."
        )
    return f"Both records agree on strap {component} for {ticket}. The slip lists {observed['bin']}."


def _shelf(shelf):
    bin_name, sighting = shelf.split("/")
    return f"Shelf sighting: {sighting} in {bin_name}."


def _seal(wrapper):
    item, bin_name, state = wrapper.split("/")
    return f"Wrapper for the {item} in {bin_name}: seal {state}."


SLIP = Parameter(("slip", "slip_line"))
RECONCILE = User(
    (
        "Reconcile this detached strap's custody. Tag (component/ticket/fabric): {tag}. Slip (component/ticket/bin/fabric): {slip}.",
        "Are these two custody records referring to the same loose strap? ID/ticket/fabric on tag: {tag}. ID/ticket/bin/fabric on slip: {slip}.",
        "Check both IDs before confirming the strap's custody: tag {tag} (ID/ticket/fabric); slip {slip} (ID/ticket/bin/fabric). Leave the strap and labels alone.",
    )
)


def _reconciliation(issue):
    return Task(
        issue,
        (
            (
                RECONCILE,
                Call("tag", save_as="marked", tag="{tag}"),
                Call(
                    "compare",
                    component="{marked.component}",
                    ticket="{marked.ticket}",
                    slip="{slip}",
                ),
                Assistant(("{result} No attachment or relabeling done.",)),
            ),
        ),
        partial(_cases, issue=issue),
    )


SCHEMA = Schema(
    id="repair_intake_component_custody",
    offer_all_tools=True,
    tools=(
        Tool(
            "tag",
            ("read_strap_tag", "decode_fabric_tag"),
            (
                "Read a tag's component, ticket and fabric.",
                "Transcribe the tie-on tag, including blanks.",
            ),
            (Parameter(("tag", "tag_line")),),
        ),
        Tool(
            "slip",
            ("read_custody_slip", "transcribe_strap_slip"),
            (
                "Read a custody slip's component, ticket, bin and fabric.",
                "Extract the slip's identifiers, storage and description.",
            ),
            (SLIP,),
        ),
        Tool(
            "compare",
            ("compare_strap_custody", "reconcile_detached_part"),
            (
                "Compare tag component and ticket against a custody slip.",
                "Check both marked IDs against the independently written slip.",
            ),
            (
                Parameter(("component", "marked_component")),
                Parameter(("ticket", "marked_ticket")),
                SLIP,
            ),
        ),
        Tool(
            "shelf",
            ("read_shelf_sighting", "summarize_bin_observation"),
            (
                "Read a volunteer's physical bin sighting.",
                "Extract what was seen and where from the shelf line.",
            ),
            (Parameter(("shelf", "sighting_line")),),
        ),
        Tool(
            "seal",
            ("read_wrapper_seal", "inspect_seal_note"),
            (
                "Read the observed wrapper seal, not the strap IDs.",
                "Extract seal state from the packaging note.",
            ),
            (Parameter(("wrapper", "seal_line")),),
        ),
    ),
    tasks=(
        *map(
            _reconciliation,
            (
                "agree",
                "component_conflict",
                "ticket_conflict",
                "tag_component_blank",
                "tag_ticket_blank",
                "slip_component_blank",
                "slip_ticket_blank",
            ),
        ),
        Task(
            "slip_only",
            (
                (
                    User(
                        (
                            "Read just the slip's component, ticket, bin and fabric: {slip}.",
                            "What does this custody slip say? Component/ticket/bin/fabric: {slip}. No tag check.",
                            "Transcribe custody slip {slip} (component/ticket/bin/fabric) without confirming a match.",
                        )
                    ),
                    Call("slip", slip="{slip}"),
                    Assistant(
                        (
                            "Slip: {result.component} for {result.ticket}, {result.fabric}, listed in {result.bin}. This is not a tag match.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_sighting",
            (
                (
                    User(
                        (
                            "What did the shelf volunteer actually see? Bin/item: {shelf}.",
                            "Use this shelf sighting {shelf} (bin/item) to report physical location only.",
                            "Tell me what was in which bin from the direct sighting: {shelf}. No record match.",
                        )
                    ),
                    Call("shelf", shelf="{shelf}"),
                    Assistant(("{result} This does not establish ticket custody.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "seal_only",
            (
                (
                    User(
                        (
                            "Read the seal observation only, item/bin/seal: {wrapper}.",
                            "Before anyone opens a wrapper, tell me its recorded seal state: {wrapper} (item/bin/seal).",
                            "Can you report the wrapper's observed condition from {wrapper}? The fields are item, bin, seal.",
                        )
                    ),
                    Call("seal", wrapper="{wrapper}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "tag": (direct_case, _tag),
    "slip": (direct_case, _slip),
    "compare": (direct_case, _compare),
    "shelf": (direct_case, _shelf),
    "seal": (direct_case, _seal),
}
