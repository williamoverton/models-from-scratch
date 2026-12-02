"""Reconcile links in a fictional consultation without altering source submissions."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Packet:
    old: str
    new: str
    existing_topic: str
    incoming_topic: str
    signed: bool
    directive: str
    channel: str
    exported: tuple[str, ...]


def _packets():
    rng = Random(86531)
    topics = ("square plan", "path lights", "garden access", "market hours")
    refs = iter(rng.sample(range(10000, 99999), 720))
    for number in rng.sample(range(10000, 99999), 360):
        old, new = f"S{next(refs)}", f"S{next(refs)}"
        topic = rng.choice(topics)
        incoming = (
            topic
            if rng.random() < 0.8
            else rng.choice([t for t in topics if t != topic])
        )
        # The export capture comes from a second fixture, not from the link reader.
        exported = rng.choice(((old,), (old,), (new,), (old, new), ()))
        yield (
            f"C{number}",
            Packet(
                old,
                new,
                topic,
                incoming,
                rng.random() < 0.8,
                rng.choice(("supersede", "add", "unspecified")),
                rng.choice(("kiosk", "mail", "web form")),
                exported,
            ),
        )


PACKETS = dict(_packets())


def _assess(packet):
    if packet.existing_topic != packet.incoming_topic:
        return (
            "hold",
            f"topic mismatch: {packet.existing_topic} vs {packet.incoming_topic}",
        )
    if not packet.signed:
        return "hold", "instruction is unsigned"
    if packet.directive == "unspecified":
        return "hold", "signed note does not say replace or add"
    if packet.directive == "supersede":
        return "replace", f"signed supersession for {packet.existing_topic}"
    return "supplement", f"signed addendum for {packet.existing_topic}"


def review(packet):
    item = PACKETS[packet]
    action, basis = _assess(item)
    return {"current": item.old, "incoming": item.new, "action": action, "basis": basis}


def _apply(packet, current, incoming, action):
    item = PACKETS[packet]
    if (current, incoming) != (item.old, item.new) or _assess(item)[0] != action:
        return {"links": "unchanged", "sources": "unchanged", "status": "not applied"}
    links = incoming if action == "replace" else f"{current}, {incoming}"
    return {"links": links, "sources": f"{current}, {incoming}", "status": "applied"}


def replace(packet, current, incoming):
    return _apply(packet, current, incoming, "replace")


def supplement(packet, current, incoming):
    return _apply(packet, current, incoming, "supplement")


def sources(packet):
    item = PACKETS[packet]
    return {"current": item.old, "incoming": item.new, "channel": item.channel}


def audit(packet):
    item = PACKETS[packet]
    register = (item.old,)
    return {
        "register": item.old,
        "export": ", ".join(item.exported) or "none",
        "finding": "match" if set(register) == set(item.exported) else "mismatch",
    }


def cases(rng, count, *, action=None):
    keys = [
        key
        for key, packet in PACKETS.items()
        if action is None or _assess(packet)[0] == action
    ]
    for packet in rng.choices(keys, k=count):
        yield {"packet": packet}


PACKET = Parameter(("packet", "consultation_ref"))
LINK_ARGS = (
    PACKET,
    Parameter(("current", "linked_source")),
    Parameter(("incoming", "new_source")),
)
REVIEW = User(
    (
        "Review the incoming response in {packet}. Should it replace the current link, add a link, or wait? No edits yet.",
        "For {packet}, read the evidence and tell me whether to supersede the link, keep both linked, or hold. Inspect only.",
        "Check what the submission in {packet} supports. Recommend replace, supplement, or hold without changing anything.",
    )
)
REVIEW_CALL = Call("review", save_as="reviewed", packet="{packet}")
REVIEW_REPLY = Assistant(("{reviewed.action}: {reviewed.basis}. Nothing changed.",))
APPROVAL = User(
    (
        "Apply the supported link change only, preserving both sources. If held, just read the source receipts.",
        "Go ahead only if the evidence supports it. Don't touch either submission; on hold, look up their receipts instead.",
        "I approve replace or add if justified. Keep both records; if neither is supported, just look up the receipts.",
    )
)
SOURCE_CALL = Call("sources", packet="{packet}")
SOURCE_REPLY = Assistant(
    (
        "Source receipts: {result.current} and {result.incoming}; incoming via {result.channel}.",
    )
)


def _change_trace(action):
    return (
        REVIEW,
        REVIEW_CALL,
        REVIEW_REPLY,
        APPROVAL,
        Call(
            action,
            packet="{packet}",
            current="{reviewed.current}",
            incoming="{reviewed.incoming}",
        ),
        Assistant(
            (
                "Active links: {result.links}. Both source records retained: {result.sources}.",
            )
        ),
    )


SCHEMA = Schema(
    id="civic_consultation_response_linkage",
    offer_all_tools=True,
    tools=(
        Tool(
            "review",
            ("review_response_link", "assess_submission_linkage"),
            (
                "Read linkage evidence. Require a signed replace/add directive on the same topic; otherwise hold.",
                "Recommend replace, supplement or hold from the signed instruction and topic match. No edit.",
            ),
            (PACKET,),
        ),
        Tool(
            "replace",
            ("replace_response_link", "supersede_link_only"),
            (
                "After approval, switch the current link to the incoming source. Preserve both records.",
                "Make the incoming response the sole active link, without deleting either source.",
            ),
            LINK_ARGS,
        ),
        Tool(
            "supplement",
            ("add_response_link", "link_response_addendum"),
            (
                "After approval, add the incoming link beside the current one. Preserve both records.",
                "Link the incoming source as an addendum without removing the current link.",
            ),
            LINK_ARGS,
        ),
        Tool(
            "sources",
            ("read_submission_receipts", "inspect_intake_sources"),
            (
                "Read both source IDs and the incoming submission channel.",
                "Look up the original intake receipts, not the public link state.",
            ),
            (PACKET,),
        ),
        Tool(
            "audit",
            ("audit_consultation_links", "compare_register_export"),
            (
                "Compare active links in the register to an independent export capture.",
                "Check whether the saved public export and link register agree. Read only.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        Task(
            "authorized_replace",
            (_change_trace("replace"),),
            partial(cases, action="replace"),
        ),
        Task(
            "authorized_supplement",
            (_change_trace("supplement"),),
            partial(cases, action="supplement"),
        ),
        Task(
            "hold_and_read_receipts",
            (
                (
                    REVIEW,
                    REVIEW_CALL,
                    REVIEW_REPLY,
                    APPROVAL,
                    SOURCE_CALL,
                    Assistant(
                        (
                            "Held: {reviewed.basis}. Receipts {result.current} and {result.incoming}; no link changed.",
                        )
                    ),
                ),
            ),
            partial(cases, action="hold"),
        ),
        Task("review_only", ((REVIEW, REVIEW_CALL, REVIEW_REPLY),), cases),
        Task(
            "intake_provenance",
            (
                (
                    User(
                        (
                            "Read the two source receipts in {packet}. How did the new response arrive?",
                            "I need the original submission IDs and incoming channel for {packet}, not a linkage decision.",
                            "For {packet}, get the intake references and tell me the channel of the newer submission.",
                        )
                    ),
                    SOURCE_CALL,
                    SOURCE_REPLY,
                ),
            ),
            cases,
        ),
        Task(
            "inspect_export",
            (
                (
                    User(
                        (
                            "For {packet}, does the public export agree with the link register? Don't fix it.",
                            "Compare {packet}'s register and saved export for link drift. No changes.",
                            "Check active links for {packet} against the independent export capture. Report what each shows.",
                        )
                    ),
                    Call("audit", packet="{packet}"),
                    Assistant(
                        (
                            "Register: {result.register}. Export: {result.export}. Result: {result.finding}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "review": (direct_case, review),
    "replace": (direct_case, replace),
    "supplement": (direct_case, supplement),
    "sources": (direct_case, sources),
    "audit": (direct_case, audit),
}
