"""Keep timed descriptions distinct from the condition actually signed on a receipt."""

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


def _build():
    rng = Random(51273)
    handoffs, before, after, receipts, countercopies, cases = {}, {}, {}, {}, {}, []
    descriptions = (
        ("tin boat", ("paint intact", "paint chipped", "bow dented")),
        ("cloth dog", ("seam closed", "seam split", "ear creased")),
        ("wood car", ("axle straight", "axle bent", "wheel scuffed")),
        ("finger puppet", ("felt clean", "felt marked", "trim loose")),
    )
    for packet, receipt, copy in zip(
        rng.sample(range(1000, 9999), 420),
        rng.sample(range(1000, 9999), 420),
        rng.sample(range(1000, 9999), 420),
    ):
        packet, receipt, copy = f"H{packet}", f"R{receipt}", f"C{copy}"
        toy, terms = rng.choice(descriptions)
        handoff = rng.randrange(10, 18)
        handoffs[packet] = {
            "time": f"{handoff}:00",
            "receiver_ref": receipt,
            "sender_ref": copy,
        }
        before[packet] = {
            "time": f"{handoff - rng.randint(1, 3)}:00",
            "note": rng.choice(terms),
        }
        after[packet] = {
            "time": f"{handoff + rng.randint(1, 3)}:00",
            "note": rng.choice(terms),
        }
        commonly_reported = rng.choice(terms)
        receipts[receipt] = (
            rng.choice((True, True, True, True, False)),
            rng.choice((*terms, commonly_reported, commonly_reported, None)),
        )
        countercopies[copy] = (
            rng.choice((True, True, True, True, False)),
            rng.choice((*terms, commonly_reported, commonly_reported, None)),
        )
        cases.append(dict(packet=packet, copy=copy, toy=toy))
    return handoffs, before, after, receipts, countercopies, cases


HANDOFFS, BEFORE, AFTER, RECEIPTS, COUNTERCOPIES, CASES = _build()


def _handoff(packet):
    return HANDOFFS[packet]


def _before(packet):
    return BEFORE[packet]


def _after(packet):
    return AFTER[packet]


def _copy_view(record):
    signed, note = record
    if not signed:
        return {"claim": "unknown (not signed)"}
    return {
        "claim": note if note is not None else "unknown (signed with condition blank)"
    }


def _receipt(receipt):
    return _copy_view(RECEIPTS[receipt])


def _countercopy(copy):
    return _copy_view(COUNTERCOPIES[copy])


def _cases(rng, count):
    for case in rng.sample(CASES, count):
        docket = HANDOFFS[case["packet"]]
        receiver_signed, received_as = RECEIPTS[docket["receiver_ref"]]
        sender_signed, sent_as = COUNTERCOPIES[docket["sender_ref"]]
        if (
            not receiver_signed
            or not sender_signed
            or received_as is None
            or sent_as is None
        ):
            comparison = "There aren't two signed condition entries to compare."
        elif received_as != sent_as:
            comparison = "The signed entries conflict; neither establishes when any change happened."
        else:
            comparison = (
                "The signed entries agree; this doesn't establish a physical history."
            )
        yield dict(case, comparison=comparison)


def _task(key, prompts, calls, answer):
    return Task(key, ((User(prompts), *calls, Assistant((answer,))),), _cases)


PACKET = Parameter(("packet", "handoff_ref"))
HANDOFF = Call("handoff", packet="{packet}", save_as="docket")
BEFORE_NOTE = Call("before", packet="{packet}", save_as="early")
AFTER_NOTE = Call("after", packet="{packet}", save_as="late")
SIGNED = Call("receipt", receipt="{docket.receiver_ref}", save_as="signed_copy")
SENDER = Call("countercopy", copy="{docket.sender_ref}", save_as="other_copy")
SCHEMA = Schema(
    id="toy_handoff_condition_note_temporal_scope",
    tools=(
        Tool(
            "handoff",
            ("read_handoff_index", "lookup_receipt_links"),
            (
                "Read exchange time and linked receiver and sender copies.",
                "Look up transfer time and receipt references for a handoff.",
            ),
            (PACKET,),
        ),
        Tool(
            "before",
            ("read_before_description", "lookup_pre_handoff_note"),
            (
                "Read the descriptive note from before the handoff.",
                "Get the earlier observation, not a signed receipt.",
            ),
            (PACKET,),
        ),
        Tool(
            "after",
            ("read_after_description", "lookup_post_handoff_note"),
            (
                "Read the descriptive note from after the handoff.",
                "Get the later observation, not a signed receipt.",
            ),
            (PACKET,),
        ),
        Tool(
            "receipt",
            ("read_receiver_receipt", "lookup_signed_condition"),
            (
                "Read the receiver's signed condition, or why it is unknown.",
                "Get the condition recorded on the receiver's receipt only if signed.",
            ),
            (Parameter(("receipt", "receiver_ref")),),
        ),
        Tool(
            "countercopy",
            ("read_sender_copy", "lookup_sender_receipt"),
            (
                "Read the separately signed sender copy or its missing condition status.",
                "Get the signed condition on the sender's counterpart receipt.",
            ),
            (Parameter(("copy", "sender_ref")),),
        ),
    ),
    tasks=(
        _task(
            "exchange_time",
            (
                "When was {packet} handed over, and what receipt copies are linked?",
                "Find the exchange time and the two document refs on {packet}.",
                "Read {packet}'s transfer time and receipt links only.",
            ),
            (HANDOFF,),
            "Exchange at {docket.time}; receiver {docket.receiver_ref}, sender {docket.sender_ref}.",
        ),
        _task(
            "earlier_description",
            (
                "What did the before-handoff note say about the {toy} in {packet}?",
                "Read the early description on {packet}, not the receipt.",
                "How was {packet}'s {toy} described before the exchange?",
            ),
            (BEFORE_NOTE,),
            "At {early.time}, the pre-handoff note says: {early.note}.",
        ),
        _task(
            "later_description",
            (
                "What did the note after {packet} say about the {toy}?",
                "Give me the post-handoff observation for {packet}, not the signed condition.",
                "How was the {toy} described after the exchange in {packet}?",
            ),
            (AFTER_NOTE,),
            "At {late.time}, the post-handoff note says: {late.note}.",
        ),
        _task(
            "receiver_attestation",
            (
                "What condition did the receiver sign for on {packet}? Don't substitute another note.",
                "Check {packet}'s receiver receipt for the condition it actually attests to.",
                "For {packet}, report the signed receiver condition, or say why it's unknown.",
            ),
            (HANDOFF, SIGNED),
            "Receiver's signed condition: {signed_copy.claim}.",
        ),
        _task(
            "sender_attestation",
            (
                "What signed condition appears on sender copy {copy}?",
                "Read the sender's receipt {copy}, not the receiver's statement.",
                "Check condition on the other signed copy, {copy}; report if unavailable.",
            ),
            (Call("countercopy", copy="{copy}"),),
            "Sender's signed condition: {result.claim}.",
        ),
        _task(
            "separate_notes_from_receipt",
            (
                "For {packet}, separate the before and after notes from what the receiver signed. Don't infer when damage happened.",
                "Give me the early note, late note and receiver's receipt condition for {packet} as separate records.",
                "Trace {packet}'s descriptions on either side of handoff, then tell me what's signed, without guessing physical history.",
            ),
            (HANDOFF, BEFORE_NOTE, AFTER_NOTE, SIGNED),
            "Before ({early.time}): {early.note}. Exchange: {docket.time}. After ({late.time}): {late.note}. Receiver's signed condition: {signed_copy.claim}. These don't show when any change occurred.",
        ),
        _task(
            "compare_signed_copies",
            (
                "Do the two signed receipt conditions for {packet} agree? Leave the records unchanged.",
                "Compare the sender and receiver copies for {packet}; report conflicts or missing signed conditions only.",
                "Can {packet}'s receiver condition be corroborated by the sender's signed copy? Don't amend anything.",
            ),
            (HANDOFF, SIGNED, SENDER),
            "Receiver: {signed_copy.claim}. Sender: {other_copy.claim}. {comparison}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("handoff", _handoff),
        ("before", _before),
        ("after", _after),
        ("receipt", _receipt),
        ("countercopy", _countercopy),
    )
}
