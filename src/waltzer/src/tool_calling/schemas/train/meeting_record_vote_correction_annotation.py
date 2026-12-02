"""Append a fictional vote correction without editing the recorded roll call."""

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


STATES = (
    "confirmed",
    "wrong_item",
    "wrong_member",
    "wrong_original",
    "unsigned",
    "unconfirmed",
)
VOTES = ("yes", "no", "abstained", "recused")
ITEMS = (
    "Garden budget",
    "Market hours",
    "Park path",
    "Studio lease",
    "Mural design",
    "Bike racks",
)


def _fixtures():
    rng = Random(57081)
    states = list(STATES) * 192
    rng.shuffle(states)
    ids = iter(rng.sample(range(0x10000, 0x100000), 8 * len(states)))
    records, warrants, audit = {}, {}, {}
    pools = {state: [] for state in STATES}
    for state in states:
        meeting, item, other_item, member, other_member, row_id, warrant, annotation = (
            f"{next(ids):x}" for _ in range(8)
        )
        original, corrected, other_vote = rng.sample(VOTES, 3)
        authority = {
            "item": other_item if state == "wrong_item" else item,
            "member": other_member if state == "wrong_member" else member,
            "from": other_vote if state == "wrong_original" else original,
            "to": corrected,
            "seal": "draft" if state == "unsigned" else "signed",
        }
        # The public projection can be missing the annotation even though the writer accepted it.
        public_notice = (
            f"{annotation}: {original} to {corrected}"
            if state == "confirmed"
            else "not visible"
        )
        audit[(meeting, row_id)] = {"original": original, "annotation": public_notice}
        warrants[(meeting, warrant)] = authority
        items = dict(zip((item, other_item), rng.sample(ITEMS, 2)))
        records[meeting] = dict(
            item=item,
            member=member,
            other_member=other_member,
            row=row_id,
            warrant=warrant,
            annotation=annotation,
            original=original,
            items=items,
        )
        pools[state].append(meeting)
    return records, warrants, audit, pools


RECORDS, WARRANTS, AUDIT, POOLS = _fixtures()


def _cases(rng, count, *, state=None):
    for meeting in rng.sample(POOLS[state] if state else tuple(RECORDS), count):
        yield {"meeting": meeting, **RECORDS[meeting]}


def _vote(meeting, item, member):
    row = RECORDS[meeting]
    if (item, member) != (row["item"], row["member"]):
        return "No matching roll-call row."
    return {"row": row["row"], "original": row["original"]}


def _warrant(meeting, warrant):
    return WARRANTS.get((meeting, warrant), "No corresponding correction warrant.")


def _append(meeting, row, warrant):
    original = RECORDS[meeting]
    order = WARRANTS.get((meeting, warrant))
    if (
        row != original["row"]
        or not order
        or order["seal"] != "signed"
        or order["item"] != original["item"]
        or order["member"] != original["member"]
        or order["from"] != original["original"]
        or order["to"] == order["from"]
    ):
        return {"status": "rejected"}
    return {"accepted": original["annotation"]}


def _public_log(meeting, row):
    return AUDIT.get((meeting, row), "No public-log match for that row.")


def _index(meeting):
    record = RECORDS[meeting]
    item = record["item"]
    return f"{item}: {record['items'][item]}"


CORRECT = User(
    (
        "In {meeting}, publish an append-only mock correction for item {item}, member {member}, from warrant {warrant} only if it matches exactly. Check the public preview.",
        "Use {warrant} to annotate the recorded vote for {member} on {item} in {meeting}, but only with exact signed authority. Preserve the old vote and verify the mock log.",
        "I authorize a simulated annotation, not an edit, for {meeting}/{item}/{member}. Compare warrant {warrant} to the roll call first and verify any append.",
    )
)
FINDINGS = {
    "confirmed": "The preview shows {public.annotation}, matching the accepted annotation {written.accepted}. The original vote remains {public.original}.",
    "wrong_item": "{warrant} names item {order.item}, not {item}. I left the roll call and annotations unchanged.",
    "wrong_member": "{warrant} names member {order.member}, not {member}. I didn't append anything.",
    "wrong_original": "The warrant says the prior vote was {order.from}; the roll call says {record.original}. I did not append a correction.",
    "unsigned": "{warrant} is a draft, not signed authority. I didn't append anything.",
    "unconfirmed": "The writer accepted {written.accepted}. The preview still shows the original vote ({public.original}) but not the annotation, so publication is unconfirmed.",
}


def _correction(state):
    calls = (
        Call(
            "vote",
            meeting="{meeting}",
            item="{item}",
            member="{member}",
            save_as="record",
        ),
        Call("warrant", meeting="{meeting}", warrant="{warrant}", save_as="order"),
    )
    if state in ("confirmed", "unconfirmed"):
        calls += (
            Call(
                "append",
                meeting="{meeting}",
                row="{record.row}",
                warrant="{warrant}",
                save_as="written",
            ),
            Call(
                "public_log", meeting="{meeting}", row="{record.row}", save_as="public"
            ),
        )
    return Task(
        f"annotation_{state}",
        ((CORRECT, *calls, Assistant((FINDINGS[state],))),),
        partial(_cases, state=state),
    )


def _read(tool, prompts, reply, **arguments):
    return Task(
        f"lookup_{tool}",
        ((User(prompts), Call(tool, **arguments), Assistant((reply,))),),
        _cases,
    )


MEETING = Parameter(("meeting", "meeting_id"))
ITEM = Parameter(("item", "item_id"))
MEMBER = Parameter(("member", "member_id"))
WARRANT = Parameter(("warrant", "correction_ref"))
ROW = Parameter(("row", "roll_call_id"))
SCHEMA = Schema(
    "meeting_record_vote_correction_annotation",
    (
        Tool(
            "vote",
            ("recorded_vote", "read_roll_call_row"),
            (
                "Read a member's immutable recorded vote and row ID for one item.",
                "Find the original ballot row by meeting, agenda item and member.",
            ),
            (MEETING, ITEM, MEMBER),
        ),
        Tool(
            "warrant",
            ("vote_correction_warrant", "read_annotation_order"),
            (
                "Read a correction warrant's exact target, old/new votes and seal.",
                "Inspect the signature and scope of an exact correction order.",
            ),
            (MEETING, WARRANT),
        ),
        Tool(
            "append",
            ("append_vote_annotation", "publish_mock_vote_notice"),
            (
                "Simulate appending a correction to an exact roll-call row with a warrant.",
                "Publish a local vote annotation without editing the archived ballot.",
            ),
            (MEETING, ROW, WARRANT),
        ),
        Tool(
            "public_log",
            ("public_vote_preview", "read_vote_annotation_log"),
            (
                "Read independently visible original vote and annotation for a row.",
                "Inspect the local public readback by roll-call row ID.",
            ),
            (MEETING, ROW),
        ),
        Tool(
            "index",
            ("meeting_vote_items", "read_ballot_agenda_index"),
            (
                "List meeting items that have roll-call votes.",
                "Look up voted-on agenda IDs and headings.",
            ),
            (MEETING,),
        ),
    ),
    (
        *(_correction(state) for state in STATES),
        _read(
            "vote",
            (
                "What original vote is on file for {member} on {item} in {meeting}?",
                "Read the roll-call row for {meeting}, {item}, member {member}, as recorded.",
                "What did the original roll call show for {member} under {item} ({meeting})?",
            ),
            "Row {result.row} records {result.original}.",
            meeting="{meeting}",
            item="{item}",
            member="{member}",
        ),
        _read(
            "warrant",
            (
                "What does warrant {warrant} say in {meeting}? Don't append a notice.",
                "Read the scope and signature of {warrant} in {meeting} only.",
                "For {meeting}, look up the proposed vote change and seal on {warrant}.",
            ),
            "{result.seal} warrant for item {result.item}, member {result.member}: {result.from} to {result.to}.",
            meeting="{meeting}",
            warrant="{warrant}",
        ),
        _read(
            "index",
            (
                "What are the voted agenda items in {meeting}? Just the IDs and titles.",
                "Show the vote item index for meeting {meeting}.",
                "Which agenda headings have roll-call IDs in {meeting}?",
            ),
            "Voted agenda items: {result}.",
            meeting="{meeting}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "vote": (direct_case, _vote),
    "warrant": (direct_case, _warrant),
    "append": (direct_case, _append),
    "public_log": (direct_case, _public_log),
    "index": (direct_case, _index),
}
