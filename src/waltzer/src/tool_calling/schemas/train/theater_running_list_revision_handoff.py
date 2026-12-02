"""Compare the posted running list, a proposed revision and the dresser's acknowledgement."""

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


_SHOWS = (
    "Thu matinee",
    "Thu evening",
    "Fri matinee",
    "Fri evening",
    "Sat matinee",
    "Sat evening",
)
_DRESSERS = ("Nell", "Kit", "Ren", "Ada", "Sol", "Mika")
_ACTIONS = (
    "set gloves",
    "hang coat",
    "lay out sash",
    "move cloak",
    "check buckles",
    "fold shawl",
    "set veil",
)
_PLACES = ("wing L", "wing R", "rack A", "rack B", "bay 1", "bay 2", "crossover")


def _fixtures():
    rng = Random("running list revision handoff")
    outcomes = [
        "eligible",
        "draft",
        "unpublished",
        "cue mismatch",
        "other show",
        "already",
    ] * 220
    rng.shuffle(outcomes)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 5 * len(outcomes)))
    specs = rng.sample(
        list(product(_SHOWS, _DRESSERS, range(1, 13), _ACTIONS, _PLACES)), len(outcomes)
    )
    packets, posted, proposals, acks = {}, {}, {}, {}
    for (show, dresser, cue, action, place), outcome in zip(specs, outcomes):
        sheet, list_ref, proposal, ack, receipt = (
            f"{next(refs):06X}" for _ in range(5)
        )
        old, new = (f"r{number}" for number in sorted(rng.sample(range(10, 80), 2)))
        other_place = rng.choice(
            [location for location in _PLACES if location != place]
        )
        proposal_show = (
            show
            if outcome != "other show"
            else rng.choice([s for s in _SHOWS if s != show])
        )
        active = new if outcome in ("eligible", "cue mismatch", "already") else old
        posted_place = place if outcome in ("eligible", "already") else other_place
        packets[sheet] = {
            "show": show,
            "dresser": dresser,
            "list": list_ref,
            "proposal": proposal,
            "ack": ack,
            "receipt": receipt,
        }
        posted[list_ref] = {
            "show": show,
            "revision": active,
            "cue": f"Q{cue} {action} @ {posted_place}",
        }
        proposals[proposal] = {
            "show": proposal_show,
            "revision": new,
            "cue": f"Q{cue} {action} @ {place}",
            "approval": "draft" if outcome == "draft" else "approved",
        }
        before = new if outcome == "already" else rng.choice((old, "none"))
        acks[ack] = {"show": show, "dresser": dresser, "revision": before}
        observed = new if rng.randrange(4) else before
        acks[receipt] = {"show": show, "dresser": dresser, "revision": observed}
    return packets, posted, proposals, acks


_PACKETS, _POSTED, _PROPOSALS, _ACKS = _fixtures()


def _packet(sheet):
    return {key: value for key, value in _PACKETS[sheet].items() if key != "receipt"}


def _posted(list_ref):
    return _POSTED[list_ref]


def _proposal(proposal):
    return _PROPOSALS[proposal]


def _ack(ledger):
    return _ACKS[ledger]


def _blocker(packet, posted, proposal, ack):
    if proposal["show"] != packet["show"]:
        return "the proposal is for a different performance"
    if proposal["approval"] != "approved":
        return "the proposal is still a draft"
    if (posted["show"], posted["revision"]) != (proposal["show"], proposal["revision"]):
        return "the approved proposal is not the posted list"
    if posted["cue"] != proposal["cue"]:
        return "the posted cue differs from the proposal"
    if (ack["show"], ack["dresser"], ack["revision"]) == (
        packet["show"],
        packet["dresser"],
        proposal["revision"],
    ):
        return "this dresser already acknowledged the posted revision"
    return ""


def _record(sheet):
    packet = _PACKETS[sheet]
    proposal = _proposal(packet["proposal"])
    if _blocker(packet, _posted(packet["list"]), proposal, _ack(packet["ack"])):
        return {"status": "blocked"}
    return {"revision": proposal["revision"], "receipt": packet["receipt"]}


def _cases(view):
    def cases(rng, count):
        pool = {}
        for sheet, packet in _PACKETS.items():
            posted, proposal, ack = (
                _posted(packet["list"]),
                _proposal(packet["proposal"]),
                _ack(packet["ack"]),
            )
            reason = _blocker(packet, posted, proposal, ack)
            if (view == "eligible" and reason) or (view == "blocked" and not reason):
                continue
            values = {"posted": posted, "proposal": proposal, "ack": ack}.get(view)
            signature = (
                tuple(values.values())
                if values is not None
                else (*posted.values(), *proposal.values(), *ack.values())
            )
            pool.setdefault(signature, []).append(sheet)
        for signature in rng.sample(list(pool), count):
            sheet = rng.choice(pool[signature])
            packet = _PACKETS[sheet]
            posted, proposal, ack = (
                _posted(packet["list"]),
                _proposal(packet["proposal"]),
                _ack(packet["ack"]),
            )
            reason = _blocker(packet, posted, proposal, ack)
            observed = _ack(packet["receipt"])
            match = (observed["show"], observed["dresser"], observed["revision"]) == (
                packet["show"],
                packet["dresser"],
                proposal["revision"],
            )
            yield {
                "sheet": sheet,
                "show": packet["show"],
                "dresser": packet["dresser"],
                "list_ref": packet["list"],
                "proposal_ref": packet["proposal"],
                "ack_ref": packet["ack"],
                "reason": reason or "ready to acknowledge",
                "match": "agrees" if match else "does not agree",
            }

    return cases


_SHEET = Parameter(("sheet", "handoff_ref"))
_LIST_REF = Parameter(("list_ref", "list"))
_PROPOSAL = Parameter(("proposal", "edit_ref"))
_LEDGER = Parameter(("ledger", "ack_ref"))
_CONTEXT = Call("packet", save_as="packet", sheet="{sheet}")
_POST = Call("posted", save_as="posted", list_ref="{packet.list}")
_DRAFT = Call("proposal", save_as="proposal", proposal="{packet.proposal}")
_ACK = Call("ack", save_as="ack", ledger="{packet.ack}")
_POST_LINE = "Posted {posted.show} {posted.revision}: {posted.cue}."
_PROPOSAL_LINE = "Proposal {proposal.show} {proposal.revision} ({proposal.approval}): {proposal.cue}."
_ACK_LINE = "{ack.show}, dresser {ack.dresser}: acknowledgement {ack.revision}."
_STATUS = _POST_LINE + " " + _PROPOSAL_LINE + " " + _ACK_LINE + " Finding: {reason}."
_CONDITIONAL = User(
    (
        "{sheet}, {show}, {dresser}: acknowledge only an approved, posted, unacknowledged proposal for this show. Verify any write.",
        "At {sheet}, log and verify {dresser}'s ack only if the proposal is approved, posted for {show}, and not already acknowledged.",
        "For {show}, record {dresser}'s ack at {sheet} only if approved, posted for that show and not already acknowledged. Read it back.",
    )
)

SCHEMA = Schema(
    id="theater_running_list_revision_handoff",
    offer_all_tools=True,
    tools=(
        Tool(
            "packet",
            ("read_handoff", "lookup_dresser_sheet"),
            (
                "Read handoff scope and linked record refs.",
                "Get show, dresser and list/proposal/ledger refs.",
            ),
            (_SHEET,),
        ),
        Tool(
            "posted",
            ("read_posted_list", "get_approved_list"),
            (
                "Read the official show revision and cue.",
                "Get the posted cue and revision for one show.",
            ),
            (_LIST_REF,),
        ),
        Tool(
            "proposal",
            ("read_proposal", "get_list_edit"),
            (
                "Read proposal scope, revision, cue and approval.",
                "Get the proposed cue and draft/approved status.",
            ),
            (_PROPOSAL,),
        ),
        Tool(
            "ack",
            ("read_ack", "inspect_ack_log"),
            (
                "Read show, dresser and revision by ledger ref.",
                "Read acknowledgement by ledger ref or receipt.",
            ),
            (_LEDGER,),
        ),
        Tool(
            "record",
            ("record_ack", "acknowledge_revision"),
            (
                "Acknowledge the eligible proposal; return a receipt.",
                "Record an eligible revision for the scoped dresser.",
            ),
            (_SHEET,),
        ),
    ),
    tasks=(
        Task(
            "posted",
            (
                (
                    User(
                        (
                            "Read the approved running-list line and revision at {list_ref}.",
                            "What is posted in list record {list_ref}? Give me the show, revision and cue.",
                            "Report only the official list entry at {list_ref}, not a proposal.",
                        )
                    ),
                    Call("posted", save_as="posted", list_ref="{list_ref}"),
                    Assistant((_POST_LINE,)),
                ),
            ),
            _cases("posted"),
        ),
        Task(
            "proposal",
            (
                (
                    User(
                        (
                            "Look up proposed edit {proposal_ref}, including its approval state and scope.",
                            "Does the submission {proposal_ref} say draft or approved? Give me its cue and show too.",
                            "Tell me exactly what change {proposal_ref} proposes and for which show.",
                        )
                    ),
                    Call("proposal", save_as="proposal", proposal="{proposal_ref}"),
                    Assistant((_PROPOSAL_LINE,)),
                ),
            ),
            _cases("proposal"),
        ),
        Task(
            "ledger",
            (
                (
                    User(
                        (
                            "What has {dresser} acknowledged for {show} in ledger row {ack_ref}?",
                            "Read {ack_ref} for {dresser} on {show}; no acknowledgement write.",
                            "Look up the acknowledgement only: {ack_ref}, {show}, dresser {dresser}.",
                        )
                    ),
                    Call("ack", save_as="ack", ledger="{ack_ref}"),
                    Assistant((_ACK_LINE,)),
                ),
            ),
            _cases("ack"),
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Compare posted and proposed revisions at {sheet} and tell me where the dresser stands; don't acknowledge.",
                            "Audit {sheet} for exact show, approval, posting and existing acknowledgement. No writes.",
                            "Read the three records for {sheet}; what's keeping this revision from being ready, if anything?",
                        )
                    ),
                    _CONTEXT,
                    _POST,
                    _DRAFT,
                    _ACK,
                    Assistant((_STATUS,)),
                ),
            ),
            _cases("compare"),
        ),
        Task(
            "conditional_blocked",
            (
                (
                    _CONDITIONAL,
                    _CONTEXT,
                    _POST,
                    _DRAFT,
                    _ACK,
                    Assistant(("No acknowledgement recorded: {reason}.",)),
                ),
            ),
            _cases("blocked"),
        ),
        Task(
            "conditional_eligible",
            (
                (
                    _CONDITIONAL,
                    _CONTEXT,
                    _POST,
                    _DRAFT,
                    _ACK,
                    Call("record", save_as="write", sheet="{sheet}"),
                    Call("ack", ledger="{write.receipt}"),
                    Assistant(
                        (
                            "Expected {write.revision}. Ledger: {result.show}, {result.dresser}, {result.revision}. It {match}.",
                        )
                    ),
                ),
            ),
            _cases("eligible"),
        ),
    ),
)

SIMULATIONS = {
    "packet": (direct_case, _packet),
    "posted": (direct_case, _posted),
    "proposal": (direct_case, _proposal),
    "ack": (direct_case, _ack),
    "record": (direct_case, _record),
}
