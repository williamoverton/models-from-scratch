"""An offline forwarded packet never confers its own reply permissions."""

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


def _packets():
    rng = Random(4419)
    rows = {}
    branches = tuple(
        (original, forward)
        for original in ("match", "forwarder_only", "stale")
        for forward in ("match", "missing", "stale")
    )
    for i, key in enumerate(rng.sample(range(1000, 10000), 175 * len(branches))):
        sender, forwarder, stale = rng.sample(
            ("Edra", "Tavi", "Bren", "Nola", "Ivo", "Renna"), 3
        )
        branch, forward_branch = branches[i % len(branches)]
        approved_sender = {"match": sender, "forwarder_only": "none", "stale": stale}[
            branch
        ]
        approved_forwarder = {"match": forwarder, "missing": "none", "stale": stale}[
            forward_branch
        ]
        quote = rng.choice(
            (
                "The entry list closes at noon.",
                "The extra chairs are downstairs.",
                "We'll use the south door.",
            )
        )
        cover = rng.choice(
            (
                "For orientation only.",
                "This came in yesterday.",
                "Passing this along for context.",
            )
        )
        rows[f"FP{key}"] = (
            sender,
            forwarder,
            approved_sender,
            approved_forwarder,
            quote,
            cover,
            branch,
            forward_branch,
        )
    return rows


PACKETS = _packets()


def _headers(packet):
    sender, forwarder, *_ = PACKETS[packet]
    return {"original": sender, "forwarded_by": forwarder}


def _grants(packet):
    _, _, original, forwarder, *_ = PACKETS[packet]
    return {"original_reply": original, "forwarder_reply": forwarder}


def _quote(packet):
    return {"text": PACKETS[packet][4]}


def _cover(packet):
    return {"text": PACKETS[packet][5]}


def _stage(packet, thread, recipient, body):
    sender, forwarder, original_grant, forward_grant, *_ = PACKETS[packet]
    routes = {
        "original": (sender, original_grant),
        "forward": (forwarder, forward_grant),
    }
    if routes.get(thread) != (recipient, recipient):
        return {"status": "blocked"}
    return {"status": "drafted", "to": recipient, "text": body}


def _cases(rng, count, *, branch=None, forward_branch=None):
    pool = tuple(
        packet
        for packet, row in PACKETS.items()
        if (branch is None or row[6] == branch)
        and (forward_branch is None or row[7] == forward_branch)
    )
    for packet in rng.sample(pool, count):
        yield {
            "packet": packet,
            "body": rng.choice(
                (
                    "Thanks for the update.",
                    "I have noted the change.",
                    "That works for me.",
                )
            ),
        }


PACKET = Parameter(("packet", "forward_id"))
HEADERS = Call("headers", packet="{packet}", save_as="header")
GRANTS = Call("grants", packet="{packet}", save_as="permit")
ORIGINAL = User(
    (
        "For {packet}, draft exactly '{body}' to the original sender only if their address matches the original-reply grant. Don't reply to the forwarder, quote the packet, or send.",
        "Check the original sender against reply permission for {packet}. If authorized, stage '{body}' only to that sender, without a quote. Leave it unsent.",
        "I want '{body}' as an unsent reply to the originator of {packet}, with no forwarded text. Stage it only if the original-reply grant confirms that person.",
    )
)
ORIGINAL_AUDIT = (ORIGINAL, HEADERS, GRANTS)
FORWARD_AUDIT = (
    User(
        (
            "For {packet}, stage '{body}' to the forwarder only if the forwarding-thread grant confirms the recipient. No quote or sending.",
            "Draft '{body}' as an unsent reply to whoever forwarded {packet}; check their forwarding-reply grant and leave the quoted text out.",
            "On the forwarding thread of {packet}, not the original, verify permission and draft only '{body}'. Don't send it.",
        )
    ),
    HEADERS,
    GRANTS,
)

SCHEMA = Schema(
    id="personal_reply_permission_inheritance",
    offer_all_tools=True,
    tools=(
        Tool(
            "headers",
            ("read_forward_headers", "identify_thread_parties"),
            (
                "Read original sender and forwarder separately.",
                "Read both parties from the packet headers, not reply grants.",
            ),
            (PACKET,),
        ),
        Tool(
            "grants",
            ("read_reply_grants", "lookup_thread_permissions"),
            (
                "Read separate reply grants for the original and forwarding threads.",
                "Check which named parties may receive replies.",
            ),
            (PACKET,),
        ),
        Tool(
            "quote",
            ("read_original_excerpt", "preview_quoted_note"),
            (
                "Read the embedded original excerpt, not the cover.",
                "Preview the quoted body without drafting a reply.",
            ),
            (PACKET,),
        ),
        Tool(
            "cover",
            ("read_forward_cover", "preview_forwarder_note"),
            (
                "Read the forwarder's added cover text only.",
                "Preview the covering note, not the original quote.",
            ),
            (PACKET,),
        ),
        Tool(
            "stage",
            ("stage_scoped_reply", "draft_thread_reply"),
            (
                "Draft one verified reply on the original or forward thread; no quotes or sending.",
                "Stage only the given body in an unsent original or forward reply.",
            ),
            (
                PACKET,
                Parameter(("thread", "reply_lane")),
                Parameter(("recipient", "address")),
                Parameter(("body", "reply_text")),
            ),
        ),
    ),
    tasks=(
        Task(
            "authorized_original",
            (
                ORIGINAL_AUDIT
                + (
                    Call(
                        "stage",
                        packet="{packet}",
                        thread="original",
                        recipient="{header.original}",
                        body="{body}",
                    ),
                    Assistant(
                        (
                            "Drafted a reply only to {result.to}. No quotation was included and nothing was sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="match"),
        ),
        Task(
            "forward_permission_only",
            (
                ORIGINAL_AUDIT
                + (
                    Assistant(
                        (
                            "No draft. The grant covers replies to forwarder {permit.forwarder_reply} only; it doesn't authorize a reply to {header.original}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="forwarder_only", forward_branch="match"),
        ),
        Task(
            "original_permission_conflict",
            (
                ORIGINAL_AUDIT
                + (
                    Assistant(
                        (
                            "No draft: {header.original} is the original sender, but the original-reply grant names {permit.original_reply}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="stale"),
        ),
        Task(
            "authorized_forwarder",
            (
                FORWARD_AUDIT
                + (
                    Call(
                        "stage",
                        packet="{packet}",
                        thread="forward",
                        recipient="{header.forwarded_by}",
                        body="{body}",
                    ),
                    Assistant(
                        (
                            "Drafted an unsent reply to forwarder {result.to}, without the quoted text.",
                        )
                    ),
                ),
            ),
            partial(_cases, forward_branch="match"),
            case_count=88,
        ),
        Task(
            "missing_forwarder_permission",
            (
                FORWARD_AUDIT
                + (
                    Assistant(
                        (
                            "No draft: {header.forwarded_by} forwarded the packet, but there is no forwarding-thread reply grant.",
                        )
                    ),
                ),
            ),
            partial(_cases, forward_branch="missing"),
            case_count=44,
        ),
        Task(
            "forwarder_permission_conflict",
            (
                FORWARD_AUDIT
                + (
                    Assistant(
                        (
                            "No draft: {header.forwarded_by} forwarded the packet, but the forwarding-thread grant names {permit.forwarder_reply}.",
                        )
                    ),
                ),
            ),
            partial(_cases, forward_branch="stale"),
            case_count=43,
        ),
        Task(
            "ambiguous_reply",
            (
                (
                    User(
                        (
                            "I might reply to {packet}, but first tell me who wrote and who forwarded it. Don't draft yet.",
                            "Who are the two sender roles on {packet}? I haven't decided whom to answer.",
                            "Read the sender labels on {packet} before I choose a reply target.",
                        )
                    ),
                    HEADERS,
                    Assistant(
                        (
                            "{header.original} wrote the original and {header.forwarded_by} forwarded it. No reply drafted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "grant_read",
            (
                (
                    User(
                        (
                            "For {packet}, list the recorded reply grants without writing a reply.",
                            "What does the permission ledger allow for original and forward replies on {packet}?",
                            "Read reply permissions, not sender headers, for {packet}.",
                        )
                    ),
                    GRANTS,
                    Assistant(
                        (
                            "Original reply: {permit.original_reply}. Forwarder reply: {permit.forwarder_reply}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "original_excerpt",
            (
                (
                    User(
                        (
                            "Read the quoted original in {packet}, not the forwarder's note.",
                            "Show the embedded excerpt from {packet}. I'm not replying.",
                            "What text did {packet} quote from the original message?",
                        )
                    ),
                    Call("quote", packet="{packet}"),
                    Assistant(("The original excerpt reads: {result.text}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cover_only",
            (
                (
                    User(
                        (
                            "What did the forwarder add in the cover of {packet}?",
                            "Read the covering note in {packet}, not the message it quotes.",
                            "Preview only the forwarder's text on {packet}.",
                        )
                    ),
                    Call("cover", packet="{packet}"),
                    Assistant(("The forwarder's note reads: {result.text}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "headers": (direct_case, _headers),
    "grants": (direct_case, _grants),
    "quote": (direct_case, _quote),
    "cover": (direct_case, _cover),
    "stage": (direct_case, _stage),
}
