"""Sequence published handout text, never direct shuttle operations."""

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


_VENUES = (
    "Alder",
    "Ash",
    "Birch",
    "Cedar",
    "Dogwood",
    "Elm",
    "Fir",
    "Hazel",
    "Larch",
    "Maple",
    "Oak",
    "Pine",
    "Rowan",
    "Willow",
)
_EDITIONS = (
    "arrival",
    "community",
    "conference",
    "family",
    "festival",
    "guest",
    "matinee",
    "member",
    "open day",
    "preview",
    "reunion",
    "school",
    "staff",
    "volunteer",
)
_LINES = (
    "Save the confirmation email.",
    "Have the booking code handy.",
    "Keep the claim slip.",
    "Check the name on your pass.",
    "Keep both parts of your ticket.",
    "Save a copy of your pass.",
    "Retain your group confirmation.",
    "Keep your acknowledgement card.",
)
_OUTCOMES = ("agrees", "draft", "tied", "copy_order", "copy_text", "no_copy")


def _fixtures():
    rng = Random(81423)
    specs = list(product(_VENUES, _EDITIONS, _OUTCOMES))
    rng.shuffle(specs)
    codes = iter(rng.sample(range(0x10000, 0x100000), len(specs) * 4))
    packets, deposits, cards = {}, {}, {}
    for venue, edition, outcome in specs:
        packet, filing, a, b = (f"{next(codes):05x}" for _ in range(4))
        first, second, other = rng.sample(_LINES, 3)
        pos = rng.randrange(1, 12)
        late = pos if outcome == "tied" else pos + rng.randrange(1, 4)
        public = "proof" if outcome == "draft" else "published"
        rows = [(a, pos, "published"), (b, late, public)]
        rng.shuffle(rows)
        filed_a, filed_b = first, second
        if outcome == "copy_text":
            if rng.getrandbits(1):
                filed_a = other
            else:
                filed_b = other
        if public != "published":
            filed_b = "not released"
        cards[a] = {"state": "published", "text": filed_a}
        cards[b] = {"state": public, "text": filed_b}
        filed = ((a, filed_a), (b, filed_b))
        deposits[filing] = (
            {"filing": "missing"}
            if outcome == "no_copy"
            else {"cards_in_order": filed[::-1] if outcome == "copy_order" else filed}
        )
        packets[packet] = {
            "venue": venue,
            "edition": edition,
            "outcome": outcome,
            "filing": filing,
            "rows": rows,
            "a": a,
            "b": b,
            "first": first,
            "second": second,
            "proof": rng.choice(
                ("awaiting copy edit", "awaiting sign-off", "under review")
            )
            if public == "proof"
            else "none open",
        }
    return packets, deposits, cards


_PACKETS, _DEPOSITS, _CARDS = _fixtures()


def _register(packet, view):
    row = _PACKETS[packet]
    result = {"entries": row["rows"], "columns": "card, position, state"}
    if view == "public_text":
        texts = {row["a"]: row["first"], row["b"]: row["second"]}
        result["filing"] = row["filing"]
        result["source"] = {
            card: texts[card] for card, _, state in row["rows"] if state == "published"
        }
    return result


def _filed_order(filing):
    return _DEPOSITS[filing]


def _card(card):
    return _CARDS[card]


def _proof(packet):
    return {"proof_queue": _PACKETS[packet]["proof"]}


def _cover(packet):
    row = _PACKETS[packet]
    return {"venue": row["venue"], "edition": row["edition"]}


def _cases(rng, count, outcome=None):
    pool = [
        (packet, row)
        for packet, row in _PACKETS.items()
        if outcome is None or row["outcome"] == outcome
    ]
    for packet, row in rng.sample(pool, count):
        yield {
            "packet": packet,
            "label": f"{row['venue']} {row['edition']}",
            "card": rng.choice((row["a"], row["b"])),
            "first": row["first"],
            "second": row["second"],
            "order": " then ".join(
                f"{code} at {pos} ({state})"
                for code, pos, state in sorted(row["rows"], key=lambda item: item[1])
            ),
        }


PACKET = Parameter(("packet", "handout_ref"))
FILING = Parameter(("filing", "file_copy_ref"))
CARD = Parameter(("card", "instruction_ref"))
VIEW = Parameter(("view", "register_view"))
REGISTER = Call("register", packet="{packet}", view="public_text", save_as="reg")
POSITIONS = Call("register", packet="{packet}", view="positions")
FILE = Call("filing", filing="{reg.filing}", save_as="file")
SEQUENCE = User(
    (
        "Quote the two published cards in transfer order for {label}, packet {packet}, only if the filed order and both lines agree.",
        "For {packet} ({label}), give the exact two public handoff lines in order. Hold the quote unless the filing confirms their order and wording.",
        "Check the two-card sequence for {label} / {packet} against the filed order and text. Quote it only if both cards are published and the checks pass.",
    )
)


def _task(task_id, prompt, reply, *calls, outcome=None):
    return Task(
        task_id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="shuttle_passenger_notice_transfer_sequence",
    offer_all_tools=True,
    tools=(
        Tool(
            "register",
            ("read_transfer_register", "packet_position_index"),
            (
                "Use positions for metadata only or public_text for wording and filing.",
                "Read positions alone, or public_text to include released lines and the filing reference.",
            ),
            (PACKET, VIEW),
        ),
        Tool(
            "filing",
            ("read_filed_card_order", "filed_packet_positions"),
            (
                "Read card IDs and text in order from the separately filed copy.",
                "Look up the ordered public card text in a filed packet.",
            ),
            (FILING,),
        ),
        Tool(
            "card",
            ("read_public_card_copy", "lookup_filed_instruction"),
            (
                "Read a filed card's public text, if released.",
                "Inspect publication state and text for one card copy.",
            ),
            (CARD,),
        ),
        Tool(
            "proof",
            ("read_proof_queue", "packet_copy_review"),
            (
                "Read the packet's internal proof status without quoting it.",
                "Check for pending copy review on a packet.",
            ),
            (PACKET,),
        ),
        Tool(
            "cover",
            ("read_packet_cover", "lookup_handout_label"),
            (
                "Read the venue and edition from a packet cover.",
                "Identify a handout by its recorded cover labels.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        _task(
            "agrees",
            SEQUENCE,
            "Verified published sequence: 1. {first} 2. {second}",
            REGISTER,
            FILE,
            outcome="agrees",
        ),
        _task(
            "draft",
            SEQUENCE,
            "One card is still a proof. I won't quote a two-card public sequence.",
            REGISTER,
            outcome="draft",
        ),
        _task(
            "tied",
            SEQUENCE,
            "Both cards are published, but they share a position. No ordered quote until the register is corrected.",
            REGISTER,
            outcome="tied",
        ),
        _task(
            "copy_order",
            SEQUENCE,
            "The filed copy puts the cards in the opposite order. No verified sequence to quote.",
            REGISTER,
            FILE,
            outcome="copy_order",
        ),
        _task(
            "copy_text",
            SEQUENCE,
            "The filed order agrees, but the wording doesn't match the register. I'm withholding the quote.",
            REGISTER,
            FILE,
            outcome="copy_text",
        ),
        _task(
            "no_copy",
            SEQUENCE,
            "The register has two public cards, but the filed copy is missing. I can't verify or quote the sequence.",
            REGISTER,
            FILE,
            outcome="no_copy",
        ),
        _task(
            "positions",
            User(
                (
                    "List the indexed positions and release states for {packet} ({label}), without quoting the lines.",
                    "For {label}, packet {packet}, show card positions and whether each is public. Index only.",
                    "Read the position register for {packet} / {label}. Skip the filing check and the card text.",
                )
            ),
            "Indexed cards: {order}.",
            POSITIONS,
        ),
        _task(
            "single_card",
            User(
                (
                    "For card {card}, read just its publication state and any released text from the filed copy.",
                    "Look up filed instruction {card}; don't reconstruct a sequence or quote a proof.",
                    "Give me the public wording and release state of card {card} alone.",
                )
            ),
            "Filed card: {result.state}. Public text: {result.text}",
            Call("card", card="{card}"),
        ),
        _task(
            "proof_queue",
            User(
                (
                    "Any pending copy review for {label} packet {packet}? Don't quote or order the cards.",
                    "Check just the proof queue for {packet} ({label}).",
                    "What's the internal copy review status for {packet}, {label}? No text needed.",
                )
            ),
            "Proof queue: {result.proof_queue}.",
            Call("proof", packet="{packet}"),
        ),
        _task(
            "cover",
            User(
                (
                    "Read the venue and edition printed on packet {packet}'s cover.",
                    "What handout is {packet}? I only need its recorded venue and edition.",
                    "Identify {packet} by its cover labels, not the notice text.",
                )
            ),
            "Cover: {result.venue}, {result.edition} edition.",
            Call("cover", packet="{packet}"),
        ),
    ),
)

SIMULATIONS = {
    "register": (direct_case, _register),
    "filing": (direct_case, _filed_order),
    "card": (direct_case, _card),
    "proof": (direct_case, _proof),
    "cover": (direct_case, _cover),
}
