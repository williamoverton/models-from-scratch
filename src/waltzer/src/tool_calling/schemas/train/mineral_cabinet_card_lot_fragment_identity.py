"""Distinguish physical piece identities from lots, cards, and pencilled references."""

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


OUTCOMES = ("matched", "stale", "unsigned", "ambiguous", "mismatched")


def _fixtures():
    rng = Random(34811)
    refs = iter(rng.sample(range(0x10000, 0x100000), len(OUTCOMES) * 192 * 14))
    lots, proofs, display, pools = {}, {}, {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for _ in range(192):
            lot, proof, old, new, unknown, possible, *ids = (
                f"{next(refs):05X}" for _ in range(14)
            )
            pieces = ids[: rng.randint(2, 4)]
            subject = rng.choice(pieces)
            cards = [f"{old}→{subject}"]
            cards.extend(
                f"{card}→{piece}"
                for card, piece in zip(
                    ids[4:7], (key for key in pieces if key != subject)
                )
            )
            if rng.random() < 0.7:
                cards.append(
                    f"{ids[7]}→{subject}"
                )  # A second card can refer to the same physical piece.
            unresolved = [unknown, possible][: rng.randint(1, 2)]
            rng.shuffle(cards)
            lots[lot] = (proof, old, new, subject, cards, unresolved)
            candidate = subject
            if outcome == "ambiguous":
                candidate = f"{subject} or {rng.choice([piece for piece in pieces if piece != subject])}"
            elif outcome == "mismatched":
                candidate = rng.choice([piece for piece in pieces if piece != subject])
            proofs[proof] = {
                "old": old,
                "new": new,
                "piece": candidate,
                "signoff": "draft" if outcome == "unsigned" else "signed",
            }
            display[lot] = {
                "card": new if outcome == "matched" else old,
                "piece": subject,
            }
            pools[outcome].append({"lot": lot, "note_ref": proof})
    return lots, proofs, display, pools


LOTS, PROOFS, DISPLAY, POOLS = _fixtures()


def _cards(lot):
    proof, _, _, _, cards, unresolved = LOTS[lot]
    return {
        "links": ", ".join(cards),
        "loose": ", ".join(unresolved),
        "relabel_note": proof,
    }


def _count(lot):
    _, _, _, _, cards, unresolved = LOTS[lot]
    pieces = {card.split("→")[1] for card in cards}
    return {"pieces": len(pieces), "cards": len(cards), "loose": ", ".join(unresolved)}


def _evidence(note):
    return PROOFS[note]


def _record(lot, old, new, piece):
    proof, source, replacement, identity, _, _ = LOTS[lot]
    signed = {"old": old, "new": new, "piece": piece, "signoff": "signed"}
    valid = (source, replacement, identity) == (old, new, piece) and PROOFS[
        proof
    ] == signed
    return {"status": "accepted" if valid else "refused"}


def _display(lot):
    return DISPLAY[lot]


def _cases(rng, count, *, outcome=None):
    return rng.sample(POOLS[outcome] if outcome else sum(POOLS.values(), []), count)


RELABEL = User(
    (
        "For lot {lot}, replace the old display card only if its signed note preserves one existing piece's identity. Check the public index afterward.",
        "Apply the relabel for {lot} only if the signed note links both cards to the same existing piece. Verify the public link if posted.",
        "Lot {lot}: follow its relabel note, but post only a signed, unambiguous replacement for the piece the old card already names. Check the public index if posted.",
    )
)
REPLIES = {
    "matched": "The relabel was accepted and the public index now links {result.card} to piece {result.piece}. The piece count did not change.",
    "stale": "The relabel was accepted, but the index still links card {result.card} to piece {result.piece}; I can't verify the replacement {proof.new} is live.",
    "unsigned": "The note proposes {proof.old} → {proof.new} but is unsigned. I left the card link unchanged.",
    "ambiguous": "The signed note lists {proof.piece}, not a unique piece identity. I made no change.",
    "mismatched": "The note names piece {proof.piece}, but the old card points to a different piece. I did not replace it.",
}


def _relabel(outcome):
    trace = (
        RELABEL,
        Call("cards", lot="{lot}", save_as="cards"),
        Call("evidence", note="{cards.relabel_note}", save_as="proof"),
    )
    if outcome in ("matched", "stale"):
        trace += (
            Call(
                "record",
                lot="{lot}",
                old="{proof.old}",
                new="{proof.new}",
                piece="{proof.piece}",
                save_as="receipt",
            ),
            Call("display", lot="{lot}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


LOT = Parameter(("lot", "lot_key"))
SCHEMA = Schema(
    id="mineral_cabinet_card_lot_fragment_identity",
    tools=(
        Tool(
            "cards",
            ("lot_card_links", "read_lot_roster"),
            (
                "Read card-to-piece links, loose references and note key.",
                "List raw lot card links and relabel-note reference.",
            ),
            (LOT,),
        ),
        Tool(
            "count",
            ("count_lot_pieces", "lot_identity_tally"),
            (
                "Deduplicate confirmed pieces and list loose references.",
                "Tally distinct confirmed pieces separately from cards.",
            ),
            (LOT,),
        ),
        Tool(
            "evidence",
            ("read_relabel_note", "relabel_signoff"),
            (
                "Read proposed card replacement and signature.",
                "Read the relabel identity and signoff.",
            ),
            (Parameter(("note", "note_key")),),
        ),
        Tool(
            "record",
            ("post_card_relabel", "replace_card_link"),
            (
                "Post a signed card replacement for one existing piece.",
                "Log approved old/new card IDs without changing piece identity.",
            ),
            (
                LOT,
                Parameter(("old", "old_card")),
                Parameter(("new", "new_card")),
                Parameter(("piece", "piece_key")),
            ),
        ),
        Tool(
            "display",
            ("read_public_card_link", "lookup_display_index"),
            (
                "Read the independently displayed card-to-piece pair.",
                "Check which card link is live in the public index.",
            ),
            (LOT,),
        ),
    ),
    tasks=(
        *(_relabel(outcome) for outcome in OUTCOMES),
        Task(
            "count",
            (
                (
                    User(
                        (
                            "For lot {lot}, count distinct confirmed pieces and flag loose references. Don't count cards as pieces.",
                            "How many separately identified pieces does {lot} contain? List the unresolved references separately.",
                            "Give me the deduplicated piece tally for {lot}, with any loose refs kept out of the total.",
                        )
                    ),
                    Call("count", lot="{lot}"),
                    Assistant(
                        (
                            "Lot {lot} has {result.pieces} confirmed pieces across {result.cards} linked cards. Not counted: {result.loose}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory",
            (
                (
                    User(
                        (
                            "Transcribe the raw card-to-piece links for lot {lot}, including any loose refs.",
                            "For {lot}, show the card links as written, not a distinct-piece tally.",
                            "What links and unassigned references are written on lot {lot}'s roster?",
                        )
                    ),
                    Call("cards", lot="{lot}"),
                    Assistant(
                        ("Card → piece: {result.links}. Unassigned: {result.loose}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "note",
            (
                (
                    User(
                        (
                            "Read relabel note {note_ref}: what change does it propose and is it signed?",
                            "Check the signoff on note {note_ref} and quote its card IDs and piece reference.",
                            "What does {note_ref} authorize, if anything? Read the note only.",
                        )
                    ),
                    Call("evidence", note="{note_ref}"),
                    Assistant(
                        (
                            "Note {note_ref} ({result.signoff}): replace {result.old} with {result.new}, for piece reference {result.piece}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "public",
            (
                (
                    User(
                        (
                            "Which card and piece are paired publicly for lot {lot}?",
                            "Look at the public index for {lot}; report its actual card link, not the proposal.",
                            "Read the live display link on lot {lot}; no changes.",
                        )
                    ),
                    Call("display", lot="{lot}"),
                    Assistant(
                        (
                            "The public index links card {result.card} to piece {result.piece}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "cards": _cards,
        "count": _count,
        "evidence": _evidence,
        "record": _record,
        "display": _display,
    }.items()
}
