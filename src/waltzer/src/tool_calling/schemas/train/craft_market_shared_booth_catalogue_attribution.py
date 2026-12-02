"""Keep shared-booth maker credit bound to the exact listing."""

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


def _records():
    rng = Random(71193)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 4096 * 4))
    for index in range(4096):
        booth = f"{('Canal', 'Grove', 'Depot', 'Orchard')[index // 1024]} {index % 1024 + 1}"
        listing, neighbor, note, other_note = (f"{next(refs):x}" for _ in range(4))
        title = rng.choice(
            ("Ripple Cup", "Seed Tray", "Little Loom", "Moth Pin", "Arc Bowl")
        )
        first, second, third = rng.sample(
            ("Inez", "Oona", "Farah", "Hana", "Neri", "Vik", "Mira"), 3
        )
        joint = rng.choice((False, True))
        credit = (
            rng.choice((f"{first} with {second}", f"{second} & {first}"))
            if joint
            else first
        )
        note_listing = rng.choices((listing, neighbor), (5, 1))[0]
        signed = rng.choices((True, False), (5, 1))[0]
        published = rng.choices(
            (credit, third, f"{second} / {first}", first), (4, 2, 1, 1)
        )[0]
        cards = {
            "front": dict(item=listing, note=note),
            "side": dict(item=neighbor, note=other_note),
        }
        doc = (note_listing, signed, credit if note_listing == listing else third)
        yield booth, (title, cards, doc, third, published)


_BOOTHS = dict(_records())
_NOTES = {}
for _, cards, document, other_credit, _ in _BOOTHS.values():
    for position, card in cards.items():
        data = document if position == "front" else (card["item"], True, other_credit)
        _NOTES[card["note"]] = dict(item=data[0], signed=data[1], exact=data[2])


def _cards(booth):
    title, cards, *_ = _BOOTHS[booth]
    return {"same_title": title, **cards}


def _document(note):
    return _NOTES[note]


def _proof(booth):
    _, cards, _, other_credit, published = _BOOTHS[booth]
    return {
        "printed": {
            cards["front"]["item"]: published,
            cards["side"]["item"]: other_credit,
        }
    }


def _eligibility(item, note):
    doc = _document(note)
    problems = []
    if doc["item"] != item:
        problems.append("note belongs to another listing")
    if not doc["signed"]:
        problems.append("note unsigned")
    return "; ".join(problems)


def _preview(item, note):
    problem = _eligibility(item, note)
    return {
        "summary": f"Ineligible: {problem}"
        if problem
        else f"Would print '{_document(note)['exact']}'"
    }


def _stage(item, note):
    problem = _eligibility(item, note)
    return (
        {"blocked": problem} if problem else {"draft_credit": _document(note)["exact"]}
    )


def _cases(rng, count, *, eligible=None):
    candidates = []
    for booth, (_, cards, _, _, published) in _BOOTHS.items():
        front = cards["front"]
        item, note = front["item"], front["note"]
        problem = _eligibility(item, note)
        if eligible is not None and eligible != (not problem):
            continue
        candidates.append(
            {
                "booth": booth,
                "note": note,
                "problem": problem,
                "printed": published,
                "comparison": "matches"
                if published == _NOTES[note]["exact"]
                else "differs from",
            }
        )
    return rng.sample(candidates, count)


BOOTH = Parameter(("booth", "booth_label"))
NOTE = Parameter(("note", "credit_ref"))
ITEM = Parameter(("item", "listing_ref"))
CARDS = Call("cards", booth="{booth}", save_as="cards")
DOC = Call("document", note="{cards.front.note}", save_as="doc")
PROOF = Call("proof", booth="{booth}", save_as="proof")
ARGS = {"item": "{cards.front.item}", "note": "{cards.front.note}"}
CHANGE = User(
    (
        "Stage the exact documented maker credit for the front card at {booth}, but only on a signed note for that listing. Leave the side card alone.",
        "At {booth}, change only the front card's draft credit if its note is signed and covers that exact listing. Preserve the note's spelling and order.",
        "Please put the documented credit on the {booth} front-card draft, only with matching signed paperwork. Don't touch the other card.",
    )
)
PREVIEW = User(
    (
        "Preview the exact maker credit for the front card at {booth}; tell me if it can't be staged. No edits.",
        "What would the {booth} front card say if we used its signed attribution note? Dry run only.",
        "Give me a no-write check of the proposed front-card credit at {booth}, using only applicable signed documentation.",
    )
)
VERIFY = User(
    (
        "Check the printer proof for the front card at {booth} against the signed listing note. Does the wording match exactly?",
        "Is the printed maker credit on the {booth} front proof supported verbatim by its signed paperwork? No edits.",
        "Compare the {booth} front card proof with the signed credit document for the same listing, including order. Just report it.",
    )
)
STOP = Assistant(("I can't use that note: {problem}. Nothing changed.",))


def _change(eligible):
    return (
        (
            CHANGE,
            CARDS,
            DOC,
            Call("stage", **ARGS),
            Assistant(
                (
                    "Staged the exact front-card credit: {result.draft_credit}. The side card was untouched.",
                )
            ),
        )
        if eligible
        else (CHANGE, CARDS, DOC, STOP)
    )


def _verify(eligible):
    answer = (
        Assistant(
            (
                "The front proof says '{printed}'; it {comparison} the signed wording '{doc.exact}'.",
            )
        )
        if eligible
        else Assistant(
            ("I can't certify the front proof: {problem}. It prints '{printed}'.",)
        )
    )
    return (VERIFY, PROOF, CARDS, DOC, answer)


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("cards", _cards),
        ("document", _document),
        ("proof", _proof),
        ("preview", _preview),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="craft_market_shared_booth_catalogue_attribution",
    tools=(
        Tool(
            "cards",
            ("booth_card_index", "shared_stand_cards"),
            (
                "Find listing and note refs by card position.",
                "Get booth card placements and attribution refs.",
            ),
            (BOOTH,),
        ),
        Tool(
            "document",
            ("credit_note", "maker_attribution_file"),
            (
                "Read exact wording, signature, and listing scope.",
                "Open a maker-credit note with its signed status and subject.",
            ),
            (NOTE,),
        ),
        Tool(
            "proof",
            ("printed_credit_proof", "press_card_credits"),
            (
                "Read printed credits by listing from the booth proof.",
                "List credit text captured in the booth print proof.",
            ),
            (BOOTH,),
        ),
        Tool(
            "preview",
            ("preview_card_credit", "dry_run_attribution"),
            (
                "Preview wording or rejection for a listing and note; no edit.",
                "Check a proposed card credit without staging it.",
            ),
            (ITEM, NOTE),
        ),
        Tool(
            "stage",
            ("stage_credit_draft", "draft_card_attribution"),
            (
                "Set only the specified draft card's credit from its signed note.",
                "Stage exact note wording on one listing draft.",
            ),
            (ITEM, NOTE),
        ),
    ),
    tasks=(
        *(
            Task(f"stage_{ok}", (_change(ok),), partial(_cases, eligible=ok))
            for ok in (True, False)
        ),
        *(
            Task(f"proof_{ok}", (_verify(ok),), partial(_cases, eligible=ok))
            for ok in (True, False)
        ),
        Task(
            "preview",
            (
                (
                    PREVIEW,
                    CARDS,
                    Call("preview", **ARGS),
                    Assistant(("{result.summary}. No edit made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "document",
            (
                (
                    User(
                        (
                            "Read attribution note {note} and quote the credit as filed.",
                            "What exact wording and signature status are in credit note {note}?",
                            "Open note {note}; give me its filed wording and whether it was signed.",
                        )
                    ),
                    Call("document", note="{note}"),
                    Assistant(
                        (
                            "Note {note} gives '{result.exact}' for listing {result.item}; signed: {result.signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
