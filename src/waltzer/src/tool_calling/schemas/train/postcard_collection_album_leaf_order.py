"""Resolve album locations by physical leaf, not by treating old numbers as current ones."""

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
    rng = Random(113463)
    ids = iter(rng.sample(range(1 << 20, 1 << 24), 6 * 4096))
    leaves = [f"{next(ids):06X}" for _ in range(2 * 4096)]
    shelf = leaves.copy()
    rng.shuffle(shelf)
    for start in range(0, len(shelf), 32):
        album = shelf[start : start + 32]
        padded = ["none", *album, "none"]
        for leaf, previous, following in zip(album, padded, padded[2:]):
            _NEIGHBORS[leaf] = {"previous": previous, "following": following}
    for i in range(4096):
        card, slip, ticket, receipt = (f"{next(ids):06X}" for _ in range(4))
        leaf, alternate = leaves[2 * i : 2 * i + 2]
        scheme = rng.choice(
            ("dealer folio", "binder pencil", "estate inventory", "original pagination")
        )
        number = str(rng.randrange(1, 89))
        listed = rng.choice((leaf, leaf, leaf, alternate, "unmapped"))
        register = rng.choice((leaf, leaf, leaf, alternate, "unmapped"))
        mount = rng.choice((leaf, leaf, leaf, alternate, "not located", "ambiguous"))
        trace = rng.choice(
            (
                "torn corner outline",
                "album hinge offset",
                "paired corner slits",
                "adhesive outline",
            )
        )
        if mount in ("not located", "ambiguous"):
            trace = (
                "no surviving trace"
                if mount == "not located"
                else "two matching traces"
            )
        state = rng.choice(
            (
                "editable blank",
                "editable blank",
                "editable blank",
                "locked blank",
                "already set",
            )
        )
        yield (
            card,
            (
                slip,
                ticket,
                receipt,
                listed,
                scheme,
                number,
                register,
                mount,
                trace,
                state,
            ),
        )


_NEIGHBORS = {}
_CARDS = dict(_records())
_SLIPS = {row[0]: row for row in _CARDS.values()}
_TICKETS = {row[1]: row for row in _CARDS.values()}


def _adjacent(leaf):
    return _NEIGHBORS[leaf]


def _index(card):
    slip, ticket, _, listed, *_, state = _CARDS[card]
    return {
        "physical_leaf": listed,
        "locator_slip": slip,
        "field": state,
        **({"ticket": ticket} if state == "editable blank" else {}),
    }


def _numbering(slip):
    _, _, _, _, scheme, number, leaf, *_ = _SLIPS[slip]
    return {"old_mark": f"{scheme} {number}", "physical_leaf": leaf}


def _mount(card):
    _, _, _, _, _, _, _, mount, trace, _ = _CARDS[card]
    return {"trace": trace, "physical_leaf": mount}


def _save(ticket, leaf):
    _, _, receipt, listed, _, _, register, mount, _, state = _TICKETS[ticket]
    if (
        state != "editable blank"
        or listed == "unmapped"
        or not leaf == listed == register == mount
    ):
        return {"status": "refused"}
    return {"status": "linked only this card", "receipt": receipt}


def _cases(rng, count, *, eligible=None):
    pool = []
    for card, (slip, _, _, listed, _, _, register, mount, _, state) in _CARDS.items():
        if listed == "unmapped" or register == "unmapped":
            reading = (
                "The index or numbering concordance lacks a physical-leaf mapping."
            )
        elif listed != register:
            reading = f"The index points to {listed}, but the old-number concordance points to {register}."
        elif mount == "not located":
            reading = "The index and concordance agree, but there is no surviving mount trace."
        elif mount == "ambiguous":
            reading = (
                "The index and concordance agree, but the mount evidence is ambiguous."
            )
        elif listed != mount:
            reading = f"The index and concordance point to {listed}, but the mount trace points to {mount}."
        else:
            reading = f"The index, old-number concordance and mounting trace all point to physical leaf {listed}."
        agrees = listed != "unmapped" and listed == register == mount
        ready = agrees and state == "editable blank"
        hold = (
            reading
            if not agrees
            else f"The evidence agrees, but the card's leaf field is {state}."
        )
        if eligible is None or eligible == ready:
            pool.append(dict(card=card, slip=slip, reading=reading, hold=hold))
    return rng.sample(pool, count)


UPDATE = User(
    (
        "Link {card} to a physical album leaf only if its field is blank and editable and the index, old-number concordance and mount trace all point to the same leaf.",
        "For {card}, compare the album index, historical number mapping and mounting evidence. Set the leaf only if all agree and the field is writable and blank.",
        "Fill the leaf field for {card} if it is editable and empty and all three sources agree: current index, historical numbering and mount traces. Otherwise leave it alone.",
    )
)
INDEX = Call("index", card="{card}", save_as="entry")
NUMBERING = Call("numbering", slip="{entry.locator_slip}", save_as="historic")
MOUNT = Call("mount", card="{card}", save_as="mounting")
UPDATE_READS = (UPDATE, INDEX, NUMBERING, MOUNT)
CARD = Parameter(("card", "postcard_ref"))
SLIP = Parameter(("slip", "locator_ref"))

SIMULATIONS = {
    "index": (direct_case, _index),
    "numbering": (direct_case, _numbering),
    "mount": (direct_case, _mount),
    "save": (direct_case, _save),
    "adjacent": (direct_case, _adjacent),
}

SCHEMA = Schema(
    id="postcard_collection_album_leaf_order",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_album_card_index", "preview_album_leaf_link"),
            (
                "Read indexed physical leaf, locator slip, and edit eligibility.",
                "Get a card's album index entry and leaf-field status.",
            ),
            (CARD,),
        ),
        Tool(
            "numbering",
            ("read_number_concordance", "resolve_historic_folio"),
            (
                "Read the old mark and its physical-leaf mapping by locator slip.",
                "Look up a locator slip in the historical numbering concordance.",
            ),
            (SLIP,),
        ),
        Tool(
            "mount",
            ("read_album_mount_traces", "inspect_mount_survey"),
            (
                "Read the independent physical mounting survey for a card.",
                "Return the card's matching mount trace and its leaf, if located.",
            ),
            (CARD,),
        ),
        Tool(
            "save",
            ("link_card_to_album_leaf", "record_physical_leaf"),
            (
                "Fill one card's blank leaf field with its preview ticket.",
                "Record a verified physical leaf for one prepared card.",
            ),
            (Parameter(("ticket", "edit_ref")), Parameter(("leaf", "physical_leaf"))),
        ),
        Tool(
            "adjacent",
            ("list_neighboring_leaves", "read_leaf_neighbors"),
            (
                "List neighboring physical leaves in current album order.",
                "Read the adjacent leaves on the current shelf sequence.",
            ),
            (Parameter(("leaf", "physical_leaf")),),
        ),
    ),
    tasks=(
        Task(
            "supported_link",
            (
                (
                    *UPDATE_READS,
                    Call(
                        "save", ticket="{entry.ticket}", leaf="{mounting.physical_leaf}"
                    ),
                    Assistant(
                        (
                            "Linked {card} to physical leaf {mounting.physical_leaf}. The index, old-number mapping and mount trace agree. Receipt: {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "withheld_link",
            ((*UPDATE_READS, Assistant(("No link added. {hold}",))),),
            partial(_cases, eligible=False),
        ),
        Task(
            "index_only",
            (
                (
                    User(
                        (
                            "What physical leaf does the index list for {card}? Just report the entry.",
                            "Read the current album index location for {card}; do not infer it from the old number.",
                            "Which physical leaf is indexed for {card}? I'm not asking you to assign one.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "The index's physical-leaf entry for {card} is {entry.physical_leaf}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "old_locator",
            (
                (
                    User(
                        (
                            "Read locator slip {slip}: which numbering system and old mark does it cite, and where does the concordance map it?",
                            "Look up the old leaf label and its physical mapping from slip {slip}. No catalogue edit.",
                            "What old numbering and current leaf mapping are recorded for {slip}?",
                        )
                    ),
                    Call("numbering", slip="{slip}"),
                    Assistant(
                        (
                            "Old mark: {result.old_mark}. Physical-leaf mapping: {result.physical_leaf}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "mount_only",
            (
                (
                    User(
                        (
                            "What physical mounting evidence survives for {card}, and which leaf does it identify, if any?",
                            "Read the mount survey for {card}. I want physical traces, not an index guess.",
                            "Has a mounting trace for {card} been located? Report the survey only.",
                        )
                    ),
                    MOUNT,
                    Assistant(
                        (
                            "Mount survey: {mounting.trace}. Physical-leaf finding: {mounting.physical_leaf}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_read_only",
            (
                (
                    User(
                        (
                            "Compare the index, old numbering and mount traces for {card}. Identify a leaf only where they agree, and don't enter anything.",
                            "Which physical leaf can all three sources support for {card}? Check the index, number concordance and mount survey without editing.",
                            "Resolve {card}'s physical location from all three album records if possible; no changes and no guesses.",
                        )
                    ),
                    INDEX,
                    NUMBERING,
                    MOUNT,
                    Assistant(("{reading}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_neighbors",
            (
                (
                    User(
                        (
                            "Which leaves come immediately before and after physical leaf {leaf} in the album now?",
                            "Read the neighboring leaves for accession {leaf} in current album order, not old foliation.",
                            "In the current shelf sequence, what are the closest leaves on either side of {leaf}?",
                        )
                    ),
                    Call("adjacent", leaf="{leaf}"),
                    Assistant(
                        (
                            "Previous leaf: {result.previous}. Following leaf: {result.following}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: (
                dict(leaf=leaf) for leaf in rng.sample(tuple(_NEIGHBORS), count)
            ),
        ),
    ),
)
