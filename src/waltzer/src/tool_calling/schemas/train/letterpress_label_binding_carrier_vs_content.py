"""Keep folder names and locations separate from exact paper-leaf bindings."""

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


def _inventory():
    rng = Random(81870)
    ids = iter(rng.sample(range(10000, 99000), 4320))
    folders, claims, slips, histories = {}, {}, {}, {}
    index = []
    names = (
        "Iris Oil",
        "Harbor Tea",
        "Pear Soap",
        "Orchard Ink",
        "Atlas Twine",
        "Linden Wax",
    )
    for i in range(720):
        folder, leaf, other, claim, slip, history = (
            f"{prefix}{next(ids)}" for prefix in "FLLCSI"
        )
        title = rng.choice(names)
        bay = rng.choice(("flat file 3", "map case 8", "shelf B", "cabinet 5"))
        folders[folder] = {"caption": title, "bay": bay, "claim": claim}
        claims[claim] = {"leaf": leaf, "title": title, "slip": slip}
        slips[slip] = {
            "leaf": other if i % 3 == 1 else leaf,
            "folder": folder if i % 3 != 2 else "not seen in folder",
        }
        histories[history] = {
            "caption": title,
            "former_folder": rng.choice(("Red L", "Box 12", "Blue V")),
            "leaf": rng.choice((leaf, other, "not recorded")),
        }
        index.append((folder, claim, history))
    return index, folders, claims, slips, histories


# Each catalog is keyed separately; the bench slip records its own observation.
_INDEX, _FOLDERS, _CLAIMS, _SLIPS, _HISTORY = _inventory()


def _folder_record(folder):
    return _FOLDERS[folder]


def _claim_record(claim):
    return _CLAIMS[claim]


def _bench(slip):
    return _SLIPS[slip]


def _history_record(history):
    return _HISTORY[history]


def _bind(folder, leaf):
    claim = _CLAIMS[_FOLDERS[folder]["claim"]]
    slip = _SLIPS[claim["slip"]]
    if leaf == claim["leaf"] == slip["leaf"] and folder == slip["folder"]:
        return {"status": "binding recorded"}
    return {"status": "refused"}


def _cases(rng, count, *, outcome=None):
    eligible = []
    for folder, claim, history in _INDEX:
        entry = _CLAIMS[claim]
        slip = _SLIPS[entry["slip"]]
        verdict = (
            "different_leaf"
            if slip["leaf"] != entry["leaf"]
            else "unseen"
            if slip["folder"] != folder
            else "confirmed"
        )
        if outcome is None or outcome == verdict:
            eligible.append({"folder": folder, "claim": claim, "history": history})
    return rng.sample(eligible, count)


FOLDER = Parameter(("folder", "carrier_id"))
CLAIM = Parameter(("claim", "leaf_entry"))
SLIP = Parameter(("slip", "bench_note"))
HISTORY = Parameter(("history", "old_entry"))
LEAF = Parameter(("leaf", "paper_id"))
CARRIER = Call("folder", folder="{folder}", save_as="carrier")
CURRENT = Call("claim", claim="{carrier.claim}", save_as="entry")
PRINTED = Call("claim", claim="{claim}", save_as="entry")
HISTORICAL = Call("history", history="{history}", save_as="old")
REVIEW = User(
    (
        "Check folder {folder} and record its leaf binding only if the bench saw the exact registered leaf inside it.",
        "Please bind the paper to {folder} if a bench observation confirms that the folder contains its cataloged leaf. Don't go by the caption.",
        "For {folder}, compare the attached catalog entry with its bench slip. Save the binding only on an exact leaf and folder match.",
    )
)


def _review(outcome):
    steps = (
        REVIEW,
        CARRIER,
        CURRENT,
        Call("bench", slip="{entry.slip}", save_as="seen"),
    )
    if outcome == "confirmed":
        return (
            *steps,
            Call("bind", folder="{folder}", leaf="{seen.leaf}"),
            Assistant(
                (
                    "Bound leaf {seen.leaf} to {folder}. The catalog and bench observations agree.",
                )
            ),
        )
    return (
        *steps,
        Assistant(
            (
                {
                    "different_leaf": "No binding saved: the registered leaf is {entry.leaf}, but the bench saw {seen.leaf}.",
                    "unseen": "No binding saved. The bench identifies {seen.leaf}, but doesn't place it inside {folder}.",
                }[outcome],
            )
        ),
    )


SIMULATIONS = {
    "folder": (direct_case, _folder_record),
    "claim": (direct_case, _claim_record),
    "bench": (direct_case, _bench),
    "history": (direct_case, _history_record),
    "bind": (direct_case, _bind),
}

SCHEMA = Schema(
    id="letterpress_label_binding_carrier_vs_content",
    offer_all_tools=True,
    tools=(
        Tool(
            "folder",
            ("read_label_folder", "locate_paper_carrier"),
            (
                "Read current folder caption, location and claim reference.",
                "Look up a carrier, not its physical contents.",
            ),
            (FOLDER,),
        ),
        Tool(
            "claim",
            ("read_catalog_leaf", "get_leaf_claim"),
            (
                "Read the exact leaf ID and bench slip cited by a catalog entry.",
                "Read a catalog claim for a paper leaf.",
            ),
            (CLAIM,),
        ),
        Tool(
            "bench",
            ("read_folder_bench_slip", "get_leaf_sighting"),
            (
                "Read the leaf and folder observed at the bench.",
                "Retrieve the independent physical sighting.",
            ),
            (SLIP,),
        ),
        Tool(
            "history",
            ("read_old_label_index", "get_transfer_entry"),
            (
                "Read former filing and any exact leaf recorded there.",
                "Look up a historical transfer entry, not current location.",
            ),
            (HISTORY,),
        ),
        Tool(
            "bind",
            ("record_leaf_binding", "link_paper_to_folder"),
            (
                "Save a verified association between an exact leaf and its current folder.",
                "Register the observed paper under its carrier.",
            ),
            (FOLDER, LEAF),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_review(outcome),), partial(_cases, outcome=outcome))
            for outcome in ("confirmed", "different_leaf", "unseen")
        ),
        Task(
            "find_carrier",
            (
                (
                    User(
                        (
                            "Where is folder {folder} and what does its cover say? Don't identify its contents.",
                            "Just give me the current location and caption of carrier {folder}.",
                            "I need to pull {folder}. Which bay and cover name do I look for?",
                        )
                    ),
                    CARRIER,
                    Assistant(
                        (
                            "{folder} is in {carrier.bay}, captioned {carrier.caption}. That's the folder record, not a leaf identification.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_exact_claim",
            (
                (
                    User(
                        (
                            "Which exact leaf does entry {claim} name? I only need the catalog claim.",
                            "Give me the registered paper ID from {claim}, not an observed folder location.",
                            "Read the catalog leaf and cited bench slip in {claim}; don't bind it.",
                        )
                    ),
                    PRINTED,
                    Assistant(
                        (
                            "{claim} names leaf {entry.leaf} and cites slip {entry.slip}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_old_filing",
            (
                (
                    User(
                        (
                            "What former filing and leaf does old index entry {history} record?",
                            "Look up where the old register {history} said this was filed and whether it named a leaf.",
                            "Read transfer entry {history} for its historical folder and leaf, not where the paper is now.",
                        )
                    ),
                    HISTORICAL,
                    Assistant(
                        (
                            "Former folder: {old.former_folder}; leaf: {old.leaf}. This is the transfer record, not a current binding.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_captions_only",
            (
                (
                    User(
                        (
                            "Compare current folder {folder} and transfer entry {history}. Do those two records alone establish the leaf is in that folder? Don't look for other evidence or write a binding.",
                            "Use only folder {folder} and old index {history}. Check the captions and tell me whether the old filing proves what's inside now.",
                            "A colleague wants to identify the leaf in {folder} from transfer entry {history}. Check those entries only; don't link on the strength of matching captions.",
                        )
                    ),
                    CARRIER,
                    HISTORICAL,
                    Assistant(
                        (
                            "Both say {carrier.caption}. The transfer entry records former folder {old.former_folder}; it doesn't show what paper is inside {folder} now. No binding saved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
