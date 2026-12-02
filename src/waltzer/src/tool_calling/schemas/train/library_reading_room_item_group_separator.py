"""Separate contiguous folder groups on paper, without moving any originals."""

from functools import partial
from itertools import combinations, product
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

_REASONS = (
    "powder transfer",
    "loose pigment",
    "oil residue",
    "friable seal",
    "detached fastener",
    "torn sleeve",
    "flaking emulsion",
    "unstable insert",
)


def _fixtures():
    rng = Random(87139)
    grid = list(product(range(3), range(20), range(12)))
    rng.shuffle(grid)
    ids = iter(rng.sample(range(2**32), 4 * len(grid)))
    batches, drafts, receipts = {}, {}, {}
    for mode, drawer, carton in grid:
        lot, other_lot, token, receipt = (f"{next(ids):08x}" for _ in range(4))
        folders = tuple(
            rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", rng.choice((4, 5, 6, 7)))
        )
        revisions = rng.sample(range(2, 90), 2)
        revision, old_revision = (f"R{value}" for value in revisions)
        pairs = rng.sample(list(combinations(folders, 2)), rng.choice((1, 2, 3)))
        conflict_scope, conflict_version, complete = lot, revision, True
        if mode == 0:
            fault = rng.choice(("incomplete", "stale", "wrong lot", "none"))
            if fault == "incomplete":
                complete = False
            elif fault == "stale":
                conflict_version = old_revision
            elif fault == "wrong lot":
                conflict_scope = other_lot
            else:
                pairs = []
        notes = tuple(zip(pairs, rng.sample(_REASONS, len(pairs))))
        row = {
            "location": f"Drawer {drawer + 1}, carton {carton + 1}",
            "folders": folders,
            "version": revision,
            "scope": conflict_scope,
            "note_version": conflict_version,
            "complete": complete,
            "notes": notes,
        }
        batches[lot] = row
        if mode == 0:
            continue
        row["token"] = token
        drafts[token] = receipt
        groups = _partition(folders, pairs)
        if mode == 2:
            if rng.choice((False, True)):
                groups = (groups[0] + groups[1], *groups[2:])
            else:
                revision = old_revision
        receipts[receipt] = {"version": revision, "groups": " / ".join(groups)}
    return batches, drafts, receipts


def _partition(folders, pairs):
    """Take the longest legal prefix; any suffix of a legal group stays legal."""
    blocked = {frozenset(pair) for pair in pairs}
    groups = []
    current = ""
    for folder in folders:
        if any(frozenset((member, folder)) in blocked for member in current):
            groups.append(current)
            current = ""
        current += folder
    return (*groups, current)


_BATCHES, _DRAFTS, _RECEIPTS = _fixtures()


def _order(lot):
    row = _BATCHES[lot]
    return {
        "order": "".join(row["folders"]),
        "version": row["version"],
        "shelf": row["location"],
    }


def _incompatibilities(lot):
    row = _BATCHES[lot]
    return {
        "scope": row["scope"],
        "note_version": row["note_version"],
        "coverage": "complete" if row["complete"] else "incomplete",
        "pairs": "; ".join(f"{a}/{b}: {reason}" for (a, b), reason in row["notes"])
        or "none",
    }


def _preview(lot):
    row = _BATCHES[lot]
    doc = {**_order(lot), **_incompatibilities(lot), "groups": "not proposed"}
    if row["scope"] != lot:
        doc["finding"] = "The notes cover a different lot."
    elif row["version"] != row["note_version"]:
        doc["finding"] = "The notes do not match the current folder revision."
    elif not row["complete"]:
        doc["finding"] = (
            "The notes are incomplete; undocumented pairs cannot be assumed compatible."
        )
    else:
        groups = _partition(row["folders"], [pair for pair, _ in row["notes"]])
        doc["groups"] = " / ".join(groups)
        if len(groups) == 1:
            doc["finding"] = (
                "Current complete notes document no incompatible pairs. No split needed."
            )
        else:
            doc.update(
                finding="Split required; folder order stays intact.", token=row["token"]
            )
    return doc


def _save(token):
    return {"receipt": _DRAFTS[token]}


def _read_receipt(receipt):
    return _RECEIPTS[receipt]


def _cases(rng, count, intent):
    pool = []
    for lot in _BATCHES:
        if intent in ("order", "notes", "preview"):
            pool.append({"lot": lot})
            continue
        preview = _preview(lot)
        if "token" not in preview:
            if intent == "blocked":
                pool.append({"lot": lot})
            continue
        receipt = _DRAFTS[preview["token"]]
        if intent == "receipt":
            pool.append({"receipt": receipt})
        else:
            observed = _read_receipt(receipt)
            state = (
                "verified"
                if all(observed[key] == preview[key] for key in observed)
                else "mismatch"
            )
            if state == intent:
                pool.append({"lot": lot})
    yield from rng.sample(pool, count)


_LOT = Parameter(("lot", "folder_set"))
_RECEIPT = Parameter(("receipt", "separator_ticket"))
_PREVIEW = Call("preview", lot="{lot}", save_as="plan")
_SAVE = Call("save", token="{plan.token}", save_as="write")
_PROOF = Call("receipt", receipt="{write.receipt}", save_as="stored")
_REQUEST = User(
    (
        "For {lot}, file a digital separator plan only if complete current notes require a split. Keep folder order and verify. Don't move anything.",
        "Split {lot} on paper only if its own current, complete notes document incompatible folders. Save the ordered draft if needed and read it back. No physical changes.",
        "If current notes for {lot} are complete and require separation, save and verify the ordered groups in the draft register. Leave the folders alone.",
    )
)

SCHEMA = Schema(
    "library_reading_room_item_group_separator",
    (
        Tool(
            "order",
            ("read_folder_sequence", "get_lot_manifest"),
            (
                "Read original folder order, location and revision.",
                "Find the manifest and ordered folders for a lot.",
            ),
            (_LOT,),
        ),
        Tool(
            "notes",
            ("read_separation_notes", "get_incompatibility_register"),
            (
                "Read incompatible pairs and the notes' scope, revision and completeness.",
                "List documented pair restrictions with their lot and revision.",
            ),
            (_LOT,),
        ),
        Tool(
            "preview",
            ("preview_folder_groups", "plan_digital_separators"),
            (
                "Check note coverage and form fewest ordered compatible groups, longest first.",
                "Preview contiguous groups from complete matching pair notes; extend each group as far as allowed.",
            ),
            (_LOT,),
        ),
        Tool(
            "save",
            ("save_separator_draft", "record_folder_group_plan"),
            (
                "Save an eligible digital plan without moving folders.",
                "Store the proposed separator draft using its preview token.",
            ),
            (Parameter(("token", "group_plan_key")),),
        ),
        Tool(
            "receipt",
            ("read_separator_draft", "inspect_group_plan_receipt"),
            (
                "Read the recorded revision and actual grouping by receipt.",
                "Look up the stored separator draft's revision and groups.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "folder-order",
            (
                (
                    User(
                        (
                            "Read the original folder order, manifest revision and location for {lot}. No group plan.",
                            "What order and revision does the shelf manifest for {lot} show? Include its location.",
                            "Look up {lot}'s existing manifest order and where it's stored. Don't apply any separators.",
                        )
                    ),
                    Call("order", lot="{lot}"),
                    Assistant(
                        (
                            "{result.shelf}, {result.version}; recorded folder order: {result.order}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="order"),
        ),
        Task(
            "documented-pairs",
            (
                (
                    User(
                        (
                            "List the separation notes for {lot}, with their scope and coverage, but don't group the folders.",
                            "Which pairs are listed as incompatible in the notes for {lot}? Include the notes' lot, revision and completeness.",
                            "Read only the incompatibility sheet for {lot}, including which lot and revision it covers and whether it's complete.",
                        )
                    ),
                    Call("notes", lot="{lot}"),
                    Assistant(
                        (
                            "Notes for {result.scope}, {result.note_version} ({result.coverage}): {result.pairs}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="notes"),
        ),
        Task(
            "group-preview",
            (
                (
                    User(
                        (
                            "Suggest ordered folder groups for {lot} under its documented restrictions. Preview only.",
                            "Show the compatible contiguous groups for {lot} if the evidence supports them; otherwise give the blocker. Don't save.",
                            "Preview where separators would go in {lot}, preserving folder order. Don't save or move anything.",
                        )
                    ),
                    _PREVIEW,
                    Assistant(
                        ("{plan.finding} Groups: {plan.groups}. No draft saved.",)
                    ),
                ),
            ),
            partial(_cases, intent="preview"),
        ),
        Task(
            "separator-receipt",
            (
                (
                    User(
                        (
                            "Read the recorded revision and ordered groups under separator receipt {receipt}.",
                            "What grouping actually appears on {receipt}, and at which manifest revision?",
                            "Look up draft receipt {receipt}; report the revision and folder groups as stored.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(("Stored at {result.version}: {result.groups}.",)),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "draft-blocked",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    Assistant(("{plan.finding} No draft saved or folders moved.",)),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "draft-verified",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _SAVE,
                    _PROOF,
                    Assistant(
                        (
                            "Verified digital draft {write.receipt}: {stored.groups} at {stored.version}. No folders moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "draft-mismatch",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _SAVE,
                    _PROOF,
                    Assistant(
                        (
                            "Couldn't verify {write.receipt}: expected {plan.groups} at {plan.version}; stored {stored.groups} at {stored.version}. No folders moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "order": (direct_case, _order),
    "notes": (direct_case, _incompatibilities),
    "preview": (direct_case, _preview),
    "save": (direct_case, _save),
    "receipt": (direct_case, _read_receipt),
}
