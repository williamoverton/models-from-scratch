"""Adjudicate one handling action without resolving ambiguous exceptions by guesswork."""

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

_ACTIONS = (
    "use an overhead camera",
    "turn a leaf without a spatula",
    "use an acrylic weight",
    "open the binding flat",
    "use a foam wedge",
    "remove the protective sleeve",
    "turn a leaf with gloves",
    "use transmitted light",
    "use a magnifier stand",
    "rest the item on felt",
    "unfold the full sheet",
    "move the support board",
)
_MEDIA = (
    "vellum deed",
    "foldout map",
    "bound ledger",
    "glass plate sleeve",
    "scrapbook",
    "charcoal study",
    "field notebook",
    "wax seal packet",
)
_OTHER_SCOPES = ("exhibitions only", "collections studio only", "conservation only")


def _fixtures():
    rng = Random(39347)
    grid = list(product(range(3), range(20), _ACTIONS))
    rng.shuffle(grid)
    ids = iter(rng.sample(range(2**32), 4 * len(grid)))
    records, writes, receipts = {}, {}, {}
    for mode, section, action in grid:
        file, item, token, receipt = (f"{next(ids):08x}" for _ in range(4))
        room = rng.choice(("Map", "East", "Print", "North"))
        row = {
            "item": item,
            "room": room,
            "action": action,
            "medium": rng.choice(_MEDIA),
            "section": f"§{section + 1}",
            "room_rule": "default allow",
            "item_rule": "deny",
            "exception": "none",
            "scope": None,
            "signed": False,
        }
        if mode == 0:
            fault = rng.choice(("missing item", "unsigned", "unknown scope"))
            if fault == "missing item":
                row.update(
                    item_rule=None,
                    room_rule=rng.choice(("default allow", "default deny")),
                )
            else:
                row.update(
                    room_rule="mandatory deny",
                    item_rule="allow",
                    exception="claimed",
                    scope="exact file" if fault == "unsigned" else None,
                    signed=fault == "unknown scope",
                )
        else:
            pattern = rng.randrange(5)
            if pattern == 1:
                row.update(room_rule="default deny", item_rule="allow")
            elif pattern == 2:
                row.update(room_rule="mandatory deny", item_rule="allow")
            elif pattern == 3:
                row.update(
                    room_rule="mandatory deny",
                    item_rule="allow",
                    exception="claimed",
                    scope="exact file",
                    signed=True,
                )
            elif pattern == 4:
                row.update(
                    room_rule="mandatory deny",
                    item_rule="allow",
                    exception="claimed",
                    scope=rng.choice(_OTHER_SCOPES),
                    signed=True,
                )
            row["token"] = token
            writes[token] = receipt
            verdict, _ = _adjudicate(row)
            observed_action = action
            if mode == 2:
                if rng.choice((False, True)):
                    verdict = "deny" if verdict == "allow" else "allow"
                else:
                    observed_action = rng.choice(
                        [other for other in _ACTIONS if other != action]
                    )
            receipts[receipt] = {
                "item": item,
                "room": room,
                "action": observed_action,
                "verdict": verdict,
            }
        records[file] = row
    return records, writes, receipts


def _adjudicate(row):
    item_rule = row["item_rule"]
    if item_rule is None:
        return "unresolved", "No current item instruction is on file."
    if row["room_rule"].startswith("default"):
        return item_rule, "The current item instruction overrides the room default."
    if row["exception"] == "none" or item_rule == "deny":
        return "deny", "The mandatory room prohibition controls."
    scope = row["scope"]
    if scope is not None and scope != "exact file":
        return (
            "deny",
            "The signed exception applies elsewhere; the mandatory room rule controls here.",
        )
    if not row["signed"] or scope is None:
        return (
            "unresolved",
            "The claimed exception lacks a duty officer signature or exact scope.",
        )
    return (
        "allow",
        "The duty officer signed an exception for this item, room and action.",
    )


_RECORDS, _WRITES, _RECEIPTS = _fixtures()


def _room(file):
    row = _RECORDS[file]
    return {
        "room": row["room"],
        "section": row["section"],
        "rule": row["room_rule"],
        "action": row["action"],
        "policy": "Item rules override defaults; mandatory bans need a signed exact exception.",
    }


def _item(file):
    row = _RECORDS[file]
    return {
        "item": row["item"],
        "medium": row["medium"],
        "action": row["action"],
        "instruction": row["item_rule"] or "missing",
    }


def _review(file):
    row = _RECORDS[file]
    verdict, reason = _adjudicate(row)
    review = {
        "item": row["item"],
        "room": row["room"],
        "action": row["action"],
        "rule": row["room_rule"],
        "instruction": row["item_rule"] or "missing",
        "room_clause": row["section"],
        "verdict": verdict,
        "reason": reason,
    }
    if row["exception"] == "claimed":
        signature = "officer signed" if row["signed"] else "unsigned"
        review["exception"] = f"{row['scope'] or 'scope missing'}, {signature}"
    if verdict != "unresolved":
        review["token"] = row["token"]
    return review


def _file_guidance(token):
    return {"receipt": _WRITES[token]}


def _read_guidance(receipt):
    return _RECEIPTS[receipt]


def _cases(rng, count, intent):
    pool = []
    for file in _RECORDS:
        if intent in ("room", "item", "review"):
            pool.append({"file": file})
            continue
        review = _review(file)
        if "token" not in review:
            if intent == "unresolved":
                pool.append({"file": file})
            continue
        receipt = _WRITES[review["token"]]
        if intent == "receipt":
            pool.append({"receipt": receipt})
        else:
            observed = _read_guidance(receipt)
            state = (
                "verified"
                if all(observed[key] == review[key] for key in observed)
                else "mismatch"
            )
            if state == intent:
                pool.append({"file": file})
    yield from rng.sample(pool, count)


_FILE = Parameter(("file", "handling_case"))
_RECEIPT = Parameter(("receipt", "guidance_ticket"))
_REVIEW = Call("review", file="{file}", save_as="assessment")
_FILE_GUIDANCE = Call("file", token="{assessment.token}", save_as="write")
_PROOF = Call("receipt", receipt="{write.receipt}", save_as="observed")
_REQUEST = User(
    (
        "For {file}, post desk guidance only if the item and room rules settle the handling action. Verify the posted guidance.",
        "Resolve the handling instructions in {file}. If the applicable rule is clear, file guidance and read it back; don't guess at exceptions.",
        "Review {file}; record an allow or deny note only if the evidence supports it, then verify the note. Leave an unclear exception unresolved.",
    )
)

SCHEMA = Schema(
    "library_reading_room_handling_instruction_conflict",
    (
        Tool(
            "room",
            ("read_room_handling_policy", "get_room_rule"),
            (
                "Read the applicable room clause and precedence policy.",
                "Find the room's rule for the action, including whether it is mandatory.",
            ),
            (_FILE,),
        ),
        Tool(
            "item",
            ("read_item_handling_card", "get_object_instruction"),
            (
                "Read the current instruction for the item itself.",
                "Find the item's handling action and directive on file.",
            ),
            (_FILE,),
        ),
        Tool(
            "review",
            ("assess_handling_precedence", "review_handling_conflict"),
            (
                "Compare authority, scope and signatures for the case's action.",
                "Preview a handling ruling from room and item rules and any exception.",
            ),
            (_FILE,),
        ),
        Tool(
            "file",
            ("post_desk_guidance", "record_handling_ruling"),
            (
                "File guidance from a resolved assessment; do not change rules.",
                "Record desk guidance using an eligible assessment token.",
            ),
            (Parameter(("token", "assessment_key")),),
        ),
        Tool(
            "receipt",
            ("read_guidance_register", "inspect_guidance_receipt"),
            (
                "Read observed guidance by receipt.",
                "Look up the recorded handling action, scope and ruling.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "room-policy",
            (
                (
                    User(
                        (
                            "For {file}, read the room's published rule and precedence policy, not the item's instruction.",
                            "What clause does the room have on file for {file}, and how does it treat item directions?",
                            "Look up the room rule and its authority for the action in {file}. Don't decide the item case.",
                        )
                    ),
                    Call("room", file="{file}"),
                    Assistant(
                        (
                            "{result.room} room {result.section}: {result.rule} for '{result.action}'. {result.policy}",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="room"),
        ),
        Task(
            "item-card",
            (
                (
                    User(
                        (
                            "Read the item handling card for {file} without comparing it to the room policy.",
                            "What action and direction are on the item's card in {file}? Just the item record.",
                            "For {file}, tell me what the item instruction says on its own. No ruling.",
                        )
                    ),
                    Call("item", file="{file}"),
                    Assistant(
                        (
                            "Item {result.item} ({result.medium}): {result.instruction} for '{result.action}'.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="item"),
        ),
        Task(
            "preview-precedence",
            (
                (
                    User(
                        (
                            "For {file}, assess the handling conflict but don't post guidance.",
                            "Which instruction controls the action in {file}? If it isn't clear, explain why. Read only.",
                            "Preview a ruling for {file}, with its reason. Don't write to the desk register.",
                        )
                    ),
                    _REVIEW,
                    Assistant(
                        (
                            "'{assessment.action}': {assessment.verdict}. {assessment.reason}",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="review"),
        ),
        Task(
            "guidance-receipt",
            (
                (
                    User(
                        (
                            "What scope and ruling are stored under guidance receipt {receipt}?",
                            "Read receipt {receipt}; give the room, item, action and recorded decision.",
                            "Look up desk guidance {receipt}. Show what's on file, without filing another note.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "{result.room} room, item {result.item}: {result.verdict} for '{result.action}'.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "post-unresolved",
            (
                (
                    _REQUEST,
                    _REVIEW,
                    Assistant(("{assessment.reason} No guidance posted.",)),
                ),
            ),
            partial(_cases, intent="unresolved"),
        ),
        Task(
            "post-verified",
            (
                (
                    _REQUEST,
                    _REVIEW,
                    _FILE_GUIDANCE,
                    _PROOF,
                    Assistant(
                        (
                            "Verified {write.receipt}: {observed.verdict} for '{observed.action}'. {assessment.reason}",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "post-mismatch",
            (
                (
                    _REQUEST,
                    _REVIEW,
                    _FILE_GUIDANCE,
                    _PROOF,
                    Assistant(
                        (
                            "Couldn't verify {write.receipt}: expected {assessment.verdict} for '{assessment.action}'; the register shows {observed.verdict} for '{observed.action}'.",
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
    "room": (direct_case, _room),
    "item": (direct_case, _item),
    "review": (direct_case, _review),
    "file": (direct_case, _file_guidance),
    "receipt": (direct_case, _read_guidance),
}
