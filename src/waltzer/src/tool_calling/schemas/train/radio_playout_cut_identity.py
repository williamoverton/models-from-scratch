"""Audit a scheduled cut against a separately signed approval record."""

from functools import cache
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


_ASSETS = (
    "harbor-bed",
    "weather-lead",
    "arts-sting",
    "garden-cut",
    "market-wrap",
    "jazz-link",
)
_OUTCOMES = ("match", "asset", "revision", "checksum", "missing")


@cache
def _catalog():
    rng = Random(719251)
    slots, files, approvals, cohorts = {}, {}, {}, {kind: [] for kind in _OUTCOMES}
    # Opaque lookup keys are assigned independently of the evidence branch.
    slot_keys = iter(rng.sample(range(10000, 99999), 1600))
    read_keys = iter(rng.sample(range(10000, 99999), 1600))
    digests = iter(rng.sample(range(0x100000, 0x1000000), 640))
    for index in range(320):
        asset, alternate = rng.sample(_ASSETS, 2)
        rev = rng.randint(1, 12)
        checksum, alternate_sum = f"{next(digests):06x}", f"{next(digests):06x}"
        air_s = 300 + index * 71
        checked_after_s = 60 + index * 17
        for kind in _OUTCOMES:
            slot, read = f"B{next(slot_keys)}", f"P{next(read_keys)}"
            slots[slot] = {"asset": asset, "read": read, "air_s": air_s}
            files[read] = {"rev": rev, "checksum": checksum}
            approvals[slot] = {
                "asset": alternate if kind == "asset" else asset,
                "rev": rev + rng.randint(1, 4) if kind == "revision" else rev,
                "checksum": alternate_sum if kind == "checksum" else checksum,
            }
            if kind == "missing":
                approvals[slot] = {"asset": None, "rev": None, "checksum": None}
            approvals[slot]["checked_after_s"] = checked_after_s
            cohorts[kind].append(slot)
    return slots, files, approvals, cohorts


def slot_assignment(slot):
    return _catalog()[0][slot]


def played_fingerprint(read):
    return _catalog()[1][read]


def signed_approval(slot):
    return _catalog()[2][slot]


def _cases(rng, count, kind=None):
    slots, _, _, cohorts = _catalog()
    for slot in rng.sample(cohorts["match" if kind is None else kind], count):
        yield {"slot": slot, "read": slots[slot]["read"]}


_AUDIT = User(
    (
        "Was the cut in slot {slot} the exact approved one? Check without changing anything.",
        "Can you verify the actual cut for {slot} against sign-off? Read only.",
        "Audit {slot}: does playout match the approved asset, revision and checksum?",
    )
)
_SLOT = Call("slot", save_as="booking", slot="{slot}")
_PLAYED = Call("played", save_as="played", read="{booking.read}")
_APPROVAL = Call("approval", save_as="signed", slot="{slot}")
_ACTUAL = "Playout: {booking.asset} r{played.rev}, {played.checksum}."
_SIGNED = "Approved: {signed.asset} r{signed.rev}, {signed.checksum}."
_FINDING = {
    "match": "All three fields match.",
    "asset": "The asset IDs differ, although revision and checksum match.",
    "revision": "The revision differs, although asset and checksum match.",
    "checksum": "The checksums differ, despite matching asset and revision.",
    "missing": "No signed approval was found at the recorded check, so I can't verify the cut.",
}
_PRE_SWAP = User(
    (
        "Could we replace the cut for {slot}? For now, just check whether it has sign-off.",
        "Before I decide on a swap at {slot}, look for approval. Leave the slot alone.",
        "I haven't cleared a change to {slot}; first find out if there is a signed cut.",
    )
)


def _audit(kind):
    detail = _ACTUAL if kind == "missing" else f"{_ACTUAL} {_SIGNED}"
    return Task(
        kind,
        (
            (
                _AUDIT,
                _SLOT,
                _PLAYED,
                _APPROVAL,
                Assistant((f"{_FINDING[kind]} {detail}",)),
            ),
        ),
        lambda rng, count: _cases(rng, count, kind),
    )


SCHEMA = Schema(
    id="radio_playout_cut_identity",
    offer_all_tools=True,
    tools=(
        Tool(
            "slot",
            ("slot_asset", "read_booking"),
            (
                "Read as-run asset and playback reference.",
                "Look up the asset logged against an aired slot.",
            ),
            (Parameter(("slot", "booking")),),
        ),
        Tool(
            "played",
            ("played_fingerprint", "playout_hash"),
            (
                "Read actual played revision and checksum.",
                "Fetch the fingerprint captured at playout.",
            ),
            (Parameter(("read", "play_ref")),),
        ),
        Tool(
            "approval",
            ("signed_cut", "approval_record"),
            (
                "Read the signed cut identity for a slot.",
                "Look up slot sign-off and approved fingerprint.",
            ),
            (Parameter(("slot", "booking")),),
        ),
        Tool(
            "asset",
            ("asset_tags", "library_entry"),
            (
                "Read the library title and tags for an asset.",
                "Look up descriptive asset metadata.",
            ),
            (Parameter(("asset", "cut")),),
        ),
        Tool(
            "history",
            ("recent_airings", "airing_history"),
            ("List earlier airings for an asset.", "Find prior air dates by cut ID."),
            (Parameter(("asset", "cut")),),
        ),
    ),
    tasks=(
        *(_audit(kind) for kind in _OUTCOMES),
        Task(
            "assigned_asset",
            (
                (
                    User(
                        (
                            "What asset ID is logged in the as-run record for slot {slot}?",
                            "Look up the cut logged against {slot}, not its sign-off.",
                            "Which asset does the slot record show for {slot}?",
                        )
                    ),
                    _SLOT,
                    Assistant(("{booking.asset} is logged against {slot}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "played_receipt",
            (
                (
                    User(
                        (
                            "Give me the revision and checksum recorded on playback receipt {read}.",
                            "What fingerprint did playout actually capture for {read}?",
                            "Read the actual playback fingerprint at {read}; don't look up sign-off.",
                        )
                    ),
                    Call("played", save_as="played", read="{read}"),
                    Assistant(
                        (
                            "Playout recorded revision {played.rev} and checksum {played.checksum}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_signoff",
            (
                (
                    User(
                        (
                            "What cut was signed off for {slot}, if any? I don't need the actual playout.",
                            "Pull the approval record for {slot} only.",
                            "Which cut identity did sign-off specify for {slot}?",
                        )
                    ),
                    _APPROVAL,
                    Assistant((_SIGNED,)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "match"),
        ),
        Task(
            "pending_swap_unsigned",
            (
                (
                    _PRE_SWAP,
                    _APPROVAL,
                    Assistant(
                        ("No cut is signed off for {slot}. I didn't change the slot.",)
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "missing"),
        ),
        Task(
            "pending_swap_signed",
            (
                (
                    _PRE_SWAP,
                    _APPROVAL,
                    Assistant((f"{_SIGNED} I didn't change the slot.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "slot": (direct_case, slot_assignment),
    "played": (direct_case, played_fingerprint),
    "approval": (direct_case, signed_approval),
}
