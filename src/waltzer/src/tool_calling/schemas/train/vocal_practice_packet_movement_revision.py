"""Stage one verified movement replacement without rewriting the approved packet."""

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


def _fixtures():
    rng = Random(23459)
    for _ in range(680):
        key = f"B{rng.getrandbits(40):010x}"
        movement, other = rng.sample(
            ("Kyrie", "Gloria", "Credo", "Sanctus", "Agnus", "Benedictus"), 2
        )
        rev = rng.randint(2, 9)
        new = f"f{rng.getrandbits(24):06x}"
        old = f"f{rng.getrandbits(24):06x}"
        other_file = f"f{rng.getrandbits(24):06x}"
        roster = rng.choice(("S:E2,A:E1", "A:E1,T:E3", "S:E3,T:E2", "S:E1,A:E1,T:E2"))
        previous = rng.choice((roster, "S:E1,A:E1", "A:E2,T:E2"))
        fault = rng.choice(("none", "none", "movement", "revision", "roster"))
        item = {
            "movement": other if fault == "movement" else movement,
            "rev": str(rev - 1 if fault == "revision" else rev),
            "parts": previous
            if fault == "roster" and previous != roster
            else ("S:E9" if fault == "roster" else roster),
        }
        yield (
            key,
            {
                "movement": movement,
                "other": other,
                "other_file": other_file,
                "old": old,
                "new": new,
                "rev": str(rev),
                "prior_rev": str(rev - 1),
                "roster": roster,
                "previous": previous,
                "item": item,
            },
        )


ROWS = dict(_fixtures())


def _row(packet, movement):
    row = ROWS[packet]
    if row["movement"] != movement:
        raise ValueError("Movement is outside this packet change request")
    return row


def _approved(packet, movement):
    row = _row(packet, movement)
    return {
        "file": row["old"],
        "rev": row["prior_rev"],
        "parts": row["previous"],
        "keep": f"{row['other']} {row['other_file']}",
    }


def _revision(packet, movement):
    row = _row(packet, movement)
    return {"rev": row["rev"], "candidate": row["new"]}


def _roster(packet, movement):
    return _row(packet, movement)["roster"]


def _inspect(packet, file):
    row = ROWS[packet]
    if file != row["new"]:
        raise ValueError("No item observation for this file")
    return row["item"]


def _differences(row):
    expected = {"movement": row["movement"], "rev": row["rev"], "parts": row["roster"]}
    return [key for key, value in expected.items() if row["item"][key] != value]


def _stage(packet, movement, approved_file, replacement_file):
    row = _row(packet, movement)
    if (approved_file, replacement_file) != (row["old"], row["new"]) or _differences(
        row
    ):
        raise ValueError("Unverified replacement or wrong approved base")
    return {
        "draft": f"{movement}: {replacement_file}",
        "kept": f"{row['other']} {row['other_file']}",
    }


def _cases(rng, count, match=None):
    keys = [
        key
        for key, row in ROWS.items()
        if match is None or (not _differences(row)) == match
    ]
    for packet in rng.sample(keys, count):
        row = ROWS[packet]
        yield {
            "packet": packet,
            "movement": row["movement"],
            "file": row["new"],
            "mismatched": ", ".join(_differences(row)),
        }


PACKET = Parameter(("packet", "packet_ref"))
MOVEMENT = Parameter(("movement", "score_section"))
FILE = Parameter(("file", "item_ref"))
APPROVED = Call("approved", packet="{packet}", movement="{movement}", save_as="base")
REVISION = Call("revision", packet="{packet}", movement="{movement}", save_as="update")
ROSTER = Call("roster", packet="{packet}", movement="{movement}", save_as="parts")
DRAFT_REQUEST = User(
    (
        "For packet {packet}, bring only {movement} up to date in a local draft if the candidate matches the filed revision and part editions. Keep the approved packet and other movement intact.",
        "Check {movement} in {packet} against the revision and roster. If the actual replacement checks out, stage just that movement in a local draft. Don't publish or touch other entries.",
        "Make a local, {movement}-only revision draft for {packet}, but only if the replacement file agrees with the revision and roster by edition. Preserve everything else.",
    )
)
DRAFT_EVIDENCE = (
    APPROVED,
    REVISION,
    ROSTER,
    Call("inspect", packet="{packet}", file="{update.candidate}", save_as="item"),
)

SCHEMA = Schema(
    id="vocal_practice_packet_movement_revision",
    offer_all_tools=True,
    tools=(
        Tool(
            "approved",
            ("approved_packet_entry", "filed_movement"),
            (
                "Read the approved movement entry and kept neighbor.",
                "Look up the filed file, revision and part editions.",
            ),
            (PACKET, MOVEMENT),
        ),
        Tool(
            "revision",
            ("movement_revision", "latest_movement_record"),
            (
                "Read the issued revision and candidate file.",
                "Find the revision ledger's replacement for one movement.",
            ),
            (PACKET, MOVEMENT),
        ),
        Tool(
            "roster",
            ("required_part_editions", "movement_part_roster"),
            (
                "Read the required voices and edition per voice.",
                "Look up the movement roster with assigned editions.",
            ),
            (PACKET, MOVEMENT),
        ),
        Tool(
            "inspect",
            ("inspect_practice_item", "read_file_manifest"),
            (
                "Inspect movement, revision and part editions on the actual file.",
                "Read independent file inventory tags, not the revision ledger.",
            ),
            (PACKET, FILE),
        ),
        Tool(
            "stage",
            ("draft_movement_swap", "stage_packet_entry"),
            (
                "Stage one verified file swap in a local draft only.",
                "Draft a replacement from the approved entry, preserving other movements.",
            ),
            (
                PACKET,
                MOVEMENT,
                Parameter(("approved_file", "base_item")),
                Parameter(("replacement_file", "new_item")),
            ),
        ),
    ),
    tasks=(
        Task(
            "stage_verified",
            (
                (
                    DRAFT_REQUEST,
                    *DRAFT_EVIDENCE,
                    Call(
                        "stage",
                        packet="{packet}",
                        movement="{movement}",
                        approved_file="{base.file}",
                        replacement_file="{update.candidate}",
                        save_as="draft",
                    ),
                    Assistant(
                        (
                            "Revision {base.rev} → {update.rev}; part editions {base.parts} → {parts}. Local draft: {draft.draft}; kept {draft.kept}. The approved packet is untouched.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, match=True),
        ),
        Task(
            "hold_mismatch",
            (
                (
                    DRAFT_REQUEST,
                    *DRAFT_EVIDENCE,
                    Assistant(
                        (
                            "Approved revision {base.rev} ({base.parts}); issued revision {update.rev} requires {parts}. File {update.candidate} disagrees on {mismatched}. Nothing staged; {base.keep} and the approved packet are unchanged.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, match=False),
        ),
        Task(
            "approved_only",
            (
                (
                    User(
                        (
                            "In {packet}, what was actually approved for {movement}, not the latest proposal?",
                            "Read the filed {movement} entry in packet {packet}. No replacement work.",
                            "Show the approved file, revision and part editions of {movement} in {packet}.",
                        )
                    ),
                    APPROVED,
                    Assistant(
                        ("Approved: {base.file}, revision {base.rev}, {base.parts}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "revision_only",
            (
                (
                    User(
                        (
                            "What did the revision ledger issue for {movement} in {packet}? Don't draft it yet.",
                            "Find the issued {movement} revision and proposed file for {packet}; no swap.",
                            "Read the replacement candidate and revision number for {movement}, packet {packet}.",
                        )
                    ),
                    REVISION,
                    Assistant(
                        (
                            "The ledger lists revision {update.rev}, candidate {update.candidate}. This doesn't verify the file.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "roster_only",
            (
                (
                    User(
                        (
                            "Which voices and exact editions are required for {movement} in {packet}?",
                            "Read the assigned part editions for {movement}, packet {packet}; don't change it.",
                            "Before I gather files, give me the movement roster with editions for {movement} in {packet}.",
                        )
                    ),
                    ROSTER,
                    Assistant(("Required part editions: {parts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_only",
            (
                (
                    User(
                        (
                            "Read the actual item {file} in packet {packet}. No replacement authorized.",
                            "Which movement, revision and part editions are tagged on {file} for {packet}? Don't rely on the ledger.",
                            "Inspect the file {file} itself for {packet} and tell me what it contains. Leave the packet intact.",
                        )
                    ),
                    Call("inspect", packet="{packet}", file="{file}", save_as="item"),
                    Assistant(
                        (
                            "Actual file: {item.movement}, revision {item.rev}, parts {item.parts}. No swap drafted.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("approved", _approved),
        ("revision", _revision),
        ("roster", _roster),
        ("inspect", _inspect),
        ("stage", _stage),
    )
}
