"""Replay field-scoped insert revisions in fictional choir packets."""

from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _fixtures():
    rng = Random(729056)
    ids = rng.sample(range(1000, 9999), 900)
    proofs = rng.sample(range(1000, 9999), len(ids))
    for i, (key, proof) in enumerate(zip(ids, proofs)):
        field, untouched = rng.sample(("caption", "cue", "heading", "entry"), 2)
        old, mid, new, rival, side, side_edit = rng.sample(
            ("Dawn", "Evensong", "Echo", "River", "Dusk", "Rain", "Spring", "Sky"), 6
        )
        anchor, patch, contender, other = rng.sample(
            tuple("abcdefghijkmnpqrstuvwxyz"), 4
        )
        journal = [
            (anchor, "base", field, mid),
            (patch, anchor, field, new),
            (other, "base", untouched, side_edit),
        ]
        # This leaf conflicts only if it supersedes a revision on the live chain.
        journal.append((contender, anchor if i % 3 == 2 else "withdrawn", field, rival))
        rng.shuffle(journal)
        observed = mid if i % 3 == 1 else new
        yield (
            f"I{key}",
            (field, {field: old, untouched: side}, journal, f"P{proof}", observed),
        )


_PACKETS = dict(_fixtures())
_PROOFS = {
    proof: (packet, field, value)
    for packet, (field, _, _, proof, value) in _PACKETS.items()
}


def _journal(packet):
    _, _, rows, _, _ = _PACKETS[packet]
    return {
        "rows": "; ".join(
            f"{rev} > {parent}: {field}={value}" for rev, parent, field, value in rows
        )
    }


def _snapshot(packet):
    return {
        "fields": "; ".join(
            f"{field}={value}" for field, value in _PACKETS[packet][1].items()
        )
    }


def _replay(packet, field):
    _, baseline, rows, proof, _ = _PACKETS[packet]
    parent, value = "base", baseline[field]
    while True:
        children = [
            (rev, replacement)
            for rev, prior, target, replacement in rows
            if prior == parent and target == field
        ]
        if not children:
            return {"value": value, "leaf": parent, "proof": proof}
        if len(children) > 1:
            return {"fork": "/".join(rev for rev, _ in children), "at": parent}
        parent, value = children[0]


def _proof(proof):
    packet, field, value = _PROOFS[proof]
    return {"packet": packet, "field": field, "value": value}


def _apply(packet, field, leaf):
    replay = _replay(packet, field)
    if replay.get("leaf") != leaf or _proof(replay["proof"]) != {
        "packet": packet,
        "field": field,
        "value": replay["value"],
    }:
        raise InvalidCombination("unconfirmed revision")
    saved = _PACKETS[packet][1].copy()
    saved[field] = replay["value"]
    return {
        "updated": field,
        "value": saved.pop(field),
        "kept": ", ".join(f"{key}={value}" for key, value in saved.items()),
    }


def _cases(rng, count, *, branch=None):
    pool = []
    for packet, (field, _, _, proof, observed) in _PACKETS.items():
        replay = _replay(packet, field)
        outcome = (
            "fork"
            if "fork" in replay
            else "match"
            if replay["value"] == observed
            else "mismatch"
        )
        if branch is None or outcome == branch:
            pool.append({"packet": packet, "field": field, "proof": proof})
    return rng.sample(pool, count)


PACKET = Parameter(("packet", "packet_id"))
FIELD = Parameter(("field", "entry_key"))
PROOF = Parameter(("proof", "proof_id"))
REPLAY = Call("replay", packet="{packet}", field="{field}", save_as="replay")
PROVE = Call("proof", proof="{replay.proof}", save_as="proof_copy")
REVISE = User(
    (
        "For {packet}, update only {field} if replay has one leaf and the separately collated proof agrees on the value.",
        "Replay the insert for {packet}'s {field}. Apply only an unforked revision confirmed by the proof copy; keep other fields.",
        "Change {field} in {packet} only if a single live revision survives and the proof copy backs it. Leave everything else alone.",
    )
)

SIMULATIONS = {
    "journal": (direct_case, _journal),
    "snapshot": (direct_case, _snapshot),
    "replay": (direct_case, _replay),
    "proof": (direct_case, _proof),
    "apply": (direct_case, _apply),
}

SCHEMA = Schema(
    "choir_programme_packet_insert_supersession",
    (
        Tool(
            "journal",
            ("insert_journal", "revision_links"),
            (
                "List revision parents and field edits.",
                "Read raw insert history, including stale links.",
            ),
            (PACKET,),
        ),
        Tool(
            "snapshot",
            ("packet_snapshot", "current_entries"),
            ("Read current packet fields.", "Show the packet's saved values."),
            (PACKET,),
        ),
        Tool(
            "replay",
            ("replay_field", "trace_supersession"),
            (
                "Follow live links for one field; return leaf or fork.",
                "Replay one field and identify any competing live revisions.",
            ),
            (PACKET, FIELD),
        ),
        Tool(
            "proof",
            ("proof_copy", "collated_entry"),
            (
                "Read the independently collated proof entry.",
                "Read a field from the separate proof copy.",
            ),
            (PROOF,),
        ),
        Tool(
            "apply",
            ("apply_field_revision", "save_insert_field"),
            (
                "Apply one confirmed leaf to its field only.",
                "Write a verified revision without changing other fields.",
            ),
            (PACKET, FIELD, Parameter(("leaf", "revision"))),
        ),
    ),
    (
        Task(
            "read_journal",
            (
                (
                    User(
                        (
                            "Show the raw revision links in {packet}; include inactive edits.",
                            "For {packet}, list each insert revision, its parent and its edit.",
                            "Which supersession links are logged for {packet}? I want the journal, not a replay.",
                        )
                    ),
                    Call("journal", packet="{packet}"),
                    Assistant(("Revision > parent: {result.rows}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_saved",
            (
                (
                    User(
                        (
                            "Read the saved fields for {packet}, not the proposed edits.",
                            "What's currently in {packet}? Don't replay the journal.",
                            "Show the packet snapshot for {packet} as it stands today.",
                        )
                    ),
                    Call("snapshot", packet="{packet}"),
                    Assistant(("Saved fields: {result.fields}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proof",
            (
                (
                    User(
                        (
                            "Read the independently collated entry on proof {proof}.",
                            "What's on proof copy {proof}? I need the packet, field and value.",
                            "From {proof} alone, show the proof reader's recorded entry.",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(
                        (
                            "Proof reading for {result.packet}: {result.field}={result.value}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "update_confirmed",
            (
                (
                    REVISE,
                    REPLAY,
                    PROVE,
                    Call(
                        "apply",
                        packet="{packet}",
                        field="{field}",
                        leaf="{replay.leaf}",
                    ),
                    Assistant(
                        (
                            "Replay and proof agree. Set {result.updated}={result.value}; kept {result.kept}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="match"),
        ),
        Task(
            "hold_mismatch",
            (
                (
                    REVISE,
                    REPLAY,
                    PROVE,
                    Assistant(
                        (
                            "No change: replay gives {replay.value} but the proof reads {proof_copy.value}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="mismatch"),
        ),
        Task(
            "hold_fork",
            (
                (
                    REVISE,
                    REPLAY,
                    Assistant(
                        (
                            "No change: {field} forks at {replay.at} into {replay.fork}; there is no single leaf to confirm.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="fork"),
        ),
    ),
    offer_all_tools=True,
)
