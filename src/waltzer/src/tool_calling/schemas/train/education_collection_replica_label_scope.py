"""Keep teaching replica labels scoped to the tray or accession they describe."""

from functools import partial
from hashlib import blake2s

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


KINDS = ("teaching replica", "original")
HEADING = "Originals and teaching replicas"


def _draw(key):
    return blake2s(key.encode()).digest()


def _register(accession):
    kind, subject = _draw(f"accession:{accession}")[:2]
    return {
        "kind": KINDS[kind % 2],
        "title": ("tile sample", "print block", "stamp sample", "brooch model")[
            subject % 4
        ],
    }


def _layout(tray):
    return _draw(f"layout:{tray}")[0] % 3


def _tray(tray, accession):
    layout = _layout(tray)
    observed = _draw(f"placement:{tray}:{accession}")
    found, recorded_kind = observed[:2]
    kind, slot = "not listed", "none"
    if found % 5:
        kind = KINDS[recorded_kind % 2] if layout == 0 else KINDS[layout - 1]
        slot = f"S-{observed[2:4].hex()}"
    return {
        "roster_kind": kind,
        "slot": slot,
        "contents": ("mixed", "replicas only", "originals only")[layout],
    }


def _proof(accession):
    observed = _draw(f"printer:{accession}")
    identity, kind, scope = observed[:3]
    if identity % 4:
        printed = accession
    else:
        printed = f"A-{observed[3:6].hex()}"
    return {
        "printed_accession": printed,
        "printed_kind": KINDS[kind % 2],
        "scope": "object" if scope % 5 else "tray",
    }


def _can_label(tray, accession):
    return (
        _register(accession)["kind"]
        == _tray(tray, accession)["roster_kind"]
        == KINDS[0]
    )


def _label(tray, accession, slot):
    if not _can_label(tray, accession) or slot != _tray(tray, accession)["slot"]:
        return {"status": "not labeled"}
    return {"scope": "object", "accession": accession, "text": "Teaching replica"}


def _heading(tray):
    if _layout(tray) != 0:
        return {"status": "no mixed heading saved"}
    return {"scope": "tray heading", "text": HEADING}


def _proof_matches(accession):
    proof = _proof(accession)
    return (
        proof["printed_accession"] == accession
        and proof["scope"] == "object"
        and proof["printed_kind"] == _register(accession)["kind"]
    )


def _cases(rng, count, *, condition=None, expected=None):
    for _ in range(count):
        while True:
            accession = f"A-{rng.getrandbits(24):06x}"
            tray = f"T-{rng.getrandbits(24):06x}"
            if condition is None or condition(tray, accession) == expected:
                yield {"tray": tray, "accession": accession}
                break


def _mixed(tray, accession):
    return _tray(tray, accession)["contents"] == "mixed"


def _matching_proof(tray, accession):
    return _proof_matches(accession)


ACCESSION = Parameter(("accession", "object_ref"))
TRAY = Parameter(("tray", "tray_ref"))
REGISTER = Call("register", accession="{accession}", save_as="entry")
TRAY_READ = Call("tray", tray="{tray}", accession="{accession}", save_as="roster")
PROOF = Call("proof", accession="{accession}", save_as="printed")
OBJECT_LABEL = User(
    (
        "In {tray}, put a Teaching replica label on {accession} alone if both the accession register and tray roster identify it as a replica. Otherwise leave it unlabeled. Don't change the tray heading.",
        "For {accession} on {tray}, apply an object-only Teaching replica label only if the register and tray roster agree it's a replica there. Keep the accession number and leave the tray heading alone.",
        "Label just {accession} as a Teaching replica on {tray} if both records support that exact object; if they don't, leave labels as they are.",
    )
)
TRAY_HEADING = User(
    (
        "Check {tray} (the roster should include {accession}). If the tray contains both originals and teaching replicas, set a mixed-contents heading. Do not edit object labels.",
        "Set a heading saying Originals and teaching replicas on {tray} only if the roster lists mixed contents. Use {accession} for the roster lookup. Leave individual labels alone.",
        "For tray {tray}, use {accession} to check the roster. Publish a mixed heading only if both kinds are present; leave each accession label as it is.",
    )
)
CHECK_PROOF = User(
    (
        "Compare the proof for {accession} to the register: check the printed accession, object scope and object kind. Don't reprint anything.",
        "Is the proof for {accession} object-only and consistent with the accession register? Leave labels unchanged.",
        "Verify the label proof for {accession} against the register. It should show the same number and kind for the object alone; reporting only.",
    )
)

SCHEMA = Schema(
    id="education_collection_replica_label_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "register",
            ("read_object_register", "get_accession_identity"),
            (
                "Read the accession's registered title and object kind.",
                "Look up whether one accession is an original or a teaching replica.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "tray",
            ("inspect_tray_roster", "read_tray_placement"),
            (
                "Read the tray's mix and check the named accession's recorded kind and slot.",
                "Check tray-level contents and the recorded presence, kind and position of one accession.",
            ),
            (TRAY, ACCESSION),
        ),
        Tool(
            "proof",
            ("read_printed_proof", "inspect_label_proof"),
            (
                "Read the staged proof's printed accession, kind and label scope.",
                "Inspect the actual label proof filed for an accession without editing it.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "label",
            ("set_object_replica_label", "label_teaching_replica"),
            (
                "Set a Teaching replica label at the confirmed accession's tray slot.",
                "Apply an object-only replica label at the roster slot without changing accession or tray heading.",
            ),
            (TRAY, ACCESSION, Parameter(("slot", "roster_position"))),
        ),
        Tool(
            "heading",
            ("set_mixed_tray_heading", "label_mixed_contents"),
            (
                "Set the mixed-contents heading for a confirmed mixed tray; leave object labels alone.",
                "Publish a tray heading acknowledging originals and replicas without changing accessions.",
            ),
            (TRAY,),
        ),
    ),
    tasks=(
        Task(
            "object_label_supported",
            (
                (
                    OBJECT_LABEL,
                    REGISTER,
                    TRAY_READ,
                    Call(
                        "label",
                        tray="{tray}",
                        accession="{accession}",
                        slot="{roster.slot}",
                    ),
                    Assistant(
                        (
                            "Set ‘{result.text}’ on {result.accession} only. The accession number and tray heading were not changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_can_label, expected=True),
        ),
        Task(
            "object_label_unsupported",
            (
                (
                    OBJECT_LABEL,
                    REGISTER,
                    TRAY_READ,
                    Assistant(
                        (
                            "I left labels unchanged. For {accession}, the register says {entry.kind} and the tray roster says {roster.roster_kind}; the two do not establish an object on this tray as a replica.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_can_label, expected=False),
        ),
        Task(
            "mixed_heading_supported",
            (
                (
                    TRAY_HEADING,
                    TRAY_READ,
                    Call("heading", tray="{tray}"),
                    Assistant(
                        (
                            "Set the tray heading to ‘{result.text}’. Object labels and accession numbers stayed as they were.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_mixed, expected=True),
        ),
        Task(
            "mixed_heading_unsupported",
            (
                (
                    TRAY_HEADING,
                    TRAY_READ,
                    Assistant(
                        (
                            "I did not set a mixed heading: the roster reports {roster.contents}. No labels were changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_mixed, expected=False),
        ),
        Task(
            "proof_matches",
            (
                (
                    CHECK_PROOF,
                    PROOF,
                    REGISTER,
                    Assistant(
                        (
                            "The proof is for {printed.printed_accession} at object scope and shows {printed.printed_kind}, matching the register. Nothing was changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_matching_proof, expected=True),
        ),
        Task(
            "proof_mismatch",
            (
                (
                    CHECK_PROOF,
                    PROOF,
                    REGISTER,
                    Assistant(
                        (
                            "The proof does not match: it shows {printed.printed_accession}, {printed.printed_kind}, scope {printed.scope}; expected {accession}, {entry.kind}, object scope. Nothing was changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, condition=_matching_proof, expected=False),
        ),
        Task(
            "identity_before_labeling",
            (
                (
                    User(
                        (
                            "Can you tell me what {accession} is registered as? I haven't decided which label to use.",
                            "Look up the registered title and kind of {accession}; don't edit any label.",
                            "I only have accession {accession}. Read its identity before we decide anything about the display.",
                        )
                    ),
                    REGISTER,
                    Assistant(
                        (
                            "{accession} is registered as ‘{entry.title}’ ({entry.kind}). No labels changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_display_roster",
            (
                (
                    User(
                        (
                            "Read what kinds of objects are on {tray} and whether {accession} is listed. Don't change the labels.",
                            "Does the roster for {tray} list {accession}, and how does it describe the tray overall?",
                            "Before making a sign for {tray}, show the overall contents and the roster entry for {accession}. No edits yet.",
                        )
                    ),
                    TRAY_READ,
                    Assistant(
                        (
                            "Tray contents: {roster.contents}. Roster entry for {accession}: {roster.roster_kind}; slot: {roster.slot}. No labels changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "register": (direct_case, _register),
    "tray": (direct_case, _tray),
    "proof": (direct_case, _proof),
    "label": (direct_case, _label),
    "heading": (direct_case, _heading),
}
