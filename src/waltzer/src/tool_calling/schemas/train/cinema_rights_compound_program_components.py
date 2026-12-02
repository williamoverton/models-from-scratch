"""Build a fictional component coverage matrix for one exact screening."""

import random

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


_INDEX = {}
_SLOTS = {}
_MANIFESTS = {}
_FILES = {}
_VENUES = ("Kite", "Spruce", "River", "Wren")
_FORMATS = ("DCP", "16mm", "Blu-ray")
_OTHER_ROLES = ("trailer", "interview", "newsreel", "intro")


def _populate():
    rng = random.Random(3513)
    refs = iter(map(str, rng.sample(range(1000, 9999), 3600)))
    for _ in range(512):
        program, slot, manifest, packet = (next(refs) for _ in range(4))
        _INDEX[program] = (slot, manifest, packet)
        day = rng.randint(2, 26)
        venue, other_venue = rng.sample(_VENUES, 2)
        format_, other_format = rng.sample(_FORMATS, 2)
        exact = (day, venue, format_)
        _SLOTS[slot] = exact
        off_scope = (
            (day + 1, venue, format_),
            (day, other_venue, format_),
            (day, venue, other_format),
        )
        roles = ("feature", "short", rng.choice(_OTHER_ROLES))
        roster = tuple((role, next(refs)) for role in roles)
        _MANIFESTS[manifest] = roster
        rows = []
        for _, component in roster:
            terms = rng.choice(
                (("allow",), ("allow",), ("deny",), ("allow", "deny"), (), ())
            )
            rows.extend((component, exact, term) for term in terms)
            if rng.random() < 0.65:
                rows.append(
                    (component, rng.choice(off_scope), rng.choice(("allow", "deny")))
                )
        rng.shuffle(rows)
        _FILES[packet] = tuple(rows)


_populate()


def _index(program):
    slot, manifest, packet = _INDEX[program]
    return {"slot": slot, "manifest": manifest, "packet": packet}


def _slot_label(screening):
    day, venue, format_ = screening
    return f"June {day}, {venue}, {format_}"


def _slot(slot):
    return _slot_label(_SLOTS[slot])


def _manifest(manifest):
    return "; ".join(f"{role} {component}" for role, component in _MANIFESTS[manifest])


def _file(packet):
    return (
        "; ".join(
            f"{component}: {term} ({_slot_label(screening)})"
            for component, screening, term in _FILES[packet]
        )
        or "no clauses filed"
    )


def _matrix(slot, manifest, packet):
    screening = _SLOTS[slot]
    rows = _FILES[packet]
    findings = []
    for role, code in _MANIFESTS[manifest]:
        related = [
            (scope, term) for component, scope, term in rows if component == code
        ]
        exact = {term for scope, term in related if scope == screening}
        if len(exact) == 2:
            status = "conflicting"
        elif "allow" in exact:
            status = "covered"
        elif "deny" in exact:
            status = "excluded"
        else:
            status = "no exact slot clause" if related else "no clause filed"
        findings.append(f"{role} {code}: {status}")
    return {"screening": _slot_label(screening), "matrix": "; ".join(findings)}


def _cases(rng, count):
    for program in rng.sample(tuple(_INDEX), count):
        slot, manifest, packet = _INDEX[program]
        yield {"program": program, "slot": slot, "manifest": manifest, "packet": packet}


PROGRAM = Parameter(("program", "program_ref"))
SLOT = Parameter(("slot", "screening_ref"))
MANIFEST = Parameter(("manifest", "reel_list"))
PACKET = Parameter(("packet", "rights_file"))
READ_INDEX = Call("index", program="{program}", save_as="refs")

SIMULATIONS = {
    "index": (direct_case, _index),
    "slot": (direct_case, _slot),
    "manifest": (direct_case, _manifest),
    "file": (direct_case, _file),
    "matrix": (direct_case, _matrix),
}

SCHEMA = Schema(
    id="cinema_rights_compound_program_components",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_program_packet_refs", "index_program_sources"),
            (
                "Read a program's slot, manifest and rights-file refs.",
                "Find the three source records linked to a program.",
            ),
            (PROGRAM,),
        ),
        Tool(
            "slot",
            ("read_exact_screening", "screening_slot_terms"),
            (
                "Read the scheduled day, venue and format.",
                "Get the exact exhibition slot details.",
            ),
            (SLOT,),
        ),
        Tool(
            "manifest",
            ("read_component_manifest", "list_program_reels"),
            (
                "List components and IDs from the manifest.",
                "Read the component roster, not its rights.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "file",
            ("read_component_clauses", "inspect_rights_file"),
            (
                "Read the filed allow and deny rows verbatim in scope.",
                "Show the evidence rows, including other slots.",
            ),
            (PACKET,),
        ),
        Tool(
            "matrix",
            ("build_screening_coverage", "matrix_component_rights"),
            (
                "Compare a slot and manifest with a rights file by exact slot and component.",
                "Classify each component as covered, excluded, conflicting or missing for a slot.",
            ),
            (SLOT, MANIFEST, PACKET),
        ),
    ),
    tasks=(
        Task(
            "assess_each_component",
            (
                (
                    User(
                        (
                            "Build the coverage matrix for program {program}'s exact screening. Check every manifest component; distinguish absent and contradictory evidence.",
                            "Compare the linked rights file and roster for {program} at its scheduled slot. Report a separate finding per component; do not publish.",
                            "For {program}, assess feature, short and any extras against the exact day, venue and format. Don't treat another slot's clause as coverage.",
                        )
                    ),
                    READ_INDEX,
                    Call(
                        "matrix",
                        slot="{refs.slot}",
                        manifest="{refs.manifest}",
                        packet="{refs.packet}",
                    ),
                    Assistant(("{result.screening}: {result.matrix}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_linked_sources",
            (
                (
                    User(
                        (
                            "Which source records are linked to program {program}? No coverage review yet.",
                            "List just the slot, roster and rights-file references for {program}.",
                            "Look up the source pointers on {program}; don't open the linked records.",
                        )
                    ),
                    READ_INDEX,
                    Assistant(
                        (
                            "Slot {refs.slot}; manifest {refs.manifest}; rights file {refs.packet}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_slot",
            (
                (
                    User(
                        (
                            "Show the scheduled day, venue and playback format on slot {slot}.",
                            "What exact screening does slot {slot} describe? No rights comparison.",
                            "Read the screening schedule entry {slot} only.",
                        )
                    ),
                    Call("slot", slot="{slot}"),
                    Assistant(("Slot {slot}: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_roster",
            (
                (
                    User(
                        (
                            "List the pieces in manifest {manifest}, with their IDs. Don't check rights.",
                            "Which feature, short and extra are present on reel list {manifest}?",
                            "Read the component roster on {manifest}; no slot or grant lookup.",
                        )
                    ),
                    Call("manifest", manifest="{manifest}"),
                    Assistant(("Manifest {manifest}: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_filed_evidence",
            (
                (
                    User(
                        (
                            "Show all rights rows in file {packet}, including those for other screenings. Don't decide coverage yet.",
                            "Read filed inclusions and exclusions from {packet}; keep their original slot scope.",
                            "What component clauses are recorded in packet {packet}? Just show the evidence.",
                        )
                    ),
                    Call("file", packet="{packet}"),
                    Assistant(("{result}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
