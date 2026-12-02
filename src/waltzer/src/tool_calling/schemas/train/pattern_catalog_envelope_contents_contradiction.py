"""Keep cover claims, issue records and physical part observations separate."""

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

_CLAIMS = ("included", "optional", "silent")
_ISSUE = ("omitted", "issued", "no entry")
_INSPECTION = ("found", "not seen", "not checked")


def _classification(cover, issue, inspection):
    if inspection == "found":
        return "present"
    if issue == "omitted":
        return "not issued"
    return "marketed, unverified" if cover == "included" else "unverified"


def _catalog():
    rng = Random(23957)
    numbers = iter(rng.sample(range(0x10000, 0xFFFFF), 480 * 2))
    parts = (
        "transfer sheet",
        "wooden toggle",
        "lace trim",
        "size insert",
        "motif card",
        "bead packet",
    )
    for index in range(480):
        packet, receipt = (f"{next(numbers):x}" for _ in range(2))
        part = rng.choice(parts)
        cover = rng.choice((*_CLAIMS, "included"))
        issue, inspection = (
            (rng.choice(_ISSUE), "found"),
            ("omitted", rng.choice(_INSPECTION[1:])),
            (rng.choice(_ISSUE[1:]), "not seen"),
            (rng.choice(_ISSUE[1:]), "not checked"),
        )[index % 4]
        directions = rng.choice(
            (f"use in step {rng.randint(2, 8)}", "supply yourself", "not mentioned")
        )
        yield (packet, part), (cover, directions, issue, inspection, receipt)


_PACKETS = dict(_catalog())
_WRITABLE = ("present", "not issued")


_FIELDS = ("packet", "part", "finding", "cover", "directions", "issue list", "tray")


def _ledger():
    rng = Random(88377)
    for (packet, part), (
        cover,
        directions,
        issue,
        inspection,
        receipt,
    ) in _PACKETS.items():
        state = _classification(cover, issue, inspection)
        if state not in _WRITABLE:
            continue
        # The catalog transcription can silently lose a claim or miscopy the physical check.
        error = rng.randrange(7)
        if error == 0:
            cover = "included" if cover == "silent" else "silent"
        elif error == 1:
            inspection = "found" if inspection != "found" else "not seen"
        yield receipt, (packet, part, state, cover, directions, issue, inspection)


_LEDGER = dict(_ledger())


def _cover(packet, part):
    return {"claim": _PACKETS[packet, part][0]}


def _booklet(packet, part):
    _, directions, issue, *_ = _PACKETS[packet, part]
    return {"directions": directions, "issue": issue}


def _tray(packet, part):
    return {"observation": _PACKETS[packet, part][3]}


def _record(packet, part, finding):
    cover, directions, issue, inspection, receipt = _PACKETS[packet, part]
    state = _classification(cover, issue, inspection)
    if state not in _WRITABLE or finding != state:
        return {"finding": "The requested finding is not established; nothing filed."}
    return {
        "receipt": receipt,
        "expected": "|".join(
            (packet, part, state, cover, directions, issue, inspection)
        ),
    }


def _verify(receipt, expected):
    observed = _LEDGER[receipt]
    wanted = tuple(expected.split("|"))
    if observed == wanted:
        return {"finding": "Exact readback confirmed."}
    if len(wanted) != len(_FIELDS):
        return {"finding": f"Mismatch. Ledger: {'|'.join(observed)}."}
    differences = ", ".join(
        f"{field} {actual} (expected {target})"
        for field, actual, target in zip(_FIELDS, observed, wanted, strict=True)
        if actual != target
    )
    return {"finding": f"Ledger mismatch: {differences}."}


def _contrast(cover, directions, issue, inspection):
    notes = []
    if cover == "included" and issue == "omitted":
        notes.append("Cover says included; signed list says omitted.")
    if directions == "supply yourself":
        if cover == "included":
            notes.append("Directions say supply your own, unlike the cover.")
        if issue == "issued":
            notes.append("Directions say supply your own, unlike the issue list.")
    if inspection == "found" and issue == "omitted":
        notes.append("Found despite the signed omission.")
    return "".join(f" {note}" for note in notes)


def _cases(rng, count, *, mode="all"):
    population = []
    for (packet, part), (
        cover,
        directions,
        issue,
        inspection,
        receipt,
    ) in _PACKETS.items():
        state = _classification(cover, issue, inspection)
        if mode == "all" or (state in _WRITABLE) == (mode in ("write", "audit")):
            population.append((packet, part, state, receipt))
    for packet, part, state, receipt in rng.sample(population, count):
        case = {"packet": packet, "part": part, "state": state}
        if mode in ("audit", "write"):
            evidence = _PACKETS[packet, part][:4]
            if mode == "audit":
                case.update(
                    receipt=receipt, expected="|".join((packet, part, state, *evidence))
                )
            else:
                case["contrast"] = _contrast(*evidence)
        yield case


_FILE = User(
    (
        "Check cover, booklet and tray for {packet}'s {part}. File proven presence or non-issue only; keep conflicts and verify.",
        "For {packet}, compare all sources for {part}. Save and verify only if found or documented omitted; preserve disagreements.",
        "Reconcile {part} in {packet}. File only proven presence or omission, keep conflicting evidence and read it back.",
    )
)
_READS = (
    Call("cover", packet="{packet}", part="{part}", save_as="cover"),
    Call("booklet", packet="{packet}", part="{part}", save_as="booklet"),
    Call("tray", packet="{packet}", part="{part}", save_as="tray"),
)
_FACTS = "{state}; cover {cover.claim}; directions {booklet.directions}; issue list {booklet.issue}; tray {tray.observation}"
_PACKET = Parameter(("packet", "envelope"))
_PART = Parameter(("part", "component"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("cover", _cover),
        ("booklet", _booklet),
        ("tray", _tray),
        ("record", _record),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "pattern_catalog_envelope_contents_contradiction",
    (
        Tool(
            "cover",
            ("read_cover", "cover_claim"),
            ("Read the packaging claim.", "Check cover text only."),
            (_PACKET, _PART),
        ),
        Tool(
            "booklet",
            ("read_booklet", "issue_notes"),
            (
                "Read directions and signed issue list.",
                "Get use note and signed issue status.",
            ),
            (_PACKET, _PART),
        ),
        Tool(
            "tray",
            ("read_tray", "tray_check"),
            ("Read physical inspection.", "Check found, not seen or unchecked."),
            (_PACKET, _PART),
        ),
        Tool(
            "record",
            ("file_finding", "save_evidence"),
            (
                "Keep all sources. Tray found means 'present' even if omitted; otherwise signed omission means 'not issued'.",
                "Save all evidence: 'present' if found; 'not issued' only with signed omission and no found result.",
            ),
            (_PACKET, _PART, Parameter(("finding", "state"))),
        ),
        Tool(
            "verify",
            ("check_receipt", "audit_finding"),
            ("Compare the full saved entry.", "Check ledger against expected entry."),
            (Parameter(("receipt", "ref")), Parameter(("expected", "entry"))),
        ),
    ),
    (
        Task(
            "cover_claim",
            (
                (
                    User(
                        (
                            "What does the envelope {packet} advertise for {part}?",
                            "Read {packet}'s cover claim for the {part} only.",
                            "Does the label on {packet} list {part} as included or optional?",
                        )
                    ),
                    Call("cover", packet="{packet}", part="{part}"),
                    Assistant(
                        (
                            "Cover for {part}: {result.claim}. That is packaging copy, not physical evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "booklet_sources",
            (
                (
                    User(
                        (
                            "What does {packet}'s booklet say about using and issuing {part}?",
                            "Read the directions and signed issue list for {part} in {packet}.",
                            "For {packet}, show what the booklet's use note and issue record each say about {part}.",
                        )
                    ),
                    Call("booklet", packet="{packet}", part="{part}"),
                    Assistant(
                        (
                            "Directions: {result.directions}; signed issue list: {result.issue}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_check",
            (
                (
                    User(
                        (
                            "Did a physical inspection of {packet} actually find {part}?",
                            "For {packet}, read only the tray check for {part}.",
                            "Tell me whether the {part} in {packet} was physically found, not seen, or never checked.",
                        )
                    ),
                    Call("tray", packet="{packet}", part="{part}"),
                    Assistant(("Physical check for {part}: {result.observation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_sources",
            (
                (
                    User(
                        (
                            "Compare the cover, instructions and inspection for {part} in {packet}; no edits.",
                            "What can we establish about {packet}'s {part}? Compare all sources and leave the record alone.",
                            "Reconcile the three contents sources for {part} in {packet}, read-only.",
                        )
                    ),
                    *_READS,
                    Assistant((_FACTS + ". No changes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_finding",
            (
                (
                    _FILE,
                    *_READS,
                    Call(
                        "record",
                        packet="{packet}",
                        part="{part}",
                        finding="{state}",
                        save_as="saved",
                    ),
                    Call(
                        "verify", receipt="{saved.receipt}", expected="{saved.expected}"
                    ),
                    Assistant(
                        (
                            "Evidence supports {state} for {part}.{contrast} {result.finding}",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "hold_finding",
            ((_FILE, *_READS, Assistant((_FACTS + ". No finding filed.",))),),
            partial(_cases, mode="hold"),
        ),
        Task(
            "finding_readback",
            (
                (
                    User(
                        (
                            "Verify contents receipt {receipt}; expect {expected}.",
                            "Does {receipt} match this finding and its source facts: {expected}?",
                            "Check the part register at {receipt} against {expected}, without editing.",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
