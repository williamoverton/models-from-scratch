"""Count physical multilingual label copies separately from installation IDs."""

from collections import Counter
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


_SCOPES = ("guide/east", "guide/west", "insert/east", "insert/west", "catalog/all")
_LANGUAGES = ("EN", "FR", "CY", "DE", "IT", "PL")


def _counts(installations, labels):
    languages = Counter()
    unresolved = []
    local = set(installations)
    for ref, lang, quantity, targets, signed in labels:
        if (
            not targets
            or not set(targets) <= local
            or (len(targets) > 1 and not signed)
        ):
            unresolved.append(ref)
        else:
            languages[lang] += quantity
    return len(local), languages, tuple(unresolved)


def _fixtures():
    rng = Random(221710)
    states = ["match", "mismatch", "pending"] * 235
    rng.shuffle(states)
    for key, state in zip(rng.sample(range(1 << 36), len(states)), states):
        scoped = {}
        for scope_index, scope in enumerate(rng.sample(_SCOPES, 2)):
            a, b, c, outside = (f"I{n}" for n in rng.sample(range(10, 99), 4))
            x, y, z = rng.sample(_LANGUAGES, 3)
            installations = rng.choice(((a, b, a), (a, b, c, a), (b, a, b, c)))
            pending = state == "pending" if scope_index == 0 else rng.randrange(5) == 0
            qx, qy, qj = (rng.randrange(1, 4) for _ in range(3))
            joint_language = rng.choice((x, z))
            labels = [
                ("L1", x, qx, (a,), True),
                ("L2", y, qy, (b,), True),
                (
                    "L3",
                    joint_language,
                    qj,
                    rng.choice(((a, outside), (a, b), ())) if pending else (a, b),
                    not pending,
                ),
            ]
            rng.shuffle(labels)
            # The press sheet records the production run, not the link auditor's tally.
            press_total = 3 if c in installations else 2
            press_copies = Counter({x: qx, y: qy})
            press_copies[joint_language] += qj
            if scope_index == 0 and state == "mismatch":
                discrepancy = rng.choice(
                    ("extra copy", "language swap", "extra installation")
                )
                if discrepancy == "extra copy":
                    press_copies[x] += 1
                elif discrepancy == "language swap":
                    press_copies[x] -= 1
                    press_copies[y] += 1
                else:
                    press_total += 1
            proof = f"{rng.getrandbits(45):012x}"
            scoped[scope] = (
                installations,
                tuple(labels),
                press_total,
                +press_copies,
                proof,
            )
        yield f"{key:09x}", scoped


_PACKETS = dict(_fixtures())


def _installations(packet, scope):
    installations, _, _, _, _ = _PACKETS[packet][scope]
    return {
        "ids": ", ".join(sorted(set(installations))),
        "count": len(set(installations)),
    }


def _label_rows(packet, scope):
    _, labels, _, _, _ = _PACKETS[packet][scope]
    rows = []
    for ref, lang, quantity, targets, signed in labels:
        link = "+".join(targets) or "no target"
        provenance = "attested" if signed else "unattested"
        rows.append(f"{ref} {lang}×{quantity} → {link} ({provenance})")
    return {"labels": "; ".join(rows)}


def _by_language(copies):
    return ", ".join(f"{lang} {copies[lang]}" for lang in sorted(copies))


def _report(packet, scope):
    installations, labels, _, _, proof = _PACKETS[packet][scope]
    total, copies, unresolved = _counts(installations, labels)
    return {
        "installations": total,
        "copies": sum(copies.values()),
        "languages": _by_language(copies),
        "unresolved": ", ".join(unresolved) or "none",
        "press_ref": proof,
    }


def _compare(packet, scope, press_ref):
    installations, labels, press_total, press_copies, proof = _PACKETS[packet][scope]
    if press_ref != proof:
        return {"status": "unlinked"}
    total, copies, unresolved = _counts(installations, labels)
    if unresolved:
        return {"status": "unresolved"}
    if (total, copies) != (press_total, press_copies):
        return {
            "status": "mismatch",
            "press": f"{press_total} installations; {_by_language(press_copies)}",
        }
    return {"status": "match"}


def _file(packet, scope, press_ref):
    if _compare(packet, scope, press_ref)["status"] != "match":
        return {"status": "not filed"}
    return {"receipt": f"counts/{press_ref}"}


def _cases(rng, count, *, status=None):
    pool = [
        (key, scope)
        for key, records in _PACKETS.items()
        for scope, item in records.items()
        if status is None or _compare(key, scope, item[-1])["status"] == status
    ]
    for packet, scope in rng.sample(pool, count):
        yield {
            "packet": packet,
            "scope": scope,
            "press_ref": _PACKETS[packet][scope][-1],
        }


_INSTALLATIONS = Call("installations", packet="{packet}", scope="{scope}")
_LABELS = Call("labels", packet="{packet}", scope="{scope}")
_REPORT = Call("counts", packet="{packet}", scope="{scope}", save_as="counts")
_TALLY = "{counts.installations} distinct installations; {counts.copies} supported label copies ({counts.languages})."
_AUDIT = User(
    (
        "Tally installations and label copies for {packet}, {scope} only. File only if all label links are supported and the print tally agrees.",
        "For {packet} in {scope}, count installations separately from copies by language. Archive only a fully supported tally confirmed by the press sheet.",
        "Give {packet}'s counts for precisely {scope}; file only with documented scope for each label and matching press totals.",
    )
)


def _audit(status):
    steps = (_REPORT,)
    if status != "unresolved":
        steps += (
            Call(
                "compare",
                packet="{packet}",
                scope="{scope}",
                press_ref="{counts.press_ref}",
                save_as="audit",
            ),
        )
    if status == "match":
        steps += (
            Call(
                "file",
                packet="{packet}",
                scope="{scope}",
                press_ref="{counts.press_ref}",
            ),
        )
        suffix = " Press agrees; filed as {result.receipt}."
    elif status == "mismatch":
        suffix = " Press differs ({audit.press}); nothing filed."
    else:
        suffix = " No verified in-scope link for {counts.unresolved}; nothing filed."
    return Task(
        status,
        ((_AUDIT, *steps, Assistant((_TALLY + suffix,))),),
        partial(_cases, status=status),
    )


def _read(id, prompts, call, reply):
    return Task(id, ((User(prompts), call, Assistant((reply,))),), _cases)


_PACKET = Parameter(("packet", "label_packet"))
_SCOPE = Parameter(("scope", "edition_section"))
_PRESS = Parameter(("press_ref", "tally_ref"))
SCHEMA = Schema(
    "fountain_exhibit_label_language_count_basis",
    (
        Tool(
            "installations",
            ("list_installation_ids", "read_installation_roster"),
            (
                "List distinct installation IDs in the exact edition/section.",
                "Read the scoped installation roster without counting labels.",
            ),
            (_PACKET, _SCOPE),
        ),
        Tool(
            "labels",
            ("read_label_copies", "open_label_links"),
            (
                "Read language, physical quantities, targets and scope attestation.",
                "List scoped label copy rows and their linkage evidence.",
            ),
            (_PACKET, _SCOPE),
        ),
        Tool(
            "counts",
            ("tally_label_basis", "count_installations_and_labels"),
            (
                "Count scoped IDs and supported copies by language; flag unverifiable links.",
                "Count jointly scoped copies once with evidence and return press reference.",
            ),
            (_PACKET, _SCOPE),
        ),
        Tool(
            "compare",
            ("compare_press_tally", "audit_publication_counts"),
            (
                "Check both count bases against the independent scoped press tally.",
                "Compare IDs counted and per-language copies with the print-room tally.",
            ),
            (_PACKET, _SCOPE, _PRESS),
        ),
        Tool(
            "file",
            ("file_archive_counts", "record_verified_label_tally"),
            (
                "Archive counts for one scope only after verification.",
                "Save supported ID and copy tallies if the linked press sheet agrees.",
            ),
            (_PACKET, _SCOPE, _PRESS),
        ),
    ),
    (
        *(_audit(status) for status in ("match", "mismatch", "unresolved")),
        _read(
            "installation_roster",
            (
                "Which distinct installations are listed in {packet} for {scope}? Ignore labels.",
                "Read the ID roster for {packet}, exact scope {scope}; I don't need copy counts.",
                "How many different installation IDs are in {packet}'s {scope} roster, and which ones?",
            ),
            _INSTALLATIONS,
            "{result.count} distinct IDs: {result.ids}.",
        ),
        _read(
            "link_evidence",
            (
                "Read the label-copy rows and link evidence for {packet} in {scope}.",
                "Which copies in {packet}, {scope}, are joint and what links were attested? Show the rows.",
                "For {packet}'s {scope} section, list the language, quantity and targets of each label.",
            ),
            _LABELS,
            "Label-copy rows: {result.labels}.",
        ),
        _read(
            "count_preview",
            (
                "Preview the counts for {packet}, {scope} only; don't file while I choose copy for the archive.",
                "For {packet}'s {scope}, count installations and label copies by language, read-only.",
                "Just draft the scoped installation and copy tally for {packet} in {scope}.",
            ),
            _REPORT,
            _TALLY + " Unresolved links: {counts.unresolved}. Nothing filed.",
        ),
        _read(
            "press_check",
            (
                "Compare {packet}'s {scope} tally against press sheet {press_ref}; don't file.",
                "Do the installation and copy counts for {packet} in {scope} match {press_ref}?",
                "Validate the {scope} count for {packet} against print-room tally {press_ref}, read-only.",
            ),
            Call(
                "compare", packet="{packet}", scope="{scope}", press_ref="{press_ref}"
            ),
            "Comparison: {result.status}. Nothing filed.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("installations", _installations),
        ("labels", _label_rows),
        ("counts", _report),
        ("compare", _compare),
        ("file", _file),
    )
}
