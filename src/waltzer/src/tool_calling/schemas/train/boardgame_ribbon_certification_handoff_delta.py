"""Read certification changes without treating a correction proposal as sign-off."""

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


CRITERIA = ("art", "balance", "clarity", "pace")


def _format(values):
    return ", ".join(f"{key}:{values[key]}" for key in sorted(values)) or "none"


def _parse(text):
    scores = {}
    if text != "none":
        for part in text.split(","):
            key, raw_value = (field.strip() for field in part.split(":"))
            value = int(raw_value)
            if key in scores and scores[key] != value:
                raise ValueError(f"conflicting scores for {key}")
            scores[key] = value
    return scores


def _fixtures():
    rng = Random(490403)
    rows = {}
    for ref in rng.sample(range(1000, 9999), 320):
        values = {key: rng.randint(2, 9) for key in CRITERIA}
        initial = {
            key: values[key] for key in rng.sample(CRITERIA, rng.choice((1, 2, 3)))
        }
        proposed = {
            key: rng.choice([n for n in range(1, 11) if n != values[key]])
            for key in rng.sample(CRITERIA, rng.choice((1, 2)))
        }
        after = initial.copy()
        unsigned = {}
        for key, value in proposed.items():
            decision = rng.choice(("accept", "hold", "reopen"))
            if decision == "accept":
                after[key] = value
            else:
                unsigned[key] = value
                if decision == "reopen":
                    after.pop(key, None)
        register = after.copy()
        if rng.random() < 0.45:
            stale_key = rng.choice(CRITERIA)
            if stale_key in register:
                if rng.randrange(2):
                    register[stale_key] = (register[stale_key] % 10) + 1
                else:
                    del register[stale_key]
            else:
                register[stale_key] = values[stale_key]
        rows[f"H{ref}"] = tuple(map(_format, (initial, after, unsigned, register)))
    return rows


ROWS = _fixtures()


def _handoff(packet):
    return {"certified": ROWS[packet][0]}


def _correction(packet):
    _, signed, pending, _ = ROWS[packet]
    return {"certified": signed, "proposed_not_signed": pending}


def _register(packet):
    return {"listed": ROWS[packet][3]}


def _changes(old, new):
    added = {key: new[key] for key in new.keys() - old.keys()}
    removed = {key: old[key] for key in old.keys() - new.keys()}
    revised = (
        ", ".join(
            f"{key}:{old[key]}->{new[key]}"
            for key in sorted(old.keys() & new.keys())
            if old[key] != new[key]
        )
        or "none"
    )
    return {"added": _format(added), "removed": _format(removed), "revised": revised}


def _delta(before, after):
    parsed = []
    invalid = []
    for label, text in (("earlier", before), ("later", after)):
        try:
            parsed.append(_parse(text))
        except ValueError as exc:
            invalid.append(f"{label} snapshot has {exc}")
    if invalid:
        return {"finding": f"No reliable delta: {'; '.join(invalid)}."}
    diff = _changes(*parsed)
    return {
        "finding": (
            f"Newly certified: {diff['added']}; no longer certified: {diff['removed']}; "
            f"revised scores: {diff['revised']}."
        )
    }


def _audit(signed, listed):
    try:
        diff = _changes(_parse(signed), _parse(listed))
    except ValueError as exc:
        return {"finding": f"No reliable comparison: {exc}."}
    if all(value == "none" for value in diff.values()):
        finding = "The register agrees with the signed correction on scope and scores."
    else:
        finding = (
            f"Register mismatch: extra {diff['added']}; missing {diff['removed']}; "
            f"different values (signed->listed) {diff['revised']}."
        )
    return {"finding": finding}


def _cases(rng, count):
    for packet in rng.sample(list(ROWS), count):
        yield {"packet": packet}


def _with_conflict(rng, snapshot):
    scores = _parse(snapshot)
    if not scores:
        scores[rng.choice(CRITERIA)] = rng.randint(1, 10)
    key = rng.choice(list(scores))
    return f"{_format(scores)}, {key}:{scores[key] % 10 + 1}"


def _supplied(rng, count):
    snapshots = list(ROWS.values())
    for case in _cases(rng, count):
        before, after, _, _ = rng.choice(snapshots)
        if rng.randrange(4) == 0:
            before = _with_conflict(rng, before)
        if rng.randrange(4) == 0:
            after = _with_conflict(rng, after)
        yield dict(case, before=before, after=after)


P = Parameter(("packet", "handoff_ref"))
B = Parameter(("before", "initial_certified"))
A = Parameter(("after", "corrected_certified"))
HANDOFF = Call("handoff", packet="{packet}", save_as="initial")
CORRECTION = Call("correction", packet="{packet}", save_as="corrected")
REGISTER = Call("register", packet="{packet}", save_as="index")
DELTA = Assistant(("{result.finding}",))

SCHEMA = Schema(
    id="boardgame_ribbon_certification_handoff_delta",
    tools=(
        Tool(
            "handoff",
            ("read_original_handoff", "get_initial_acceptance"),
            (
                "Read original partial certification.",
                "Get criteria accepted at handoff.",
            ),
            (P,),
        ),
        Tool(
            "correction",
            ("read_signed_correction", "get_reviewed_correction"),
            (
                "Read certified scope and unsigned proposals after review.",
                "Get the correction's sign-off and pending edits.",
            ),
            (P,),
        ),
        Tool(
            "register",
            ("read_ribbon_register", "get_certification_index"),
            (
                "Read the clerk's separate register.",
                "Get listed criterion scores from the index.",
            ),
            (P,),
        ),
        Tool(
            "delta",
            ("diff_certified_criteria", "compare_certified_snapshots"),
            (
                "Find additions, removals and revised values in two criterion:score lists.",
                "Compare certification before and after.",
            ),
            (B, A),
        ),
        Tool(
            "audit",
            ("audit_certification_register", "check_index_against_signoff"),
            (
                "Compare signed criterion scores with the separate register.",
                "Check for missing, extra or wrong register entries.",
            ),
            (
                Parameter(("signed", "signed_scope")),
                Parameter(("listed", "registered_scope")),
            ),
        ),
    ),
    tasks=(
        Task(
            "initial_acceptance",
            (
                (
                    User(
                        (
                            "What did the first handoff for {packet} actually certify? Ignore later paperwork.",
                            "Show the partial acceptance at handoff for {packet}, not the correction.",
                            "Read only the originally signed criteria for {packet}.",
                        )
                    ),
                    HANDOFF,
                    Assistant(
                        ("The original certification covered {initial.certified}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "correction_status",
            (
                (
                    User(
                        (
                            "For {packet}, tell me what the correction certifies and what it merely proposes. Don't certify anything else.",
                            "Read the later correction on {packet}. Separate sign-off from unsigned edits.",
                            "I need the current signed list for {packet} and any unapproved changes, not an update to the file.",
                        )
                    ),
                    CORRECTION,
                    Assistant(
                        (
                            "Certified: {corrected.certified}. Proposed but unsigned: {corrected.proposed_not_signed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff_delta",
            (
                (
                    User(
                        (
                            "What changed in certified scope between handoff and correction for {packet}? Exclude unsigned proposals.",
                            "Compare the original acceptance with the later sign-off for {packet}. Which criteria entered or left scope, and which certified scores changed?",
                            "Get the initial handoff and later signed correction for {packet}; report certification changes only.",
                        )
                    ),
                    HANDOFF,
                    CORRECTION,
                    Call(
                        "delta",
                        before="{initial.certified}",
                        after="{corrected.certified}",
                    ),
                    DELTA,
                ),
            ),
            _cases,
        ),
        Task(
            "verify_index",
            (
                (
                    User(
                        (
                            "Does the certification register for {packet} match the signed correction? Don't reconcile it yet.",
                            "Start with the {packet} index, then spot-check its coverage and values against the correction's signature.",
                            "Audit {packet}'s register against the latest sign-off; report discrepancies without editing either source.",
                        )
                    ),
                    REGISTER,
                    CORRECTION,
                    Call(
                        "audit", signed="{corrected.certified}", listed="{index.listed}"
                    ),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "supplied_delta",
            (
                (
                    User(
                        (
                            "For {packet}, my signed snapshots were '{before}' then '{after}'. Compare those lists as given.",
                            "Diff the criterion:score snapshots for {packet}: original '{before}', corrected '{after}'. No lookup.",
                            "Show the certification change for {packet} using my earlier list '{before}' and later list '{after}'.",
                        )
                    ),
                    Call("delta", before="{before}", after="{after}"),
                    DELTA,
                ),
            ),
            _supplied,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("handoff", _handoff),
        ("correction", _correction),
        ("register", _register),
        ("delta", _delta),
        ("audit", _audit),
    )
}
