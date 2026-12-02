"""Gate each rink card independently, then apply any whole-publication embargo."""

from datetime import datetime, timedelta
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


_NAMES = (
    "Open Skate",
    "Quiet Ice",
    "Edge Class",
    "Glide Club",
    "Skills Hour",
    "Family Ice",
)
_STATES = ("ready", "partial", "none", "embargo")
_DEFECTS = ("wrong entry", "old revision", "early", "expired", "withdrawn", "unsigned")


def _fixtures():
    rng = Random(937230)
    states = list(_STATES) * 200
    rng.shuffle(states)
    ids = iter(rng.sample(range(0x10000, 0x100000), 10 * len(states)))
    for state in states:
        batch, ready_ref, embargo_ref, receipt, *row_refs = (
            f"{next(ids):05X}" for _ in range(10)
        )
        now = datetime(2027, 3, 1, 9) + timedelta(
            days=rng.randrange(240), minutes=15 * rng.randrange(36)
        )
        embargo_end = (
            now + timedelta(minutes=rng.choice((15, 45, 120)))
            if state == "embargo"
            else None
        )
        defects = {
            "ready": ("ok", "ok", "ok"),
            "partial": ("ok", *rng.sample(_DEFECTS, 2)),
            "none": tuple(rng.sample(_DEFECTS, 3)),
            "embargo": ("ok", "ok", rng.choice(_DEFECTS)),
        }[state]
        rows, approvals, revoked, expected = [], {}, set(), []
        for index, (label, defect) in enumerate(zip(rng.sample(_NAMES, 3), defects)):
            entry, approval = row_refs[2 * index : 2 * index + 2]
            revision = rng.randint(2, 9)
            starts = now - timedelta(minutes=rng.choice((0, 15, 45, 90)))
            ends = now + timedelta(minutes=rng.choice((15, 30, 60, 120)))
            if defect == "early":
                starts, ends = now + timedelta(minutes=15), now + timedelta(minutes=60)
            elif defect == "expired":
                starts, ends = (
                    now - timedelta(minutes=60),
                    now - timedelta(minutes=rng.choice((0, 15, 30))),
                )
            if defect == "withdrawn":
                revoked.add(approval)
            if defect == "ok":
                expected.append(entry)
            rows.append((entry, label, revision, approval))
            other_entry = row_refs[(2 * index + 2) % len(row_refs)]
            approvals[approval] = (
                other_entry if defect == "wrong entry" else entry,
                revision - (defect == "old revision"),
                starts,
                ends,
                defect != "unsigned",
            )
        rng.shuffle(rows)
        released = frozenset(expected) if not embargo_end else frozenset()
        actual = set(released)
        if released and rng.random() < 0.28:
            actual.symmetric_difference_update((rng.choice(row_refs[::2]),))
        yield (
            batch,
            (now, tuple(rows), ready_ref, receipt, state),
            (embargo_end, embargo_ref),
            approvals,
            revoked,
            released,
            actual,
        )


_BATCHES = {}
_EMBARGOES = {}
_APPROVALS = {}
_WITHDRAWALS = set()
_RELEASE_LOG = {}
_PUBLIC = {}
for _batch, _issue, _hold, _approval_rows, _revoked, _released, _actual in _fixtures():
    if _released:
        _RELEASE_LOG[_issue[3]] = (_batch, _released)
    _BATCHES[_batch] = _issue
    _EMBARGOES[_batch] = _hold
    _APPROVALS.update(_approval_rows)
    _WITHDRAWALS.update(_revoked)
    _PUBLIC[_issue[3]] = frozenset(_actual)
_READY = {row[2]: batch for batch, row in _BATCHES.items()}


def _stamp(moment):
    return moment.isoformat(sep=" ", timespec="minutes")


def _approval(approval):
    entry, revision, starts, ends, signed = _APPROVALS[approval]
    return {
        "entry": entry,
        "revision": revision,
        "window": f"[{_stamp(starts)}, {_stamp(ends)}) local",
        "signed": signed,
        "withdrawn": approval in _WITHDRAWALS,
    }


def _evaluate(batch):
    now, rows, *_ = _BATCHES[batch]
    eligible, blocked = {}, {}
    for entry, label, revision, approval in rows:
        owner, approved_rev, starts, ends, signed = _APPROVALS[approval]
        if not signed or (entry, revision) != (owner, approved_rev):
            reason = (
                "unsigned"
                if not signed
                else "wrong approval entry"
                if owner != entry
                else "wrong approval revision"
            )
        elif approval in _WITHDRAWALS:
            reason = "approval withdrawn"
        elif now < starts:
            reason = f"opens {starts:%H:%M}"
        elif now >= ends:
            reason = f"closed {ends:%H:%M}"
        else:
            eligible[entry] = label
            continue
        blocked[label] = reason
    return eligible, blocked


def _readiness(batch):
    now, _, ready_ref, _, _ = _BATCHES[batch]
    eligible, blocked = _evaluate(batch)
    result = {
        "as_of": _stamp(now),
        "eligible": ", ".join(eligible.values()) or "none",
        "blocked": "; ".join(f"{label}: {reason}" for label, reason in blocked.items())
        or "none",
    }
    if eligible:
        result["ready_ref"] = ready_ref
    return result


def _embargo(batch):
    until, clearance = _EMBARGOES[batch]
    now = _BATCHES[batch][0]
    if until and now < until:
        return {"status": f"entire edition held until {_stamp(until)}"}
    return {"status": "no whole-edition embargo", "clearance": clearance}


def _publish(ready_ref, clearance):
    batch = _READY[ready_ref]
    eligible, _ = _evaluate(batch)
    if _embargo(batch).get("clearance") != clearance or not eligible:
        return {"status": "refused: no current eligible and cleared set"}
    return {"receipt": _BATCHES[batch][3], "sent": ", ".join(eligible.values())}


def _readback(receipt):
    release = _RELEASE_LOG.get(receipt)
    if release is None:
        return {"finding": "No eligible, cleared release for that receipt."}
    batch, expected = release
    actual = _PUBLIC[receipt]
    names = {entry: label for entry, label, *_ in _BATCHES[batch][1]}
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        return {
            "finding": f"Not confirmed. Missing: {', '.join(names[key] for key in sorted(missing)) or 'none'}; "
            f"unexpected: {', '.join(names[key] for key in sorted(extra)) or 'none'}."
        }
    return {
        "finding": f"Public readback confirms exactly: {', '.join(names[key] for key in sorted(expected))}."
    }


def _cases(rng, count, *, states=_STATES):
    for batch in rng.sample(
        [key for key, row in _BATCHES.items() if row[-1] in states], count
    ):
        _, rows, _, receipt, _ = _BATCHES[batch]
        yield {"batch": batch, "approval": rng.choice(rows)[3], "receipt_ref": receipt}


READINESS = Call("readiness", batch="{batch}", save_as="eligible")
EMBARGO = Call("embargo", batch="{batch}", save_as="hold")
RELEASE = User(
    (
        "Publish the currently eligible cards in edition {batch} if there is no whole-edition embargo. Keep eligible cards even if others are blocked; confirm what appears.",
        "Release {batch} now if the edition isn't under embargo. Send only the entries whose approvals have cleared and verify the public result.",
        "For {batch}, allow a partial release of individually eligible entries, but never bypass an edition embargo. Check the public view after any release.",
    )
)
CHECK = Assistant(("{result.finding}",))
_BATCH = Parameter(("batch", "edition_ref"))
_CAN_RELEASE = ("ready", "partial")


SCHEMA = Schema(
    "rink_schedule_publication_window",
    (
        Tool(
            "approval",
            ("read_ice_card_approval", "inspect_publication_signoff"),
            (
                "Read one approval's entry, revision, window and independent withdrawal flag.",
                "Look up a sign-off and any separately recorded withdrawal.",
            ),
            (Parameter(("approval", "approval_ref")),),
        ),
        Tool(
            "readiness",
            ("preview_entry_readiness", "check_rink_card_windows"),
            (
                "Dry-run each card's matching approval, withdrawal and inclusive-open/exclusive-close window. Never publish.",
                "Preview individually eligible and blocked entries; does not check edition embargoes.",
            ),
            (_BATCH,),
        ),
        Tool(
            "embargo",
            ("read_edition_embargo", "check_whole_release_hold"),
            (
                "Check the separate whole-edition embargo independently of entry approval.",
                "Read the publication-wide hold, not per-entry readiness.",
            ),
            (_BATCH,),
        ),
        Tool(
            "publish",
            ("release_ready_rink_cards", "publish_eligible_edition_subset"),
            (
                "Publish only the eligible set with matching edition clearance.",
                "Release the readiness subset after the whole-edition embargo check.",
            ),
            (
                Parameter(("ready_ref", "eligible_set_ticket")),
                Parameter(("clearance", "edition_clearance")),
            ),
        ),
        Tool(
            "readback",
            ("verify_rink_edition_receipt", "compare_public_edition_cards"),
            (
                "Compare the release receipt's subset with the separate public view.",
                "Find missing or extra cards after release, without republishing.",
            ),
            (Parameter(("receipt", "publication_receipt")),),
        ),
    ),
    (
        Task(
            "release_eligible_subset",
            (
                (
                    RELEASE,
                    READINESS,
                    EMBARGO,
                    Call(
                        "publish",
                        ready_ref="{eligible.ready_ref}",
                        clearance="{hold.clearance}",
                        save_as="write",
                    ),
                    Call("readback", receipt="{write.receipt}"),
                    Assistant(("{result.finding} Held back: {eligible.blocked}.",)),
                ),
            ),
            partial(_cases, states=_CAN_RELEASE),
        ),
        Task(
            "hold_whole_edition",
            (
                (
                    RELEASE,
                    READINESS,
                    EMBARGO,
                    Assistant(
                        (
                            "No release: {hold.status}. Individually ready: {eligible.eligible}.",
                        )
                    ),
                ),
            ),
            partial(_cases, states=("embargo",)),
        ),
        Task(
            "hold_no_eligible_cards",
            (
                (
                    RELEASE,
                    READINESS,
                    EMBARGO,
                    Assistant(
                        ("No eligible cards: {eligible.blocked}. Nothing published.",)
                    ),
                ),
            ),
            partial(_cases, states=("none",)),
        ),
        Task(
            "preview_readiness_and_hold",
            (
                (
                    User(
                        (
                            "Preview {batch}: which cards are ready on their own, and is the whole edition held? Never publish.",
                            "Give me a dry run for {batch}, including per-card blockers and any edition embargo. No release.",
                            "What could go out in {batch}? Check approval windows, withdrawals and the separate hold; preview only.",
                        )
                    ),
                    READINESS,
                    EMBARGO,
                    Assistant(
                        (
                            "As of {eligible.as_of} local: ready {eligible.eligible}; blocked {eligible.blocked}; {hold.status}. No release.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_embargo_only",
            (
                (
                    User(
                        (
                            "Is the whole edition {batch} under embargo? I don't need a card-by-card check.",
                            "Read the publication-wide hold for {batch}; don't release anything.",
                            "Check only the embargo for edition {batch}, not its entries' approvals.",
                        )
                    ),
                    EMBARGO,
                    Assistant(("Edition {batch}: {hold.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_approval_record",
            (
                (
                    User(
                        (
                            "Read sign-off {approval}: what entry, revision and window does it cover, and was it withdrawn?",
                            "What does approval {approval} authorize, and is there a withdrawal on file?",
                            "Show approval {approval}'s identity, signed status, window and withdrawal flag without publishing.",
                        )
                    ),
                    Call("approval", approval="{approval}"),
                    Assistant(
                        (
                            "Approval for {result.entry} r{result.revision}: {result.window}; signed: {result.signed}, withdrawn: {result.withdrawn}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_published_subset",
            (
                (
                    User(
                        (
                            "Check whether the public edition matches receipt {receipt_ref}. Don't retry the release.",
                            "Verify the independently displayed cards for {receipt_ref}, including extra rows.",
                            "Audit release {receipt_ref} against what actually appeared; read only.",
                        )
                    ),
                    Call("readback", receipt="{receipt_ref}"),
                    CHECK,
                ),
            ),
            partial(_cases, states=_CAN_RELEASE),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("approval", _approval),
        ("readiness", _readiness),
        ("embargo", _embargo),
        ("publish", _publish),
        ("readback", _readback),
    )
}
