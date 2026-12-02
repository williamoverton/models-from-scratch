"""Select a single object label for a confirmed half-open installation interval."""

from datetime import date, timedelta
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


_EPOCH = date(2026, 1, 1)
_TITLES = (
    "Embroidered panel",
    "Ceremonial sash",
    "Loom-woven cover",
    "Brocade fragment",
    "Patchwork hanging",
)
_STATUSES = ("ready", "gap", "overlap", "wrong_object")


def _window(start, end):
    return f"{_EPOCH + timedelta(days=start)} to {_EPOCH + timedelta(days=end)} (end excluded)"


def _fixtures():
    rng = Random(61387)
    refs = iter(rng.sample(range(0x10000, 0x100000), 216 * len(_STATUSES) * 2 * 9))
    calendar, proofs, signoffs, receipts, cases = {}, {}, {}, {}, []
    for status in _STATUSES:
        for agrees in (False, True):
            for _ in range(216):
                install, obj, other, check, receipt, *labels = (
                    f"{next(refs):05X}" for _ in range(9)
                )
                start = rng.randrange(730)
                end = start + rng.randint(9, 40)
                margin = rng.randint(0, 6)
                cut = rng.randint(1, 5)
                # A proper coverage candidate, an in-window competitor, and two lookalikes.
                entries = [
                    (
                        obj if status != "wrong_object" else other,
                        start - margin,
                        end - cut if status == "gap" else end + margin,
                    ),
                    (obj, end - cut, end + margin)
                    if status == "overlap"
                    else (obj, end, end + cut),
                    (other, start - margin, end + margin),
                    (obj, start - cut, start),
                ]
                rng.shuffle(entries)
                for label, entry in zip(labels, entries, strict=True):
                    proofs[label] = (*entry, rng.choice(_TITLES))
                calendar[install] = obj, start, end, tuple(labels), check
                signed_obj, signed_start, signed_end = obj, start, end
                if not agrees:
                    match rng.choice(("object", "start", "end")):
                        case "object":
                            signed_obj = other
                        case "start":
                            signed_start += rng.choice((-1, 1))
                        case "end":
                            signed_end += rng.choice((-1, 1))
                signoffs[check] = signed_obj, signed_start, signed_end
                receipts[install] = receipt
                cases.append(
                    (dict(install=install, label=rng.choice(labels)), status, agrees)
                )
    return calendar, proofs, signoffs, receipts, cases


_CALENDAR, _PROOFS, _SIGNOFFS, _RECEIPTS, _CASES = _fixtures()


def _calendar(install):
    obj, start, end, _, _ = _CALENDAR[install]
    return {"object": obj, "window": _window(start, end)}


def _proof(label):
    obj, start, end, title = _PROOFS[label]
    return {"object": obj, "effective": _window(start, end), "title": title}


def _preview(install):
    obj, start, end, labels, check = _CALENDAR[install]
    entries = [(_PROOFS[label], label) for label in labels]
    covering = [
        (source, label)
        for (source, lo, hi, _), label in entries
        if lo <= start and hi >= end
    ]
    same_object = sorted(
        (max(lo, start), min(hi, end), label)
        for (source, lo, hi, _), label in entries
        if source == obj and lo < end and start < hi
    )
    for (_, first_end, first), (second_start, _, second) in zip(
        same_object, same_object[1:]
    ):
        if second_start < first_end:
            return {
                "reason": f"proofs {first} and {second} overlap within the installation"
            }
    exact = [label for source, label in covering if source == obj]
    if len(exact) == 1:
        return {
            "label": exact[0],
            "object": obj,
            "window": _window(start, end),
            "check": check,
        }
    foreign = [label for source, label in covering if source != obj]
    if not same_object and foreign:
        return {"reason": f"covering proofs are for a different object, not {obj}"}
    return {
        "reason": f"no proof for {obj} covers the full interval {_window(start, end)}"
    }


def _signoff(check):
    obj, start, end = _SIGNOFFS[check]
    return {"object": obj, "window": _window(start, end)}


def _stage(install, label, check):
    obj, start, end, _, linked = _CALENDAR[install]
    if (
        check != linked
        or _SIGNOFFS[check] != (obj, start, end)
        or _preview(install).get("label") != label
    ):
        return {"status": "refused"}
    return {"receipt": _RECEIPTS[install]}


def _cases(rng, count, *, statuses=_STATUSES, agrees=None):
    return rng.sample(
        [
            fields
            for fields, status, verified in _CASES
            if status in statuses and (agrees is None or verified == agrees)
        ],
        count,
    )


def _task(task_id, request, reply, *calls, **criteria):
    return Task(
        task_id, ((request, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_INSTALL = Parameter(("install", "rotation_ref"))
_LABEL = Parameter(("label", "proof_ref"))
_CHECK = Parameter(("check", "crew_record"))
_PREVIEW = Call("preview", save_as="catalog", install="{install}")
_SIGNOFF = Call("signoff", save_as="crew", check="{catalog.check}")
_READY = ("ready",)
_BLOCKED = tuple(status for status in _STATUSES if status != "ready")
_LOOK = User(
    (
        "Preview the label proof for rotation {install}. It must cover the whole scheduled interval for the right object with no overlap. No edits.",
        "For {install}, check the calendar and effectivity index only. Is there one unambiguous proof for that object and full window?",
        "Find the single applicable proof for {install} in the index, if there is one. Preview only; no signoff or staging.",
    )
)
_APPLY = User(
    (
        "Stage a label for {install} only if one proof covers the full interval for its object without overlap and the crew log confirms that object and interval.",
        "Use the sole full-window proof for {install} if the installation log confirms the schedule and object. Don't stage if either check fails.",
        "For {install}, stage the proof only if the index has an unambiguous full-interval match and the crew signed off on the same object and dates.",
    )
)

SCHEMA = Schema(
    "textile_exhibit_rotation_label_effectivity",
    (
        Tool(
            "calendar",
            ("read_rotation_slot", "lookup_installation_calendar"),
            (
                "Read the scheduled object and interval.",
                "Get a slot's dates from the calendar, not the crew log.",
            ),
            (_INSTALL,),
        ),
        Tool(
            "proof",
            ("read_label_proof", "inspect_proof_effectivity"),
            (
                "Read the object, title and effective dates from a cited proof.",
                "Open a single proof, without matching it to a slot.",
            ),
            (_LABEL,),
        ),
        Tool(
            "preview",
            ("preview_rotation_label", "match_label_effectivity"),
            (
                "Find one proof for the entire slot with no same-object overlap; returns a crew record ref.",
                "Preview label effectivity against the schedule and object; no edits.",
            ),
            (_INSTALL,),
        ),
        Tool(
            "signoff",
            ("read_crew_signoff", "inspect_installation_log"),
            (
                "Read the crew's independently recorded object and dates.",
                "Open the signed installation record.",
            ),
            (_CHECK,),
        ),
        Tool(
            "stage",
            ("stage_rotation_proof", "assign_draft_label_proof"),
            (
                "Stage an authorized proof for a verified installation.",
                "Set the draft slot label using the matching proof and crew record.",
            ),
            (_INSTALL, _LABEL, _CHECK),
        ),
    ),
    (
        _task(
            "scheduled_interval",
            User(
                (
                    "What object and dates are scheduled for {install}?",
                    "Read calendar slot {install}, not the crew log.",
                    "Give me the scheduled object and full date window for rotation {install}.",
                )
            ),
            "Calendar: {result.object}, {result.window}.",
            Call("calendar", install="{install}"),
        ),
        _task(
            "proof_as_filed",
            User(
                (
                    "Read the object, title and effectivity dates on proof {label}.",
                    "What does label proof {label} cover as filed?",
                    "Open proof {label} and give me its title, object and dates without choosing a rotation.",
                )
            ),
            "{result.title}, object {result.object}; effective {result.effective}.",
            Call("proof", label="{label}"),
        ),
        _task(
            "preview_unique",
            _LOOK,
            "Proof {catalog.label} covers {catalog.object} for {catalog.window}. No edits.",
            _PREVIEW,
            statuses=_READY,
        ),
        _task(
            "preview_blocked",
            _LOOK,
            "No unambiguous proof: {catalog.reason}. No edits.",
            _PREVIEW,
            statuses=_BLOCKED,
        ),
        _task(
            "stage_confirmed",
            _APPLY,
            "Staged {catalog.label} for {crew.object}, {crew.window}. Receipt: {result.receipt}.",
            _PREVIEW,
            _SIGNOFF,
            Call(
                "stage",
                install="{install}",
                label="{catalog.label}",
                check="{catalog.check}",
            ),
            statuses=_READY,
            agrees=True,
        ),
        _task(
            "stage_coverage_gap",
            _APPLY,
            "Nothing staged: {catalog.reason}.",
            _PREVIEW,
            statuses=("gap",),
        ),
        _task(
            "stage_overlapping_proofs",
            _APPLY,
            "Nothing staged: {catalog.reason}.",
            _PREVIEW,
            statuses=("overlap",),
        ),
        _task(
            "stage_wrong_object",
            _APPLY,
            "Nothing staged: {catalog.reason}.",
            _PREVIEW,
            statuses=("wrong_object",),
        ),
        _task(
            "stage_signoff_conflict",
            _APPLY,
            "The schedule has {catalog.object}, {catalog.window}; the crew recorded {crew.object}, {crew.window}. Nothing staged.",
            _PREVIEW,
            _SIGNOFF,
            statuses=_READY,
            agrees=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("calendar", _calendar),
        ("proof", _proof),
        ("preview", _preview),
        ("signoff", _signoff),
        ("stage", _stage),
    )
}
