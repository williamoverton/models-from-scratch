"""File fictional judge amendments only within their signed and requested scope."""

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


CRITERIA = ("art", "balance", "clarity")


def _format(values):
    return ", ".join(f"{key}:{values[key]}" for key in sorted(values))


def _parse(text):
    scores = {}
    for part in text.split(","):
        key, value = (field.strip() for field in part.split(":"))
        if key in scores:
            reason = (
                "has conflicting scores for"
                if scores[key] != value
                else "repeats the score for"
            )
            raise ValueError(f"The slip {reason} {key}.")
        scores[key] = value
    return scores


def _fixtures():
    rng = Random(490404)
    kinds = [
        "exact",
        "exact",
        "full",
        "full",
        "wrong criterion",
        "wrong sheet",
        "unclear",
        "extra row",
        "duplicate row",
        "duplicate full",
    ] * 128
    rng.shuffle(kinds)
    refs = rng.sample(range(1000, 9999), len(kinds))
    slip_refs = rng.sample(range(1000, 9999), len(refs))
    sheets, slips = {}, {}
    for i, (ref, slip_ref, kind) in enumerate(zip(refs, slip_refs, kinds)):
        sheet, slip = f"J{ref}", f"S{slip_ref}"
        criterion, other = rng.sample(CRITERIA, 2)
        old = {key: rng.randint(2, 8) for key in CRITERIA}
        new = {
            key: rng.choice([n for n in range(1, 10) if n != value])
            for key, value in old.items()
        }
        revision = f"v{rng.randint(2, 9)}"
        linked = f"J{refs[(i + 1) % len(refs)]}" if kind == "wrong sheet" else sheet
        signed = {
            "full": "full sheet",
            "duplicate full": "full sheet",
            "unclear": "unclear",
            "wrong criterion": other,
        }.get(kind, criterion)
        keys = {
            "full": CRITERIA,
            "duplicate full": CRITERIA,
            "extra row": (criterion, other),
            "wrong criterion": (other,),
        }.get(kind, (criterion,))
        patch = _format({key: new[key] for key in keys})
        if kind in {"duplicate row", "duplicate full"}:
            patch += f", {criterion}:{old[criterion]}"
        expected = _format({criterion: new[criterion]})
        journal = rng.choice(
            (expected, _format({criterion: old[criterion]}), _format(new), "not filed")
        )
        sheets[sheet] = (revision, old, journal)
        slips[slip] = (sheet, linked, signed, patch, criterion, expected, kind)
    return sheets, slips


SHEETS, SLIPS = _fixtures()


def _filed(sheet):
    revision, old, _ = SHEETS[sheet]
    return {"rev": revision, "scores": _format(old)}


def _slip(slip):
    _, linked, signed, patch, _, _, _ = SLIPS[slip]
    return {"sheet": linked, "scope": signed, "scores": patch}


def _review(sheet, linked_sheet, scope, proposed_scores, requested):
    if sheet != linked_sheet:
        finding = f"The slip names {linked_sheet}, not {sheet}."
    elif scope == "unclear":
        finding = "The signed scope is ambiguous; ask the judge which rows to replace."
    elif scope != requested:
        finding = f"The slip authorizes {scope}, not {requested}."
    else:
        try:
            scores = _parse(proposed_scores)
        except ValueError as exc:
            return {"finding": str(exc)}
        if scores.keys() == (set(CRITERIA) if scope == "full sheet" else {scope}):
            return {
                "finding": f"Signed scope and scores match {requested}.",
                "approved": proposed_scores,
            }
        finding = "The score rows do not match the signed scope."
    return {"finding": finding}


def _file(sheet, prior, replacement):
    revision, old, _ = SHEETS[sheet]
    if revision != prior:
        return {"finding": "The prior revision does not match; nothing was filed."}
    try:
        updated = old | _parse(replacement)
    except ValueError as exc:
        return {"finding": f"Nothing was filed. {exc}"}
    return {
        "finding": f"Filed {_format(updated)} as v{int(prior[1:]) + 1}; kept {prior} unchanged in history."
    }


def _audit(sheet, expected):
    observed = SHEETS[sheet][2]
    if observed == expected:
        return {
            "finding": f"The separate filing journal matches the expected amendment: {observed}."
        }
    return {
        "finding": f"Journal shows {observed}; expected {expected}. No record was changed."
    }


def _select(rng, count, kinds=None):
    pool = [slip for slip, row in SLIPS.items() if kinds is None or row[-1] in kinds]
    for slip in rng.sample(pool, count):
        sheet, _, _, _, criterion, expected, _ = SLIPS[slip]
        yield dict(slip=slip, sheet=sheet, criterion=criterion, expected=expected)


def _cases(rng, count):
    return _select(rng, count)


def _exact(rng, count):
    return _select(rng, count, {"exact"})


def _blocked(rng, count):
    return _select(
        rng,
        count,
        {
            "full",
            "wrong criterion",
            "wrong sheet",
            "unclear",
            "extra row",
            "duplicate row",
        },
    )


def _full(rng, count):
    return _select(rng, count, {"full"})


def _not_full(rng, count):
    return _select(
        rng,
        count,
        {
            "exact",
            "wrong criterion",
            "wrong sheet",
            "unclear",
            "extra row",
            "duplicate full",
        },
    )


def _review_call(requested):
    return Call(
        "review",
        sheet="{sheet}",
        linked_sheet="{amendment.sheet}",
        scope="{amendment.scope}",
        proposed_scores="{amendment.scores}",
        requested=requested,
        save_as="check",
    )


S = Parameter(("sheet", "judge_sheet_id"))
FILED = Call("filed", sheet="{sheet}", save_as="filed")
SLIP = Call("slip", slip="{slip}", save_as="amendment")
EXACT = _review_call("{criterion}")
FULL = _review_call("full sheet")
FILE = Call(
    "file", sheet="{sheet}", prior="{filed.rev}", replacement="{check.approved}"
)
FILED_REPLY = Assistant(("{result.finding}",))
HELD = Assistant(("Nothing filed. {check.finding}",))
EXACT_REQUEST = User(
    (
        "File slip {slip} on {sheet} for {criterion} only, and only if it matches the signed scope exactly. Keep the old revision.",
        "Apply {slip} to the {criterion} row of {sheet} if that's exactly what the judge signed. Otherwise hold it.",
        "On {sheet}, replace only {criterion} from {slip} if the slip and score rows agree. Preserve history.",
    )
)
FULL_REQUEST = User(
    (
        "File {slip} as a full replacement for {sheet} only if the signature and scores cover the whole sheet. Preserve the prior version.",
        "Replace all scores for {sheet} with {slip} if it is a valid signed full-sheet submission. Never file a partial one here.",
        "Please file the full-sheet correction {slip} for {sheet} if it checks out as complete. Keep the old revision.",
    )
)

SCHEMA = Schema(
    id="boardgame_ribbon_judge_sheet_resubmission_scope",
    tools=(
        Tool(
            "filed",
            ("read_current_judge_sheet", "lookup_filed_scores"),
            ("Get current scores and revision.", "Read the filed judging snapshot."),
            (S,),
        ),
        Tool(
            "slip",
            ("read_amendment_slip", "get_signed_resubmission"),
            (
                "Read the slip's target, signed scope and proposed scores.",
                "Look up a judge's signed resubmission.",
            ),
            (Parameter(("slip", "amendment_ref")),),
        ),
        Tool(
            "review",
            ("check_resubmission_scope", "compare_signed_scope"),
            (
                "Match signed target and rows to requested scope.",
                "Validate one criterion or full sheet against the signed slip.",
            ),
            (
                S,
                Parameter(("linked_sheet", "slip_target")),
                Parameter(("scope", "signed_scope")),
                Parameter(("proposed_scores", "slip_scores")),
                Parameter(("requested", "authorized_scope")),
            ),
        ),
        Tool(
            "file",
            ("append_judge_revision", "file_approved_scores"),
            (
                "Append approved replacement scores, retaining the prior revision.",
                "File verified rows against the current revision.",
            ),
            (
                S,
                Parameter(("prior", "base_revision")),
                Parameter(("replacement", "approved_scores")),
            ),
        ),
        Tool(
            "audit",
            ("audit_filing_journal", "check_recorded_amendment"),
            (
                "Compare expected criterion:score changes to the filing journal.",
                "Check what was actually logged versus an expected amendment.",
            ),
            (S, Parameter(("expected", "expected_patch"))),
        ),
    ),
    tasks=(
        Task(
            "filed_scores",
            (
                (
                    User(
                        (
                            "Read the currently filed scores and revision for {sheet}, not the resubmission.",
                            "What version and scores are on file for {sheet} before any correction?",
                            "Show the official snapshot for {sheet}. Don't replace any rows.",
                        )
                    ),
                    FILED,
                    Assistant(("{filed.rev}: {filed.scores}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_uncertain_slip",
            (
                (
                    User(
                        (
                            "I have slip {slip} but don't know what it covers. Read the signed scope; don't file anything.",
                            "Before we decide what to do with {slip}, show its target and scope. This isn't permission to file.",
                            "Can you tell me what the judge sent on {slip}? I haven't approved any replacement.",
                        )
                    ),
                    SLIP,
                    Assistant(
                        (
                            "Target: {amendment.sheet}; scope: {amendment.scope}; proposed scores: {amendment.scores}. Nothing filed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_one",
            ((EXACT_REQUEST, SLIP, EXACT, FILED, FILE, FILED_REPLY),),
            _exact,
        ),
        Task("hold_one", ((EXACT_REQUEST, SLIP, EXACT, HELD),), _blocked),
        Task(
            "file_full", ((FULL_REQUEST, SLIP, FULL, FILED, FILE, FILED_REPLY),), _full
        ),
        Task("hold_full", ((FULL_REQUEST, SLIP, FULL, HELD),), _not_full),
        Task(
            "audit_journal",
            (
                (
                    User(
                        (
                            "The intended change for {sheet} was {expected} only. Check the independent filing journal against that.",
                            "For {sheet}, our expected journal entry is {expected}. Does the clerk's record agree?",
                            "Compare what was actually logged for {sheet} with this intended patch: {expected}. Leave the file alone.",
                        )
                    ),
                    Call("audit", sheet="{sheet}", expected="{expected}"),
                    FILED_REPLY,
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("filed", _filed),
        ("slip", _slip),
        ("review", _review),
        ("file", _file),
        ("audit", _audit),
    )
}
