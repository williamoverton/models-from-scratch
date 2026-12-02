"""Replay claim-scoped edits to fictional notices against dated archive captures."""

from datetime import date, timedelta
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


VALUES = {
    "fee": ("25c", "35c", "50c", "65c"),
    "uses": ("2", "3", "5", "7"),
    "edition": ("Birch", "Finch", "Lark", "Moss"),
}


def _shown(claims):
    return ", ".join(f"{key}={claims[key]}" for key in sorted(claims)) or "none"


def _archive():
    rng = Random(370336)
    bulletins, captures, edits = {}, {}, {}
    ref_sets = [rng.sample(range(1000, 9999), 900) for _ in range(3)]
    for index in range(450):
        bulletin = f"B{ref_sets[0][index]}"
        capture = f"C{ref_sets[1][index]}"
        refs = [f"E{number}" for number in ref_sets[2][2 * index : 2 * index + 2]]
        issued = date(2044, 1, 1) + timedelta(days=rng.randrange(280))
        first = issued + timedelta(days=rng.randrange(2, 5))
        second = first + timedelta(days=rng.randrange(2, 5))
        captured = rng.choice(
            (issued + timedelta(days=1), first, second, second + timedelta(days=1))
        )
        original = {key: rng.choice(values) for key, values in VALUES.items()}
        retract, replace = rng.sample(tuple(original), 2)
        value = rng.choice(
            [item for item in VALUES[replace] if item != original[replace]]
        )
        operations = [("retract", retract, None), ("replace", replace, value)]
        rng.shuffle(operations)
        amendments = []
        for ref, day, (action, claim, replacement) in zip(
            refs, (first, second), operations
        ):
            edit = {
                "date": day.isoformat(),
                "action": action,
                "claim": claim,
                "replacement": replacement,
            }
            amendments.append(edit)
            edits[ref] = {"bulletin": bulletin, **edit}
        bulletins[bulletin] = {
            "issued": issued.isoformat(),
            "capture": capture,
            "as_of": captured.isoformat(),
            "original": original,
            "amendments": amendments,
            "edit_refs": refs,
        }
        # The dated capture is a separate publication stream: it may lag or omit a line.
        cutoff = captured - timedelta(days=rng.choice((0, 0, 0, 0, 1, 3)))
        effective = {
            edit["action"] for edit in amendments if edit["date"] <= cutoff.isoformat()
        }
        printed = {
            key: value if key == replace and "replace" in effective else old
            for key, old in original.items()
            if key != retract or "retract" not in effective
        }
        if rng.randrange(7) == 0:
            printed.pop(rng.choice(tuple(printed)))
        captures[capture] = {"dated": captured.isoformat(), "claims": _shown(printed)}
    return bulletins, captures, edits


BULLETINS, CAPTURES, EDITS = _archive()


def _edit_text(edit):
    action, claim = edit["action"], edit["claim"]
    value = f" with {edit['replacement']}" if action == "replace" else ""
    return f"{edit['date']}: {action} {claim}{value}"


def _history(bulletin, as_of):
    row = BULLETINS[bulletin]
    return {
        "issued": row["issued"],
        "original": _shown(row["original"]),
        "edits": "; ".join(
            _edit_text(edit) for edit in row["amendments"] if edit["date"] <= as_of
        )
        or "none",
        "capture": row["capture"],
    }


def _capture(capture):
    return CAPTURES[capture]


def _original(bulletin, claim):
    row = BULLETINS[bulletin]
    return {
        "issued": row["issued"],
        "value": row["original"].get(claim, "not recorded"),
    }


def _amendment(edit):
    row = EDITS[edit]
    return {"bulletin": row["bulletin"], "operation": _edit_text(row)}


def _coverage(bulletin):
    row = BULLETINS[bulletin]
    return {
        "first": row["issued"],
        "last_edit": row["amendments"][-1]["date"],
        "scope": "fictional history only",
    }


def _cases(rng, count):
    for bulletin in rng.sample(tuple(BULLETINS), count):
        row = BULLETINS[bulletin]
        claims = row["original"].copy()
        for edit in row["amendments"]:
            if edit["date"] > row["as_of"]:
                break
            if edit["action"] == "retract":
                del claims[edit["claim"]]
            else:
                claims[edit["claim"]] = edit["replacement"]
        replay = _shown(claims)
        capture = CAPTURES[row["capture"]]
        yield {
            "bulletin": bulletin,
            "as_of": row["as_of"],
            "capture_id": row["capture"],
            "edit_id": rng.choice(row["edit_refs"]),
            "claim": rng.choice(tuple(VALUES)),
            "replay": replay,
            "comparison": "matches" if replay == capture["claims"] else "differs from",
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


BULLETIN = Parameter(("bulletin", "notice"))
SCHEMA = Schema(
    "fictional_fare_alert_retraction_scope",
    (
        Tool(
            "history",
            ("claim_history", "notice_replay_inputs"),
            (
                "Read original claims and edits through a date, with capture ID.",
                "Get the dated amendment sequence and separate capture reference.",
            ),
            (BULLETIN, Parameter(("as_of", "through"))),
        ),
        Tool(
            "capture",
            ("read_notice_capture", "archival_printout"),
            (
                "Read a separately archived dated printout by ID.",
                "Get what the independent capture actually shows.",
            ),
            (Parameter(("capture", "image_ref")),),
        ),
        Tool(
            "original",
            ("issued_claim", "original_line"),
            (
                "Read a single claim from the first issue.",
                "Get wording as issued, without amendments.",
            ),
            (BULLETIN, Parameter(("claim", "claim_key"))),
        ),
        Tool(
            "amendment",
            ("read_amendment", "claim_edit_record"),
            (
                "Read date, action and scope of one amendment.",
                "Look up which claim a particular edit modifies.",
            ),
            (Parameter(("edit", "amendment_id")),),
        ),
        Tool(
            "coverage",
            ("bulletin_archive_scope", "record_span"),
            (
                "Read issue date, last edit and archive scope.",
                "Find the history's archival boundaries, not current rules.",
            ),
            (BULLETIN,),
        ),
    ),
    (
        Task(
            "replay_and_compare",
            (
                (
                    User(
                        (
                            "Replay fictional bulletin {bulletin} through {as_of}. Compare the surviving claims with its linked capture.",
                            "As of {as_of}, what was still in force in {bulletin}? Read its linked printout too and flag any mismatch.",
                            "Apply only the scoped edits to {bulletin} by {as_of}, then check the result against the attached dated capture.",
                        )
                    ),
                    Call(
                        "history",
                        save_as="history_row",
                        bulletin="{bulletin}",
                        as_of="{as_of}",
                    ),
                    Call(
                        "capture",
                        save_as="capture_row",
                        capture="{history_row.capture}",
                    ),
                    Assistant(
                        (
                            "Replay through {as_of}: {replay}. That {comparison} the {capture_row.dated} capture "
                            "({capture_row.claims}); the capture doesn't override claim-scoped edits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "capture",
            (
                "Transcribe the archived printout {capture_id}, without replaying amendments.",
                "What did capture {capture_id} show, and on what date?",
                "Read the independent record {capture_id} as printed; don't assume it is current.",
            ),
            "Dated {result.dated}: {result.claims}.",
            capture="{capture_id}",
        ),
        _lookup(
            "original",
            (
                "Read claim {claim} as first issued in {bulletin}, before any later edits.",
                "What did the original {bulletin} say for {claim}? Include its issue date.",
                "I need the unamended value of {claim} in fictional bulletin {bulletin}.",
            ),
            "As first issued on {result.issued}, {claim}={result.value}.",
            bulletin="{bulletin}",
            claim="{claim}",
        ),
        _lookup(
            "amendment",
            (
                "Read amendment {edit_id}: which notice and claim did it change, and how?",
                "Give me the single dated operation recorded under {edit_id}, not the full bulletin.",
                "Was {edit_id} a retraction or replacement? Tell me its date and scope.",
            ),
            "Bulletin {result.bulletin}, {result.operation}. The operation targets only that claim.",
            edit="{edit_id}",
        ),
        _lookup(
            "coverage",
            (
                "Can {bulletin} justify changing today's wording? Check the archive's scope and dates first.",
                "I have only {bulletin}; confirm its record span before treating it as a current rule.",
                "What issue and last-edit dates are in the archive for {bulletin}? Don't revise any notices.",
            ),
            "Issued {result.first}; last recorded edit {result.last_edit}. This is {result.scope}, not grounds for a current edit.",
            bulletin="{bulletin}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "history": (direct_case, _history),
    "capture": (direct_case, _capture),
    "original": (direct_case, _original),
    "amendment": (direct_case, _amendment),
    "coverage": (direct_case, _coverage),
}
