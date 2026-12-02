"""Bind a caption approval to the take actually used in a specific export."""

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


def _cut(export):
    return _CUTS[export]


def _approval(ticket):
    return _APPROVALS[ticket]


def _attach(export, take, ticket):
    cut, approval = _cut(export), _approval(ticket)
    if cut["matches"] != take or (
        approval["export"],
        approval["take"],
        approval["status"],
    ) != (export, take, "approved"):
        return {"receipt": "none"}
    return {"receipt": _RECEIPTS[export]}


def _verify(receipt, export, take, ticket):
    observed = _READBACK[receipt]
    differences = [
        f"{label}: expected {want}, read {found}"
        for label, want, found in zip(
            ("export", "take", "approval"), (export, take, ticket), observed
        )
        if want != found
    ]
    return {
        "finding": "; ".join(differences)
        if differences
        else "Exact export, take and approval match"
    }


_CUTS, _APPROVALS, _RECEIPTS, _READBACK = {}, {}, {}, {}
_ROWS = {"bound": [], "ambiguous": [], "inapplicable": []}
_rng = Random(28301)
_refs = iter(_rng.sample(range(0x10000, 0x100000), 6 * 1800))
for _ in range(1800):
    _export, _sibling, _take, _alternate, _ticket, _receipt = (
        f"{next(_refs):x}" for _ in range(6)
    )
    _ambiguous = _rng.random() < 0.27
    _applicability = _rng.choice(
        ("exact", "exact", "exact", "wrong take", "wrong export", "withdrawn")
    )
    _scene, _line = _rng.choice(
        (
            ("Landing", "Leave the light."),
            ("Attic", "Listen again."),
            ("Quay", "Wait for the bell."),
            ("Kitchen", "Set another place."),
        )
    )
    _candidates = [_take, _alternate]
    _rng.shuffle(_candidates)
    _CUTS[_export] = {
        "scene": _scene,
        "line": _line,
        "candidates": "/".join(_candidates),
        "matches": "/".join(_candidates) if _ambiguous else _take,
    }
    _CUTS[_sibling] = {**_CUTS[_export], "matches": _take}
    _APPROVALS[_ticket] = {
        "export": _sibling if _applicability == "wrong export" else _export,
        "take": _alternate if _applicability == "wrong take" else _take,
        "status": "withdrawn" if _applicability == "withdrawn" else "approved",
    }
    _branch = (
        "ambiguous"
        if _ambiguous
        else "bound"
        if _applicability == "exact"
        else "inapplicable"
    )
    _ROWS[_branch].append({"export": _export, "ticket": _ticket})
    if _branch == "bound":
        _RECEIPTS[_export] = _receipt
        # Independently imported local attachment index, which can contain a stale or missing entry.
        _READBACK[_receipt] = _rng.choice(
            ((_export, _take, _ticket),) * 5
            + (
                (_sibling, _take, _ticket),
                (_export, _alternate, _ticket),
                (_export, _take, "absent"),
            )
        )


def _cases(rng, count, *, branch=None):
    pool = (
        [row for rows in _ROWS.values() for row in rows]
        if branch is None
        else _ROWS[branch]
    )
    yield from rng.sample(pool, count)


def _checks(rng, count):
    for row in rng.sample(_ROWS["bound"], count):
        export = row["export"]
        yield {**row, "take": _cut(export)["matches"], "receipt": _RECEIPTS[export]}


_STAGE = User(
    (
        "For export {export}, attach approval {ticket} locally only if the edit identifies one take and the approval covers that exact take and export. Verify any attachment.",
        "Check the cut behind {export} and ticket {ticket}. Make a local attachment only if both identities match and approval is current; check the saved binding.",
        "Can you bind ticket {ticket} to export {export} in the local caption copy? Do it only with one confirmed take and exact approval, then read it back.",
    )
)
_MAP = Call("cut", save_as="edit", export="{export}")
_TICKET = Call("approval", save_as="letter", ticket="{ticket}")
_EXPORT = Parameter(("export", "render_ref"))
_TAKE = Parameter(("take", "source_take"))
_APPROVAL = Parameter(("ticket", "approval_ref"))
_RECEIPT = Parameter(("receipt", "attachment_ref"))

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("cut", _cut),
        ("approval", _approval),
        ("attach", _attach),
        ("verify", _verify),
        (
            "candidates",
            lambda export: {
                "scene": _cut(export)["scene"],
                "line": _cut(export)["line"],
                "takes": _cut(export)["candidates"],
            },
        ),
    )
}

SCHEMA = Schema(
    "theater_caption_retake_take_binding",
    (
        Tool(
            "cut",
            ("read_cut_lineage", "trace_edit_take"),
            (
                "Read take candidates and source matches in the edit log.",
                "Resolve source take matches from an export’s cut map.",
            ),
            (_EXPORT,),
        ),
        Tool(
            "approval",
            ("read_caption_approval", "inspect_approval_ticket"),
            (
                "Read an approval’s exact export, take and status.",
                "Look up what a caption approval covers and whether it stands.",
            ),
            (_APPROVAL,),
        ),
        Tool(
            "attach",
            ("attach_caption_locally", "bind_local_approval"),
            (
                "Record an approved take/export pair in a local copy.",
                "Attach an exact caption approval offline.",
            ),
            (_EXPORT, _TAKE, _APPROVAL),
        ),
        Tool(
            "verify",
            ("verify_caption_attachment", "compare_attachment_index"),
            (
                "Compare local attachment readback against the expected export, take and ticket.",
                "Check three expected identifiers against the saved binding.",
            ),
            (_RECEIPT, _EXPORT, _TAKE, _APPROVAL),
        ),
        Tool(
            "candidates",
            ("list_matching_retake_dialogue", "read_retake_candidates"),
            (
                "List takes sharing the scene and dialogue, without cut lineage.",
                "Show dialogue-level candidates before edit disambiguation.",
            ),
            (_EXPORT,),
        ),
    ),
    (
        Task(
            "candidate_inventory",
            (
                (
                    User(
                        (
                            "Which takes share the dialogue for export {export}? No edit lookup.",
                            "Show the scene, line and all retake candidates for {export}.",
                            "List dialogue matches for {export}, not the selected source.",
                        )
                    ),
                    Call("candidates", export="{export}"),
                    Assistant(
                        (
                            "{result.scene}, “{result.line}”: {result.takes}. Dialogue alone does not identify the take.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "trace_edit",
            (
                (
                    User(
                        (
                            "What source take or takes does the cut map support for {export}?",
                            "Read the actual edit lineage for export {export}, without attaching anything.",
                            "What are the edit-log matches for {export}, beyond the shared words?",
                        )
                    ),
                    _MAP,
                    Assistant(
                        (
                            "Edit matches: {edit.matches}. Dialogue candidates: {edit.candidates}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_ticket",
            (
                (
                    User(
                        (
                            "Read current approval scope for ticket {ticket}.",
                            "Which take and exact render does {ticket} name, and is it active?",
                            "Look up caption ticket {ticket}; leave the caption copy alone.",
                        )
                    ),
                    _TICKET,
                    Assistant(
                        (
                            "Ticket {ticket}: {letter.status}, take {letter.take}, export {letter.export}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "stage_exact",
            (
                (
                    _STAGE,
                    _MAP,
                    _TICKET,
                    Call(
                        "attach",
                        save_as="saved",
                        export="{export}",
                        take="{edit.matches}",
                        ticket="{ticket}",
                    ),
                    Call(
                        "verify",
                        receipt="{saved.receipt}",
                        export="{export}",
                        take="{edit.matches}",
                        ticket="{ticket}",
                    ),
                    Assistant(
                        (
                            "Local attachment {saved.receipt}: {result.finding}. Nothing published.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="bound"),
        ),
        Task(
            "hold_ambiguous",
            (
                (
                    _STAGE,
                    _MAP,
                    _TICKET,
                    Assistant(
                        (
                            "No attachment. The edit still supports {edit.matches}; ticket {ticket} naming {letter.take} does not resolve which take was used.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ambiguous"),
        ),
        Task(
            "hold_inapplicable",
            (
                (
                    _STAGE,
                    _MAP,
                    _TICKET,
                    Assistant(
                        (
                            "No attachment. The edit pins {edit.matches} in {export}; the ticket is {letter.status} for {letter.take} in {letter.export}. Exact current approval is required.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="inapplicable"),
        ),
        Task(
            "audit_local",
            (
                (
                    User(
                        (
                            "Verify local attachment {receipt}: export {export}, take {take}, approval {ticket}.",
                            "Does {receipt} actually bind {ticket} to take {take} in {export}? Read only.",
                            "Compare saved record {receipt} with expected export {export}, source {take} and ticket {ticket}.",
                        )
                    ),
                    Call(
                        "verify",
                        receipt="{receipt}",
                        export="{export}",
                        take="{take}",
                        ticket="{ticket}",
                    ),
                    Assistant(("{result.finding}. No changes made.",)),
                ),
            ),
            _checks,
        ),
    ),
    offer_all_tools=True,
)
