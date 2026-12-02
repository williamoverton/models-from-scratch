"""Resolve an explicit revision subset or change only its on-screen markup view."""

from functools import partial
from hashlib import sha256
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


def _seal(text):
    return sha256(text.encode()).hexdigest()[:8]


def _ids(values):
    return ",".join(sorted(values)) or "none"


def _fixtures():
    rng = Random(88457)
    authors = ("Inez", "Noor", "Marta", "Vik", "Robin")
    documents, selections, audits, view_tickets = {}, {}, {}, {}
    view_modes = [
        "already-hidden",
        "confirmed",
        "markup",
        "visible_comments",
        "pending_ids",
    ] * 480
    rng.shuffle(view_modes)
    for number, mode in zip(
        rng.sample(range(1000, 9999), len(view_modes)), view_modes, strict=True
    ):
        doc = f"D{number}"
        start = rng.randint(8, 24)
        lines = sorted(rng.sample(range(start, start + 12), rng.randint(3, 5)))
        *ids, alternate = (f"R{n}" for n in rng.sample(range(100, 999), len(lines) + 1))
        revisions = tuple(
            zip(ids, rng.choices(authors, k=len(lines)), lines, strict=True)
        )
        comments = _seal(f"{rng.getrandbits(64)}")
        visible_comments = [
            f"C{n}" for n in rng.sample(range(10, 99), rng.randint(1, 3))
        ]
        view = {
            "markup": "hidden" if mode == "already-hidden" else "shown",
            "pending": len(revisions),
            "pending_ids": _ids(ids),
            "visible_comments": _ids(visible_comments),
            "comments": comments,
        }
        documents[doc] = view
        view_ticket = f"V{number}"
        view_tickets[doc] = view_ticket
        proof = {**view, "markup": "shown" if mode == "markup" else "hidden"}
        if mode == "visible_comments":
            proof["visible_comments"] = _ids(visible_comments[1:])
        if mode == "pending_ids":
            proof["pending_ids"] = _ids([alternate, *ids[1:]])
        audits[view_ticket] = proof
        start += rng.randint(0, 8)
        end = start + rng.randint(1, 3)
        author = rng.choice(authors)
        for by, value, selected in (
            (
                "author",
                author,
                [rev for rev, editor, _ in revisions if editor == author],
            ),
            (
                "range",
                f"{start}-{end}",
                [rev for rev, _, line in revisions if start <= line <= end],
            ),
        ):
            # Keep revisions outside the selection in the document so preservation is testable.
            if len(selected) == len(revisions):
                continue
            selection = f"S{rng.getrandbits(48):012x}"
            outside = _seal(
                ",".join(f"{rev}:pending" for rev in ids if rev not in selected)
            )
            preview = {
                "selection": selection,
                "ids": _ids(selected),
                "outside": outside,
                "comments": comments,
            }
            selections[(doc, by, value)] = preview
            for decision in ("accept", "reject"):
                audit = rng.choice(("fresh", "fresh", "partial", "comments"))
                audits[(selection, decision)] = {
                    "ids": _ids(selected[:-1] if audit == "partial" else selected),
                    "decision": decision,
                    "outside": outside,
                    "comments": _seal(comments) if audit == "comments" else comments,
                }
    return documents, selections, audits, view_tickets


DOCUMENTS, SELECTIONS, AUDITS, VIEW_TICKETS = _fixtures()
BY_KEY = {preview["selection"]: preview for preview in SELECTIONS.values()}
RECEIPTS = {f"P{i}": audit for i, audit in enumerate(AUDITS.values(), 1)}
TICKETS = dict(zip(AUDITS, RECEIPTS, strict=True))


def _preview(document, by, value):
    scope = (document, by, value)
    if document in DOCUMENTS and scope not in SELECTIONS:
        return {
            "status": "unavailable",
            "reason": "No preview is available for that scope",
        }
    return SELECTIONS[scope]


def _resolve(selection, decision):
    if BY_KEY[selection]["ids"] == "none":
        return {"status": "not applied"}
    return {"ticket": TICKETS[(selection, decision)]}


def _view(document):
    return DOCUMENTS[document]


def _hide(document):
    return {"ticket": TICKETS[VIEW_TICKETS[document]]}


def _audit(ticket):
    return RECEIPTS[ticket]


def _resolution_cases(rng, count, by, decision, branch):
    pool = []
    for (doc, kind, value), preview in SELECTIONS.items():
        if kind != by:
            continue
        audit = AUDITS[(preview["selection"], decision)]
        matches = audit["decision"] == decision and all(
            audit[k] == preview[k] for k in ("ids", "outside", "comments")
        )
        state = (
            "empty"
            if preview["ids"] == "none"
            else "confirmed"
            if matches
            else "unconfirmed"
        )
        if branch == state:
            pool.append((doc, value))
    for document, value in rng.sample(pool, count):
        yield {"document": document, "value": value}


def _view_cases(rng, count, branch=None):
    pool = []
    mismatch_pools = {"markup": [], "visible_comments": [], "pending_ids": []}
    for document, before in DOCUMENTS.items():
        after = AUDITS[VIEW_TICKETS[document]]
        expected = {**before, "markup": "hidden"}
        mismatches = [field for field in expected if after[field] != expected[field]]
        state = (
            "already-hidden"
            if before["markup"] == "hidden"
            else "unconfirmed"
            if mismatches
            else "confirmed"
        )
        if branch == state == "unconfirmed":
            (mismatch,) = mismatches
            mismatch_pools[mismatch].append(document)
        elif branch is None or branch == state:
            pool.append(document)
    if branch == "unconfirmed":
        # Cover each independent failure without giving it a separate prompt or tool catalog.
        per_mismatch, extra = divmod(count, len(mismatch_pools))
        groups = list(mismatch_pools.values())
        rng.shuffle(groups)
        samples = [
            doc
            for i, group in enumerate(groups)
            for doc in rng.sample(group, per_mismatch + (i < extra))
        ]
        rng.shuffle(samples)
    else:
        samples = rng.sample(pool, count)
    for document in samples:
        yield {"document": document, "ticket": TICKETS[VIEW_TICKETS[document]]}


DOCUMENT = Parameter(("document", "file"))
AUTHOR = User(
    (
        "Accept only changes authored by {value} in {document}. Keep comments and other revisions; check the audit.",
        "In {document}, accept {value}'s tracked changes only. Leave comments and everyone else's changes alone; verify.",
        "Resolve {value}'s revisions in {document} by accepting them. Don't touch any others or comments. Check the result.",
    )
)
RANGE = User(
    (
        "Reject changes in inclusive lines {value} of {document} only, across all authors. Preserve comments and verify the audit.",
        "For {document}, reject tracked edits by anyone on lines {value} inclusive. Leave comments and out-of-range edits; verify.",
        "Reject only the revisions at lines {value}, endpoints included, in {document}. Preserve comments and check the result.",
    )
)
HIDE = User(
    (
        "Hide change marks in {document} if shown. Do not resolve revisions or hide comments. Verify the view.",
        "For {document}, switch off tracked-change markup only. Keep comments and all decisions pending; check the result.",
        "Give me a clean view of {document} by hiding change marks, not by accepting or rejecting anything. Leave comments and verify.",
    )
)
READ_AUDIT = User(
    (
        "Read the markup setting and pending count in view proof {ticket}, without changing anything.",
        "Does view proof {ticket} show revision marks, and how many edits are pending?",
        "Inspect proof {ticket} for view mode and pending edits. No changes.",
    )
)
VIEW = Call("view", document="{document}", save_as="before")
AUDIT = Call("audit", ticket="{edit.ticket}", save_as="proof")
HIDE_CHANGE = (HIDE, VIEW, Call("hide", document="{document}", save_as="edit"), AUDIT)


def _scope_tasks():
    for by, decision, prompt in (
        ("author", "accept", AUTHOR),
        ("range", "reject", RANGE),
    ):
        read = Call(
            "preview", document="{document}", by=by, value="{value}", save_as="scope"
        )
        edit = Call(
            "resolve", selection="{scope.selection}", decision=decision, save_as="edit"
        )
        for branch, tail in (
            (
                "confirmed",
                (
                    edit,
                    AUDIT,
                    Assistant(
                        (
                            "Audit confirms {proof.decision} for {proof.ids}; comments and revisions outside the selection are unchanged.",
                        )
                    ),
                ),
            ),
            (
                "unconfirmed",
                (
                    edit,
                    AUDIT,
                    Assistant(
                        (
                            "The audit doesn't match the preview. It shows {proof.decision} for {proof.ids} and comment seal {proof.comments}; expected {scope.ids} and {scope.comments}. I can't verify the resolution.",
                        )
                    ),
                ),
            ),
            (
                "empty",
                (
                    Assistant(
                        (
                            "There are no pending changes in that selection. I left revisions and comments alone.",
                        )
                    ),
                ),
            ),
        ):
            yield Task(
                f"{by}-{branch}",
                ((prompt, read, *tail),),
                partial(_resolution_cases, by=by, decision=decision, branch=branch),
            )


SCHEMA = Schema(
    "track_changes_resolution_scope",
    (
        Tool(
            "preview",
            ("preview_revision_scope", "select_pending_edits"),
            (
                "Read pending revisions and preservation seals by exact author or inclusive line range.",
                "Preview edits selected by author name or line range; no resolution.",
            ),
            (
                DOCUMENT,
                Parameter(("by", "selector")),
                Parameter(("value", "criterion")),
            ),
        ),
        Tool(
            "resolve",
            ("resolve_revision_selection", "apply_revision_decision"),
            (
                "Accept or reject only the previewed selection; returns an audit ticket.",
                "Resolve selected revisions by decision accept or reject. Leaves comments alone.",
            ),
            (Parameter(("selection", "scope_key")), Parameter(("decision", "action"))),
        ),
        Tool(
            "view",
            ("read_markup_view", "inspect_revision_display"),
            (
                "Read change-mark visibility, pending revision IDs, visible comment IDs and comment seal.",
                "Read revision display, exact pending revisions and which comments are visible.",
            ),
            (DOCUMENT,),
        ),
        Tool(
            "hide",
            ("hide_revision_marks", "switch_off_change_markup"),
            (
                "Hide change markup without resolving revisions or hiding comments.",
                "Turn off change marks only; returns a view audit ticket.",
            ),
            (DOCUMENT,),
        ),
        Tool(
            "audit",
            ("read_revision_audit", "inspect_change_proof"),
            (
                "Read independent revision or view observations by ticket.",
                "Read the observed resolution or display state from an audit ticket.",
            ),
            (Parameter(("ticket", "audit_key")),),
        ),
    ),
    (
        *_scope_tasks(),
        Task(
            "hide-confirmed",
            (
                (
                    *HIDE_CHANGE,
                    Assistant(
                        (
                            "Change marks are hidden. The same revisions are pending ({proof.pending_ids}) and the same comments are visible ({proof.visible_comments}). The comment seal is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_view_cases, branch="confirmed"),
        ),
        Task(
            "hide-unconfirmed",
            (
                (
                    *HIDE_CHANGE,
                    Assistant(
                        (
                            "I can't verify the view change. Marks: {proof.markup} (expected hidden). Visible comment IDs: {proof.visible_comments} (was {before.visible_comments}); pending revision IDs: {proof.pending_ids} (was {before.pending_ids}).",
                        )
                    ),
                ),
            ),
            partial(_view_cases, branch="unconfirmed"),
        ),
        Task(
            "already-hidden",
            (
                (
                    HIDE,
                    VIEW,
                    Assistant(
                        (
                            "Change marks are already hidden. I made no changes; revisions {before.pending_ids} are pending and comments {before.visible_comments} are visible.",
                        )
                    ),
                ),
            ),
            partial(_view_cases, branch="already-hidden"),
        ),
        Task(
            "view-proof",
            (
                (
                    READ_AUDIT,
                    Call("audit", ticket="{ticket}"),
                    Assistant(
                        (
                            "Proof {ticket}: change marks {result.markup}, {result.pending} pending revisions.",
                        )
                    ),
                ),
            ),
            _view_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "preview": (direct_case, _preview),
    "resolve": (direct_case, _resolve),
    "view": (direct_case, _view),
    "hide": (direct_case, _hide),
    "audit": (direct_case, _audit),
}
