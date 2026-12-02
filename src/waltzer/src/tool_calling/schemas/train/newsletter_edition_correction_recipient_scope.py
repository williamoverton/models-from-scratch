"""Build unsent fictional correction previews from exact delivery and revision evidence."""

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

REVISIONS = ("r1", "r2", "r3")


def _people(edition):
    rng = Random(f"fictional issue roster:{edition}")
    return tuple(f"p{key}" for key in sorted(rng.sample(range(100, 999), 4)))


def _list(people):
    return ", ".join(people) or "none"


def eligible(edition):
    rng = Random(f"original eligibility:{edition}")
    return {
        "eligible": _list(
            person for person in _people(edition) if rng.choice((True, True, False))
        )
    }


def _deliveries(edition, ledger):
    rng = Random(f"{ledger}:{edition}")
    return {
        person: rng.choice((*REVISIONS, *REVISIONS, "not delivered", "not delivered"))
        for person in _people(edition)
    }


def delivery(edition):
    observed = _deliveries(edition, "dispatch manifest")
    return {
        "records": "; ".join(
            f"{person}: {revision}" for person, revision in observed.items()
        )
    }


def scope(edition, correction):
    rng = Random(f"correction register:{edition}:{correction}")
    revision = rng.choice((*REVISIONS, *REVISIONS, "unknown"))
    if revision == "unknown":
        return {"revision": revision, "recipients": "unknown"}
    observed = _deliveries(edition, "dispatch manifest")
    return {
        "revision": revision,
        "recipients": _list(
            person for person, got in observed.items() if got == revision
        ),
    }


def receipt_audit(edition, revision):
    observed = _deliveries(edition, "separate receipt ledger")
    return {
        "recipients": _list(
            person for person, got in observed.items() if got == revision
        )
    }


def preview(edition, correction, recipients):
    scoped = scope(edition, correction)
    if (
        recipients in ("none", "unknown")
        or scoped["recipients"] != recipients
        or receipt_audit(edition, scoped["revision"])["recipients"] != recipients
    ):
        return {"status": "not prepared"}
    return {"status": "unsent preview"}


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            edition = f"e{rng.randrange(16**6):06x}"
            correction = f"c{rng.randrange(16**5):05x}"
            if branch is not None:
                scoped = scope(edition, correction)
                recipients = scoped["recipients"]
                if recipients == "unknown":
                    outcome = "scope_unknown"
                elif recipients == "none":
                    outcome = "empty_scope"
                elif (
                    receipt_audit(edition, scoped["revision"])["recipients"]
                    != recipients
                ):
                    outcome = "ledger_conflict"
                else:
                    outcome = "preview_ready"
                if branch != outcome:
                    continue
            yield {
                "edition": edition,
                "correction": correction,
                "revision": rng.choice(REVISIONS),
            }
            break


EDITION = Parameter(("edition", "issue_ref"))
CORRECTION = Parameter(("correction", "fix_ref"))
REVISION = Parameter(("revision", "shipped_version"))
RECIPIENTS = Parameter(("recipients", "profile_list"))
SCOPE_ARGS = {"edition": "{edition}", "correction": "{correction}"}
SCOPE = Call("scope", **SCOPE_ARGS, save_as="scope")
AUDIT = Call("audit", edition="{edition}", revision="{scope.revision}", save_as="audit")
PREVIEW = User(
    (
        "Prepare an unsent recipient preview for {correction} in {edition} only if the affected revision has recipients and receipts confirm the exact delivery list.",
        "For {edition}'s correction {correction}, preview only actual recipients of the affected revision. Require a nonempty list and exact agreement with receipts. Don't send.",
        "Make a local list for {correction} in {edition} only if dispatch found affected recipients and the receipt ledger confirms the set. No send.",
    )
)


def branch(name, answer, *steps):
    return Task(
        name,
        ((PREVIEW, SCOPE, *steps, Assistant((answer,))),),
        partial(cases, branch=name),
    )


SCHEMA = Schema(
    id="newsletter_edition_correction_recipient_scope",
    tools=(
        Tool(
            "eligible",
            ("read_original_eligibility", "list_edition_qualifiers"),
            (
                "List who qualified before dispatch.",
                "Read the issue's original eligibility roster, not deliveries.",
            ),
            (EDITION,),
        ),
        Tool(
            "delivery",
            ("read_dispatch_manifest", "get_delivered_versions"),
            (
                "Read actual delivery revisions and non-deliveries.",
                "List what each profile received, if anything.",
            ),
            (EDITION,),
        ),
        Tool(
            "scope",
            ("read_correction_scope", "find_affected_deliveries"),
            (
                "Resolve the affected revision and its dispatch recipients.",
                "Find recipients who actually got the version this correction covers.",
            ),
            (EDITION, CORRECTION),
        ),
        Tool(
            "audit",
            ("audit_revision_receipts", "read_receipt_scope"),
            (
                "Read recipients of a revision from the separate receipt ledger.",
                "Check independent delivery receipts for one issue version.",
            ),
            (EDITION, REVISION),
        ),
        Tool(
            "preview",
            ("draft_correction_recipients", "make_unsent_scope_list"),
            (
                "Prepare an unsent list for an exactly verified scope.",
                "Render only the local recipient preview. No send.",
            ),
            (EDITION, CORRECTION, RECIPIENTS),
        ),
    ),
    tasks=(
        Task(
            "original_eligibility",
            (
                (
                    User(
                        (
                            "Who qualified for {edition} before delivery?",
                            "Show {edition}'s original eligible profiles, not dispatch.",
                            "Read the pre-dispatch roster for {edition}.",
                        )
                    ),
                    Call("eligible", edition="{edition}"),
                    Assistant(
                        ("Originally eligible for {edition}: {result.eligible}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "actual_delivery",
            (
                (
                    User(
                        (
                            "Who actually received which version of {edition}? Include non-deliveries.",
                            "Read the dispatch outcomes for {edition}, not original eligibility.",
                            "Show received revisions and missed deliveries for {edition}.",
                        )
                    ),
                    Call("delivery", edition="{edition}"),
                    Assistant(("Dispatch for {edition}: {result.records}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "dispatch_scope",
            (
                (
                    User(
                        (
                            "For {correction} in {edition}, what revision and recipients does dispatch put in scope? No preview.",
                            "Read {edition}'s affected version and dispatch list for {correction}. Don't draft anything.",
                            "Look up the dispatch-based recipient scope for {correction} in {edition}; no receipt audit or preview.",
                        )
                    ),
                    SCOPE,
                    Assistant(
                        (
                            "Affected revision: {scope.revision}. Dispatch recipients in scope: {scope.recipients}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "read_revision_receipts",
            (
                (
                    User(
                        (
                            "Who does the receipt ledger list for {edition} revision {revision}? Don't draft a correction.",
                            "Read independent delivery receipts for {edition} at {revision}, not the dispatch manifest.",
                            "Find receipt-side recipients of {edition} {revision}; no preview.",
                        )
                    ),
                    Call("audit", edition="{edition}", revision="{revision}"),
                    Assistant(
                        ("Receipts for {edition} {revision}: {result.recipients}.",)
                    ),
                ),
            ),
            cases,
        ),
        branch(
            "scope_unknown",
            "The affected revision is unknown, so no preview was prepared.",
        ),
        branch(
            "empty_scope",
            "Dispatch lists no recipients of {scope.revision}; no preview was prepared.",
        ),
        branch(
            "ledger_conflict",
            "For {scope.revision}, dispatch lists {scope.recipients}; receipts list {audit.recipients}. No preview.",
            AUDIT,
        ),
        branch(
            "preview_ready",
            "Prepared an {result.status} for {scope.recipients}, recipients of {scope.revision} confirmed by both records.",
            AUDIT,
            Call("preview", **SCOPE_ARGS, recipients="{scope.recipients}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "eligible": (direct_case, eligible),
    "delivery": (direct_case, delivery),
    "scope": (direct_case, scope),
    "audit": (direct_case, receipt_audit),
    "preview": (direct_case, preview),
}
