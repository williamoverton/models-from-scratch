"""Keep anonymous fictional reading copies tied to the exact audience alias."""

from functools import partial
from itertools import product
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


_AUDIENCES = ("class", "jury")


def _fixtures():
    rng = Random(13745)
    titles = (
        "Lantern",
        "Footbridge",
        "Rain Gauge",
        "Field Notes",
        "Silt",
        "Low Tide",
        "Quarry",
        "Turnstile",
    )
    aliases = tuple(
        f"{color} {bird}"
        for color, bird in product(
            ("Ash", "Blue", "Copper", "Pale", "Grey", "Amber", "Silver", "White"),
            ("Wren", "Tern", "Kite", "Rook", "Loon", "Ibis", "Lark", "Rail"),
        )
    )
    specs = list(product(titles, range(1, 81)))
    sources = rng.sample(range(10000, 99999), len(specs))
    copies = iter(rng.sample(range(10000, 99999), len(specs) * len(_AUDIENCES)))
    receipts = iter(rng.sample(range(1 << 36), len(specs) * len(_AUDIENCES)))
    denied = {
        audience: set(rng.sample(sources, len(sources) // 4)) for audience in _AUDIENCES
    }
    unmapped = {
        audience: set(rng.sample(sources, len(sources) // 5)) for audience in _AUDIENCES
    }
    for source, (title, edition) in zip(sources, specs):
        exact = rng.sample(aliases, len(_AUDIENCES))
        for audience, alias, other in zip(_AUDIENCES, exact, reversed(exact)):
            grant = source not in denied[audience]
            mapped = alias if source not in unmapped[audience] else ""
            copy = f"C{next(copies)}"
            receipt = f"{next(receipts):09x}"
            printed = alias if rng.randrange(5) else other
            scrubbed = rng.randrange(8) != 0
            yield (
                (f"P{source}", audience),
                (title, edition, grant, mapped, copy, receipt, printed, scrubbed),
            )


_RECORDS = dict(_fixtures())
_COPIES = {record[4]: (audience, record) for (_, audience), record in _RECORDS.items()}
_PROOFS = {
    record[5]: (record[4], record[6], record[7])
    for record in _RECORDS.values()
    if record[2] and record[3]
}


def _cases(rng, count, *, grant=None, mapped=None):
    refs = [
        key
        for key, record in _RECORDS.items()
        if (grant is None or record[2] == grant)
        and (mapped is None or bool(record[3]) == mapped)
    ]
    for submission, audience in rng.sample(refs, count):
        title, edition, _, _, copy, _, _, _ = _RECORDS[submission, audience]
        yield {
            "submission": submission,
            "audience": audience,
            "title": title,
            "edition": edition,
            "copy": copy,
        }


def _grant(submission, audience):
    return {
        "permission": "granted" if _RECORDS[submission, audience][2] else "not granted"
    }


def _alias(submission, audience):
    _, _, _, alias, copy, _, _, _ = _RECORDS[submission, audience]
    return {"alias": alias or "no mapping", **({"copy": copy} if alias else {})}


def _inventory(copy):
    audience, (title, edition, *_) = _COPIES[copy]
    return {"title": title, "edition": edition, "audience": audience}


def _preview(copy, audience, alias):
    target, (_, _, grant, exact, _, receipt, _, _) = _COPIES[copy]
    if target != audience or not grant or not exact or alias != exact:
        return {"status": "not authorized for that copy and alias"}
    return {"receipt": receipt}


def _proof(receipt, alias):
    copy, printed, scrubbed = _PROOFS[receipt]
    if printed != alias or not scrubbed:
        return {"handoff": "withhold; proof failed anonymity or alias check"}
    return {"handoff": f"copy {copy} verified under {alias}"}


S = Parameter(("submission", "intake_ref"))
A = Parameter(("audience", "reading_group"))
C = Parameter(("copy", "reading_copy"))
N = Parameter(("alias", "pen_name"))
GRANT = Call("grant", submission="{submission}", audience="{audience}", save_as="grant")
ALIAS = Call(
    "alias", submission="{submission}", audience="{audience}", save_as="mapping"
)
SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("grant", _grant),
        ("alias", _alias),
        ("inventory", _inventory),
        ("preview", _preview),
        ("proof", _proof),
    )
}
HANDOFF = User(
    (
        "For {submission} ({title} ed. {edition}), check consent and the exact {audience} alias, then preview and verify the anonymous copy. Don't deliver it.",
        "Please prepare and verify an unsent anonymous {audience} handoff for {title} edition {edition}, intake {submission}, after checking consent and its label.",
        "Check grant and mapping for {submission}, {title} edition {edition}. Preview the anonymous {audience} copy and confirm the proof; no sending.",
    )
)

SCHEMA = Schema(
    "poetry_workshop_submission_alias_separation",
    (
        Tool(
            "grant",
            ("read_reading_consent", "anonymous_audience_grant"),
            (
                "Check consent for an anonymous copy for this audience.",
                "Read the audience-specific release grant, not the byline.",
            ),
            (S, A),
        ),
        Tool(
            "alias",
            ("resolve_audience_alias", "lookup_reading_label"),
            (
                "Read the exact anonymous alias and its copy ref; no private identity.",
                "Find the submission's approved reading label for this audience.",
            ),
            (S, A),
        ),
        Tool(
            "inventory",
            ("read_copy_inventory", "reading_copy_metadata"),
            (
                "Read title, edition and destination from the public copy catalog.",
                "Get reading copy metadata by copy ref; not consent.",
            ),
            (C,),
        ),
        Tool(
            "preview",
            ("preview_anonymous_copy", "stage_reading_proof"),
            (
                "Prepare a private proof for an authorized copy and alias without sending.",
                "Preview an anonymous reading handoff; no delivery.",
            ),
            (C, A, N),
        ),
        Tool(
            "proof",
            ("verify_copy_anonymity", "inspect_reading_proof"),
            (
                "Check independent rendered byline and scrub status; expose no private identity.",
                "Verify the stored proof uses the expected anonymous label and contains no identity metadata.",
            ),
            (Parameter(("receipt", "proof_ref")), N),
        ),
    ),
    (
        Task(
            "consent",
            (
                (
                    User(
                        (
                            "For {title} edition {edition}, intake {submission}, is anonymous reading authorized for the {audience}? No handoff.",
                            "Check the {audience} consent grant on {submission} ({title}, ed. {edition}). Don't create a copy.",
                            "Is {submission}, {title} edition {edition}, cleared for an anonymous {audience} copy? I only need consent.",
                        )
                    ),
                    GRANT,
                    Assistant(
                        (
                            "Consent for an anonymous {audience} copy: {grant.permission}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_label",
            (
                (
                    User(
                        (
                            "Which anonymous label is registered for the {audience} on {submission}, {title} edition {edition}? Just the alias.",
                            "Look up the {audience} pen name for {title} ed. {edition} ({submission}); don't substitute a different audience's label.",
                            "Read the alias mapping for {submission} ({title}, edition {edition}) for the {audience} only. Don't prepare anything.",
                        )
                    ),
                    ALIAS,
                    Assistant(("{audience} alias lookup: {mapping.alias}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory",
            (
                (
                    User(
                        (
                            "Can you read the title, edition and destination on copy {copy}? I only have this copy ref.",
                            "Identify reading copy {copy} from inventory: title, edition, audience.",
                            "What does the copy catalog list for {copy}? None of the intake information, please.",
                        )
                    ),
                    Call("inventory", copy="{copy}", save_as="inventory"),
                    Assistant(
                        (
                            "Copy {copy}: {inventory.title}, edition {inventory.edition}, for the {inventory.audience}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "readiness",
            (
                (
                    User(
                        (
                            "I haven't approved a preview. Check separately for {audience} consent and an exact alias on {submission} ({title}, edition {edition}).",
                            "Before deciding whether to request a copy, tell me if {submission} ({title} ed. {edition}) has a grant and alias for the {audience}.",
                            "For {submission}, {title} edition {edition}, report both the {audience} grant and mapping. Don't make the handoff yet.",
                        )
                    ),
                    GRANT,
                    ALIAS,
                    Assistant(
                        (
                            "{audience} consent: {grant.permission}; alias: {mapping.alias}. Nothing was prepared.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "handoff_preview",
            (
                (
                    HANDOFF,
                    GRANT,
                    ALIAS,
                    Call(
                        "preview",
                        copy="{mapping.copy}",
                        audience="{audience}",
                        alias="{mapping.alias}",
                        save_as="preview",
                    ),
                    Call(
                        "proof",
                        receipt="{preview.receipt}",
                        alias="{mapping.alias}",
                        save_as="proof",
                    ),
                    Assistant(
                        (
                            "{audience} preview {preview.receipt}: {proof.handoff}. Nothing delivered.",
                        )
                    ),
                ),
            ),
            partial(_cases, grant=True, mapped=True),
        ),
        Task(
            "handoff_denied",
            (
                (
                    HANDOFF,
                    GRANT,
                    Assistant(
                        (
                            "Consent for the {audience} is {grant.permission}. I didn't look up the alias or prepare a preview.",
                        )
                    ),
                ),
            ),
            partial(_cases, grant=False, mapped=True),
        ),
        Task(
            "handoff_unmapped",
            (
                (
                    HANDOFF,
                    GRANT,
                    ALIAS,
                    Assistant(
                        (
                            "Consent for the {audience} is {grant.permission}, but there's no alias mapped to that audience. I didn't prepare a preview.",
                        )
                    ),
                ),
            ),
            partial(_cases, grant=True, mapped=False),
        ),
    ),
    offer_all_tools=True,
)
