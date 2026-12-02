"""Resolve an authoritative field-scoped correction chain before patching a registration."""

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


OUTCOMES = (
    "posted",
    "collateral_change",
    "unauthorized",
    "wrong_field",
    "broken_link",
    "fork",
    "already_current",
)
VALUES = {
    "paper": ("cotton rag", "linen", "bamboo", "kozo", "wove", "laid"),
    "year": ("1998", "1999", "2001", "2003", "2006", "2007"),
    "format": ("folio", "quarto", "octavo", "square", "panorama", "miniature"),
}
ROLES = ("registrar", "edition editor", "records steward", "catalog lead")


def _terminal(notices, revision, field, signer):
    """Follow a single scoped, authorized chain rooted in the current revision."""
    if not notices or any(n[2] != field or n[3] != signer for n in notices):
        return None
    current = revision
    remaining = list(notices)
    while remaining:
        successors = [notice for notice in remaining if notice[1] == current]
        if len(successors) != 1:
            return None
        terminal = successors[0]
        remaining.remove(terminal)
        current = terminal[0]
    return terminal


def _fixtures():
    rng = Random(13801)
    size = 192
    ids = rng.sample(range(0x100000, 0x1000000), size * len(OUTCOMES))
    slips = rng.sample(range(0x100000, 0x1000000), len(ids))
    rows = {}
    pools = {key: [] for key in OUTCOMES}
    index = {}
    for outcome in OUTCOMES:
        for _ in range(size):
            edition = f"ED-{ids.pop():06X}"
            receipt = f"{slips.pop():06X}"
            revision, root, leaf, spare, other = (
                f"{n:03X}" for n in rng.sample(range(256, 4096), 5)
            )
            field, affected = rng.sample(tuple(VALUES), 2)
            signer, wrong_signer = rng.sample(ROLES, 2)
            baseline = {key: rng.choice(values) for key, values in VALUES.items()}
            old, intermediate, final = rng.sample(VALUES[field], 3)
            baseline[field] = final if outcome == "already_current" else old
            notices = [
                (root, revision, field, signer, intermediate),
                (
                    leaf,
                    spare if outcome == "broken_link" else root,
                    field,
                    signer,
                    final,
                ),
            ]
            if outcome in ("wrong_field", "unauthorized"):
                position = rng.randrange(len(notices))
                ref, parent, _, _, value = notices[position]
                if outcome == "wrong_field":
                    notices[position] = (
                        ref,
                        parent,
                        affected,
                        signer,
                        rng.choice(VALUES[affected]),
                    )
                else:
                    notices[position] = (ref, parent, field, wrong_signer, value)
            if outcome == "fork":
                alternatives = [
                    v for v in VALUES[field] if v not in (old, intermediate, final)
                ]
                notices.append((other, root, field, signer, rng.choice(alternatives)))
            rng.shuffle(notices)
            rows[edition] = (revision, baseline, field, signer, notices, receipt)
            if outcome in ("posted", "collateral_change"):
                projection = {**baseline, field: final}
                if outcome == "collateral_change":
                    projection[affected] = rng.choice(
                        [v for v in VALUES[affected] if v != baseline[affected]]
                    )
                index[receipt] = projection
            pools[outcome].append(edition)
    return rows, pools, index


ROWS, POOLS, INDEX = _fixtures()


def _entry(edition):
    revision, registration, _, _, _, _ = ROWS[edition]
    return {"rev": revision, **registration}


def _notices(edition):
    notes = ROWS[edition][4]
    return {
        "docket": "; ".join(
            f"{ref} from {parent}: {scope}={value} ({signer})"
            for ref, parent, scope, signer, value in notes
        )
    }


def _authority(edition, field):
    _, _, target, signer, _, _ = ROWS[edition]
    if field != target:
        return {"status": "no delegation on file"}
    return {
        "signer": signer,
        "rule": "One same-field chain from live rev; every notice signed by delegate.",
    }


def _patch(edition, revision, notice):
    live_revision, baseline, field, signer, notices, receipt = ROWS[edition]
    head = _terminal(notices, live_revision, field, signer)
    if (
        head
        and revision == live_revision
        and notice == head[0]
        and baseline[field] != head[4]
    ):
        return {"receipt": receipt}
    return {"status": "not applied"}


def _readback(receipt):
    return INDEX.get(receipt, {"status": "receipt not indexed"})


def _cases(rng, count, *, outcome=None):
    pool = tuple(ROWS) if outcome is None else POOLS[outcome]
    for edition in rng.sample(pool, count):
        revision, baseline, field, signer, notices, receipt = ROWS[edition]
        head = _terminal(notices, revision, field, signer)
        projection = INDEX.get(receipt, {})
        affected = next(
            (
                key
                for key in baseline
                if key != field
                and key in projection
                and projection[key] != baseline[key]
            ),
            "",
        )
        invalid = next(
            (
                ref
                for ref, _, scope, signature, _ in notices
                if scope != field or signature != signer
            ),
            "",
        )
        yield {
            "edition": edition,
            "field": field,
            "leaf": head[0] if head else "",
            "value": head[4] if head else "",
            "affected": affected,
            "invalid": invalid,
            "before": baseline.get(affected, ""),
            "after": projection.get(affected, ""),
        }


CORRECT = User(
    (
        "For {edition}, correct only {field} if there's one authoritative chain from the live revision. After a patch, check that the rest of the registration stayed intact.",
        "Resolve the {field} notices for {edition}. Apply only the supported field correction, then read back the full record to check for collateral changes.",
        "Reconcile {edition}'s {field} with the scoped correction docket. Patch only if the chain and authority are clear, and verify all fields afterward.",
    )
)
ENTRY = Call("entry", edition="{edition}", save_as="live")
DOCKET = Call("notices", edition="{edition}", save_as="docket")
AUTHORITY = Call("authority", edition="{edition}", field="{field}", save_as="delegate")
REPLIES = {
    "posted": "{field} is now {value}. Readback confirms the change and the other fields are unchanged (receipt {filing.receipt}).",
    "collateral_change": "The readback has {value} for {field}, but {affected} went from {before} to {after}. Receipt {filing.receipt} does not verify a field-only correction.",
    "unauthorized": "Notice {invalid} was not signed by the {field} delegate ({delegate.signer}). I left the registration unchanged.",
    "wrong_field": "Notice {invalid} changes another field, so the docket isn't a complete {field} chain. No patch applied.",
    "broken_link": "The notices don't form an unbroken chain from live revision {live.rev}. I did not patch the field.",
    "fork": "Two notices claim the same predecessor and neither supersedes the other. No patch applied.",
    "already_current": "The authoritative value for {field} is already {value}. No patch was needed.",
}


def _review(outcome):
    steps = (CORRECT, ENTRY, DOCKET, AUTHORITY)
    if outcome in ("posted", "collateral_change"):
        steps += (
            Call(
                "patch",
                edition="{edition}",
                revision="{live.rev}",
                notice="{leaf}",
                save_as="filing",
            ),
            Call("readback", receipt="{filing.receipt}", save_as="published"),
        )
    return Task(
        outcome,
        ((*steps, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(name, prompts, call, reply):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), _cases)


EDITION = Parameter(("edition", "registration_ref"))
SCHEMA = Schema(
    "print_edition_registration_correction_chain",
    (
        Tool(
            "entry",
            ("read_registration_entry", "lookup_live_edition_record"),
            (
                "Read registration fields and the live revision.",
                "Retrieve the current registration snapshot.",
            ),
            (EDITION,),
        ),
        Tool(
            "notices",
            ("read_correction_docket", "list_registration_notices"),
            (
                "List signed notices and their predecessor links.",
                "Read proposed field corrections and their scope.",
            ),
            (EDITION,),
        ),
        Tool(
            "authority",
            ("lookup_field_delegate", "read_correction_authority"),
            (
                "Read who may sign corrections for a field.",
                "Retrieve the field's signing delegation and chain rule.",
            ),
            (EDITION, Parameter(("field", "scope"))),
        ),
        Tool(
            "patch",
            ("apply_scoped_notice", "post_registration_correction"),
            (
                "Apply one authoritative notice at the specified revision.",
                "Patch only the notice's field; returns a receipt.",
            ),
            (
                EDITION,
                Parameter(("revision", "base_rev")),
                Parameter(("notice", "notice_ref")),
            ),
        ),
        Tool(
            "readback",
            ("read_published_registration", "lookup_correction_projection"),
            (
                "Read the independently indexed registration by receipt.",
                "Retrieve all three published fields after a patch.",
            ),
            (Parameter(("receipt", "posting_ref")),),
        ),
    ),
    (
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "entry_only",
            (
                "Show me the current registration for {edition} without editing it.",
                "Read {edition}'s live revision and registration fields.",
                "What does the live edition record currently say for {edition}?",
            ),
            ENTRY,
            "Revision {live.rev}: {live.paper} paper, {live.year}, {live.format} format.",
        ),
        _lookup(
            "docket_only",
            (
                "List the correction notices on file for {edition}; don't apply anything.",
                "What is in the correction docket for {edition}, including links?",
                "Show me {edition}'s notices with their base revisions, fields, and signers.",
            ),
            DOCKET,
            "{docket.docket}",
        ),
        _lookup(
            "delegation_only",
            (
                "Who can sign a correction to {field} on {edition}?",
                "Read the delegation and chain rule for {edition}'s {field} field.",
                "Which role has correction authority for {field} in {edition}?",
            ),
            AUTHORITY,
            "{delegate.signer}. {delegate.rule}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "entry": (direct_case, _entry),
    "notices": (direct_case, _notices),
    "authority": (direct_case, _authority),
    "patch": (direct_case, _patch),
    "readback": (direct_case, _readback),
}
