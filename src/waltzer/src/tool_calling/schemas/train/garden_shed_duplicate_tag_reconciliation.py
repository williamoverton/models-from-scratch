"""Reconcile garden-shed tags against serials and signed accession records."""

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


ITEMS = ("edger", "rake", "hoe", "loppers", "spade", "fork")
SHEDS = ("Maple", "Birch", "Alder", "Hazel", "Rowan", "Cedar")
USES = (
    "seed beds",
    "orchard",
    "paths",
    "greenhouse",
    "community plots",
    "compost yard",
)
SOURCES = (
    "spring grant",
    "school transfer",
    "community drive",
    "parks surplus",
    "club purchase",
    "repair exchange",
)
OUTCOMES = ("retired", "still_listed", "two_assets", "mixed", "unsigned")


def _fixtures():
    rng = Random(21061)
    combinations = tuple(product(ITEMS, SHEDS, USES))
    size = len(combinations) * len(OUTCOMES)
    keys = iter(rng.sample(range(1 << 44), size * 4))
    records, receipts = {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for item, shed, use in combinations:
            source = rng.choice(SOURCES)
            tag, original, copy, receipt = (f"{next(keys):011x}" for _ in range(4))
            serials = rng.sample(range(1000, 9999), 2)
            accession = rng.sample(range(100, 999), 2)
            signed = (
                original
                if (
                    outcome in ("retired", "still_listed")
                    or (
                        outcome in ("two_assets", "mixed") and rng.choice((True, False))
                    )
                )
                else "unavailable"
            )
            rows = [
                (original, str(serials[0])),
                (copy, str(serials[outcome == "two_assets"])),
            ]
            references = {
                original: str(accession[0]),
                copy: str(accession[outcome in ("two_assets", "mixed")]),
            }
            rng.shuffle(rows)
            records[tag] = (rows, references, signed, original, copy, receipt, source)
            if outcome in ("retired", "still_listed"):
                active = (
                    (original,)
                    if outcome == "retired"
                    else tuple(row for row, _ in rows)
                )
                receipts[receipt] = {"active": ", ".join(active)}
            pools[outcome].append(
                {"tag": tag, "context": f"{shed} shed / {item} / {use}", "drop": copy}
            )
    return records, receipts, pools


RECORDS, RECEIPTS, POOLS = _fixtures()


def _tag_rows(tag):
    rows, *_ = RECORDS[tag]
    return {"serial_by_row": dict(rows)}


def _accessions(tag):
    _, references, signed, *_ = RECORDS[tag]
    return {"accession_by_row": references, "signed_original": signed}


def _retire(tag, row):
    rows, references, signed, original, copy, receipt, _ = RECORDS[tag]
    if (
        row != copy
        or signed != original
        or len({serial for _, serial in rows}) != 1
        or len(set(references.values())) != 1
    ):
        return {"status": "refused"}
    return {"receipt": receipt}


def _registry_view(receipt):
    return RECEIPTS[receipt]


def _history(tag):
    *_, source = RECORDS[tag]
    return {"intake_source": source}


def _cases(rng, count, *, outcome):
    return rng.sample(POOLS[outcome], count)


RECONCILE = User(
    (
        "{context}: Resolve shared tag {tag}. Retire just the duplicate if serial and accession match and the signed original is known; verify what remains live.",
        "For {context}, two rows use {tag}. Keep both unless they agree on serial and accession and one is the signed original. If so, retire the other and check the live view.",
        "Check overlap on {tag} ({context}). Preserve both on any uncertainty. If serial and accession prove a duplicate, keep the signed original only and confirm the registry caught up.",
    )
)
FINDINGS = {
    "retired": "Retirement {write.receipt} is reflected in the live view: only signed original {proof.signed_original} remains.",
    "still_listed": "Retirement {write.receipt} was acknowledged, but the live view still lists {drop}. I can't confirm it was removed.",
    "two_assets": "The rows have different serials and accession references. This is a shared tag on two assets; I left both rows in place.",
    "mixed": "The serials match but the accession references differ. I left both rows unchanged rather than guessing which is a duplicate.",
    "unsigned": "Both identity fields match, but there is no signed original to tell me which row to keep. I retired neither.",
}


def _reconcile(outcome):
    trace = (
        RECONCILE,
        Call("tag_rows", tag="{tag}", save_as="rows"),
        Call("accessions", tag="{tag}", save_as="proof"),
    )
    if outcome in ("retired", "still_listed"):
        trace += (
            Call("retire", tag="{tag}", row="{drop}", save_as="write"),
            Call("registry_view", receipt="{write.receipt}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool,
        ((User(prompts), Call(tool, tag="{tag}"), Assistant((reply,))),),
        partial(_cases, outcome="two_assets"),
    )


TAG = Parameter(("tag", "shed_tag"))
SCHEMA = Schema(
    id="garden_shed_duplicate_tag_reconciliation",
    tools=(
        Tool(
            "tag_rows",
            ("read_tag_rows", "lookup_tag_serials"),
            (
                "Read ledger rows and serials by tag.",
                "List the rows and recorded serial numbers under a shared tag.",
            ),
            (TAG,),
        ),
        Tool(
            "accessions",
            ("read_signed_accessions", "lookup_intake_identity"),
            (
                "Read accession references and signed original row by tag.",
                "Get independent accession matches and signed provenance for tag rows.",
            ),
            (TAG,),
        ),
        Tool(
            "retire",
            ("retire_duplicate_row", "remove_tag_copy"),
            (
                "Retire a duplicate row, not the physical asset.",
                "Remove a confirmed copy from active tag rows.",
            ),
            (TAG, Parameter(("row", "duplicate_row"))),
        ),
        Tool(
            "registry_view",
            ("check_live_tag_view", "read_post_retirement_registry"),
            (
                "Read live rows from the registry for a retirement receipt.",
                "Check a receipt against the independent live tag projection.",
            ),
            (Parameter(("receipt", "write_ref")),),
        ),
        Tool(
            "history",
            ("read_intake_source", "lookup_tag_origin"),
            (
                "Read the original intake source for a tag.",
                "Find which intake channel supplied the tagged stock.",
            ),
            (TAG,),
        ),
    ),
    tasks=(
        *(_reconcile(outcome) for outcome in OUTCOMES),
        _lookup(
            "tag_rows",
            (
                "List the recorded rows and their serials for {tag} ({context}).",
                "For {context}, which ledger serials are under {tag}?",
                "Show the row-to-serial mapping at {tag} / {context}. Read only.",
            ),
            "Recorded serials by row: {result.serial_by_row}. No changes made.",
        ),
        _lookup(
            "accessions",
            (
                "Which row, if any, has signed original provenance at {tag} ({context})?",
                "Pull the signed intake evidence for {tag} in {context}.",
                "For {context} / {tag}, look up the accession references and signed original, not the ledger serials.",
            ),
            "Signed original: {result.signed_original}. Accession references: {result.accession_by_row}.",
        ),
        _lookup(
            "history",
            (
                "Where did {tag} ({context}) originally enter the ledger?",
                "Read the intake source for {tag} in {context}; don't reconcile it.",
                "For {context}, look up how the tagged stock under {tag} came in.",
            ),
            "The recorded intake source is {result.intake_source}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in {
        "tag_rows": _tag_rows,
        "accessions": _accessions,
        "retire": _retire,
        "registry_view": _registry_view,
        "history": _history,
    }.items()
}
