"""Reconcile things packed in one instrument case, not separate accessory returns."""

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


_ACCESSORIES = (
    ("shoulder rest", "rosin"),
    ("endpin stop", "rosin"),
    ("mouthpiece cap", "cleaning cloth"),
    ("swab", "reed guard"),
    ("peg winder", "spare strings"),
    ("valve brush", "slide cloth"),
)
_OUTCOMES = ("omitted", "unrecorded", "packed", "disagrees", "different_scope")


def _fixtures():
    rng = Random(95160)
    ids = iter(rng.sample(range(0x10000, 0x100000), 7 * 205 * len(_OUTCOMES)))
    for outcome in _OUTCOMES:
        for _ in range(205):
            case, tag, other_case, other_tag, receipt, line, observation = (
                f"{next(ids):05X}" for _ in range(7)
            )
            item, companion = rng.sample(rng.choice(_ACCESSORIES), 2)
            receipt_case, receipt_tag, scan_tag = case, tag, tag
            status = {
                "omitted": "omitted",
                "packed": "packed",
                "disagrees": "omitted",
            }.get(outcome)
            if outcome == "different_scope":
                miss = rng.randrange(3)
                if miss == 0:
                    receipt_case = other_case
                elif miss == 1:
                    receipt_tag = other_tag
                else:
                    scan_tag = other_tag
                status = rng.choice((None, "packed", "omitted"))
            packed = outcome in ("packed", "disagrees") or (
                outcome in ("unrecorded", "different_scope")
                and rng.choice((False, True))
            )
            contents = {companion: rng.choice(("packed", "omitted", "not checked"))}
            if status is not None:
                contents[item] = status
            fields = {
                "case_tag": case,
                "instrument": tag,
                "receipt": receipt,
                "item": item,
            }
            slip = {
                "case": receipt_case,
                "tag": receipt_tag,
                "contents": contents,
                "ref": line,
            }
            scan = {"tag": scan_tag, "count": int(packed), "ref": observation}
            yield outcome, fields, slip, scan


_FIXTURES = tuple(_fixtures())
_RECEIPTS = {fields["receipt"]: slip for _, fields, slip, _ in _FIXTURES}
_CHECKS = {
    (fields["case_tag"], fields["item"]): scan for _, fields, _, scan in _FIXTURES
}
_SLIPS_BY_REF = {slip["ref"]: slip for slip in _RECEIPTS.values()}
_CHECKS_BY_REF = {scan["ref"]: (*scope, scan) for scope, scan in _CHECKS.items()}


def _receipt(receipt):
    return _RECEIPTS[receipt]


def _scan(case_tag, item):
    return _CHECKS[case_tag, item]


def _preview(receipt, case_tag, instrument, item):
    slip = _receipt(receipt)
    if (slip["case"], slip["tag"]) != (case_tag, instrument):
        return {"eligible": False, "reason": "receipt scope differs"}
    if slip["contents"].get(item) != "omitted":
        return {"eligible": False, "reason": "no explicit omission on receipt"}
    return {
        "eligible": True,
        "draft": f"{item}: omitted on receipt",
        "requires": "matching empty case check",
    }


def _file_note(receipt_ref, check_ref):
    slip = _SLIPS_BY_REF[receipt_ref]
    case, item, scan = _CHECKS_BY_REF[check_ref]
    if (
        (case, scan["tag"]) != (slip["case"], slip["tag"])
        or scan["count"]
        or slip["contents"].get(item) != "omitted"
    ):
        return {"filed": False}
    return {"filed": True, "item": item}


def _cases(rng, count, *, outcome=None, eligible=None):
    pool = [
        fields
        for branch, fields, slip, _ in _FIXTURES
        if (outcome is None or outcome == branch)
        and (eligible is None or _preview(**fields)["eligible"] == eligible)
    ]
    return rng.sample(pool, count)


_RECEIPT = Call("receipt", receipt="{receipt}", save_as="slip")
_SCAN = Call("scan", case_tag="{case_tag}", item="{item}", save_as="scan")
_PREVIEW = Call(
    "preview",
    receipt="{receipt}",
    case_tag="{case_tag}",
    instrument="{instrument}",
    item="{item}",
)
_RECONCILE = User(
    (
        "Reconcile the {item} in case {case_tag} for instrument {instrument} with receipt {receipt}. File a case note only if the receipt explicitly omits it and the matching physical check found none.",
        "Compare receipt {receipt} with the in-case count of {item} for {case_tag}, instrument {instrument}. Record an omission only when both exact records support it.",
        "Was the {item} explicitly left out of case {case_tag} on receipt {receipt} for tag {instrument}? Check what's physically there too. File the note only for a documented omission with none in that exact case.",
    )
)
_PREVIEW_REQUEST = User(
    (
        "Preview an omission note for {item}, case {case_tag}, instrument {instrument}, from receipt {receipt} only. Don't file it.",
        "Does receipt {receipt} support drafting an omission for {item} in case {case_tag} on tag {instrument}? Preview, no case update.",
        "Show the receipt-only note preview for {item}, {case_tag}/{instrument}, from {receipt}, even if it can't be drafted.",
    )
)
_REPLIES = {
    "omitted": "Filed the omission for {result.item}: the exact receipt marks it omitted and the matching check found none.",
    "unrecorded": "No note filed. The receipt does not list {item}; that's not a documented omission. The matching check counted {scan.count}.",
    "packed": "No note filed. The receipt lists {item} as packed and the check counted {scan.count}.",
    "disagrees": "No note filed. The receipt says {item} was omitted, but the matching check found {scan.count}.",
    "different_scope": "No note filed. Requested {case_tag}/{instrument}; receipt names {slip.case}/{slip.tag} and the check for {case_tag} scanned tag {scan.tag}. Both records must match.",
}


def _reconcile(outcome):
    steps = (_RECONCILE, _RECEIPT, _SCAN)
    if outcome == "omitted":
        steps += (Call("file", receipt_ref="{slip.ref}", check_ref="{scan.ref}"),)
    return (*steps, Assistant((_REPLIES[outcome],)))


_CASE = Parameter(("case_tag", "case_label"))
_TAG = Parameter(("instrument", "instrument_tag"))
_ITEM = Parameter(("item", "packed_item"))
_SLIP = Parameter(("receipt", "return_slip"))

SIMULATIONS = {
    "receipt": (direct_case, _receipt),
    "scan": (direct_case, _scan),
    "preview": (direct_case, _preview),
    "file": (direct_case, _file_note),
}

SCHEMA = Schema(
    id="orchestra_loan_case_contents_reconciliation",
    offer_all_tools=True,
    tools=(
        Tool(
            "receipt",
            ("read_case_receipt", "get_packing_slip"),
            (
                "Read itemized in-case return entries.",
                "Open the tagged case packing receipt.",
            ),
            (_SLIP,),
        ),
        Tool(
            "scan",
            ("read_case_count", "get_case_inspection"),
            (
                "Read the physical count and scanned tag.",
                "Find the in-case observation for one item.",
            ),
            (_CASE, _ITEM),
        ),
        Tool(
            "preview",
            ("preview_omission_note", "draft_case_omission"),
            (
                "Check receipt-only draft eligibility; no filing.",
                "Preview a documented packing omission.",
            ),
            (_SLIP, _CASE, _TAG, _ITEM),
        ),
        Tool(
            "file",
            ("file_case_omission", "record_packing_exception"),
            (
                "File an omission backed by both references.",
                "Record a matching documented and observed omission.",
            ),
            (
                Parameter(("receipt_ref", "slip_evidence")),
                Parameter(("check_ref", "count_evidence")),
            ),
        ),
        Tool(
            "manifest",
            ("read_case_issue_manifest", "get_outbound_case_inventory"),
            (
                "Read original packing requirements at issue.",
                "List what the case was meant to contain on loan.",
            ),
            (_CASE,),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_reconcile(outcome),), partial(_cases, outcome=outcome))
            for outcome in _OUTCOMES
        ),
        Task(
            "preview_eligible",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        (
                            "Draft only: {result.draft}. Filing requires a {result.requires}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "preview_ineligible",
            (
                (
                    _PREVIEW_REQUEST,
                    _PREVIEW,
                    Assistant(
                        ("No eligible draft: {result.reason}. Nothing was filed.",)
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        Task(
            "receipt_read",
            (
                (
                    User(
                        (
                            "Show the packing entries on receipt {receipt}, no case check.",
                            "Read receipt {receipt} as written; I only need the itemized contents.",
                            "Which case and instrument does {receipt} list, and what does it say was packed?",
                        )
                    ),
                    _RECEIPT,
                    Assistant(
                        (
                            "Receipt {receipt}, case {slip.case}, instrument {slip.tag}: {slip.contents}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_count",
            (
                (
                    User(
                        (
                            "Read the physical count of {item} in case {case_tag}, not the receipt.",
                            "How many of the {item} did the check of case {case_tag} actually find?",
                            "Pull the in-case observation for {item} in {case_tag}, including the tag scanned.",
                        )
                    ),
                    _SCAN,
                    Assistant(
                        (
                            "The check of {case_tag} scanned instrument {scan.tag} and counted {scan.count} for {item}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
