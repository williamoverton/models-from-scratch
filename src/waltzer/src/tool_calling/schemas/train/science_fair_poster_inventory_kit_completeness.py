"""Audit clerical poster kit records without approving or editing a kit."""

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

_PARTS = ("title", "print", "display label")
_SCOPES = (("front", "entry"), ("full", "mini"), ("easel", "shelf"))


def _registers():
    rng = Random(32915)
    codes = iter(rng.sample(range(10000, 99999), 1200))
    kits, lists, receipts = {}, {}, {}
    for _ in range(300):
        kit, signed, current, scan = (str(next(codes)) for _ in range(4))
        before = tuple((rng.randint(1, 7), rng.choice(scopes)) for scopes in _SCOPES)
        now = tuple(
            (rev + rng.choice((0, 0, 1)), rng.choice((scope, scope, *scopes)))
            for (rev, scope), scopes in zip(before, _SCOPES)
        )
        # The packing scanner records scopes independently of checklist revisions.
        packed = tuple(
            rng.choice((scope, scope, scope, *scopes, "missing"))
            for (_, scope), scopes in zip(now, _SCOPES)
        )
        kits[kit] = {"signed": signed, "current": current, "scan": scan}
        lists[signed], lists[current] = (kit, before), (kit, now)
        receipts[scan] = (kit, packed)
    return kits, lists, receipts


_KITS, _LISTS, _RECEIPTS = _registers()


def _index(kit):
    return _KITS[kit]


def _checklist(checklist):
    kit, entries = _LISTS[checklist]
    return {
        "kit": kit,
        "entries": "; ".join(
            f"{part} r{rev} / {scope}" for part, (rev, scope) in zip(_PARTS, entries)
        ),
    }


def _packing(scan):
    kit, scopes = _RECEIPTS[scan]
    return {
        "kit": kit,
        "items": "; ".join(f"{part}: {scope}" for part, scope in zip(_PARTS, scopes)),
    }


def _compare(signed, current):
    owner, before = _LISTS[signed]
    kit, now = _LISTS[current]
    if owner != kit:
        return {
            "finding": "The checklists belong to different kits; no comparison is valid."
        }
    changes = []
    for part, (old_rev, old_scope), (rev, scope) in zip(_PARTS, before, now):
        revision = "revision unchanged" if old_rev == rev else f"r{old_rev}→r{rev}"
        coverage = "scope unchanged" if old_scope == scope else f"{old_scope}→{scope}"
        changes.append(f"{part}: {revision}, {coverage}")
    return {"finding": "; ".join(changes) + "."}


def _reconcile(checklist, scan):
    kit, planned = _LISTS[checklist]
    owner, actual = _RECEIPTS[scan]
    if owner != kit:
        return {
            "finding": "The packing scan belongs to another kit; completeness is unverified."
        }
    gaps = [
        f"{part}: {observed} (need {required})"
        for part, (_, required), observed in zip(_PARTS, planned, actual)
        if observed != required
    ]
    if gaps:
        return {
            "finding": "Scope gaps: "
            + "; ".join(gaps)
            + ". Packed item revisions were not checked."
        }
    return {
        "finding": "All three packed scopes match the checklist. The scan doesn't record item revisions, "
        "so the required revisions and full kit completeness remain unverified."
    }


def _cases(rng, count):
    for kit in rng.sample(tuple(_KITS), count):
        refs = _KITS[kit]
        other = rng.choice([key for key in _KITS if key != kit])
        yield {
            "kit": kit,
            **refs,
            "checklist": rng.choice((refs["signed"], refs["current"])),
            "supplied_scan": rng.choice(
                (refs["scan"], refs["scan"], _KITS[other]["scan"])
            ),
        }


SIMULATIONS = {
    "index": (direct_case, _index),
    "checklist": (direct_case, _checklist),
    "packing": (direct_case, _packing),
    "compare": (direct_case, _compare),
    "reconcile": (direct_case, _reconcile),
}

SCHEMA = Schema(
    id="science_fair_poster_inventory_kit_completeness",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("find_kit_refs", "poster_kit_index"),
            (
                "Find signed/current checklist and scan references by kit.",
                "Look up a kit's linked records.",
            ),
            (Parameter(("kit", "kit_id")),),
        ),
        Tool(
            "checklist",
            ("read_kit_checklist", "show_checklist_snapshot"),
            (
                "Read one checklist's revisions and scopes.",
                "Open a checklist by reference.",
            ),
            (Parameter(("checklist", "list_ref")),),
        ),
        Tool(
            "packing",
            ("read_packing_scan", "show_scanned_items"),
            (
                "Read the separately recorded kit packing scan.",
                "List observed packed scopes by scan reference.",
            ),
            (Parameter(("scan", "scan_ref")),),
        ),
        Tool(
            "compare",
            ("compare_kit_checklists", "diff_checklist_records"),
            (
                "Compare signed and current revision and scope per item.",
                "Diff two checklist snapshots for one kit.",
            ),
            (
                Parameter(("signed", "signed_ref")),
                Parameter(("current", "current_ref")),
            ),
        ),
        Tool(
            "reconcile",
            ("audit_kit_contents", "reconcile_kit_scan"),
            (
                "Check packed scopes against a checklist and flag gaps.",
                "Compare planned scopes with an independent packing scan.",
            ),
            (Parameter(("checklist", "list_ref")), Parameter(("scan", "scan_ref"))),
        ),
    ),
    tasks=(
        Task(
            "audit_current_revisions",
            (
                (
                    User(
                        (
                            "For kit {kit}, check title, printing and display-label revision and scope against the signed list.",
                            "What changed since signoff on kit {kit}? Compare each of the three checklist entries, revisions and scopes separately.",
                            "Diff the signed and current checklists for kit {kit}. Include unchanged revision or scope where relevant.",
                        )
                    ),
                    Call("index", kit="{kit}", save_as="refs"),
                    Call("compare", signed="{refs.signed}", current="{refs.current}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_current_kit",
            (
                (
                    User(
                        (
                            "Check whether kit {kit} has everything on its current checklist, using the packing scan.",
                            "Does the scan for kit {kit} cover every scope on the latest checklist? Flag missing or wrong items.",
                            "Reconcile kit {kit}'s latest checklist against what was packed. This is an audit only.",
                        )
                    ),
                    Call("index", kit="{kit}", save_as="refs"),
                    Call("reconcile", checklist="{refs.current}", scan="{refs.scan}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_only_snapshot",
            (
                (
                    User(
                        (
                            "Read checklist {checklist} as filed. Don't compare it with a later version.",
                            "What are the three revision and scope pairs on checklist {checklist}?",
                            "Open checklist {checklist}; I only need its own entries.",
                        )
                    ),
                    Call("checklist", checklist="{checklist}"),
                    Assistant(("Kit {result.kit} — {result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "withhold_incomplete_signoff",
            (
                (
                    User(
                        (
                            "Read only checklist {current}. Can I sign off based on that without any packing scan?",
                            "I only have checklist {current}. Show what it requires and tell me if that alone is enough to sign off.",
                            "Using only checklist {current}, can I say the kit was packed correctly?",
                        )
                    ),
                    Call("checklist", checklist="{current}"),
                    Assistant(
                        (
                            "{result.entries}. The checklist says what to pack, not what was packed. Signoff needs independent evidence of both packed scopes and item revisions.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_only_scan",
            (
                (
                    User(
                        (
                            "What did packing scan {scan} actually observe? Don't infer what was expected.",
                            "Read scan {scan} and list what it saw, including any items noted missing.",
                            "Show the contents recorded under scan {scan}, not a checklist comparison.",
                        )
                    ),
                    Call("packing", scan="{scan}"),
                    Assistant(("Kit {result.kit} — {result.items}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_supplied_scan",
            (
                (
                    User(
                        (
                            "Verify checklist {current} against scan {supplied_scan}; make sure they're for the same kit.",
                            "Check the actual scopes on scan {supplied_scan} against checklist {current}. Flag the wrong kit if applicable.",
                            "Can scan {supplied_scan} verify the packing for checklist {current}? Check ownership and scope.",
                        )
                    ),
                    Call("reconcile", checklist="{current}", scan="{supplied_scan}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
    ),
)
