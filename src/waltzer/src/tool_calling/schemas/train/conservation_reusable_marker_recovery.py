"""Reconcile temporary recreational marker returns in a fictional equipment ledger."""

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


def _display(ids):
    return ", ".join(sorted(ids)) if ids else "none"


def _batches():
    rng = Random(64717)
    for number in rng.sample(range(1000, 10000), 960):
        markers = [f"M{n}" for n in rng.sample(range(100, 1000), 6)]
        issued = set(markers[: rng.choice((3, 4))])
        extra, alternate = markers[-2:]
        partial_return = set(rng.sample(sorted(issued), rng.randrange(1, len(issued))))
        kind = rng.choice(
            ("all", "partial", "partial", "mixed", "unexpected", "empty", "disagree")
        )
        observed = {
            "all": issued,
            "partial": partial_return,
            "mixed": partial_return | {extra},
            "unexpected": {extra},
            "empty": set(),
            "disagree": partial_return,
        }[kind]
        signed = observed.copy()
        if kind == "disagree":
            wrong = rng.choice(sorted(observed))
            signed = (signed - {wrong}) | {alternate}
        yield (
            f"K{number}",
            (
                issued,
                observed,
                signed,
                f"T{rng.randrange(10000, 99999)}",
                f"H{rng.randrange(10000, 99999)}",
                rng.choice(
                    (
                        "west equipment rack",
                        "visitor kiosk drawer",
                        "boathouse returns bin",
                    )
                ),
            ),
        )


BATCHES = dict(_batches())


def _issue(batch):
    return {"issued": _display(BATCHES[batch][0])}


def _tray(batch):
    _, observed, _, tray_ref, _, _ = BATCHES[batch]
    return {"ids": _display(observed), "ref": tray_ref}


def _handoff(batch):
    _, _, signed, _, slip_ref, _ = BATCHES[batch]
    return {"ids": _display(signed), "ref": slip_ref}


def _dropoff(batch):
    return {"station": BATCHES[batch][5]}


def _outcome(batch):
    issued, observed, signed, _, _, _ = BATCHES[batch]
    if signed != observed:
        return "disagree"
    if not observed:
        return "empty"
    if not issued & observed:
        return "unexpected"
    if observed - issued:
        return "mixed"
    return "all" if issued == observed else "partial"


def _recover(batch, ids, tray_ref, handoff_ref):
    issued, observed, signed, tray, slip, _ = BATCHES[batch]
    matched = issued & observed
    if (
        observed != signed
        or not matched
        or (ids, tray_ref, handoff_ref) != (_display(matched), tray, slip)
    ):
        return {"status": "not recorded"}
    return {"recovered": len(matched), "outstanding": _display(issued - matched)}


def _cases(rng, count, *, outcome=None):
    pool = tuple(
        batch for batch in BATCHES if outcome is None or _outcome(batch) == outcome
    )
    for batch in rng.choices(pool, k=count):
        issued, observed, signed, _, _, _ = BATCHES[batch]
        yield {
            "batch": batch,
            "matched": _display(issued & observed),
            "extra": _display(observed - issued),
            "slip_extra": _display(signed - observed - issued),
        }


BATCH = Parameter(("batch", "checkout_ref"))
ISSUE = Call("issue", batch="{batch}", save_as="issue")
TRAY = Call("tray", batch="{batch}", save_as="tray")
HANDOFF = Call("handoff", batch="{batch}", save_as="handoff")
RECOVER = User(
    (
        "For {batch}, record returns only if the tray and handoff slip list the same IDs. Credit the issued markers only; leave missing ones outstanding and report any extras.",
        "Can you log recovered markers for {batch}? Require the physical tray scan and signed slip to agree. Mark only issued IDs recovered. Tell me what's still out and what doesn't belong.",
        "Reconcile {batch}: if the observed and signed ID lists differ, don't update anything. If they match, log just the issued IDs actually returned; keep missing markers open and flag unexpected IDs.",
    )
)


def _recovery_task(outcome):
    if outcome in ("all", "partial", "mixed"):
        reply = (
            "Recorded {result.recovered} recovered. Outstanding: {result.outstanding}."
        )
        if outcome == "mixed":
            reply += " Unexpected, not credited: {extra}."
        tail = (
            Call(
                "recover",
                batch="{batch}",
                ids="{matched}",
                tray_ref="{tray.ref}",
                handoff_ref="{handoff.ref}",
            ),
            Assistant((reply,)),
        )
    else:
        reply = {
            "empty": "The tray and slip are both empty. Still outstanding: {issue.issued}. No recovery recorded.",
            "unexpected": "Both returns records show only unexpected IDs ({tray.ids}). Still outstanding: {issue.issued}. No recovery recorded.",
            "disagree": (
                "Tray shows {tray.ids}; signed slip shows {handoff.ids}. The slip-only extra, {slip_extra}, "
                "was neither issued nor verified in the tray. The records disagree, so I credited none. "
                "Issued IDs remain outstanding: {issue.issued}."
            ),
        }[outcome]
        tail = (Assistant((reply,)),)
    return Task(
        f"recover_{outcome}",
        ((RECOVER, ISSUE, TRAY, HANDOFF, *tail),),
        partial(_cases, outcome=outcome),
    )


SCHEMA = Schema(
    id="conservation_reusable_marker_recovery",
    offer_all_tools=True,
    tools=(
        Tool(
            "issue",
            ("read_marker_checkout", "get_issued_marker_ids"),
            (
                "Read marker IDs issued for the batch.",
                "Get the original issued roster, not returns.",
            ),
            (BATCH,),
        ),
        Tool(
            "tray",
            ("read_marker_tray_scan", "get_observed_return_ids"),
            (
                "Read IDs physically in the return tray.",
                "Get the independent tray scan.",
            ),
            (BATCH,),
        ),
        Tool(
            "handoff",
            ("read_marker_handoff_slip", "get_signed_return_ids"),
            (
                "Read IDs on the signed handoff slip.",
                "Get the return IDs the crew signed for.",
            ),
            (BATCH,),
        ),
        Tool(
            "dropoff",
            ("read_marker_dropoff", "get_return_station"),
            (
                "Find the assigned drop-off station.",
                "Read where the crew should bring recovered markers.",
            ),
            (BATCH,),
        ),
        Tool(
            "recover",
            ("record_recovered_markers", "close_returned_marker_ids"),
            (
                "Record issued returns with matching tray and slip refs and sorted comma-separated IDs.",
                "Credit corroborated issued IDs (sorted CSV), leaving missing markers outstanding.",
            ),
            (
                BATCH,
                Parameter(("ids", "returned_ids")),
                Parameter(("tray_ref", "scan")),
                Parameter(("handoff_ref", "slip")),
            ),
        ),
    ),
    tasks=(
        *(
            _recovery_task(o)
            for o in ("all", "partial", "mixed", "empty", "unexpected", "disagree")
        ),
        Task(
            "issued_only",
            (
                (
                    User(
                        (
                            "Which markers originally went out under {batch}? Don't credit any returns.",
                            "Show me the issued roster for {batch}, not the tray contents.",
                            "What IDs were checked out on {batch} to begin with?",
                        )
                    ),
                    ISSUE,
                    Assistant(("Issued on {batch}: {issue.issued}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "tray_only",
            (
                (
                    User(
                        (
                            "Tell me which markers were actually scanned in the tray for {batch}.",
                            "I haven't approved any recovery for {batch}. Can you read the tray scan alone?",
                            "For {batch}, give me the physically observed IDs without clearing any markers.",
                        )
                    ),
                    TRAY,
                    Assistant(
                        (
                            "Tray scan {tray.ref} lists these IDs: {tray.ids}. No recovery recorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "signed_only",
            (
                (
                    User(
                        (
                            "What IDs did the crew sign for on the {batch} handoff slip?",
                            "Read the signed marker return for {batch}, not the physical scan.",
                            "I need the IDs listed on the {batch} handoff sheet. Don't change checkout status.",
                        )
                    ),
                    HANDOFF,
                    Assistant(
                        ("Handoff {handoff.ref} lists these IDs: {handoff.ids}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dropoff_only",
            (
                (
                    User(
                        (
                            "I still have the markers for {batch}; where am I meant to bring them?",
                            "What's the drop-off station for {batch}? Don't mark anything as returned yet.",
                            "For {batch}, which station is assigned for drop-off? The tray hasn't been checked yet.",
                        )
                    ),
                    Call("dropoff", batch="{batch}"),
                    Assistant(
                        ("Bring them to the {result.station}. No returns were logged.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "issue": (direct_case, _issue),
    "tray": (direct_case, _tray),
    "handoff": (direct_case, _handoff),
    "dropoff": (direct_case, _dropoff),
    "recover": (direct_case, _recover),
}
