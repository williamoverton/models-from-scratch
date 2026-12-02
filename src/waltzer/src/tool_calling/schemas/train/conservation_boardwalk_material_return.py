"""Classify fictional boardwalk supplies returned to a stores bench."""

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


def _returns():
    rng = Random(50329)
    for number in rng.sample(range(1000, 10000), 960):
        material = rng.choice(
            ("deck screws", "spacer blocks", "edge clips", "mounting pads")
        )
        sent = rng.randrange(4, 17)
        received = rng.randrange(1, sent + 1)
        seal = rng.choice(("sealed", "open"))
        bench = {
            "packs": received,
            "seal": seal,
            "ref": f"B{rng.randrange(10000, 99999)}",
        }
        slip = {
            "packs": received,
            "seal": seal,
            "ref": f"R{rng.randrange(10000, 99999)}",
        }
        paperwork = rng.choice(("agree", "agree", "agree", "packs", "seal", "missing"))
        if paperwork == "packs":
            slip["packs"] += rng.choice((-1, 1)) if received > 1 else 1
        elif paperwork == "seal":
            slip["seal"] = "open" if seal == "sealed" else "sealed"
        elif paperwork == "missing":
            slip = {"status": "no physical receipt filed"}
        staging = rng.choice(("at returns bench", "on review shelf", "in handoff tote"))
        yield (
            f"P{number}",
            ({"material": material, "issued_packs": sent}, bench, slip, staging),
        )


RETURNS = dict(_returns())


def _issue(batch):
    return RETURNS[batch][0]


def _bench(batch):
    return RETURNS[batch][1]


def _receipt(batch):
    return RETURNS[batch][2]


def _staging(batch):
    return {"location": RETURNS[batch][3]}


def _decision(batch):
    bench, slip = _bench(batch), _receipt(batch)
    if "ref" not in slip:
        return "no_receipt"
    if (bench["packs"], bench["seal"]) != (slip["packs"], slip["seal"]):
        return "mismatch"
    return bench["seal"]


def _reuse(batch, bench_ref, receipt_ref):
    bench, slip = _bench(batch), _receipt(batch)
    if _decision(batch) != "sealed" or (bench_ref, receipt_ref) != (
        bench["ref"],
        slip["ref"],
    ):
        return {"status": "not returned to stock"}
    return {"status": "returned to reuse stock", "packs": bench["packs"]}


def _cases(rng, count, *, outcomes=None):
    pool = tuple(
        batch for batch in RETURNS if outcomes is None or _decision(batch) in outcomes
    )
    for batch in rng.choices(pool, k=count):
        yield {"batch": batch}


BATCH = Parameter(("batch", "return_ref"))
BENCH = Call("bench", batch="{batch}", save_as="bench")
RECEIPT = Call("receipt", batch="{batch}", save_as="slip")
SORT = User(
    (
        "Return the packs from {batch} to reuse stock only if the physical receipt and bench inspection agree on count and both say sealed. Otherwise tell me why review is needed.",
        "Can you restock {batch} for reuse? Do it only with matching pack counts and sealed condition on both the physical receipt and bench check. Flag anything else for my review without restocking.",
        "I authorize reuse for {batch} if the bench count matches the physical receipt and both show all packs sealed. If not, leave stock alone and explain what I should review.",
    )
)


def _sort_task(outcome):
    if outcome == "sealed":
        tail = (
            Call(
                "reuse",
                batch="{batch}",
                bench_ref="{bench.ref}",
                receipt_ref="{slip.ref}",
            ),
            Assistant(("{result.packs} sealed packs {result.status}.",)),
        )
    else:
        reply = {
            "open": "Both records show {bench.packs} open packs. They need review, not reuse; no stock change.",
            "mismatch": "Bench: {bench.packs} packs, {bench.seal}. Receipt: {slip.packs}, {slip.seal}. The discrepancy needs review; no stock change.",
            "no_receipt": "The bench saw {bench.packs} packs ({bench.seal}), but there's no physical receipt on file. Review before restocking; no stock change.",
        }[outcome]
        tail = (Assistant((reply,)),)
    return Task(
        f"sort_{outcome}",
        ((SORT, BENCH, RECEIPT, *tail),),
        partial(_cases, outcomes=(outcome,)),
    )


RECEIPT_ONLY = User(
    (
        "What does the physical return slip for {batch} actually show? Don't move stock.",
        "Pull the filed receipt for {batch} if there is one, not the original issue record.",
        "I need the physical receipt details for {batch}, or to know it isn't filed.",
    )
)

SCHEMA = Schema(
    id="conservation_boardwalk_material_return",
    offer_all_tools=True,
    tools=(
        Tool(
            "issue",
            ("read_boardwalk_issue", "get_material_checkout"),
            (
                "Read material and packs originally issued.",
                "Get outgoing stock, not physical returns.",
            ),
            (BATCH,),
        ),
        Tool(
            "bench",
            ("read_return_inspection", "get_bench_pack_check"),
            (
                "Read bench-observed pack count and seal condition.",
                "Get the independent physical bench inspection.",
            ),
            (BATCH,),
        ),
        Tool(
            "receipt",
            ("read_physical_receipt", "get_pack_return_slip"),
            (
                "Read signed-in pack count and condition from the physical slip.",
                "Find the filed physical return receipt.",
            ),
            (BATCH,),
        ),
        Tool(
            "staging",
            ("read_return_staging", "locate_staged_packs"),
            (
                "Get the staging location without moving packs.",
                "Read where the return is waiting.",
            ),
            (BATCH,),
        ),
        Tool(
            "reuse",
            ("restock_sealed_packs", "record_material_reuse"),
            (
                "Return sealed packs to stock with matching bench and physical receipt refs.",
                "Record reuse only for corroborated sealed returns.",
            ),
            (
                BATCH,
                Parameter(("bench_ref", "inspection")),
                Parameter(("receipt_ref", "slip")),
            ),
        ),
    ),
    tasks=(
        *(
            _sort_task(outcome)
            for outcome in ("sealed", "open", "mismatch", "no_receipt")
        ),
        Task(
            "bench_only",
            (
                (
                    User(
                        (
                            "How many packs of {batch} did the bench actually inspect, and were they open or sealed?",
                            "Read the bench observation for {batch}, without checking the return slip or restocking.",
                            "What condition did staff see on the bench for {batch}? Include their observed count.",
                        )
                    ),
                    BENCH,
                    Assistant(
                        (
                            "Bench inspection {bench.ref}: {bench.packs} packs, {bench.seal}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "issue_only",
            (
                (
                    User(
                        (
                            "What material and quantity originally went out under {batch}?",
                            "Read the outgoing count and material for {batch}, not the return count.",
                            "Can you look up the boardwalk supplies first issued on {batch}?",
                        )
                    ),
                    Call("issue", batch="{batch}"),
                    Assistant(
                        (
                            "Originally issued: {result.issued_packs} packs of {result.material}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "staging_only",
            (
                (
                    User(
                        (
                            "I'm not sure where {batch} belongs yet. Where is it waiting now?",
                            "Find the staging location for {batch}; I'm not authorizing restocking.",
                            "Where is {batch} right now? Leave it there until I've checked the paperwork.",
                        )
                    ),
                    Call("staging", batch="{batch}"),
                    Assistant(
                        (
                            "{batch} is {result.location}. I didn't move it or update reuse stock.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt_present",
            (
                (
                    RECEIPT_ONLY,
                    RECEIPT,
                    Assistant(
                        ("Receipt {slip.ref} lists {slip.packs} packs as {slip.seal}.",)
                    ),
                ),
            ),
            partial(_cases, outcomes=("sealed", "open", "mismatch")),
        ),
        Task(
            "receipt_missing",
            (
                (
                    RECEIPT_ONLY,
                    RECEIPT,
                    Assistant(("There is no physical receipt filed for {batch}.",)),
                ),
            ),
            partial(_cases, outcomes=("no_receipt",)),
        ),
    ),
)

SIMULATIONS = {
    "issue": (direct_case, _issue),
    "bench": (direct_case, _bench),
    "receipt": (direct_case, _receipt),
    "staging": (direct_case, _staging),
    "reuse": (direct_case, _reuse),
}
