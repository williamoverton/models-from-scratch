"""Reconcile splice boundaries and partial precedence links for fictional sound clips."""

from functools import partial
from itertools import permutations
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


def _orders(first, second, link):
    return tuple(
        "/".join(order)
        for order in permutations(("A", "B", "C"))
        if "".join(order[:2]) in first
        and "".join(order[1:]) in second
        and (not link or order.index(link[0]) < order.index(link[1]))
    )


def _files():
    rng = Random(57241)
    pairs = ["".join(pair) for pair in permutations("ABC", 2)]
    for number in rng.sample(range(1000, 10000), 780):
        assembly = "".join(rng.sample(list("ABC"), 3))
        boundaries = []
        for edge in (assembly[:2], assembly[1:]):
            matches = set(rng.sample(pairs, rng.randint(2, 4)))
            if rng.randrange(4):
                matches.add(edge)
            boundaries.append(sorted(matches))
        first, second = boundaries
        link = rng.choice(["", *pairs])
        orders = _orders(first, second, link)
        sheet_order = (
            assembly if rng.randrange(4) else "".join(rng.sample(list("ABC"), 3))
        )
        yield (
            f"edit-{number}",
            (
                rng.choice(
                    (
                        "paper folds",
                        "fountain burble",
                        "tea pouring",
                        "soft footfalls",
                        "brush strokes",
                    )
                ),
                {"cut1": ",".join(first), "cut2": ",".join(second)},
                {
                    "before": f"{link[0]} before {link[1]}" if link else "none",
                    "possible": ", ".join(orders) or "none",
                },
                {
                    "ref": f"S{rng.randrange(10000, 90000)}",
                    "order": "/".join(sheet_order),
                },
                orders,
            ),
        )


FILES = dict(_files())


def _cuts(clip):
    return FILES[clip][1]


def _links(clip):
    return {"before": FILES[clip][2]["before"]}


def _reconcile(clip):
    return FILES[clip][2]


def _sheet(clip):
    return FILES[clip][3]


def _record(clip, order, sheet):
    _, _, _, note, orders = FILES[clip]
    if orders == (order,) and note == {"ref": sheet, "order": order}:
        return {"recorded": order}
    return {"recorded": "none"}


def _outcome(file):
    orders = file[4]
    if not orders:
        return "no_order"
    if len(orders) > 1:
        return "multiple"
    return "agrees" if orders[0] == file[3]["order"] else "disagrees"


def _cases(rng, count, *, outcome=None):
    pool = [
        key
        for key, file in FILES.items()
        if outcome is None or _outcome(file) == outcome
    ]
    for clip in rng.choices(pool, k=count):
        yield {"clip": clip, "sound": FILES[clip][0]}


CLIP = Parameter(("clip", "edit_id"))
RECONCILE = Call("reconcile", clip="{clip}", save_as="match")
SHEET = Call("sheet", clip="{clip}", save_as="sheet")
PUBLISH = User(
    (
        "For {clip} ({sound}), record a parent sequence only if the cuts and known links leave one order and the editor sheet agrees. Otherwise report what remains.",
        "Can you file the order for {clip}, the {sound} edit? Require one order from cut matches and precedence, plus agreement from the editor sheet; leave it unset otherwise.",
        "Resolve {clip} ({sound}). Save the sequence only with a single cut-and-link candidate corroborated by the editor sheet. Keep any unresolved candidates.",
    )
)


def _conditional(outcome):
    trace = (PUBLISH, RECONCILE)
    if outcome == "agrees":
        trace += (
            SHEET,
            Call(
                "record", clip="{clip}", order="{match.possible}", sheet="{sheet.ref}"
            ),
        )
        reply = "Recorded {result.recorded}; the editor sheet agrees with the only compatible order."
    elif outcome == "disagrees":
        trace += (SHEET,)
        reply = "Nothing recorded: cuts and links give {match.possible}, but the sheet lists {sheet.order}."
    elif outcome == "multiple":
        reply = "Nothing recorded. The remaining orders are {match.possible}."
    else:
        reply = "Nothing recorded. No sequence fits both cuts and the known precedence."
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="sound_catalog_splice_parent_order_evidence",
    tools=(
        Tool(
            "cuts",
            ("read_splice_cuts", "boundary_candidates"),
            (
                "Show ordered parent pairs matching each cut.",
                "List raw pair matches at both splice boundaries.",
            ),
            (CLIP,),
        ),
        Tool(
            "links",
            ("read_partial_links", "known_precedence"),
            (
                "Read the known parent precedence, if any.",
                "Find archived before/after constraints.",
            ),
            (CLIP,),
        ),
        Tool(
            "reconcile",
            ("reconcile_splice_order", "enumerate_parent_orders"),
            (
                "Find all sequences that fit cuts and known links.",
                "Intersect boundary and precedence constraints.",
            ),
            (CLIP,),
        ),
        Tool(
            "sheet",
            ("read_editor_sheet", "lookup_edit_log"),
            (
                "Get the independently written editor sequence and reference.",
                "Read the separate edit sheet, not cut matches.",
            ),
            (CLIP,),
        ),
        Tool(
            "record",
            ("record_parent_order", "file_splice_sequence"),
            (
                "Save a unique corroborated sequence using its editor sheet reference.",
                "File an evidence-backed parent order.",
            ),
            (CLIP, Parameter(("order", "sequence")), Parameter(("sheet", "sheet_ref"))),
        ),
    ),
    tasks=(
        Task(
            "raw_cuts",
            (
                (
                    User(
                        (
                            "Show the ordered pair matches at both boundaries of {clip} ({sound}); no overall sequence yet.",
                            "For the {sound} edit {clip}, what parent pairs match cut one and cut two separately?",
                            "I need the raw boundary candidates for {clip}, not the reconciled parent order.",
                        )
                    ),
                    Call("cuts", clip="{clip}"),
                    Assistant(("Cut 1: {result.cut1}. Cut 2: {result.cut2}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "known_link",
            (
                (
                    User(
                        (
                            "What before/after link is already on file for {clip}? Do not infer one from the cuts.",
                            "Give me only the archived parent precedence for {clip} ({sound}).",
                            "Look up any known partial order for {clip}; leave the splice evidence out.",
                        )
                    ),
                    Call("links", clip="{clip}"),
                    Assistant(("Recorded parent precedence: {result.before}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "editor_note",
            (
                (
                    User(
                        (
                            "What order did the editor write on the separate sheet for {clip}? Just transcribe it.",
                            "Pull the editor sheet for {clip} ({sound}); I need its order and reference.",
                            "Read the authored edit sequence for {clip}, not an order inferred from the cuts.",
                        )
                    ),
                    Call("sheet", clip="{clip}"),
                    Assistant(("Sheet {result.ref} lists {result.order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "possible_orders",
            (
                (
                    User(
                        (
                            "For {clip}, list every parent order consistent with cuts and known links. Do not record one.",
                            "Which sequences are still possible for the {sound} edit {clip}? Use both cuts and precedence, read-only.",
                            "Intersect the splice evidence with the known order constraints for {clip}. Keep all candidates; no edit.",
                        )
                    ),
                    RECONCILE,
                    Assistant(
                        (
                            "Compatible sequences: {match.possible}. Known precedence: {match.before}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            _conditional(outcome)
            for outcome in ("agrees", "disagrees", "multiple", "no_order")
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("cuts", _cuts),
        ("links", _links),
        ("reconcile", _reconcile),
        ("sheet", _sheet),
        ("record", _record),
    )
}
