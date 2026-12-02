"""Fit each ribbon piece on one spool, charging loss on every cut."""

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

PIECES = "ABC"
SPOOLS = "LR"


def _jobs():
    rng = Random(98161)
    tickets = rng.sample(range(1000, 10000), 420)
    bundles = rng.sample(range(1000, 10000), 420)
    kinds = [i % 6 for i in range(420)]
    rng.shuffle(kinds)
    for ticket, bundle, kind in zip(tickets, bundles, kinds):
        loss = rng.randint(1, 4)
        length = rng.randint(11, 29)
        raw = [length + rng.randint(-3, 4) for _ in PIECES]
        a, b, c = (cm + loss for cm in raw)
        if kind == 0:  # Exact two-spool fit.
            stock = [a + b, c]
        elif (
            kind == 1
        ):  # Each piece fits alone and the sum suffices, but no spool fits two.
            raw = [length, length, length]
            stock = [2 * (length + loss) - 1] * 2
        elif kind == 2:  # More than one valid layout.
            stock = [a + b + c + rng.randint(0, 5)] * 2
        elif (
            kind == 3
        ):  # The nominal lengths fit, but cut loss makes even the total too small.
            stock = [raw[0] + raw[1], raw[2] + rng.randrange(loss)]
        elif kind == 4:
            stock = [a + b + rng.randint(0, 5), c + rng.randint(0, 5)]
            if rng.choice((True, False)):
                raw[rng.randrange(len(PIECES))] = None
            else:
                loss = None
        else:
            measured = rng.choice(
                (min(a, b, c) + rng.randint(0, 5), a + b + c + rng.randint(0, 5))
            )
            stock = [None, measured]
        rng.shuffle(stock)
        yield f"R{ticket}", f"B{bundle}", tuple(raw), loss, tuple(stock)


JOBS = {}
BUNDLES = {}
for _ticket_id, _bundle_id, _lengths, _loss, _stock_lengths in _jobs():
    JOBS[_ticket_id] = (_bundle_id, _lengths, _loss)
    BUNDLES[_bundle_id] = _stock_lengths


def _list(labels, values):
    return " ".join(
        f"{label}:{'?' if value is None else value}"
        for label, value in zip(labels, values)
    )


def _ticket(ticket):
    bundle, raw, loss = JOBS[ticket]
    return {
        "bundle": bundle,
        "pieces_cm": _list(PIECES, raw),
        "loss_cm": "?" if loss is None else loss,
    }


def _stock(bundle):
    return {"usable_cm": _list(SPOOLS, BUNDLES[bundle])}


def _missing(raw, loss, stock, used_spools):
    missing = [f"piece {p}" for p, cm in zip(PIECES, raw) if cm is None]
    if loss is None:
        missing.append("per-cut loss")
    missing.extend(
        f"spool {s}" for s, cm in zip(SPOOLS, stock) if cm is None and s in used_spools
    )
    return missing


def _used(layout, costs):
    return [
        sum(cm for pick, cm in zip(layout, costs) if pick == spool) for spool in SPOOLS
    ]


def _evaluate(assignment, raw, loss, stock):
    # Known contributions are a lower bound when a piece or the loss is unmeasured.
    used = _used(assignment, [(cm or 0) + (loss or 0) for cm in raw])
    excess = []
    for s, taken, have in zip(SPOOLS, used, stock):
        if have is not None and taken > have:
            partial = loss is None or any(
                cm is None and pick == s for cm, pick in zip(raw, assignment)
            )
            qualifier = "at least " if partial else ""
            excess.append(f"{s} exceeds capacity by {qualifier}{taken - have} cm")
    missing = [] if excess else _missing(raw, loss, stock, assignment)
    return used, excess, missing


def _plan(ticket, bundle):
    assigned, raw, loss = JOBS[ticket]
    if assigned != bundle:
        raise ValueError("Bundle does not match cut ticket")
    stock = BUNDLES[bundle]
    total_needed = (
        sum(raw) + len(PIECES) * loss if None not in raw and loss is not None else None
    )
    total_stock = sum(stock) if None not in stock else None
    if (
        total_needed is not None
        and total_stock is not None
        and total_stock < total_needed
    ):
        return {
            "finding": f"No layout: {total_needed} cm needed with loss, only {total_stock} cm usable"
        }

    unresolved = set()
    for layout in product(SPOOLS, repeat=len(PIECES)):
        used, excess, missing = _evaluate(layout, raw, loss, stock)
        if excess:
            continue
        if missing:
            unresolved.update(missing)
            continue
        picks = " ".join(f"{p}→{s}" for p, s in zip(PIECES, layout))
        left = _list(
            SPOOLS,
            (
                None if have is None else have - taken
                for taken, have in zip(used, stock)
            ),
        )
        slack = f"cm left after all cut losses: {left}"
        if total_stock is None:
            slack += " (? = unmeasured)"
        if unresolved:
            unknown = ", ".join(sorted(unresolved))
            return {
                "finding": f"Known fallback: {picks}; {slack}. Earlier layouts depend on missing cm for {unknown}, so the first fit is unconfirmed"
            }
        return {"finding": f"{picks}; {slack}"}

    if unresolved:
        return {
            "finding": f"No confirmed layout; missing cm for {', '.join(sorted(unresolved))}"
        }
    if total_needed is not None and total_stock is not None:
        return {
            "finding": f"No unjoined layout despite {total_stock} cm usable for {total_needed} cm needed"
        }
    return {
        "finding": "No unjoined layout; every assignment exceeds a measured capacity"
    }


def _audit(ticket, assignment):
    bundle, raw, loss = JOBS[ticket]
    if len(assignment) != len(PIECES) or not all(s in SPOOLS for s in assignment):
        return {"finding": "Expected one L/R spool letter per piece in A, B, C order"}
    used, excess, missing = _evaluate(assignment, raw, loss, BUNDLES[bundle])
    if excess:
        return {"finding": "; ".join(excess)}
    if missing:
        return {
            "finding": f"Cannot verify the layout; missing cm for {', '.join(missing)}"
        }
    return {"finding": f"Fits; cm used including loss: {_list(SPOOLS, used)}"}


def _compare(bundle, spool, observed_cm):
    logged = BUNDLES[bundle][SPOOLS.index(spool)]
    if logged is None:
        return {
            "finding": f"Spool {spool} has no logged length to check against {observed_cm} cm"
        }
    if logged == int(observed_cm):
        return {"finding": f"Spool {spool}: tape and log agree at {logged} cm"}
    return {
        "finding": f"Spool {spool}: tape shows {observed_cm} cm, log shows {logged} cm"
    }


def _cases(rng, count):
    for ticket in rng.sample(list(JOBS), count):
        bundle, _, _ = JOBS[ticket]
        stock = BUNDLES[bundle]
        spool = rng.choice(SPOOLS)
        logged = stock[SPOOLS.index(spool)]
        observed = (
            rng.randint(15, 70)
            if logged is None
            else logged + rng.choice((0, 0, -2, 3, 5))
        )
        if None in stock and rng.randrange(3):
            measured = next(s for s, cm in zip(SPOOLS, stock) if cm is not None)
            assignment = measured * len(PIECES)
        else:
            assignment = "".join(rng.choices(SPOOLS, k=len(PIECES)))
        yield {
            "ticket": ticket,
            "bundle": bundle,
            "spool": spool,
            "observed": observed,
            "assignment": assignment,
        }


TICKET = Parameter(("ticket", "cut_order"))
BUNDLE = Parameter(("bundle", "spool_set"))
READ = Call("ticket", ticket="{ticket}", save_as="spec")
TIE = " If several fit, take L before R comparing assignments in A, B, C order."

SCHEMA = Schema(
    "craft_ribbon_spool_piece_feasibility",
    (
        Tool(
            "ticket",
            ("read_ribbon_ticket", "ribbon_piece_specs"),
            (
                "Get finished cm, loss per cut, and the assigned spool bundle.",
                "Read the ribbon job and loss charged on every piece.",
            ),
            (TICKET,),
        ),
        Tool(
            "stock",
            ("read_spool_lengths", "ribbon_bundle_lengths"),
            (
                "List usable cm for each spool; ? is unknown.",
                "Get separate L and R lengths, leaving unmeasured spools unknown.",
            ),
            (BUNDLE,),
        ),
        Tool(
            "plan",
            ("fit_ribbon_pieces", "allocate_ribbon_cuts"),
            (
                "Find an unjoined layout charging each cut; prefer L in A/B/C order.",
                "Try whole pieces on single spools. Earliest A/B/C assignment with L before R wins.",
            ),
            (TICKET, BUNDLE),
        ),
        Tool(
            "audit",
            ("check_ribbon_assignment", "audit_spool_layout"),
            (
                "Check exact L/R choices in A/B/C order against sizes, loss and usable stock.",
                "Validate the supplied three-letter layout without substituting another.",
            ),
            (TICKET, Parameter(("assignment", "spool_letters"))),
        ),
        Tool(
            "compare",
            ("compare_spool_reading", "audit_spool_length"),
            (
                "Compare independent tape cm and the bundle's logged length.",
                "Check one spool's observed usable cm against its record.",
            ),
            (
                BUNDLE,
                Parameter(("spool", "spool_letter")),
                Parameter(("observed_cm", "tape_cm")),
            ),
        ),
    ),
    (
        Task(
            "ticket_specs",
            (
                (
                    User(
                        (
                            "List piece lengths, per-cut loss and assigned bundle on ribbon ticket {ticket}.",
                            "What does {ticket} say to cut, what loss does it state, and which bundle is listed? Don't allocate.",
                            "Read back the dimensions and per-cut allowance on {ticket}, including the bundle ref.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Piece cm: {spec.pieces_cm}; loss per cut: {spec.loss_cm} cm (? = unknown); bundle: {spec.bundle}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "unscoped_stock",
            (
                (
                    User(
                        (
                            "Read usable cm by spool in {bundle}. I have no cut ticket to work from yet.",
                            "For {bundle}, just tell me the usable length on each spool; no pieces have been specified.",
                            "Show me L and R's individual usable lengths in {bundle}. No cutting or reservations.",
                        )
                    ),
                    Call("stock", bundle="{bundle}"),
                    Assistant(
                        (
                            "Usable cm: {result.usable_cm} (? = unmeasured). No cuts planned or held.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "plan_all_pieces",
            (
                (
                    User(
                        (
                            "Can {ticket} fit on its spools without joins? Charge the stated loss on each piece, including the last cut."
                            + TIE,
                            "Preview a whole-piece layout for {ticket} on its assigned bundle, applying ticket loss to every cut. No joins."
                            + TIE,
                            "For {ticket}, find a feasible single-spool-per-piece allocation with the listed loss per cut, or say why you can't."
                            + TIE,
                        )
                    ),
                    READ,
                    Call("plan", ticket="{ticket}", bundle="{spec.bundle}"),
                    Assistant(("{result.finding}. Nothing cut or held.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_layout",
            (
                (
                    User(
                        (
                            "My proposed L/R choices for {ticket} in A, B, C order are {assignment}. Check those cuts with loss, no rewrites.",
                            "Verify my ribbon layout {assignment} for {ticket}: one spool letter per piece, A then B then C. Count all cut losses.",
                            "Someone penciled in {assignment} for {ticket} (spools for A/B/C). Is that exact plan within usable stock after loss?",
                        )
                    ),
                    Call("audit", ticket="{ticket}", assignment="{assignment}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_tape",
            (
                (
                    User(
                        (
                            "I measured {observed} usable cm on spool {spool} in {bundle}. Compare with the log without updating it.",
                            "Does the allocation ledger for {bundle} agree with my tape: spool {spool}, {observed} cm usable?",
                            "Check my independent usable-length note for {bundle}, {spool}: {observed} cm, against the stock record.",
                        )
                    ),
                    Call(
                        "compare",
                        bundle="{bundle}",
                        spool="{spool}",
                        observed_cm="{observed}",
                    ),
                    Assistant(("{result.finding}. No record changed.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("ticket", _ticket),
        ("stock", _stock),
        ("plan", _plan),
        ("audit", _audit),
        ("compare", _compare),
    )
}
