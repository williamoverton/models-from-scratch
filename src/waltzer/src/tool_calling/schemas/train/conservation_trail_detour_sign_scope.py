"""Draft temporary signs for fictional public recreational trails."""

from datetime import date, timedelta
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


_TRAILS = ("Fern Loop", "Quartz Walk", "Alder Bend", "Pond Circuit")


def _scopes():
    rng = Random(26081)
    for number in rng.sample(range(1000, 10000), 960):
        start = date(2027, 3, 1) + timedelta(days=rng.randrange(200))
        end = start + timedelta(days=rng.randrange(1, 15))
        direction = rng.choice(("eastbound", "westbound", "both ways"))
        path = rng.choice(_TRAILS)
        order = {
            "trail": path,
            "direction": direction,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "ref": f"O{rng.randrange(10000, 99999)}",
        }
        walk = {
            "trail": path,
            "direction": direction,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "ref": f"W{rng.randrange(10000, 99999)}",
        }
        check = rng.choice(("match", "match", "trail", "direction", "dates", "unfiled"))
        if check == "trail":
            walk["trail"] = rng.choice(
                tuple(trail for trail in _TRAILS if trail != path)
            )
        elif check == "direction":
            walk["direction"] = rng.choice(
                tuple(
                    d for d in ("eastbound", "westbound", "both ways") if d != direction
                )
            )
        elif check == "dates":
            walk["end"] = (end + timedelta(days=rng.randrange(1, 5))).isoformat()
        elif check == "unfiled":
            walk = {"status": "not filed"}
        drafts = ("no draft", "proof awaiting copy review", "earlier proof archived")
        yield f"S{number}", (order, walk, rng.choice(drafts))


SCOPES = dict(_scopes())


def _order(sign):
    return SCOPES[sign][0]


def _walk(sign):
    return SCOPES[sign][1]


def _draft_status(sign):
    return {"status": SCOPES[sign][2]}


def _copy_style(sign):
    return {
        "heading": "Temporary trail detour",
        "format": "Show direction and inclusive dates",
    }


def _outcome(sign):
    order, walk, _ = SCOPES[sign]
    if "ref" not in walk:
        return "unfiled"
    for field, reason in (
        ("trail", "trail"),
        ("direction", "direction"),
        ("start", "dates"),
        ("end", "dates"),
    ):
        if order[field] != walk[field]:
            return reason
    return "match"


def _draft(sign, order_ref, walk_ref):
    order = _order(sign)
    if _outcome(sign) != "match" or (order_ref, walk_ref) != (
        order["ref"],
        _walk(sign)["ref"],
    ):
        return {"status": "not drafted"}
    return {
        "status": "draft saved",
        "copy": f"{order['trail']}: temporary detour {order['direction']}, "
        f"{order['start']} through {order['end']} inclusive.",
    }


def _cases(rng, count, *, outcomes=None):
    pool = tuple(
        sign for sign in SCOPES if outcomes is None or _outcome(sign) in outcomes
    )
    for sign in rng.choices(pool, k=count):
        yield {"sign": sign}


SIGN = Parameter(("sign", "sign_ref"))
ORDER = Call("order", save_as="order", sign="{sign}")
WALK = Call("walk", save_as="walk", sign="{sign}")
DRAFT = User(
    (
        "Save a draft sign for {sign} only if the sign order and field walk agree on trail, direction and start/end dates. Don't publish it.",
        "Can you draft {sign}? Compare the order with the walk sheet first. Leave it alone if the trail, direction or effective dates aren't confirmed by both.",
        "For {sign}, I authorize a draft, not a posted sign. Use the order's scope only if the walk record confirms the same trail, direction and inclusive dates.",
    )
)


def _draft_task(outcome):
    if outcome == "match":
        tail = (
            Call(
                "draft", sign="{sign}", order_ref="{order.ref}", walk_ref="{walk.ref}"
            ),
            Assistant(("{result.status}: {result.copy} Nothing was posted.",)),
        )
    else:
        reply = {
            "trail": (
                "The order is for {order.trail}, but the walk covers {walk.trail}. "
                "The direction and dates agree, but a walk for a different trail doesn't verify this order. "
                "I didn't save a draft."
            ),
            "direction": (
                "The order says {order.direction}, but the walk says {walk.direction}. "
                "I didn't save a draft because the directions disagree."
            ),
            "dates": (
                "The order runs {order.start} through {order.end}, but the walk records {walk.start} through {walk.end}. "
                "I didn't save a draft because the dates disagree."
            ),
            "unfiled": "No field walk is filed for {sign}. I can't verify the order, so I didn't save a draft.",
        }[outcome]
        tail = (Assistant((reply,)),)
    return Task(
        f"draft_{outcome}",
        ((DRAFT, ORDER, WALK, *tail),),
        partial(_cases, outcomes=(outcome,)),
    )


SCHEMA = Schema(
    id="conservation_trail_detour_sign_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "order",
            ("read_detour_order", "get_sign_order"),
            (
                "Read ordered trail, direction and dates.",
                "Get the sign order and its scope.",
            ),
            (SIGN,),
        ),
        Tool(
            "walk",
            ("read_sign_walk", "get_field_scope"),
            (
                "Read independent field walk scope.",
                "Get the walk sheet's trail, direction and dates.",
            ),
            (SIGN,),
        ),
        Tool(
            "status",
            ("read_sign_draft_status", "get_proof_status"),
            (
                "Read current draft status only.",
                "Check whether a sign proof already exists.",
            ),
            (SIGN,),
        ),
        Tool(
            "style",
            ("read_detour_copy_style", "get_sign_layout_rule"),
            (
                "Read standard detour sign copy rules.",
                "Get heading and date-format guidance.",
            ),
            (SIGN,),
        ),
        Tool(
            "draft",
            ("save_detour_draft", "record_sign_proof"),
            (
                "Save an unpublished draft using matching order and walk refs.",
                "Record draft copy from corroborated scope only.",
            ),
            (
                SIGN,
                Parameter(("order_ref", "work_order")),
                Parameter(("walk_ref", "field_sheet")),
            ),
        ),
    ),
    tasks=(
        *(
            _draft_task(outcome)
            for outcome in ("match", "trail", "direction", "dates", "unfiled")
        ),
        Task(
            "order_scope",
            (
                (
                    User(
                        (
                            "What scope is actually on sign order {sign}?",
                            "I need the ordered direction and effective dates for {sign}, not a field check.",
                            "Just read the order for {sign}. Which trail and direction does it cover, and when?",
                        )
                    ),
                    ORDER,
                    Assistant(
                        (
                            "Order {order.ref}: {order.trail}, {order.direction}, {order.start} through {order.end} inclusive.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"walk_{state}",
                (
                    (
                        User(
                            (
                                "What did the field crew record for sign {sign}? Order details aren't what I'm after.",
                                "Read the walk sheet for {sign}, if there is one. Don't draft anything.",
                                "Can you pull the observed scope for {sign} from the field walk only?",
                            )
                        ),
                        WALK,
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, outcomes=outcomes),
            )
            for state, outcomes, reply in (
                (
                    "filed",
                    ("match", "trail", "direction", "dates"),
                    "Walk {walk.ref}: {walk.trail}, {walk.direction}, {walk.start} through {walk.end} inclusive.",
                ),
                ("missing", ("unfiled",), "There is no field walk on file for {sign}."),
            )
        ),
        Task(
            "unscoped_change",
            (
                (
                    User(
                        (
                            "Something may need changing on {sign}, but I don't have revised wording or dates. Is there a draft already?",
                            "Check whether {sign} has a proof. I haven't signed off on a scope change.",
                            "I'm not sure what to revise on {sign}. Just check its current draft status for me.",
                        )
                    ),
                    Call("status", sign="{sign}"),
                    Assistant(
                        ("Current status: {result.status}. I didn't change the sign.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "layout_rule",
            (
                (
                    User(
                        (
                            "Which heading and date format should the proof for {sign} use? Don't save one.",
                            "What are the copy rules for sign {sign}? I just need the layout guidance.",
                            "For {sign}, remind me how the standard sign displays the detour heading and dates.",
                        )
                    ),
                    Call("style", sign="{sign}"),
                    Assistant(("Use ‘{result.heading}’. {result.format}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "order": (direct_case, _order),
    "walk": (direct_case, _walk),
    "status": (direct_case, _draft_status),
    "style": (direct_case, _copy_style),
    "draft": (direct_case, _draft),
}
