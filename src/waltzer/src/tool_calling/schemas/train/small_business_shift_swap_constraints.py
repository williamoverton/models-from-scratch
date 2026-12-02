"""Draft fictional shift-swap handoffs without changing the roster."""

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


SITES = ("Quarry", "Harbor", "Mill", "Juniper")
ROLES = ("keyholder", "cash lead")


def _shift(swap):
    rng = Random(f"swap request {swap}")
    start = rng.choice((8, 9))
    return {
        "day": (date(2027, 1, 1) + timedelta(days=rng.randrange(45))).isoformat(),
        "site": rng.choice(SITES),
        "role": rng.choice(ROLES),
        "partner": f"W{rng.randrange(10000, 99999)}",
        "from": start,
        "split_at": start + 4,
        "to": start + 8,
        "return_leg": "cleared" if rng.randrange(5) else "uncovered",
    }


def _availability(worker, day):
    rng = Random(f"worker calendar {worker} {day}")
    return {
        "credential": rng.choice(ROLES),
        "from": rng.choice((8, 8, 10)),
        "to": rng.choice((12, 13, 17, 18)),
    }


def _policy(site):
    allowed = site in ("Harbor", "Mill")
    return {"split": "allowed" if allowed else "not allowed"}


def _relief(swap):
    rng = Random(f"accepted relief offers {swap}")
    return {
        "worker": f"B{rng.randrange(10000, 99999)}",
        "credential": rng.choice(ROLES),
        "from": rng.choice((12, 13, 14)),
        "to": rng.choice((16, 17, 18)),
    }


def _route(swap):
    shift = _shift(swap)
    if shift["return_leg"] != "cleared":
        return "return_uncovered"
    partner = _availability(shift["partner"], shift["day"])
    if (
        partner["credential"] != shift["role"]
        or partner["from"] > shift["from"]
        or partner["to"] < shift["split_at"]
    ):
        return "partner_unfit"
    if partner["to"] >= shift["to"]:
        return "direct"
    if _policy(shift["site"])["split"] != "allowed":
        return "split_denied"
    relief = _relief(swap)
    if (
        relief["credential"] != shift["role"]
        or relief["from"] > shift["split_at"]
        or relief["to"] < shift["to"]
    ):
        return "relief_unfit"
    return "split"


def _handoff(swap, cover_plan):
    route = _route(swap)
    if route not in ("direct", "split"):
        return {"status": "not drafted"}
    expected = _shift(swap)["partner"]
    if route == "split":
        expected += "+" + _relief(swap)["worker"]
    if cover_plan != expected:
        return {"status": "not drafted"}
    return {"draft": f"H{Random(f'handoff {swap}').randrange(10000, 99999)}"}


def _cases(rng, count, *, route=None):
    for _ in range(count):
        while True:
            swap = f"X{rng.randrange(100000, 999999)}"
            if route is None or _route(swap) == route:
                shift = _shift(swap)
                yield {
                    "swap": swap,
                    "day": shift["day"],
                    "worker": shift["partner"],
                    "site": shift["site"],
                }
                break


SWAP = Parameter(("swap", "request_ref"))
SITE = Parameter(("site", "location"))
ROSTER = Call("shift", swap="{swap}", save_as="shift")
CALENDAR = Call(
    "availability", worker="{shift.partner}", day="{shift.day}", save_as="partner"
)
POLICY = Call("policy", site="{shift.site}", save_as="policy")
RELIEF = Call("relief", swap="{swap}", save_as="relief")
PLAN = User(
    (
        "For {swap}, draft a handoff for a qualified direct swap if possible, otherwise qualified split cover if allowed. The return leg must be cleared. Don't change the roster.",
        "Check swap {swap}. If the return leg is cleared, draft direct cover first or a permitted full split with qualified staff. Leave the actual schedule alone.",
        "I'd like a handoff draft for {swap}, not a roster edit. Prefer direct cover; use a split only if permitted and fully qualified. Require a cleared return leg either way.",
    )
)

SCHEMA = Schema(
    id="small_business_shift_swap_constraints",
    offer_all_tools=True,
    tools=(
        Tool(
            "shift",
            ("read_swap_request", "swap_shift_details"),
            (
                "Read shift hours, role, partner, site and return-leg clearance.",
                "Get the swap's coverage block and reciprocal shift status.",
            ),
            (SWAP,),
        ),
        Tool(
            "availability",
            ("read_worker_coverage", "worker_calendar"),
            (
                "Read verified credential and available hours for that day.",
                "Look up a worker's qualification and daily coverage window.",
            ),
            (Parameter(("worker", "staff_ref")), Parameter(("day", "shift_date"))),
        ),
        Tool(
            "policy",
            ("read_split_rule", "site_coverage_policy"),
            (
                "Read whether a site allows splitting at the listed handoff hour.",
                "Check if the location permits partial coverage joined at the midpoint.",
            ),
            (SITE,),
        ),
        Tool(
            "relief",
            ("read_accepted_relief", "lookup_relief_offer"),
            (
                "Read the relief worker who accepted, with credential and hours.",
                "Get the accepted backup coverage details for the swap.",
            ),
            (SWAP,),
        ),
        Tool(
            "handoff",
            ("draft_swap_handoff", "prepare_staffing_handoff"),
            (
                "Draft only: use one worker ID or primary+relief, in coverage order.",
                "Draft a handoff without editing the roster. Plan is worker or worker+relief.",
            ),
            (SWAP, Parameter(("cover_plan", "covering_workers"))),
        ),
    ),
    tasks=(
        Task(
            "plan_direct",
            (
                (
                    PLAN,
                    ROSTER,
                    CALENDAR,
                    Call("handoff", swap="{swap}", cover_plan="{shift.partner}"),
                    Assistant(
                        (
                            "Draft {result.draft}: {shift.partner} is qualified and available for the full {shift.from}:00–{shift.to}:00 shift. No roster change.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="direct"),
        ),
        Task(
            "plan_split",
            (
                (
                    PLAN,
                    ROSTER,
                    CALENDAR,
                    POLICY,
                    RELIEF,
                    Call(
                        "handoff",
                        swap="{swap}",
                        cover_plan="{shift.partner}+{relief.worker}",
                    ),
                    Assistant(
                        (
                            "Draft {result.draft}: {shift.partner} until {shift.split_at}:00, then {relief.worker} until {shift.to}:00. The split is permitted, both are qualified, and the roster is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="split"),
        ),
        Task(
            "plan_split_denied",
            (
                (
                    PLAN,
                    ROSTER,
                    CALENDAR,
                    POLICY,
                    Assistant(
                        (
                            "{shift.partner} can't cover the full shift, and {shift.site} doesn't allow a split. No handoff draft or roster change.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="split_denied"),
        ),
        Task(
            "plan_relief_unfit",
            (
                (
                    PLAN,
                    ROSTER,
                    CALENDAR,
                    POLICY,
                    RELIEF,
                    Assistant(
                        (
                            "The second block needs a {shift.role} from {shift.split_at}:00 to {shift.to}:00. The relief offer is {relief.credential}, {relief.from}:00–{relief.to}:00, so it doesn't qualify. No draft or change.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="relief_unfit"),
        ),
        Task(
            "plan_partner_unfit",
            (
                (
                    PLAN,
                    ROSTER,
                    CALENDAR,
                    Assistant(
                        (
                            "The first block needs a {shift.role} from {shift.from}:00 through {shift.split_at}:00. {shift.partner} has {partner.credential}, {partner.from}:00–{partner.to}:00, so can't cover it. No draft or change.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="partner_unfit"),
        ),
        Task(
            "plan_return_uncovered",
            (
                (
                    PLAN,
                    ROSTER,
                    Assistant(
                        (
                            "The reciprocal shift is still uncovered. No handoff drafted and no roster change.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="return_uncovered"),
        ),
        Task(
            "read_request",
            (
                (
                    User(
                        (
                            "What location, hours and role are in swap request {swap}? Don't arrange cover.",
                            "Read the original shift details for {swap}: site, time and required role only.",
                            "For {swap}, just tell me where the shift is, its hours and what credential it needs.",
                        )
                    ),
                    ROSTER,
                    Assistant(
                        (
                            "{shift.site}, {shift.from}:00–{shift.to}:00; credential: {shift.role}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_policy",
            (
                (
                    User(
                        (
                            "Does {site} allow shifts to be split at the designated handoff hour?",
                            "Read the split coverage rule at {site}. Don't check any workers yet.",
                            "For {site}, are midpoint coverage splits allowed? Just the policy.",
                        )
                    ),
                    Call("policy", site="{site}"),
                    Assistant(
                        (
                            "At {site}, splitting at the designated handoff hour is {result.split}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_calendar",
            (
                (
                    User(
                        (
                            "Look up {worker}'s credential and available hours on {day}. No swap decision yet.",
                            "What are {worker}'s qualification and coverage window for {day}?",
                            "Read availability for worker {worker} on {day}, including the credential on file.",
                        )
                    ),
                    Call("availability", worker="{worker}", day="{day}"),
                    Assistant(
                        (
                            "{worker} has {result.credential} and is available {result.from}:00–{result.to}:00.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "shift": (direct_case, _shift),
    "availability": (direct_case, _availability),
    "policy": (direct_case, _policy),
    "relief": (direct_case, _relief),
    "handoff": (direct_case, _handoff),
}
