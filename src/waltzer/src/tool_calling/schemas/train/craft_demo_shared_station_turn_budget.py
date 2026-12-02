"""Test sequential craft demos against a shared station reservation."""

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


def _stations():
    rng = Random(13353)
    refs = rng.sample(range(10000, 99999), 500)
    catalog = ("braid", "print", "fold", "stamp", "weave", "bead", "coil")
    for ref in refs:
        demos = rng.sample(catalog, 3)
        lengths = dict(zip(demos, (rng.randint(5, 11) for _ in demos)))
        setup, cleanup = rng.randint(2, 4), rng.randint(2, 5)
        total = setup + sum(lengths.values()) + cleanup
        deadline_demo, shorten_demo = rng.sample(demos, 2)
        budget = total + rng.choice((-5, -3, -1, 0, 0, 2, 4))
        # Clock-card data is independently observed; it need not match the reservation.
        observed = budget + rng.choice((-2, -1, 0, 0, 1, 3))
        yield (
            f"S{ref}",
            {
                "demos": demos,
                "lengths": lengths,
                "setup": setup,
                "cleanup": cleanup,
                "budget": budget,
                "observed": observed,
                "limit_demo": deadline_demo,
                "limit": setup + lengths[deadline_demo] + rng.choice((0, 5, 9, 14, 25)),
                "shorten_demo": shorten_demo,
                "cut": rng.randint(1, 4),
                "signed": bool(rng.randrange(2)),
                "release": f"r{rng.randrange(100, 999)}",
            },
        )


STATIONS = dict(_stations())


def _reservation(station):
    row = STATIONS[station]
    return {"slot": row["budget"], "setup": row["setup"], "cleanup": row["cleanup"]}


def _run_sheet(station):
    row = STATIONS[station]
    return {
        "filed": " > ".join(f"{demo} {row['lengths'][demo]}m" for demo in row["demos"]),
        "constraint": f"{row['limit_demo']} must finish by minute {row['limit']}",
    }


def _release(station):
    row = STATIONS[station]
    if not row["signed"]:
        return {"ref": "none", "terms": "no cut signed"}
    return {
        "ref": row["release"],
        "terms": f"{row['shorten_demo']} may lose exactly {row['cut']}m",
    }


def _preview(station, order_mode, release_ref):
    row = STATIONS[station]
    if order_mode not in ("filed", "any"):
        return {"finding": "Invalid order mode"}
    if release_ref != "none" and (not row["signed"] or release_ref != row["release"]):
        return {"finding": "Invalid signed release reference"}
    full_lengths = row["lengths"]
    orders = (
        (tuple(row["demos"]),)
        if order_mode == "filed"
        else tuple(permutations(row["demos"]))
    )

    def fits(lengths):
        total = row["setup"] + sum(lengths.values()) + row["cleanup"]
        if total > row["budget"]:
            return total, []
        valid = []
        for order in orders:
            finish = row["setup"] + sum(
                lengths[demo] for demo in order[: order.index(row["limit_demo"]) + 1]
            )
            if finish <= row["limit"]:
                valid.append(" > ".join(order))
        return total, valid

    total, valid = fits(full_lengths)
    cut_note = ""
    if not valid and release_ref != "none":
        demo = row["shorten_demo"]
        shorter = full_lengths.copy()
        shorter[demo] -= row["cut"]
        cut_total, shorter_orders = fits(shorter)
        if shorter_orders:
            total, valid = cut_total, shorter_orders
            cut_note = f" with signed {demo} cut of {row['cut']}m"
        else:
            cut_note = (
                f"; signed cut still takes {cut_total}m"
                if cut_total > row["budget"]
                else f"; signed cut still misses the {row['limit_demo']} deadline"
            )
    if valid:
        slack = row["budget"] - total
        timing = "exact fit" if not slack else f"{slack}m spare"
        finding = f"{total}/{row['budget']}m ({timing}){cut_note}: {'; '.join(valid)}"
    elif total > row["budget"]:
        finding = f"No fit: full run {total}/{row['budget']}m{cut_note}"
    else:
        failure = "Filed order misses" if order_mode == "filed" else "No order meets"
        finding = f"{failure} the {row['limit_demo']} deadline{cut_note}"
    return {"finding": finding}


def _clock_check(station, booked_minutes):
    actual = STATIONS[station]["observed"]
    matches = actual == int(booked_minutes)
    return {
        "finding": f"{'Match' if matches else 'Mismatch'}: reservation {booked_minutes}m, floor clock {actual}m"
    }


def _cases(rng, count):
    for station in rng.sample(list(STATIONS), count):
        yield {"station": station}


KEY = Parameter(("station", "reservation_id"))
RESERVATION = Call("reservation", station="{station}", save_as="slot")
RELEASE = Call("release", station="{station}", save_as="consent")

SCHEMA = Schema(
    "craft_demo_shared_station_turn_budget",
    (
        Tool(
            "reservation",
            ("read_station_reservation", "get_booking_minutes"),
            (
                "Read booked minutes and separate setup and cleanup blocks.",
                "Get the booking budget and fixed overheads.",
            ),
            (KEY,),
        ),
        Tool(
            "sheet",
            ("read_run_sheet", "get_demo_timings"),
            (
                "Read filed order, demo lengths and finish deadline.",
                "Inspect nominal demo timings and the timed constraint.",
            ),
            (KEY,),
        ),
        Tool(
            "release",
            ("read_cut_consent", "get_duration_release"),
            (
                "Read signed shortening terms and the usable ref, or 'none' if unsigned.",
                "Check for an authorized cut; unsigned records return reference 'none'.",
            ),
            (KEY,),
        ),
        Tool(
            "preview",
            ("preview_station_budget", "simulate_sequential_demos"),
            (
                "Preview filed or any order with release ref 'none' or a signed release ref.",
                "Calculate fits with one setup and separate cleanup; mode filed or any, release none or signed ref.",
            ),
            (
                KEY,
                Parameter(("order_mode", "sequence_mode")),
                Parameter(("release_ref", "consent_ref")),
            ),
        ),
        Tool(
            "clock",
            ("check_floor_clock", "reconcile_station_minutes"),
            (
                "Compare booked minutes with the independent floor timecard.",
                "Check reservation duration against the clock card.",
            ),
            (KEY, Parameter(("booked_minutes", "reserved_minutes"))),
        ),
    ),
    (
        Task(
            "reservation_only",
            (
                (
                    User(
                        (
                            "For {station}, get the reserved minutes and the setup and cleanup blocks.",
                            "Look up the station time allowance for {station}; don't plan the run.",
                            "What is booked at {station}, counting the fixed setup and cleanup separately?",
                        )
                    ),
                    RESERVATION,
                    Assistant(
                        (
                            "{slot.slot} minutes booked; {slot.setup} for setup and {slot.cleanup} for cleanup.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_sheet",
            (
                (
                    User(
                        (
                            "Read back {station}'s filed demo order, lengths and deadline, not a feasibility estimate.",
                            "What did we put on the run sheet for {station}? Keep the order as filed.",
                            "For {station}, show the ordered demo durations and any timed constraint.",
                        )
                    ),
                    Call("sheet", station="{station}"),
                    Assistant(("{result.filed}. Constraint: {result.constraint}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_fit",
            (
                (
                    User(
                        (
                            "Will {station} fit in filed order at full length? Preview only.",
                            "Check {station} against the booking without resequencing or cutting any demo.",
                            "Dry-run the filed sequence for {station}; I don't have approval for cuts.",
                        )
                    ),
                    Call(
                        "preview",
                        station="{station}",
                        order_mode="filed",
                        release_ref="none",
                    ),
                    Assistant(("{result.finding}. Nothing changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "alternative_orders",
            (
                (
                    User(
                        (
                            "Find all full-length orders that fit {station}, without saving any.",
                            "Try alternate sequences at {station}. Keep every demo at its filed duration.",
                            "Preview any feasible order for {station}, but do not shorten the demos.",
                        )
                    ),
                    Call(
                        "preview",
                        station="{station}",
                        order_mode="any",
                        release_ref="none",
                    ),
                    Assistant(("{result.finding}. No changes made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "conditional_cut_preview",
            (
                (
                    User(
                        (
                            "For {station}, preview feasible orders. If full length won't fit, you may try only the signed cut, if any.",
                            "Try alternate orders for {station}; preview a shorter run only if necessary and only within signed consent.",
                            "Don't save anything for {station}. Keep full lengths if possible; otherwise use recorded shortening consent only.",
                        )
                    ),
                    RELEASE,
                    Call(
                        "preview",
                        station="{station}",
                        order_mode="any",
                        release_ref="{consent.ref}",
                    ),
                    Assistant(("{result.finding}. Preview only.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "clock_verification",
            (
                (
                    User(
                        (
                            "Does {station}'s booked span agree with the floor clock card? Don't adjust either.",
                            "Compare the reservation for {station} with the independently recorded station minutes.",
                            "Verify {station}'s booked minutes against the timekeeper's card, without editing it.",
                        )
                    ),
                    RESERVATION,
                    Call("clock", station="{station}", booked_minutes="{slot.slot}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("reservation", _reservation),
        ("sheet", _run_sheet),
        ("release", _release),
        ("preview", _preview),
        ("clock", _clock_check),
    )
}
