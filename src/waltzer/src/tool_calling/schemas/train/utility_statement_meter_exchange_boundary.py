"""Use two separate register intervals across a utility meter exchange."""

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


def _fixtures():
    rng = Random(21807)
    for number in rng.sample(range(10000, 99999), 768):
        old, new, other = (f"M-{code}" for code in rng.sample(range(1000, 9999), 3))
        opening, installed = rng.randrange(3200, 20001), rng.randrange(520, 2401)
        old_use, new_use = rng.randrange(60, 401), rng.randrange(60, 491)
        approved, scoped = rng.randrange(8) != 0, rng.randrange(8) != 0
        open_meter = other if rng.randrange(7) == 0 else old
        close_meter = other if rng.randrange(7) == 0 else new
        removal = opening + old_use + rng.choice((0, 0, 0, 0, 0, -430))
        closing = installed + new_use + rng.choice((0, 0, 0, 0, 0, -517))
        actual = rng.randrange(7) != 0
        old_drift, new_drift = rng.choice(
            ((0, 0), (0, 0), (0, 0), (9, 0), (0, 31), (16, 23))
        )
        yield (
            f"EX-{number}",
            (
                old,
                new,
                opening,
                installed,
                open_meter,
                close_meter,
                removal,
                closing,
                approved,
                scoped,
                actual,
                f"{old_use + old_drift}/{new_use + new_drift}",
            ),
        )


EXCHANGES = dict(_fixtures())


def _assignment(exchange):
    old, new, *_, approved, scoped, _, _ = EXCHANGES[exchange]
    return {
        "old": old,
        "new": new,
        "record": "signed" if approved else "unsigned",
        "scope": "this service" if scoped else "other service",
    }


def _endpoints(exchange):
    _, _, opening, _, open_meter, close_meter, _, closing, *_ = EXCHANGES[exchange]
    return {
        "opening": f"{open_meter} at {opening}",
        "closing": f"{close_meter} at {closing}",
    }


def _handoff(exchange):
    old, new, _, installed, _, _, removal, _, _, _, actual, _ = EXCHANGES[exchange]
    return {
        "removed": f"{old} at {removal}",
        "installed": f"{new} at {installed}",
        "install_read": "actual" if actual else "estimated",
    }


def _intervals(exchange):
    (
        old,
        new,
        opening,
        installed,
        open_meter,
        close_meter,
        removal,
        closing,
        approved,
        scoped,
        actual,
        _,
    ) = EXCHANGES[exchange]
    common = []
    if not approved:
        common.append("unsigned exchange")
    if not scoped:
        common.append("exchange is for another service")
    left, right = common.copy(), common.copy()
    if open_meter != old:
        left.append("opening and removal meters differ")
    elif removal < opening:
        left.append("old register fell with no rollover evidence")
    if close_meter != new:
        right.append("install and closing meters differ")
    elif closing < installed:
        right.append("new register fell with no rollover evidence")
    if not actual:
        right.append("installation reading is estimated")
    old_use = "unresolved" if left else str(removal - opening)
    new_use = "unresolved" if right else str(closing - installed)
    old_basis = "; ".join(left) or f"{old}: {removal} minus {opening}"
    new_basis = "; ".join(right) or f"{new}: {closing} minus {installed}"
    total = "unresolved" if left or right else str(int(old_use) + int(new_use))
    return {
        "exchange": exchange,
        "segments": f"{old_use}/{new_use}",
        "total": total,
        "basis": f"Old: {old_basis}. New: {new_basis}.",
    }


def _compare(exchange, segments):
    logged = EXCHANGES[exchange][-1]
    observed = logged.split("/")
    statuses = [
        "not comparable"
        if rebuilt == "unresolved"
        else "matches"
        if rebuilt == log
        else "differs"
        for rebuilt, log in zip(segments.split("/"), observed, strict=True)
    ]
    return {"recorded": logged, "check": "/".join(statuses)}


def _cases(rng, count):
    for exchange in rng.sample(tuple(EXCHANGES), count):
        yield {"exchange": exchange}


EXCHANGE = Parameter(("exchange", "swap_ref"))
SCHEMA = Schema(
    id="utility_statement_meter_exchange_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "assignment",
            ("exchange_meter_assignment", "swap_authority_record"),
            (
                "Read assigned old/new meters and signature and service scope.",
                "Check the meter replacement authorization and assigned serials.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "endpoints",
            ("cycle_endpoint_registers", "bookend_meter_reads"),
            (
                "Read opening/closing meter serials and registers, not exchange reads.",
                "Show the raw register readings at the ends of the billing cycle.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "handoff",
            ("exchange_cutover_registers", "removal_install_reads"),
            (
                "Read register values and serials at the exchange.",
                "Inspect removal and installation readings and installation quality.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "intervals",
            ("rebuild_exchange_usage", "same_meter_intervals"),
            (
                "Calculate supported old/new kWh separately, never subtract across serials.",
                "Rebuild same-meter intervals and flag incomplete evidence.",
            ),
            (EXCHANGE,),
        ),
        Tool(
            "compare",
            ("compare_meter_usage_log", "audit_exchange_intervals"),
            (
                "Compare logged old/new kWh with rebuilt segments; accept 'unresolved' per side.",
                "Read the independent interval log and compare each supported old/new value.",
            ),
            (EXCHANGE, Parameter(("segments", "rebuilt_old_new"))),
        ),
    ),
    tasks=(
        Task(
            "authorized_meters",
            (
                (
                    User(
                        (
                            "Which meters does exchange {exchange} assign, and is the service record signed and in scope?",
                            "For {exchange}, check the authorization record and give the old and new serials.",
                            "Look up scope, signature and assigned meter IDs for {exchange}; no usage calculation.",
                        )
                    ),
                    Call("assignment"),
                    Assistant(
                        (
                            "Old meter {result.old}, new meter {result.new}; {result.record}, for {result.scope}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cycle_bookends",
            (
                (
                    User(
                        (
                            "For {exchange}, show the billing cycle's opening and closing meter IDs and registers.",
                            "Read just the two cycle bookends for {exchange}, not the switch-day readings.",
                            "Find which meter and value were recorded at each cycle endpoint on {exchange}.",
                        )
                    ),
                    Call("endpoints"),
                    Assistant(
                        ("Opening: {result.opening}. Closing: {result.closing}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cutover_evidence",
            (
                (
                    User(
                        (
                            "Read the removal and installation registers and serials on {exchange}. Was installation estimated?",
                            "For {exchange}, show the two readings at the handoff, including install quality.",
                            "Get the cutover slips for {exchange}, not the cycle's opening and closing readings.",
                        )
                    ),
                    Call("handoff"),
                    Assistant(
                        (
                            "Removed: {result.removed}. Installed: {result.installed} ({result.install_read}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "interval_usage",
            (
                (
                    User(
                        (
                            "Compute separate same-meter kWh for {exchange}, and add them only if both are supported.",
                            "Rebuild usage on each side of {exchange}. No cross-meter subtraction or unsupported total.",
                            "Tell me the defensible old/new kWh for {exchange} and whether you can report a full-cycle total.",
                        )
                    ),
                    Call("intervals"),
                    Assistant(
                        (
                            "Old/new kWh: {result.segments}; total: {result.total}. {result.basis}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_intervals",
            (
                (
                    User(
                        (
                            "Read the separate usage log for {exchange} and compare it with any supported register intervals.",
                            "Audit logged old/new kWh on {exchange} without substituting the log for missing reads.",
                            "For {exchange}, show logged kWh and whether each side agrees with a same-meter rebuild.",
                        )
                    ),
                    Call("intervals", save_as="calc"),
                    Call(
                        "compare",
                        exchange="{calc.exchange}",
                        segments="{calc.segments}",
                    ),
                    Assistant(
                        (
                            "Old/new kWh: logged {result.recorded}, rebuilt {calc.segments}; {result.check}. {calc.basis}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("assignment", _assignment),
        ("endpoints", _endpoints),
        ("handoff", _handoff),
        ("intervals", _intervals),
        ("compare", _compare),
    )
}
