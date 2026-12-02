"""Match fictional exchange garments by exact preimages of rounded measurements."""

from decimal import Decimal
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

_TO_CM = {"cm": Decimal(1), "in": Decimal("2.54")}


def _interval(reading):
    value, unit, increment, ties = reading
    step = Decimal(increment)
    factor = _TO_CM[unit]
    if ties == "even":
        left = right = value / step % 2 == 0
    else:
        left, right = True, False  # Halfway values round upward on the positive scale.
    return (value - step / 2) * factor, (value + step / 2) * factor, left, right


def _number(value):
    return format(value.normalize(), "f")


def _label(interval):
    lo, hi, left, right = interval
    return f"{'[' if left else '('}{_number(lo)},{_number(hi)}{']' if right else ')'}"


def _contains(interval, value):
    lo, hi, left, right = interval
    return (lo < value or left and lo == value) and (
        value < hi or right and hi == value
    )


def _overlap(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return lo < hi or lo == hi and _contains(a, lo) and _contains(b, lo)


def _reading(value):
    center, unit, step, ties = value
    return f"{center} {unit} (step {step}, ties {ties})"


_rng = Random(67148)
_ROWS = {}
_BENCH = {}
_HOLDS = {}
for number, bench_code in zip(
    _rng.sample(range(1000, 9000), 240),
    _rng.sample(range(1000, 9000), 240),
    strict=True,
):
    exchange, bench = f"X{number}", f"B{bench_code}"
    dimension = _rng.choice(("chest", "waist", "hip"))
    unit = _rng.choice(("cm", "in"))
    step = _rng.choice((1, 2))
    center = Decimal(
        _rng.randrange(36, 52, step) if unit == "in" else _rng.randrange(86, 112, step)
    )
    target = (center, unit, step, _rng.choice(("even", "up")))
    other = _rng.choice(("cm", "in"))
    converted = center * _TO_CM[unit] / _TO_CM[other]
    offsets = _rng.choice(((0, 1), (0, 4), (1, -1), (3, 5)))
    garments = {}
    for suffix, offset in zip(_rng.sample(range(11, 99), 2), offsets, strict=True):
        garment = f"G{suffix}"
        candidate_unit = unit if offset == offsets[0] else other
        value = (
            center + offset * step
            if candidate_unit == unit
            else converted.to_integral_value() + offset
        )
        garments[garment] = (
            value,
            candidate_unit,
            step if candidate_unit == unit else 1,
            _rng.choice(("even", "up")),
        )
    _ROWS[exchange] = (dimension, target, garments, bench)
    examined = _rng.choice(tuple(garments))
    reading = garments[examined]
    observed = (
        (reading[0] + Decimal(_rng.choice(("0", "0.5", "-0.5", "1.5")))),
        reading[1],
    )
    _BENCH[bench] = (examined, *observed)
    _HOLDS[exchange] = f"H{_rng.randrange(10000, 99999)}"


def _card(exchange):
    dimension, target, garments, bench = _ROWS[exchange]
    values = "; ".join(f"{key}: {_reading(value)}" for key, value in garments.items())
    return {
        "posted": f"{dimension}: target {_reading(target)}; {values}",
        "bench": bench,
    }


def _match(exchange):
    dimension, target, garments, _ = _ROWS[exchange]
    target_interval = _interval(target)
    candidates = {key: _interval(value) for key, value in garments.items()}
    possible = [
        key for key, value in candidates.items() if _overlap(target_interval, value)
    ]
    values = "; ".join(f"{key} {_label(value)}" for key, value in candidates.items())
    status = (
        f"unique possible: {possible[0]}"
        if len(possible) == 1
        else f"possible: {', '.join(possible) or 'none'}"
    )
    return {
        "bounds": f"{dimension} cm: target {_label(target_interval)}; {values}",
        "status": status,
        "unique": possible[0] if len(possible) == 1 else "",
    }


def _bench(bench):
    garment, value, unit = _BENCH[bench]
    return {"garment": garment, "exact": f"{value} {unit}"}


def _verify(exchange, bench):
    _, _, garments, linked_bench = _ROWS[exchange]
    if bench != linked_bench:
        return {"finding": "Bench record is not linked to this exchange."}
    garment, value, unit = _BENCH[bench]
    bounds = _interval(garments[garment])
    relation = "inside" if _contains(bounds, value * _TO_CM[unit]) else "outside"
    return {
        "finding": f"{garment}: bench {value} {unit} is {relation} posted {_label(bounds)} cm."
    }


def _hold(exchange, garment):
    if not garment or garment != _match(exchange)["unique"]:
        return {"confirmation": "No hold: candidate is not uniquely possible."}
    return {
        "confirmation": f"Held {garment} for {exchange}; slip {_HOLDS[exchange]}. Fit is not guaranteed."
    }


def _cases(rng, count, *, mode="all"):
    eligible = tuple(
        key
        for key in _ROWS
        if mode == "all" or (bool(_match(key)["unique"]) == (mode == "unique"))
    )
    for _ in range(count):
        exchange = rng.choice(eligible)
        yield {"exchange": exchange, "bench": _ROWS[exchange][3]}


def _unique_cases(rng, count):
    return _cases(rng, count, mode="unique")


def _other_cases(rng, count):
    return _cases(rng, count, mode="other")


_CONDITIONAL_HOLD = User(
    (
        "For {exchange}, hold a garment only if it's the only possible measurement match. Otherwise just report the result.",
        "Can you compare {exchange} and reserve its sole possible match, if there is one? Don't hold anything otherwise.",
        "I'd accept a hold for one uniquely possible candidate on {exchange}, but none if the intervals don't narrow it to one.",
    )
)
_EXCHANGE = Parameter(("exchange", "swap_ticket"))
_BENCH_REF = Parameter(("bench", "bench_slip"))
SIMULATIONS = {
    name: (direct_case, function)
    for name, function in (
        ("card", _card),
        ("match", _match),
        ("bench", _bench),
        ("verify", _verify),
        ("hold", _hold),
    )
}

SCHEMA = Schema(
    id="clothing_exchange_measurement_interval_match",
    tools=(
        Tool(
            "card",
            ("read_swap_card", "get_posted_sizes"),
            (
                "Read the source measurements and linked bench slip.",
                "Show reported values, steps and ties on an exchange.",
            ),
            (_EXCHANGE,),
        ),
        Tool(
            "match",
            ("match_size_intervals", "compare_rounded_sizes"),
            (
                "Find possible candidates and exact endpoint bounds in cm.",
                "Compare the target and garment rounding intervals.",
            ),
            (_EXCHANGE,),
        ),
        Tool(
            "bench",
            ("read_bench_size", "get_bench_slip"),
            (
                "Read the independent exact bench measurement.",
                "Show the observed size on a bench slip.",
            ),
            (_BENCH_REF,),
        ),
        Tool(
            "verify",
            ("check_posted_size", "verify_bench_against_post"),
            (
                "Check a linked bench reading against the posted candidate's interval.",
                "Compare an independent bench value with its posted rounding range.",
            ),
            (_EXCHANGE, _BENCH_REF),
        ),
        Tool(
            "hold",
            ("hold_swap_garment", "reserve_exchange_piece"),
            (
                "File a hold for a uniquely possible garment.",
                "Reserve one identified candidate on an exchange.",
            ),
            (_EXCHANGE, Parameter(("garment", "candidate"))),
        ),
    ),
    tasks=(
        Task(
            "read_postings",
            (
                (
                    User(
                        (
                            "Show the original size readings and rounding rules on {exchange}.",
                            "What did they actually write down on {exchange}, units and steps included?",
                            "Pull {exchange}'s size card, not a fit comparison.",
                        )
                    ),
                    Call("card", exchange="{exchange}"),
                    Assistant(("{result.posted}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_candidates",
            (
                (
                    User(
                        (
                            "For {exchange}, list the bounds in cm and say which garments could match.",
                            "Do any candidates overlap the size target on {exchange}? Keep the exact endpoints.",
                            "Check {exchange} for possible matches, not a reservation. Show the intervals in cm.",
                        )
                    ),
                    Call("match", exchange="{exchange}"),
                    Assistant(
                        (
                            "{result.bounds}. {result.status}. A possible match isn't a guaranteed fit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_bench",
            (
                (
                    User(
                        (
                            "What's the exact reading on bench slip {bench}?",
                            "Pull the independent bench measurement from {bench}.",
                            "Which garment was measured on {bench}, and what size did the bench record?",
                        )
                    ),
                    Call("bench", bench="{bench}"),
                    Assistant(("{result.garment}: {result.exact}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_measurement",
            (
                (
                    User(
                        (
                            "For {exchange}, find the linked bench slip and check its measurement against the posted range.",
                            "Does the linked bench measurement agree with the posting for {exchange}? Please verify.",
                            "Look up {exchange}'s bench slip and tell me if the observed size is inside the posted rounding bounds.",
                        )
                    ),
                    Call("card", save_as="card", exchange="{exchange}"),
                    Call("verify", exchange="{exchange}", bench="{card.bench}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_unique",
            (
                (
                    _CONDITIONAL_HOLD,
                    Call("match", save_as="match", exchange="{exchange}"),
                    Call("hold", exchange="{exchange}", garment="{match.unique}"),
                    Assistant(("{result.confirmation}",)),
                ),
            ),
            _unique_cases,
        ),
        Task(
            "hold_withheld",
            (
                (
                    _CONDITIONAL_HOLD,
                    Call("match", exchange="{exchange}"),
                    Assistant(("No hold placed. {result.status}.",)),
                ),
            ),
            _other_cases,
        ),
    ),
    offer_all_tools=True,
)
