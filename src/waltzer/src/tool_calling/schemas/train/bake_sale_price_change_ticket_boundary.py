"""Price historical tickets with inclusive tariff boundaries and uncertain times."""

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


def _minute(clock):
    hours, minutes = map(int, clock.split(":"))
    return 60 * hours + minutes


def _band(tariff, time):
    cut, old, new = tariff.split("/")
    old, new = int(old), int(new)
    if time == "?":
        return tuple(sorted((old, new)))
    start, _, end = time.partition("~")
    end = end or start
    cutoff = _minute(cut)
    if _minute(end) < cutoff:
        return old, old
    if _minute(start) >= cutoff:
        return new, new
    return tuple(sorted((old, new)))


def _show_band(low, high):
    return str(low) if low == high else f"{low}-{high}"


def _quote(tariff, time):
    return {"unit_cents": _show_band(*_band(tariff, time))}


def _revenue(tariff, tickets):
    known = pending = 0
    totals = {0}
    for ticket in tickets.split(","):
        quantity, time = ticket.split("@")
        qty = int(quantity)
        min_rate, max_rate = _band(tariff, time)
        options = {qty * min_rate, qty * max_rate}
        totals = {subtotal + value for subtotal in totals for value in options}
        if min_rate == max_rate:
            known += qty * min_rate
        else:
            pending += 1
    return {
        "known": known,
        "pending": pending,
        "total_range": _show_band(min(totals), max(totals)),
        "attainable": "/".join(map(str, sorted(totals))),
    }


def _audit_times(tickets):
    exact = ranges = blank = 0
    for ticket in tickets.split(","):
        _, time = ticket.split("@")
        if time == "?":
            blank += 1
        elif "~" in time:
            ranges += 1
        else:
            exact += 1
    return {"exact": exact, "ranges": ranges, "blank": blank}


def _read_proceeds(proceeds):
    return {"filed_cents": proceeds}


def _verify(attainable, proceeds):
    if proceeds == "?":
        return {"finding": "no proceeds filed; cannot verify"}
    possible = {int(value) for value in attainable.split("/")}
    if int(proceeds) not in possible:
        finding = "no ticket timing can produce the filed total"
    elif len(possible) == 1:
        finding = "matches the ticket total"
    else:
        finding = "attainable, but uncertain ticket times prevent verification"
    return {"finding": finding}


def _clock(minute):
    return f"{minute // 60}:{minute % 60:02d}"


def _cases(rng, count):
    for _ in range(count):
        cut = rng.choice((rng.randint(600, 614), rng.randint(615, 895)))
        old, new = rng.sample(range(75, 271, 25), 2)
        tariff = f"{_clock(cut)}/{old}/{new}"
        actual_times = [cut - rng.randint(1, 24), cut, cut + rng.randint(1, 24)]
        additional = cut + rng.randint(-12, 12)
        actual_times.append(additional)
        precise = _clock(additional)
        intervals = (
            _clock(additional - 20) + "~" + _clock(additional + 20),
            _clock(additional) + "~" + _clock(additional + 3)
            if additional >= cut
            else _clock(additional - 3) + "~" + _clock(additional),
        )
        recorded = [
            *map(_clock, actual_times[:3]),
            rng.choice((precise, "?", *intervals)),
        ]
        quantities = [rng.randint(1, 6) for _ in actual_times]
        slips = [
            f"{qty}@{time}" for qty, time in zip(quantities, recorded, strict=True)
        ]
        rng.shuffle(slips)
        actual = sum(
            qty * (old if time < cut else new)
            for qty, time in zip(quantities, actual_times, strict=True)
        )
        filings = [
            actual,
            actual,
            actual + rng.randint(1, 4) * 25,
            actual + abs(old - new) * 7,
            "?",
        ]
        if recorded[-1] in ("?", intervals[0]):
            final_qty = quantities[-1]
            fixed = actual - final_qty * (old if additional < cut else new)
            low, high = sorted((fixed + final_qty * old, fixed + final_qty * new))
            filings.append(rng.randint(low + 1, high - 1))
        proceeds = rng.choice(filings)
        yield dict(
            tariff=tariff,
            tickets=",".join(slips),
            proceeds=str(proceeds),
            time=rng.choice(recorded),
        )


def _prompts(*variants, evidence):
    return User(tuple(text + evidence for text in variants))


def _tool(id_, alias, desc, variant, *params):
    return Tool(id_, (id_, alias), (desc, variant), tuple(Parameter(p) for p in params))


TARIFF = " Tariff (cutoff/old cents/new cents): {tariff}; new applies at cutoff."
TICKETS = " Tickets (qty@time): {tickets}."
TIMES = " ~ spans inclusive times; ? means time missing."
PROCEEDS = " Filed proceeds: {proceeds} cents (? = missing)."
RATE = ("tariff", "price_schedule")
ROWS = ("tickets", "ticket_lines")
FILED = ("proceeds", "filed_cents")
PRICE = Call("price_tickets", tariff="{tariff}", tickets="{tickets}")
TOTAL = "Known subtotal {result.known} cents; {result.pending} unresolved ticket(s); total bounds {result.total_range} cents."

SCHEMA = Schema(
    "bake_sale_price_change_ticket_boundary",
    (
        _tool(
            "quote_at_time",
            "historical_unit_rate",
            "Find tariff cents at a time or time interval.",
            "Look up a historical unit price or price bounds.",
            RATE,
            ("time", "ticket_time"),
        ),
        _tool(
            "price_tickets",
            "total_historical_sales",
            "Total tickets, returning subtotal and attainable cents.",
            "Price tickets and list exact totals supported by their times.",
            RATE,
            ROWS,
        ),
        _tool(
            "audit_ticket_times",
            "count_time_evidence",
            "Count exact, interval and missing ticket times.",
            "Inspect ticket time completeness without pricing.",
            ROWS,
        ),
        _tool(
            "read_proceeds",
            "read_cash_record",
            "Read independently filed proceeds, retaining blanks.",
            "Transcribe official cents without estimating revenue.",
            FILED,
        ),
        _tool(
            "check_proceeds",
            "verify_ticket_total",
            "Check filed proceeds against attainable ticket totals.",
            "Test whether a separate filing equals any possible ticket total.",
            ("attainable", "possible_totals"),
            FILED,
        ),
    ),
    (
        Task(
            "unit_rate",
            (
                (
                    _prompts(
                        "What price per item applies at this ticket time?",
                        "Look up the unit tariff for the recorded time.",
                        "Give me the historical unit rate, or its bounds if unclear.",
                        evidence=TARIFF + " Time: {time}." + TIMES,
                    ),
                    Call("quote_at_time", tariff="{tariff}", time="{time}"),
                    Assistant(("Unit rate: {result.unit_cents} cents.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ticket_revenue",
            (
                (
                    _prompts(
                        "Calculate historical revenue; keep unpriceable tickets separate.",
                        "Total the tickets at their own rates, not a single current price.",
                        "What is provably priced, and what range could the full till total be?",
                        evidence=TARIFF + TICKETS + TIMES,
                    ),
                    PRICE,
                    Assistant((TOTAL,)),
                ),
            ),
            _cases,
        ),
        Task(
            "time_audit",
            (
                (
                    _prompts(
                        "How many tickets have exact, ranged or missing times?",
                        "Audit the timestamps, not the money.",
                        "Count tickets by what kind of time was actually recorded; don't fill any blanks.",
                        evidence=TICKETS + TIMES,
                    ),
                    Call("audit_ticket_times", tickets="{tickets}"),
                    Assistant(
                        (
                            "Times: {result.exact} exact, {result.ranges} ranges, {result.blank} missing.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "file_only",
            (
                (
                    _prompts(
                        "What did the proceeds filing actually say? I haven't approved changes.",
                        "Read the filed cents only. Don't close or adjust the till.",
                        "I don't have the evidence to correct the filing; read it back unchanged.",
                        evidence=PROCEEDS,
                    ),
                    Call("read_proceeds", proceeds="{proceeds}"),
                    Assistant(
                        (
                            "The filing says {result.filed_cents} cents (? = missing). Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "proceeds_check",
            (
                (
                    _prompts(
                        "Recalculate ticket revenue and test the independent filing.",
                        "Do the proceeds agree with what these timed tickets support?",
                        "Check if the filed cash is possible at all, and whether ticket times prove that total.",
                        evidence=TARIFF + TICKETS + TIMES + PROCEEDS,
                    ),
                    PRICE,
                    Call(
                        "check_proceeds",
                        save_as="check",
                        attainable="{result.attainable}",
                        proceeds="{proceeds}",
                    ),
                    Assistant((TOTAL + " Filed proceeds: {check.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "quote_at_time": (direct_case, _quote),
    "price_tickets": (direct_case, _revenue),
    "audit_ticket_times": (direct_case, _audit_times),
    "read_proceeds": (direct_case, _read_proceeds),
    "check_proceeds": (direct_case, _verify),
}
