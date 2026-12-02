"""Offline chart legend resolution over inclusive signed row intervals."""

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


def _entries(overrides, symbol, row):
    row = int(row)
    for rule in overrides.split(","):
        key, span, meaning = rule.split(":")
        if key != symbol:
            continue
        low, high = (
            None if endpoint == "?" else int(endpoint) for endpoint in span.split("..")
        )
        if (low is not None and row < low) or (high is not None and row > high):
            continue
        # A valid inclusive interval contains each of its known endpoints.
        yield (
            span,
            meaning,
            (low is not None and high is not None) or row in (low, high),
        )


def _baseline(legend, symbol):
    return dict(item.split("=") for item in legend.split(","))[symbol]


def _resolve(legend, overrides, symbol, row):
    known, possible = set(), set()
    for _, meaning, certain in _entries(overrides, symbol, row):
        (known if certain else possible).add(meaning)
    if len(known) > 1:
        return "conflict"
    active = known or {_baseline(legend, symbol)}
    if possible - active:
        return "ambiguous"
    return next(iter(active))


def _single(legend, overrides, symbol, row):
    return {"meaning": _resolve(legend, overrides, symbol, row)}


def _window(legend, overrides, symbol, rows):
    return {
        "meanings": ", ".join(
            f"{row}={_resolve(legend, overrides, symbol, row)}"
            for row in rows.split(",")
        )
    }


def _scope(overrides, symbol, row):
    certain, maybe, meanings = [], [], set()
    for span, meaning, exact in _entries(overrides, symbol, row):
        (certain if exact else maybe).append(f"{span}={meaning}")
        if exact:
            meanings.add(meaning)
    return {
        "active": ",".join(certain) or "-",
        "possible": ",".join(maybe) or "-",
        "conflict": "yes" if len(meanings) > 1 else "no",
    }


def _base(legend, symbol):
    return {"meaning": _baseline(legend, symbol)}


def _verify(computed, transcription):
    return {
        "status": "not verifiable"
        if computed in {"ambiguous", "conflict"}
        else "agree"
        if computed == transcription
        else "disagree"
    }


def _cases(rng, count):
    for _ in range(count):
        symbol, other = rng.sample("ox+#!", 2)
        base, first, second = rng.sample(("knit", "purl", "slip", "hold", "yo"), 3)
        low, high = rng.randint(-5, -1), rng.randint(0, 4)
        start, end = rng.choice(
            (
                (str(high), str(high + 2)),
                ("?", str(high - 1)),
                (str(low + 1), "?"),
                (str(high + 1), str(high + 3)),
            )
        )
        rules = [
            f"{symbol}:{low}..{high}:{first}",
            f"{symbol}:{start}..{end}:{rng.choice((first, second))}",
            f"{other}:{low}..{high}:{second}",
        ]
        rng.shuffle(rules)
        rows = (low - 1, low, high, high + 1)
        targets = rows + tuple(
            int(endpoint) for endpoint in (start, end) if endpoint != "?"
        )
        yield {
            "legend": f"{symbol}={base},{other}={first}",
            "overrides": ",".join(rules),
            "symbol": rng.choice((symbol, symbol, symbol, other)),
            "row": str(rng.choice(targets)),
            "rows": ",".join(map(str, rows)),
            "transcription": rng.choice((base, first, second)),
        }


RULES = "Overrides {overrides} are symbol:inclusive low..high:meaning; ? is an unread endpoint."
CONTEXT = "Base {legend}. " + RULES
RESOLVE = Call(
    "resolve",
    legend="{legend}",
    overrides="{overrides}",
    symbol="{symbol}",
    row="{row}",
)


def _task(id, variants, calls, reply):
    return Task(id, ((User(variants), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "craft_swap_pattern_chart_legend_override_scope",
    (
        Tool(
            "resolve",
            ("resolve_chart_cell", "apply_row_legend"),
            (
                "Resolve a symbol at one signed row using inclusive overrides.",
                "Apply row-scoped legend entries, reporting ambiguity or conflict instead of guessing.",
            ),
            (
                Parameter(("legend", "base")),
                Parameter(("overrides", "row_rules")),
                Parameter(("symbol", "mark")),
                Parameter(("row", "row_number")),
            ),
        ),
        Tool(
            "window",
            ("map_chart_rows", "resolve_legend_slice"),
            (
                "Resolve one symbol at each requested comma-separated row.",
                "Map a row list to meanings, preserving base meanings outside overrides.",
            ),
            (
                Parameter(("legend", "base")),
                Parameter(("overrides", "row_rules")),
                Parameter(("symbol", "mark")),
                Parameter(("rows", "row_list")),
            ),
        ),
        Tool(
            "scope",
            ("inspect_override_scope", "locate_row_overrides"),
            (
                "List which overrides certainly or possibly cover a symbol and row.",
                "Inspect matching intervals without interpreting the base legend.",
            ),
            (
                Parameter(("overrides", "row_rules")),
                Parameter(("symbol", "mark")),
                Parameter(("row", "row_number")),
            ),
        ),
        Tool(
            "base",
            ("read_default_legend", "lookup_base_symbol"),
            (
                "Read one symbol's default meaning without applying overrides.",
                "Look up a mark in the printed base legend.",
            ),
            (Parameter(("legend", "base")), Parameter(("symbol", "mark"))),
        ),
        Tool(
            "verify",
            ("compare_chart_transcription", "audit_row_reading"),
            (
                "Compare a resolved cell with a separate transcription; unresolved cells cannot be verified.",
                "Check computed and independently transcribed meanings for agreement.",
            ),
            (
                Parameter(("computed", "resolved")),
                Parameter(("transcription", "hand_reading")),
            ),
        ),
    ),
    (
        _task(
            "one_row",
            (
                CONTEXT + " What does {symbol} mean at row {row}?",
                "Can I label {symbol} on row {row} confidently? Tell me the reading or what's unresolved. "
                + CONTEXT,
                CONTEXT
                + " Apply the legend to {symbol} at {row}; don't choose between conflicting entries.",
            ),
            (RESOLVE,),
            "Row {row}, {symbol}: {result.meaning}. No chart changes made.",
        ),
        _task(
            "boundary_rows",
            (
                CONTEXT
                + " Map {symbol} at rows {rows}, inside and outside the boundaries.",
                "I need the reading of {symbol} on each of {rows}. Include unaffected rows. "
                + CONTEXT,
                CONTEXT
                + " Check rows {rows} for {symbol} in one pass, with endpoints included.",
            ),
            (
                Call(
                    "window",
                    legend="{legend}",
                    overrides="{overrides}",
                    symbol="{symbol}",
                    rows="{rows}",
                ),
            ),
            "{symbol} by row: {result.meanings}.",
        ),
        _task(
            "scope_only",
            (
                RULES
                + " Which strips certainly or possibly cover {symbol} at row {row}? No final legend reading yet.",
                "Just identify override candidates at {symbol}, row {row}. " + RULES,
                RULES
                + " Audit interval coverage for {symbol} at {row}; list certain and possible scopes separately.",
            ),
            (Call("scope", overrides="{overrides}", symbol="{symbol}", row="{row}"),),
            "In scope: {result.active}; possibly in scope: {result.possible}. Certain meanings conflict: {result.conflict}.",
        ),
        _task(
            "printed_default",
            (
                "The base legend is {legend}. What's printed for {symbol}, before row overrides?",
                "Ignore special rows; look up {symbol} in the base key {legend}.",
                "I only need the default for {symbol}. Printed key: {legend}.",
            ),
            (Call("base", legend="{legend}", symbol="{symbol}"),),
            "The base meaning of {symbol} is {result.meaning}.",
        ),
        _task(
            "independent_read",
            (
                CONTEXT
                + " For {symbol} at row {row}, compare the resolved meaning with my separate transcription: {transcription}.",
                "A second copy reads {transcription} at {symbol}, row {row}. Does the ruling from this key agree? "
                + CONTEXT,
                CONTEXT
                + " Audit the reading {transcription} for {symbol}, row {row}, using these rules.",
            ),
            (
                RESOLVE,
                Call(
                    "verify",
                    computed="{result.meaning}",
                    transcription="{transcription}",
                    save_as="check",
                ),
            ),
            "Legend result: {result.meaning}. Transcription: {transcription}. Check: {check.status}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("resolve", _single),
        ("window", _window),
        ("scope", _scope),
        ("base", _base),
        ("verify", _verify),
    )
}
