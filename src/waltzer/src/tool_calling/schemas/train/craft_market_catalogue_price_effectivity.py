"""Select a price by exact market, product, approval status, and effective day."""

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


def _event(index):
    return f"{('Reed', 'Quay', 'Flint')[index // 1024]} {index % 1024 + 1}"


def _fixtures():
    rng = Random(19862)
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 3072 * 6))
    for index in range(3072):
        event = _event(index)
        other = _event((index + rng.randint(1, 3071)) % 3072)
        product, similar = rng.sample(
            ("KA7", "MK2", "PM4", "KS7", "JP8", "WS3", "NT6", "QB4"), 2
        )
        slot, file, active, prior, venue, sibling = (
            f"{next(refs):x}" for _ in range(6)
        )
        day = rng.randint(10, 23)
        amount, former, alternate, sibling_price = rng.sample(range(12, 55), 4)
        start, end = day - rng.randint(0, 3), day + rng.randint(0, 3)
        if rng.random() < 0.19:
            start, end = rng.choice(((day - 5, day - 1), (day + 1, day + 5)))
        status = rng.choices(("approved", "pending", "void"), (8, 1, 1))[0]
        rows = [
            dict(
                ref=active,
                sku=product if rng.random() < 0.9 else similar,
                market=event if rng.random() < 0.88 else other,
                may=[start, end],
                usd=amount,
                status=status,
            ),
            dict(
                ref=prior,
                sku=product,
                market=event,
                may=[day - 6, day - 1],
                usd=former,
                status="approved",
            ),
            dict(
                ref=venue,
                sku=product,
                market=other,
                may=[day - 1, day + 2],
                usd=alternate,
                status="approved",
            ),
            dict(
                ref=sibling,
                sku=similar,
                market=event,
                may=[day - 2, day + 1],
                usd=sibling_price,
                status="approved",
            ),
        ]
        if rng.random() < 0.09:
            rows[1]["may"][1] = day
        rng.shuffle(rows)
        board = dict(
            usd=rng.choices((amount, former, alternate, None), (5, 3, 1, 1))[0]
        )
        yield event, product, slot, file, day, rows, board


_LINEUP = {}
_SLOTS = {}
_FILES = {}
_BOARDS = {}
_DAYS = {}
for event, product, slot, file, day, rows, board in _fixtures():
    _LINEUP[event, product] = {"slot": slot, "file": file}
    _SLOTS[slot] = (event, product, file)
    _FILES[file] = rows
    _BOARDS[event, product, str(day)] = board
    _DAYS[event, product] = str(day)


def _lineup(event, product):
    return _LINEUP[event, product]


def _approvals(file):
    columns = ("ref", "sku", "market", "may", "usd", "status")
    return {
        "columns": columns,
        "price_rows": [[row[key] for key in columns] for row in _FILES[file]],
    }


def _board(event, product, day):
    return _BOARDS[event, product, day]


def _active(event, product, day, rows):
    return [
        row
        for row in rows
        if row["market"] == event
        and row["sku"] == product
        and row["status"] == "approved"
        and row["may"][0] <= int(day) <= row["may"][1]
    ]


def _preview(slot, day):
    event, product, file = _SLOTS[slot]
    prices = _active(event, product, day, _FILES[file])
    if len(prices) != 1:
        return {"summary": "Ineligible: " + _reason(prices)}
    return {"summary": f"Eligible: ${prices[0]['usd']}"}


def _stage(slot, day, approval):
    event, product, file = _SLOTS[slot]
    prices = _active(event, product, day, _FILES[file])
    if len(prices) != 1 or prices[0]["ref"] != approval:
        return {"blocked": "no unique applicable authorization"}
    return {"draft_usd": prices[0]["usd"]}


def _reason(prices):
    return (
        "no active approved price" if not prices else "multiple active approved prices"
    )


def _cases(rng, count, *, eligible=None):
    candidates = []
    for (event, product), lineup in _LINEUP.items():
        file = lineup["file"]
        rows = _FILES[file]
        day = _DAYS[event, product]
        prices = _active(event, product, day, rows)
        ready = len(prices) == 1
        if eligible is not None and eligible != ready:
            continue
        posted = _board(event, product, day)["usd"]
        live = f"${posted}" if posted is not None else "no price"
        if ready:
            usd = prices[0]["usd"]
            verdict = f"The board shows {live}; the approved price is ${usd}. " + (
                "They match." if posted == usd else "They don't match."
            )
        else:
            verdict = (
                f"The board shows {live}, but I can't validate it: {_reason(prices)}."
            )
        pending = any(
            row["sku"] == product
            and row["market"] == event
            and row["status"] == "pending"
            for row in rows
        )
        candidates.append(
            dict(
                event=event,
                product=product,
                day=day,
                file=file,
                selected=prices[0]["ref"] if ready else None,
                reason=_reason(prices),
                verdict=verdict,
                pending="Yes" if pending else "No",
            )
        )
    return rng.sample(candidates, count)


EVENT = Parameter(("event", "market"))
PRODUCT = Parameter(("product", "sku"))
DAY = Parameter(("day", "may_day"))
FILE = Parameter(("file", "price_book_ref"))
SLOT = Parameter(("slot", "display_slot_ref"))
APPROVAL = Parameter(("approval", "approved_row"))
LOOKUP = Call("lineup", event="{event}", product="{product}", save_as="lineup")
LEDGER = Call("approvals", file="{lineup.file}", save_as="ledger")
DRAFT = User(
    (
        "Stage the display price for {product} at {event} on May {day}, only if exactly one approved price applies that day to that product and market.",
        "Set the price draft for SKU {product} at {event} for May {day}. Do that only with one currently effective approval for those exact details.",
        "For May {day} at {event}, put the approved price for {product} in the draft if there's one clear applicable approval; otherwise leave it alone.",
    )
)


def _stage_trace(eligible):
    if not eligible:
        return (
            DRAFT,
            LOOKUP,
            LEDGER,
            Assistant(
                (
                    "I left the price draft alone: {reason} for that SKU, market and day.",
                )
            ),
        )
    # selected is the matching row in the ledger; row order does not enter selection.
    return (
        DRAFT,
        LOOKUP,
        LEDGER,
        Call("stage", slot="{lineup.slot}", day="{day}", approval="{selected}"),
        Assistant(
            ("Staged ${result.draft_usd} for {product} at {event} on May {day}.",)
        ),
    )


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("lineup", _lineup),
        ("approvals", _approvals),
        ("board", _board),
        ("preview", _preview),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="craft_market_catalogue_price_effectivity",
    tools=(
        Tool(
            "lineup",
            ("price_slot_index", "market_display_listing"),
            (
                "Find the display slot and approval file for an exact market and SKU.",
                "Look up product display and price-book refs at one event.",
            ),
            (EVENT, PRODUCT),
        ),
        Tool(
            "approvals",
            ("price_approval_rows", "catalogue_price_book"),
            (
                "Read SKU, market, approval status, USD, and inclusive May dates.",
                "Open the price ledger: both ends of each May day range apply.",
            ),
            (FILE,),
        ),
        Tool(
            "board",
            ("posted_price_board", "public_label_price"),
            (
                "Read the independently posted price on a May market day.",
                "Read the USD price printed by the event for a SKU and May day.",
            ),
            (EVENT, PRODUCT, DAY),
        ),
        Tool(
            "preview",
            ("preview_display_price", "dry_run_price_draft"),
            (
                "Preview the price or blocker for a slot and May day, no write.",
                "Dry-run the active price selection for a display slot.",
            ),
            (SLOT, DAY),
        ),
        Tool(
            "stage",
            ("stage_display_price", "set_market_price_draft"),
            (
                "Stage only the chosen active approval on a slot's May price draft.",
                "Copy a uniquely applicable approved price into a display draft.",
            ),
            (SLOT, DAY, APPROVAL),
        ),
    ),
    tasks=(
        *(
            Task(f"stage_{ok}", (_stage_trace(ok),), partial(_cases, eligible=ok))
            for ok in (True, False)
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Check the actual price on the {event} board for {product} on May {day} against applicable signed-off pricing, without editing.",
                            "Does the May {day} display at {event} match the approved price for {product}? Read only.",
                            "Compare what the {event} board showed for {product} on May {day} with the one approval that applies, if any.",
                        )
                    ),
                    Call(
                        "board",
                        event="{event}",
                        product="{product}",
                        day="{day}",
                        save_as="board",
                    ),
                    LOOKUP,
                    LEDGER,
                    Assistant(("{verdict}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview the display price for {product} on May {day} at {event}. Don't change the draft.",
                            "Give me a dry run of setting {event}'s price for {product} on May {day}, including any blocker.",
                            "Before I touch the draft for SKU {product} at {event}, what would the price preview show for May {day}?",
                        )
                    ),
                    LOOKUP,
                    Call("preview", slot="{lineup.slot}", day="{day}"),
                    Assistant(("{result.summary}. No draft changed.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pending",
            (
                (
                    User(
                        (
                            "Does price book {file} have a pending entry specifically for {product} at {event}?",
                            "Look in approval file {file} for a pending proposal for SKU {product} at {event}, ignoring other markets and products.",
                            "Can you tell if {file} contains a pending proposal for {event}'s {product}?",
                        )
                    ),
                    Call("approvals", file="{file}"),
                    Assistant(("{pending}. I checked only {product} at {event}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
