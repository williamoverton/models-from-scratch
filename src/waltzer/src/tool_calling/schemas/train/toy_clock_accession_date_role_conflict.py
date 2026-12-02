"""Keep toy-clock manufacture claims, gifts, and catalog entries distinct."""

from datetime import date, timedelta
from functools import partial
import random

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


def _records():
    rng = random.Random(5917)
    refs = rng.sample(range(10000, 99999), 2400)
    for ref in refs:
        era = rng.randint(1920, 1982)
        dial_role = rng.choice(("made", "made", "patent", "model"))
        shop_role = rng.choice(("production", "production", "production", "drawing"))
        dial_year = era + rng.choice((0, 0, 0, -1, 1))
        shop_year = era + rng.choice((0, 0, 0, -2, 2))
        gift = date(max(dial_year, shop_year), 1, 1) + timedelta(
            days=rng.randint(0, 12500)
        )
        entry = gift + timedelta(days=rng.randint(0, 1200))
        yield (
            f"TC{ref}",
            (
                dial_role,
                dial_year,
                shop_role,
                shop_year,
                gift.isoformat(),
                entry.isoformat(),
            ),
        )


_CLOCKS = dict(_records())


def _dial(clock):
    role, year = _CLOCKS[clock][:2]
    return {"label": role, "year": str(year)}


def _shop(clock):
    role, year = _CLOCKS[clock][2:4]
    return {"event": role, "year": str(year)}


def _gift(clock):
    return {"gift_date": _CLOCKS[clock][4]}


def _catalog(clock):
    return {"entry_date": _CLOCKS[clock][5]}


def _route(dial_role, year, shop_role, shop_year):
    if dial_role != "made" or shop_role != "production":
        return "wrong_role"
    return "file" if year == shop_year else "conflict"


def _file(clock, year):
    dial_role, dial_year, shop_role, shop_year, _, _ = _CLOCKS[clock]
    if (
        year != str(dial_year)
        or _route(dial_role, dial_year, shop_role, shop_year) != "file"
    ):
        return "Not filed: two agreeing manufacture sources required."
    return f"Set manufacture year to {year}; gift and entry dates unchanged."


def _cases(rng, count, *, route=None):
    pool = [
        {"clock": clock}
        for clock, row in _CLOCKS.items()
        if route is None or _route(*row[:4]) == route
    ]
    return rng.sample(pool, count)


CLOCK = Parameter(("clock", "accession"))
YEAR = Parameter(("year", "made_year"))
DIAL = Call("dial", clock="{clock}", save_as="dial")
SHOP = Call("shop", clock="{clock}", save_as="shop")
GIFT = Call("gift", clock="{clock}", save_as="gift")
CATALOG = Call("catalog", clock="{clock}", save_as="catalog")
REVIEW = User(
    (
        "Set {clock}'s manufacture year only if the dial says it was made that year and the workshop confirms production in that same year. Leave gift and entry dates alone.",
        "For {clock}, check the dial and shop log before setting manufacture year. Both must actually date manufacture and agree. Don't change gift or catalog entry dates.",
        "Only enter a manufacture year for {clock} if its dial's made date and the shop production year match. Don't substitute any other dated event.",
    )
)


def _review(route):
    reads = (REVIEW, DIAL, SHOP)
    if route == "wrong_role":
        return (
            *reads,
            Assistant(
                (
                    "Dial: {dial.label} {dial.year}; shop: {shop.event} {shop.year}. At least one source dates something other than manufacture. No change.",
                )
            ),
        )
    if route == "conflict":
        return (
            *reads,
            Assistant(
                (
                    "The dial's made year is {dial.year}; the shop's production year is {shop.year}. They conflict, so I made no change.",
                )
            ),
        )
    return (
        *reads,
        Call("file", clock="{clock}", year="{shop.year}"),
        Assistant(("{result}",)),
    )


SIMULATIONS = {
    "dial": (direct_case, _dial),
    "shop": (direct_case, _shop),
    "gift": (direct_case, _gift),
    "catalog": (direct_case, _catalog),
    "file": (direct_case, _file),
}

SCHEMA = Schema(
    id="toy_clock_accession_date_role_conflict",
    offer_all_tools=True,
    tools=(
        Tool(
            "dial",
            ("read_dial_year", "marked_date"),
            (
                "Read the dial year and what its label dates.",
                "Get the year shown on the dial with its exact date role.",
            ),
            (CLOCK,),
        ),
        Tool(
            "shop",
            ("read_workshop_year", "shop_log_event"),
            (
                "Read the workshop event type and year.",
                "Get the shop log's dated event for this clock.",
            ),
            (CLOCK,),
        ),
        Tool(
            "gift",
            ("read_gift_date", "donation_register"),
            (
                "Read the gift date from the donation record.",
                "Look up the date the gift was documented.",
            ),
            (CLOCK,),
        ),
        Tool(
            "catalog",
            ("read_entry_date", "catalog_creation_date"),
            (
                "Read the date the catalog entry was created.",
                "Get the entry date, not a dated object event.",
            ),
            (CLOCK,),
        ),
        Tool(
            "file",
            ("set_manufacture_year", "save_production_year"),
            (
                "Set only the checked manufacture year.",
                "Record the verified made year separately from other dates.",
            ),
            (CLOCK, YEAR),
        ),
    ),
    tasks=(
        *(
            Task(route, (_review(route),), partial(_cases, route=route))
            for route in ("file", "wrong_role", "conflict")
        ),
        Task(
            "read_dial_claim",
            (
                (
                    User(
                        (
                            "What year is marked on {clock}'s dial, and what does the label date?",
                            "For {clock}, read the dial claim as written, without confirming manufacture.",
                            "Pull the printed year and date label from the dial of {clock}.",
                        )
                    ),
                    DIAL,
                    Assistant(("The dial labels {dial.year} as ‘{dial.label}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_shop_event",
            (
                (
                    User(
                        (
                            "What event and year does the workshop log give for {clock}?",
                            "Get the shop's dated event for {clock}, not the dial marking.",
                            "Read what the workshop recorded for {clock} and the year attached to it.",
                        )
                    ),
                    SHOP,
                    Assistant(("Workshop log: {shop.event}, {shop.year}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_gift_date",
            (
                (
                    User(
                        (
                            "When was {clock} given? Use the gift record, not the catalog entry date.",
                            "Read the documented donation date of {clock}.",
                            "Find the gift date for {clock}; I don't need its manufacture year.",
                        )
                    ),
                    GIFT,
                    Assistant(("Gift date: {gift.gift_date}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_entry_date",
            (
                (
                    User(
                        (
                            "When was {clock}'s catalog entry created? Not when the clock was given.",
                            "Get the catalog creation date for {clock}, not a date from the object.",
                            "Only read the date of entry for {clock}.",
                        )
                    ),
                    CATALOG,
                    Assistant(("Catalog entry date: {catalog.entry_date}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "separate_dates",
            (
                (
                    User(
                        (
                            "For {clock}, give the dial's dated claim, gift date and catalog entry date separately. Don't update anything.",
                            "Read {clock}'s dial label and year, then its gift and entry dates. Keep each source distinct.",
                            "Split the dates for {clock} into what the dial marks, when it was gifted, and when it was entered. Read only.",
                        )
                    ),
                    DIAL,
                    GIFT,
                    CATALOG,
                    Assistant(
                        (
                            "Dial: {dial.label} {dial.year}; gift: {gift.gift_date}; catalog entry: {catalog.entry_date}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
