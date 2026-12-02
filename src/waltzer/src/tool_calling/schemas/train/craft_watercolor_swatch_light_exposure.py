"""Compare dated watercolor readings without turning unmatched swatches into loss estimates."""

from datetime import date, timedelta
from random import Random

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


def _samples():
    rng = Random(737)
    stock = {}
    lots = ("CP-4", "CP-9", "HP-2", "HP-8", "RP-6", "RP-11")
    sites = (
        "east window",
        "west window behind sheer",
        "daylight cabinet",
        "south window with UV film",
        "north skylight",
        "covered porch",
    )
    cards = rng.sample(range(1 << 24), 864)
    positions = rng.sample(range(len(sites) * 8 * 20), len(cards))
    days = rng.sample(range(len(cards)), len(cards))
    for index, (card, position, offset) in enumerate(
        zip(cards, positions, days, strict=True)
    ):
        start = date(2024, 1, 1) + timedelta(days=offset)
        paper = rng.choice(lots)
        density = rng.randrange(30, 91)
        follow_paper, follow_start = paper, start
        finish = str(start + timedelta(days=rng.randrange(7, 57)))
        change = rng.randrange(-16, 13)
        scenario = index % 9
        if scenario == 0:
            change = rng.randrange(-16, 0)
        elif scenario == 1:
            change = 0
        elif scenario == 2:
            change = rng.randrange(1, 13)
        elif scenario == 3:
            follow_paper = "unknown"
        elif scenario == 4:
            follow_paper = rng.choice([lot for lot in lots if lot != paper])
        elif scenario == 5:
            follow_start -= timedelta(days=rng.randrange(1, 15))
        elif scenario == 6:
            finish = "unknown"
        elif scenario == 7:
            finish = str(start)
        elif scenario == 8:
            finish = str(start - timedelta(days=rng.randrange(1, 15)))
        site, tray = divmod(position, 8 * 20)
        tray, slot = divmod(tray, 20)
        stock[f"W{card:06x}"] = (
            (paper, str(start), density),
            (follow_paper, str(follow_start), finish, density + change),
            f"{sites[site]}, tray {tray + 1}, slot {slot + 1}",
        )
    return stock


STOCK = _samples()


def cases(rng, count):
    for card in rng.sample(tuple(STOCK), count):
        yield {"card": card}


def read_baseline(card):
    paper, day, value = STOCK[card][0]
    return {"paper": paper, "day": day, "density": value}


def read_exposure(card):
    paper, start, day, value = STOCK[card][1]
    return {"paper": paper, "start": start, "day": day, "density": value}


def compare_readings(
    base_paper, base_day, base_value, light_paper, light_start, light_day, light_value
):
    observed = (
        f"Readings retained: {base_value} at baseline, {light_value} at follow-up."
    )
    if light_paper == "unknown":
        return f"Loss unknown: follow-up paper is unidentified. {observed}"
    if base_paper != light_paper:
        return f"Loss unknown: paper lots differ. {observed}"
    if base_day != light_start:
        return f"Loss unknown: baseline date does not match the recorded exposure start. {observed}"
    if light_day == "unknown" or light_day <= light_start:
        return f"Loss unknown: no valid dated follow-up. {observed}"
    days = (date.fromisoformat(light_day) - date.fromisoformat(light_start)).days
    change = int(light_value) - int(base_value)
    if change == 0:
        return f"No measured density change over {days} days."
    direction = "fell" if change < 0 else "rose"
    return f"Density {direction} by {abs(change)} points over {days} days; this does not establish a cause."


def read_placement(card):
    return STOCK[card][2]


def draft_observation(card, paper, start, day, density):
    if (paper, start, day, int(density)) != STOCK[card][1]:
        raise ValueError("draft must preserve the exposure entry")
    return {
        "note": f"{card}: paper {paper}; start {start}; read {day}; density {density}."
    }


CARD = P(("card", "swatch"))
BASE = Call("read_baseline", save_as="base", card="{card}")
LIGHT = Call("read_exposure", save_as="light", card="{card}")

SCHEMA = Schema(
    id="craft_watercolor_swatch_light_exposure",
    tools=(
        Tool(
            "read_baseline",
            ("read_baseline", "before_light"),
            (
                "Read paper lot, date and pre-exposure density.",
                "Get the original swatch measurement and its paper lot.",
            ),
            (CARD,),
        ),
        Tool(
            "read_exposure",
            ("read_exposure", "after_light"),
            (
                "Read follow-up density, paper lot, exposure start and reading date.",
                "Get the recorded follow-up, including unknown dates or paper.",
            ),
            (CARD,),
        ),
        Tool(
            "compare_readings",
            ("compare_readings", "assess_density_change"),
            (
                "Compare density only for matching paper lots and exposure dates.",
                "Check dated baseline and follow-up for comparable density change.",
            ),
            (
                P(("base_paper", "before_lot")),
                P(("base_day", "before_date")),
                P(("base_value", "before_density")),
                P(("light_paper", "after_lot")),
                P(("light_start", "exposure_start")),
                P(("light_day", "after_date")),
                P(("light_value", "after_density")),
            ),
        ),
        Tool(
            "read_placement",
            ("read_placement", "swatch_site"),
            (
                "Read the swatch's exposure location.",
                "Get where the card sat in the light trial.",
            ),
            (CARD,),
        ),
        Tool(
            "draft_observation",
            ("draft_observation", "quote_followup"),
            (
                "Draft an unsaved note preserving the follow-up fields.",
                "Compose an observation note without calculating loss or changing the log.",
            ),
            (
                CARD,
                P(("paper", "lot")),
                P(("start", "exposure_start")),
                P(("day", "reading_date")),
                P(("density", "reading")),
            ),
        ),
    ),
    tasks=(
        Task(
            "baseline",
            (
                (
                    User(
                        (
                            "What was the original paper lot, date and density for {card}?",
                            "Pull up the reading taken before exposure on {card}.",
                            "Show me the starting measurement for {card}, including its lot and date.",
                        )
                    ),
                    BASE,
                    Assistant(("{base.day}: density {base.density} on {base.paper}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "followup",
            (
                (
                    User(
                        (
                            "What is actually in the follow-up entry for {card}?",
                            "Read back the exposure entry for {card}, not a fading estimate.",
                            "Give me the recorded follow-up fields for {card} as they stand.",
                        )
                    ),
                    LIGHT,
                    Assistant(
                        (
                            "Paper {light.paper}; start {light.start}; read {light.day}; density {light.density}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Can we tell how much density {card} lost? Only compare like paper lots and dates.",
                            "Check whether the two readings for {card} support a density change; keep the observations if they don't match.",
                            "For {card}, report the density change if the exposure entries are comparable, or why it's unknown.",
                        )
                    ),
                    BASE,
                    LIGHT,
                    Call(
                        "compare_readings",
                        base_paper="{base.paper}",
                        base_day="{base.day}",
                        base_value="{base.density}",
                        light_paper="{light.paper}",
                        light_start="{light.start}",
                        light_day="{light.day}",
                        light_value="{light.density}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "placement",
            (
                (
                    User(
                        (
                            "Where was card {card} placed for the exposure?",
                            "Look up where {card} sat during the light trial.",
                            "Which spot was assigned to swatch {card} for the test?",
                        )
                    ),
                    Call("read_placement", card="{card}"),
                    Assistant(("Exposure location: {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "preserve",
            (
                (
                    User(
                        (
                            "Draft an unsaved note copying the follow-up fields on {card}. Don't infer a loss.",
                            "Quote the dated exposure observation for {card} in a draft. Keep any unknown fields as entered.",
                            "Make a draft from the raw follow-up for {card}; no edits to the log and no fading claim.",
                        )
                    ),
                    LIGHT,
                    Call(
                        "draft_observation",
                        card="{card}",
                        paper="{light.paper}",
                        start="{light.start}",
                        day="{light.day}",
                        density="{light.density}",
                    ),
                    Assistant(("Draft only: {result.note}",)),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "read_baseline": (direct_case, read_baseline),
    "read_exposure": (direct_case, read_exposure),
    "compare_readings": (direct_case, compare_readings),
    "read_placement": (direct_case, read_placement),
    "draft_observation": (direct_case, draft_observation),
}
