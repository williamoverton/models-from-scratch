"""Match conversation cards to tables using independent fit and exposure evidence."""

from functools import partial
from itertools import permutations, product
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


TABLES = ("East", "West")
TITLES = {
    "B": "Bicycles",
    "F": "Festivals",
    "G": "Gardens",
    "M": "Markets",
    "P": "Postcards",
    "S": "Songs",
}


def _catalog():
    rng = Random(784629)
    rooms, logs = {}, {}
    keys = rng.sample(range(1000, 9999), 1200)
    for number, ledger in zip(keys[::2], keys[1::2], strict=True):
        cards = tuple(sorted(rng.sample(tuple(TITLES), 3)))
        pairs = tuple(product(TABLES, cards))
        baseline = frozenset(pair for pair in pairs if rng.random() < 0.76)
        declared = baseline.symmetric_difference(
            rng.sample(pairs, rng.choice((0, 0, 0, 1)))
        )
        recent = frozenset(pair for pair in pairs if rng.random() < 0.54)
        walked = baseline.symmetric_difference(
            rng.sample(pairs, rng.choice((0, 0, 1, 2)))
        )
        logs[f"L{ledger}"] = recent
        rooms[f"G{number}"] = (cards, declared, f"L{ledger}", walked)
    return rooms, logs


ROOMS, LOGS = _catalog()


def _sets(pairs):
    return {
        table.lower(): "/".join(sorted(card for slot, card in pairs if slot == table))
        or "none"
        for table in TABLES
    }


def _setup(session):
    _, declared, exposure_log, _ = ROOMS[session]
    return {**_sets(declared), "exposure_log": exposure_log}


def _exposures(exposure_log):
    return _sets(LOGS[exposure_log])


def _plans(session, exposure_log):
    cards, declared, log, _ = ROOMS[session]
    if exposure_log != log:
        raise ValueError("Exposure log does not belong to this session")
    recent = LOGS[exposure_log]
    scored = []
    for plan in permutations(cards, len(TABLES)):
        pairs = frozenset(zip(TABLES, plan, strict=True))
        if pairs <= declared:
            scored.append((len(pairs & recent), "/".join(plan)))
    if not scored:
        return None, ()
    minimum = min(repeats for repeats, _ in scored)
    return minimum, tuple(plan for repeats, plan in scored if repeats == minimum)


def _preview(session, exposure_log):
    minimum, plans = _plans(session, exposure_log)
    return {"repeats": minimum, "east_west": ", ".join(plans) or "none"}


def _walk(session):
    return _sets(ROOMS[session][-1])


def _card(session, card):
    _, declared, log, _ = ROOMS[session]
    return {
        "title": TITLES[card],
        "usable_at": "/".join(table for table in TABLES if (table, card) in declared)
        or "neither table",
        "seen_at": "/".join(table for table in TABLES if (table, card) in LOGS[log])
        or "neither table",
    }


def _cases(rng, count, *, outcome=None, agrees=None):
    pool = []
    for session, (cards, declared, log, walked) in ROOMS.items():
        if outcome is not None:
            repeats, plans = _plans(session, log)
            status = (
                "blocked"
                if repeats is None
                else "tied"
                if len(plans) > 1
                else "unique_repeat"
                if repeats
                else "fresh"
            )
            if outcome != status:
                continue
        if agrees is not None and (declared == walked) != agrees:
            continue
        pool.append((session, cards, log))
    for _ in range(count):
        session, cards, log = rng.choice(pool)
        yield {"session": session, "card": rng.choice(cards), "log": log}


SESSION = Parameter(("session", "exchange"))
LOG = Parameter(("exposure_log", "recent_log"))
SETUP = Call("setup", session="{session}", save_as="declared")
PREVIEW = User(
    (
        "Preview {session}: one distinct usable card per table. Minimize recent repeats at the same table and show all best plans; change nothing.",
        "Which card layouts for {session} repeat the fewest recent table exposures? Respect declared fit and use different cards across tables. Preview every tie.",
        "For {session}, list the best preview plans using only usable cards, no duplicate cards, and the fewest same-table repeats. Don't assign anything.",
    )
)
VERIFY = User(
    (
        "Do declared usable cards for {session} match the floor team's walkthrough? Just compare the records.",
        "For {session}, reconcile the fit sheet against the independent table check, but don't update either.",
        "Check whether the walkthrough agrees with the declared fit at both tables in {session}. Read only.",
    )
)

SCHEMA = Schema(
    id="language_exchange_topic_card_exposure_balance",
    tools=(
        Tool(
            "setup",
            ("declared_card_fit", "read_table_card_setup"),
            (
                "Read usable card codes by table and the recent log key.",
                "Fetch declared table fit and exposure ledger reference.",
            ),
            (SESSION,),
        ),
        Tool(
            "exposures",
            ("recent_card_exposures", "read_recent_topics"),
            (
                "List cards recently used at each table.",
                "Read the exposure log, without judging card fit.",
            ),
            (LOG,),
        ),
        Tool(
            "preview",
            ("preview_card_matching", "minimize_repeat_topics"),
            (
                "Find all least-repeat plans assigning distinct usable cards.",
                "Preview minimum same-table repeats given fit and log.",
            ),
            (SESSION, LOG),
        ),
        Tool(
            "walk",
            ("walkthrough_card_fit", "observed_table_fit"),
            (
                "Read the floor team's independently observed fit.",
                "Fetch the table walkthrough rather than declared usability.",
            ),
            (SESSION,),
        ),
        Tool(
            "card",
            ("topic_card_details", "inspect_topic_use"),
            (
                "Read one card's title, declared fit and recent tables.",
                "Look up where a single card fits and where it was used.",
            ),
            (SESSION, Parameter(("card", "card_code"))),
        ),
    ),
    tasks=(
        *(
            Task(
                outcome,
                (
                    (
                        PREVIEW,
                        SETUP,
                        Call(
                            "preview",
                            session="{session}",
                            exposure_log="{declared.exposure_log}",
                        ),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, outcome=outcome),
            )
            for outcome, reply in (
                (
                    "fresh",
                    "The only minimum-repeat plan is {result.east_west} (East/West), with no repeats. Nothing was assigned.",
                ),
                (
                    "unique_repeat",
                    "{result.east_west} (East/West) is the only best plan, with {result.repeats} recent repeat(s). Nothing was assigned.",
                ),
                (
                    "tied",
                    "These East/West plans tie at {result.repeats} repeat(s): {result.east_west}. None was selected.",
                ),
                (
                    "blocked",
                    "No matching gives both tables distinct usable cards, even if repeats are allowed. Nothing was assigned.",
                ),
            )
        ),
        Task(
            "exposure_only",
            (
                (
                    User(
                        (
                            "Which cards were recently used at East and West in {log}? Hold off on planning.",
                            "Just read the recent exposure list for {log}, by table.",
                            "Read {log}: I need the cards already seen at each table, not a fit recommendation.",
                        )
                    ),
                    Call("exposures", exposure_log="{log}"),
                    Assistant(
                        ("Recent exposure: East {result.east}; West {result.west}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "one_card",
            (
                (
                    User(
                        (
                            "For {session}, what is card {card}, where is it usable, and where was it recently used? Don't pick a table.",
                            "Look up just card {card} in {session}: title, declared fit and recent exposures.",
                            "I might reuse {card} in {session}. First tell me its title, usable tables and recent tables; don't place it.",
                        )
                    ),
                    Call("card", session="{session}", card="{card}"),
                    Assistant(
                        (
                            "{result.title}: declared usable at {result.usable_at}; recently seen at {result.seen_at}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"fit_{agrees}",
                (
                    (
                        VERIFY,
                        Call("walk", session="{session}", save_as="observed"),
                        SETUP,
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, agrees=agrees),
            )
            for agrees, reply in (
                (True, "They agree: East {observed.east}; West {observed.west}."),
                (
                    False,
                    "They differ. Declared East {declared.east}, West {declared.west}; walkthrough East {observed.east}, West {observed.west}. Neither was changed.",
                ),
            )
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "setup": (direct_case, _setup),
    "exposures": (direct_case, _exposures),
    "preview": (direct_case, _preview),
    "walk": (direct_case, _walk),
    "card": (direct_case, _card),
}
