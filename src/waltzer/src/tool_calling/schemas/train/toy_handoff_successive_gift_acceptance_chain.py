"""Replay item-scoped gift decisions without inferring physical custody."""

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


def _build():
    rng = Random(89027)
    starts, offers, replies, registry, cases = {}, {}, {}, {}, []
    households = ("Alder", "Fern", "Dove", "Moss", "Reed", "Sage", "Lark", "Elm")
    for packet, chain in zip(
        rng.sample(range(1000, 9999), 420), rng.sample(range(1000, 9999), 420)
    ):
        packet, chain = f"G{packet}", f"C{chain}"
        home, first, second, third = rng.sample(households, 4)
        toy, other = rng.sample(("tin boat", "felt hare", "wood car", "hand puppet"), 2)
        day = rng.randrange(1, 19)
        starts[packet] = {"chain": chain, "home": home, "item": toy}
        final_item = rng.choice((toy, toy, toy, toy, other))
        offered = [
            (day, home, first, toy),
            (day + 2, home, second, toy),
            (day + 6, second, third, final_item),
        ]
        last = rng.choice(
            (
                (day + 7, third, "accept", toy),
                (day + 5, third, "accept", toy),
                (day + 7, third, "accept", None),
                (day + 7, third, "accept", other),
                (day + 7, third, "decline", toy),
                (day + 7, first, "accept", toy),
            )
        )
        answered = [
            (day + 1, first, "decline", toy),
            (day + 3, second, "accept", toy),
            last,
        ]
        rng.shuffle(offered)
        rng.shuffle(answered)
        offers[chain] = offered
        replies[chain] = answered
        # The intake book is a separate observation, sometimes stale or blank.
        registry[packet] = rng.choice(
            (second, second, third, third, home, "unrecorded")
        )
        cases.append(dict(packet=packet, chain=chain, toy=toy))
    return starts, offers, replies, registry, cases


STARTS, OFFERS, REPLIES, REGISTRY, CASES = _build()


def _start(packet):
    return STARTS[packet]


def _offers(chain):
    return {
        "rows": "; ".join(
            f"{day}: {giver} to {recipient}, {item}"
            for day, giver, recipient, item in OFFERS[chain]
        )
    }


def _replies(chain):
    return {
        "rows": "; ".join(
            f"{day}: {recipient} {verb}, {item or 'no item named'}"
            for day, recipient, verb, item in REPLIES[chain]
        )
    }


def _replay(chain, item, origin):
    events = [
        (day, "offer", (giver, recipient, toy))
        for day, giver, recipient, toy in OFFERS[chain]
    ]
    events.extend(
        (day, verb, (recipient, toy)) for day, recipient, verb, toy in REPLIES[chain]
    )
    holder = origin
    open_offers = set()
    accepted, declined = [], []
    latest = "no reply"
    for day, action, facts in sorted(events):
        if action == "offer":
            giver, recipient, toy = facts
            if toy == item and giver == holder:
                open_offers.add(recipient)
            continue
        recipient, toy = facts
        if toy is None:
            latest = f"day {day}: reply names no item"
        elif toy != item:
            latest = f"day {day}: reply is for {toy}, not this item"
        elif recipient not in open_offers:
            if any(
                stamp > day
                and addressee == recipient
                and label == item
                and giver == holder
                for stamp, giver, addressee, label in OFFERS[chain]
            ):
                latest = f"day {day}: reply precedes {recipient}'s offer for this item"
            else:
                latest = f"day {day}: no open offer for {recipient} and this item"
        elif action == "decline":
            open_offers.remove(recipient)
            declined.append(recipient)
            latest = f"day {day}: {recipient} declined"
        else:
            open_offers.clear()
            holder = recipient
            accepted.append(recipient)
            latest = f"day {day}: {recipient} accepted"
    return {
        "holder": holder,
        "accepted": " → ".join(accepted) or "none",
        "declined": ", ".join(declined) or "none",
        "last_reply": latest,
    }


def _registry(packet):
    return {"home": REGISTRY[packet]}


def _cases(rng, count):
    for case in rng.sample(CASES, count):
        start = _start(case["packet"])
        replayed = _replay(start["chain"], start["item"], start["home"])["holder"]
        registered = _registry(case["packet"])["home"]
        comparison = (
            "No intake entry to compare."
            if registered == "unrecorded"
            else "They agree."
            if replayed == registered
            else "The records disagree."
        )
        yield dict(case, comparison=comparison)


def _task(key, prompts, calls, answer):
    return Task(key, ((User(prompts), *calls, Assistant((answer,))),), _cases)


PACKET = Parameter(("packet", "gift_ref"))
CHAIN = Parameter(("chain", "chain_ref"))
START = Call("start", packet="{packet}", save_as="source")
REPLAY = Call(
    "replay",
    chain="{source.chain}",
    item="{source.item}",
    origin="{source.home}",
    save_as="history",
)
CHECK = Call("registry", packet="{packet}", save_as="book")
SCHEMA = Schema(
    id="toy_handoff_successive_gift_acceptance_chain",
    tools=(
        Tool(
            "start",
            ("read_origin_card", "find_gift_chain"),
            (
                "Read the original household, exact item, and linked chain.",
                "Look up a gift packet's opening record and chain reference.",
            ),
            (PACKET,),
        ),
        Tool(
            "offers",
            ("read_offer_log", "list_chain_offers"),
            (
                "List dated offers with item, sender and recipient.",
                "Read offer events only, by chain reference.",
            ),
            (CHAIN,),
        ),
        Tool(
            "replies",
            ("read_reply_log", "list_chain_answers"),
            (
                "List dated declines and acceptances as written.",
                "Read raw reply events, including replies with no item.",
            ),
            (CHAIN,),
        ),
        Tool(
            "replay",
            ("replay_gift_chain", "resolve_item_acceptances"),
            (
                "Replay dated offers and exact matching replies from the original household.",
                "Apply item, addressee and time to resolve effective acceptances on a chain.",
            ),
            (
                CHAIN,
                Parameter(("item", "toy_label")),
                Parameter(("origin", "starting_home")),
            ),
        ),
        Tool(
            "registry",
            ("read_intake_household", "check_intake_book"),
            (
                "Read the separately recorded household in the intake book.",
                "Look up the intake book's household for a gift packet.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        _task(
            "origin_only",
            (
                "Who started with the toy in gift packet {packet}, and what's its chain reference?",
                "Read the opening household and chain ID in {packet}; don't replay it.",
                "Give me {packet}'s original household and the linked gift-chain record.",
            ),
            (START,),
            "{source.home} started with the {source.item}; the chain is {source.chain}.",
        ),
        _task(
            "offer_events",
            (
                "Show the dated offers in {chain}, without counting any as accepted.",
                "Read the offer log alone for {chain}, including the addressees.",
                "Who offered which toy to whom and when in chain {chain}?",
            ),
            (Call("offers", chain="{chain}"),),
            "Offers by day: {result.rows}.",
        ),
        _task(
            "reply_events",
            (
                "Read the replies as written on {chain}. Don't fill in unnamed toys.",
                "Which accept or decline replies were logged, on what days, for {chain}?",
                "Show {chain}'s dated responses without deciding which took effect.",
            ),
            (Call("replies", chain="{chain}"),),
            "Replies by day: {result.rows}.",
        ),
        _task(
            "recorded_household",
            (
                "Which household does the intake book show for {packet}?",
                "Read the incoming register for {packet}; I don't need the chain reconstructed.",
                "What's the independent intake-book label on {packet}?",
            ),
            (CHECK,),
            "Intake book: {book.home}.",
        ),
        _task(
            "replay_chain",
            (
                "For {packet}'s {toy}, replay gifts in date order. Who accepted, who declined, and did the last reply apply?",
                "Trace {packet} for the {toy}: use only timely replies for the exact toy and addressee.",
                "Reconstruct effective acceptance and decline for the {toy} in {packet}; explain the last reply.",
            ),
            (START, REPLAY),
            "Accepted in order: {history.accepted}. Declined: {history.declined}. Last reply: {history.last_reply}.",
        ),
        _task(
            "compare_intake",
            (
                "Does the effective gift chain for {packet} agree with intake? No changes or claims about physical delivery.",
                "Cross-check {packet}'s last valid acceptance against the separate intake book; report only.",
                "Compare {packet}'s replayed household with its intake household. Don't reconcile by editing either.",
            ),
            (START, REPLAY, CHECK),
            "Chain: {history.holder}. Intake: {book.home}. {comparison} Neither confirms physical delivery.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("start", _start),
        ("offers", _offers),
        ("replies", _replies),
        ("replay", _replay),
        ("registry", _registry),
    )
}
