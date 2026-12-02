"""Read each consented speaking direction before recording a practice pairing."""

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

_LANGUAGES = (
    "Arabic",
    "Dutch",
    "French",
    "Greek",
    "Italian",
    "Japanese",
    "Korean",
    "Polish",
    "Spanish",
    "Swedish",
    "Turkish",
)


def _fixtures():
    rng = Random(90318)
    patterns = [
        (left, right)
        for left in (False, True)
        for right in (False, True)
        for _ in range(256)
    ]
    rng.shuffle(patterns)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(patterns) * 6))
    pairs, cards = {}, {}
    for left_ok, right_ok in patterns:
        pair, slot, a, b, spare, receipt = (f"{next(refs):06X}" for _ in range(6))
        mode, other_mode = rng.sample(("audio", "video", "in person"), 2)
        x, y, decoy_x, decoy_y = rng.sample(_LANGUAGES, 4)
        records = []
        for person, offer, practice, miss, incoming in (
            (a, x, y, decoy_y, right_ok),
            (b, y, x, decoy_x, left_ok),
        ):
            accepted_language, accepted_mode = (
                (True, True)
                if incoming
                else rng.choice(
                    (
                        (True, False),
                        (False, True),
                        (False, False),
                    )
                )
            )
            records.append(
                {
                    "member": person,
                    "speaks": offer,
                    "practices": practice if accepted_language else miss,
                    "practice_mode": mode if accepted_mode else other_mode,
                }
            )
        rng.shuffle(records)
        cards[slot] = records
        times = rng.sample(
            ("Mon 18:00", "Tue 19:00", "Thu 17:30", "Fri 12:00", "Sat 10:00"), 2
        )
        awaiting = rng.choice((False, True))
        copied = rng.choice((True, True, False))
        ledger_members = [a, b if copied else spare]
        rng.shuffle(ledger_members)
        pairs[pair] = (
            {"cards": slot, "mode": mode, "member_a": a, "member_b": b},
            {
                "member_a": a,
                "time_a": times[0],
                "member_b": b,
                "time_b": times[int(awaiting)],
            },
            {"first": ledger_members[0], "second": ledger_members[1]},
            receipt,
        )
    return pairs, cards


_PAIRS, _CARDS = _fixtures()


def _proposal(pair):
    return _PAIRS[pair][0]


def _profiles(cards):
    a, b = _CARDS[cards]
    return {"first": a, "second": b}


def _times(pair):
    return _PAIRS[pair][1]


def _ledger(pair):
    return _PAIRS[pair][2]


def _directions(proposal, records):
    by_member = {record["member"]: record for record in records}
    a, b = by_member[proposal["member_a"]], by_member[proposal["member_b"]]
    return tuple(
        speaker["speaks"] == learner["practices"]
        and proposal["mode"] == learner["practice_mode"]
        for speaker, learner in ((a, b), (b, a))
    )


def _queue(pair, cards):
    proposal, _, _, receipt = _PAIRS[pair]
    if cards != proposal["cards"] or not all(_directions(proposal, _CARDS[cards])):
        return {"status": "not queued"}
    return {"status": "queued", "receipt": receipt}


def _cases(rng, count, *, reciprocal=None):
    pool = []
    for pair, (proposal, _, ledger, _) in _PAIRS.items():
        cards = proposal["cards"]
        ab, ba = _directions(proposal, _CARDS[cards])
        if reciprocal is not None and reciprocal != (ab and ba):
            continue
        pool.append(
            {
                "pair": pair,
                "cards": cards,
                "ab": "fits" if ab else "doesn't fit",
                "ba": "fits" if ba else "doesn't fit",
                "balance": "reciprocal"
                if ab and ba
                else "one-sided"
                if ab or ba
                else "neither direction fits",
                "audit": "agree"
                if {proposal["member_a"], proposal["member_b"]} == set(ledger.values())
                else "disagree",
            }
        )
    return rng.sample(pool, count)


PAIR = Parameter(("pair", "proposal_ref"))
CARDS = Parameter(("cards", "preference_set"))
PROPOSAL = Call("proposal", pair="{pair}", save_as="proposal")
LOOKUP = Call("profiles", cards="{proposal.cards}", save_as="profile")
SUMMARY = "{balance}: {proposal.member_a} speaking to {proposal.member_b} {ab}; the reverse {ba} in {proposal.mode} mode."
QUEUE = User(
    (
        "Queue a practice introduction for {pair} only if both people offer what the other wants to practice in the proposed mode. Otherwise report each direction and leave it alone.",
        "For {pair}, check each speaking direction against the other learner's language and mode. Queue the intro only if both fit; if not, tell me what fits without scheduling anything.",
        "Only put {pair} in the introduction queue if each person's offered language and the proposed mode match their partner's practice preferences. If it isn't reciprocal, report both sides instead.",
    )
)

SIMULATIONS = {
    "proposal": (direct_case, _proposal),
    "profiles": (direct_case, _profiles),
    "times": (direct_case, _times),
    "queue": (direct_case, _queue),
    "ledger": (direct_case, _ledger),
}

SCHEMA = Schema(
    id="language_exchange_conversation_pair_reciprocity",
    offer_all_tools=True,
    tools=(
        Tool(
            "proposal",
            ("read_pair_proposal", "get_exchange_nomination"),
            (
                "Read proposed members, mode, and preference-card reference.",
                "Find the roster and practice mode on a pairing request.",
            ),
            (PAIR,),
        ),
        Tool(
            "profiles",
            ("read_practice_cards", "get_language_preferences"),
            (
                "Read both members' offered language and practice preferences.",
                "Retrieve speaking offers and accepted practice modes.",
            ),
            (CARDS,),
        ),
        Tool(
            "times",
            ("read_pair_availability", "get_member_time_offers"),
            (
                "Read each member's offered meeting time.",
                "Find the latest slot offered by each side.",
            ),
            (PAIR,),
        ),
        Tool(
            "queue",
            ("queue_pair_intro", "record_practice_introduction"),
            (
                "Queue a local introduction using the checked preference cards.",
                "Add a reciprocal practice pairing to the intro queue.",
            ),
            (PAIR, CARDS),
        ),
        Tool(
            "ledger",
            ("read_intro_roster", "get_published_pair_members"),
            (
                "Read member IDs from the independently copied introduction roster.",
                "Look up who appears in the intro ledger.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        Task(
            "queue_reciprocal",
            (
                (
                    QUEUE,
                    PROPOSAL,
                    LOOKUP,
                    Call("queue", pair="{pair}", cards="{proposal.cards}"),
                    Assistant(
                        (
                            "Queued the introduction for {pair}: both directions fit. Receipt {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, reciprocal=True),
        ),
        Task(
            "leave_nonreciprocal",
            (
                (
                    QUEUE,
                    PROPOSAL,
                    LOOKUP,
                    Assistant(
                        (
                            "Nothing queued. {balance}: {proposal.member_a} speaking to {proposal.member_b} {ab}; the reverse {ba} in {proposal.mode} mode.",
                        )
                    ),
                ),
            ),
            partial(_cases, reciprocal=False),
        ),
        Task(
            "assess_pair",
            (
                (
                    User(
                        (
                            "Is {pair} reciprocal, one-sided, or neither when you check the proposed mode? Report each speaking direction; don't queue it.",
                            "For proposal {pair}, who can practice with whom under the stated preferences? Check both directions without adding an intro.",
                            "Tell me whether either or both speaking directions work for {pair} in the proposed mode. Assessment only.",
                        )
                    ),
                    PROPOSAL,
                    LOOKUP,
                    Assistant((SUMMARY,)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_cards",
            (
                (
                    User(
                        (
                            "Show each member's language offer and practice preference on cards {cards}.",
                            "From preference set {cards}, who offers which language, and what do they want to practice and how?",
                            "Pull the raw speaking and practice choices on {cards}, without comparing a proposal.",
                        )
                    ),
                    Call("profiles", cards="{cards}"),
                    Assistant(
                        (
                            "{result.first.member}: offers {result.first.speaks}, practices {result.first.practices} ({result.first.practice_mode}); {result.second.member}: offers {result.second.speaks}, practices {result.second.practices} ({result.second.practice_mode}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_time_offers",
            (
                (
                    User(
                        (
                            "What time did each member offer for {pair}? I only need availability.",
                            "Look up the two proposed meeting times for {pair}, by member.",
                            "For {pair}, read each side's offered slot, not their language preferences.",
                        )
                    ),
                    Call("times", pair="{pair}"),
                    Assistant(
                        (
                            "{result.member_a}: {result.time_a}; {result.member_b}: {result.time_b}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_ledger",
            (
                (
                    User(
                        (
                            "Read the intro roster for {pair} and verify that the IDs match its proposal. Order doesn't matter.",
                            "Does the introduction ledger list the same two members as proposal {pair}? Compare the records without making changes.",
                            "Check the copied intro roster for {pair} against the members on file for its proposal. Ignore order.",
                        )
                    ),
                    Call("ledger", pair="{pair}", save_as="roster"),
                    PROPOSAL,
                    Assistant(
                        (
                            "The records {audit}: the intro roster lists {roster.first} and {roster.second}; the proposal lists {proposal.member_a} and {proposal.member_b}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
