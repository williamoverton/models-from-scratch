"""Assess two linked recreation waitlist places as one offer, never individually."""

from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _offers():
    rng = Random("paired recreation offers")
    pairs = rng.sample(range(10000, 99999), 10000)
    offers = rng.sample(range(10000, 99999), len(pairs))
    rows = {}
    for pair, offer in zip(pairs, offers):
        expiry = 17 * 60 + rng.randrange(45)
        now = expiry + rng.choice((-9, -7, -4, -2, -1, -1, -1, 0, 1, 5))
        replies = []
        for _ in range(2):
            reply = rng.choice(
                (
                    "accepted",
                    "accepted",
                    "accepted",
                    "accepted",
                    "accepted",
                    "declined",
                    "accepted old offer",
                    "no reply",
                )
            )
            early = min(now, expiry) - rng.randint(1, 6)
            time = rng.choice((early, early, early, now))
            replies.append((reply, time))
        first, second = rng.sample(range(1, 25), 2)
        holds = rng.choice(
            (
                (first, second),
                (first, second),
                (first, second),
                (first, second),
                (first, first),
                (first, None),
                (None, second),
            )
        )
        if rng.random() < 0.5:
            holds = holds[::-1]
        # The board is a separately refreshed snapshot and can be out of date.
        board_time = now - rng.choice((0, 0, 0, 1, 3, 7))
        board_holds = rng.choice((holds, holds, holds, (first, second)))
        badge = (
            board_time < expiry
            and all(
                reply == "accepted" and time <= board_time for reply, time in replies
            )
            and len(set(board_holds) - {None}) == 2
        )
        rows[f"WL-{pair}"] = (
            f"OF-{offer}",
            expiry,
            now,
            replies,
            holds,
            "ready" if badge else "blocked",
        )
    return rows


_PAIRS = _offers()
_OFFERS = {row[0]: row for row in _PAIRS.values()}


def _clock(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _minutes(clock):
    return int(clock[:2]) * 60 + int(clock[3:])


def _link(pair, as_of):
    offer, expiry, *_ = _PAIRS[pair]
    return {
        "offer": offer,
        "expiry": _clock(expiry),
        "window": "open" if _minutes(as_of) < expiry else "expired",
    }


def _replies(offer, as_of):
    _, expiry, _, replies, _, _ = _OFFERS[offer]
    valid = 0
    detail = []
    for reply, time in replies:
        if reply == "no reply" or time > _minutes(as_of):
            detail.append("no reply")
        else:
            detail.append(f"{reply} {_clock(time)}")
            valid += reply == "accepted" and time < expiry
    return {"a": detail[0], "b": detail[1], "accepted": str(valid)}


def _holds(offer):
    holds = _OFFERS[offer][4]
    return {
        "a": "none" if holds[0] is None else str(holds[0]),
        "b": "none" if holds[1] is None else str(holds[1]),
        "distinct": str(len(set(holds) - {None})),
    }


def _stage(offer, as_of):
    _, expiry, *_ = _OFFERS[offer]
    if (
        _minutes(as_of) >= expiry
        or _replies(offer, as_of)["accepted"] != "2"
        or _holds(offer)["distinct"] != "2"
    ):
        raise InvalidCombination
    return {"batch": "both places staged together"}


def _compare(window, accepted, distinct, posted):
    expected = (
        "ready" if window == "open" and accepted == distinct == "2" else "blocked"
    )
    return {
        "expected": expected,
        "finding": "agrees with" if posted == expected else "disagrees with",
    }


def _branch(row):
    offer, expiry, now, *_ = row
    accepted = _replies(offer, _clock(now))["accepted"] == "2"
    two_holds = _holds(offer)["distinct"] == "2"
    if now >= expiry:
        return "expired" if accepted and two_holds else "multiple failures"
    if not accepted:
        return "missing acceptance" if two_holds else "multiple failures"
    return "ready" if two_holds else "missing place"


def _cases(state=None):
    candidates = [
        pair for pair, row in _PAIRS.items() if state is None or _branch(row) == state
    ]

    def cases(rng, count):
        for pair in rng.sample(candidates, count):
            offer, _, now, _, _, badge = _PAIRS[pair]
            yield {"pair": pair, "as_of": _clock(now), "offer": offer, "posted": badge}

    return cases


_OFFER = Parameter(("offer", "linked_offer_ref"))
_AS_OF = Parameter(("as_of", "time_local"))
_LINK = Call("link", save_as="link", pair="{pair}", as_of="{as_of}")
_REPLIES = Call("replies", save_as="replies", offer="{link.offer}", as_of="{as_of}")
_HOLDS = Call("holds", save_as="holds", offer="{link.offer}")
_STAGE_REQUEST = User(
    (
        "At {as_of} local, stage both places for {pair} only if the offer is unexpired, both accepted it and both places are held. Never stage one.",
        "Check {pair} as of {as_of} local. If both timely acceptances and two separate holds are in place before expiry, stage them as one batch.",
        "Please stage the pair {pair} at {as_of} local, but only together: the offer must still be live, both people must have accepted it, and two holds must exist.",
    )
)


def _task(name, prompt, calls, answer, state=None):
    return Task(name, ((prompt, *calls, Assistant((answer,))),), _cases(state))


SCHEMA = Schema(
    "recreation_registration_waitlist_linked_places",
    (
        Tool(
            "link",
            ("read_linked_waitlist_offer", "paired_offer_window"),
            (
                "Find a pair's current offer and exclusive local expiry, and check if it is still open.",
                "Look up the joint offer; the window closes at the expiry minute, not after it.",
            ),
            (Parameter(("pair", "linked_waitlist_ref")), _AS_OF),
        ),
        Tool(
            "replies",
            ("read_pair_acceptances", "inspect_linked_replies"),
            (
                "Read both replies as of local time. Count only acceptances of this offer made before expiry.",
                "Find timely current-offer acceptances for both members; prior-offer replies don't count.",
            ),
            (_OFFER, _AS_OF),
        ),
        Tool(
            "holds",
            ("inspect_pair_place_holds", "linked_seat_inventory"),
            (
                "Read the two hold slots and count distinct reserved places; duplicate slots count once.",
                "Check both place holds for a linked offer, without staging either member.",
            ),
            (_OFFER,),
        ),
        Tool(
            "stage",
            ("stage_linked_places", "prepare_joint_waitlist_acceptance"),
            (
                "Stage both places atomically for a live offer with two valid acceptances and two distinct holds.",
                "Prepare one simulated pair batch after both acceptance and hold checks; never stage one entrant.",
            ),
            (_OFFER, _AS_OF),
        ),
        Tool(
            "compare",
            ("check_linked_readiness_badge", "audit_pair_board"),
            (
                "Compare live window, acceptance and place evidence with the independently posted board badge.",
                "Derive pair readiness from live facts and compare it to the supplied ready/blocked label.",
            ),
            (
                Parameter(("window", "offer_window")),
                Parameter(("accepted", "valid_reply_count")),
                Parameter(("distinct", "held_place_count")),
                Parameter(("posted", "board_badge")),
            ),
        ),
    ),
    (
        _task(
            "stage_joint_batch",
            _STAGE_REQUEST,
            (
                _LINK,
                _REPLIES,
                _HOLDS,
                Call("stage", save_as="staged", offer="{link.offer}", as_of="{as_of}"),
            ),
            "Two timely acceptances and two distinct holds before {link.expiry}: {staged.batch}. No individual promotion.",
            "ready",
        ),
        _task(
            "leave_expired_offer",
            _STAGE_REQUEST,
            (_LINK,),
            "The offer closed at {link.expiry} local and was expired at {as_of}. Neither place was staged.",
            "expired",
        ),
        _task(
            "leave_unaccepted_offer",
            _STAGE_REQUEST,
            (_LINK, _REPLIES),
            "Only {replies.accepted} of two timely acceptances for this offer. Neither place was staged.",
            "missing acceptance",
        ),
        _task(
            "leave_incomplete_hold",
            _STAGE_REQUEST,
            (_LINK, _REPLIES, _HOLDS),
            "Both accepted, but only {holds.distinct} distinct place is held. Neither place was staged.",
            "missing place",
        ),
        _task(
            "inspect_expiry_only",
            User(
                (
                    "At {as_of} local, is the current offer for {pair} still open? Don't act on it.",
                    "Look up {pair}'s expiration and tell me the window at {as_of} local.",
                    "For {pair}, just read the offer window as of {as_of} local.",
                )
            ),
            (_LINK,),
            "Offer {link.offer} expires at {link.expiry} local and was {link.window} at {as_of}.",
        ),
        _task(
            "inspect_both_replies",
            User(
                (
                    "Read both responses to {offer} as of {as_of} local, without staging anything.",
                    "Who has actually accepted {offer} by {as_of} local? Check both slots.",
                    "At {as_of} local, what replies are on file for {offer}? Include the valid count.",
                )
            ),
            (Call("replies", save_as="replies", offer="{offer}", as_of="{as_of}"),),
            "First: {replies.a}; second: {replies.b}. Timely current-offer acceptances: {replies.accepted}.",
        ),
        _task(
            "inspect_distinct_holds",
            User(
                (
                    "Check the reserved place slots for {offer}; don't stage them.",
                    "For {offer}, read both holds and count distinct places only.",
                    "Which places does {offer} actually hold? No changes, just inventory.",
                )
            ),
            (Call("holds", save_as="holds", offer="{offer}"),),
            "Hold slots: {holds.a} and {holds.b}; distinct places: {holds.distinct}.",
        ),
        _task(
            "audit_posted_badge",
            User(
                (
                    "The desk board calls {pair} {posted}. Verify that at {as_of} local, but don't stage anything.",
                    "At {as_of} local, see whether {pair}'s live evidence agrees with the board's {posted} label.",
                    "Audit the posted {posted} badge for {pair} as of {as_of} local. Leave both places alone.",
                )
            ),
            (
                _LINK,
                _REPLIES,
                _HOLDS,
                Call(
                    "compare",
                    save_as="audit",
                    window="{link.window}",
                    accepted="{replies.accepted}",
                    distinct="{holds.distinct}",
                    posted="{posted}",
                ),
            ),
            "Live pair status is {audit.expected}; it {audit.finding} the board's {posted} badge. No places staged.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "link": (direct_case, _link),
    "replies": (direct_case, _replies),
    "holds": (direct_case, _holds),
    "stage": (direct_case, _stage),
    "compare": (direct_case, _compare),
}
