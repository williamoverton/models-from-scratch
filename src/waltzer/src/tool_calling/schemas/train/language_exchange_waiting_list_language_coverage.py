"""Rank eligible wait-list offers against the actual uncovered language seats."""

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
    "French",
    "German",
    "Greek",
    "Hindi",
    "Italian",
    "Japanese",
    "Korean",
    "Polish",
    "Spanish",
    "Turkish",
)
_RULE = "Confirmed and available only. Rank by open seats in offered language (unlisted: zero), most first. Ties: earlier application minute, then lower draw number."


def _fixtures():
    rng = Random(36358)
    masks = [mask for mask in range(8) for _ in range(204)]
    rng.shuffle(masks)
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(masks) * 7))
    sessions, lists = {}, {}
    for mask in masks:
        session, roster, receipt = (f"{next(refs):06X}" for _ in range(3))
        languages = rng.sample(_LANGUAGES, 3)
        demand = {
            language: rng.randrange(0, 5) if mask & 1 else 0 for language in languages
        }
        if mask & 1 and not any(demand.values()):
            demand[rng.choice(languages)] = rng.randrange(1, 5)
        # Mix scarce, plentiful and absent-language offers; do not sort the roster.
        absent = rng.choice(tuple(lang for lang in _LANGUAGES if lang not in demand))
        offers = [
            (language, False) for language in (*rng.choices(languages, k=3), absent)
        ]
        if mask == 3:
            # Seed enough positive fixtures without making the covering offer the winner.
            offers[0] = (
                rng.choice(tuple(lang for lang, seats in demand.items() if seats)),
                True,
            )
        rng.shuffle(offers)
        draws = rng.sample(range(10, 99), 4)
        rows = {}
        for (language, assured), draw in zip(offers, draws):
            candidate = f"{next(refs):06X}"
            confirmed = assured or (bool(mask & 2) and rng.choice((True, True, False)))
            available = assured or rng.choice((True, True, True, False))
            rows[candidate] = {
                "offer": language,
                "confirmed": confirmed,
                "available": available,
                "minute": rng.choice((65, 70, 70, 76)),
                "draw": draw,
            }
        published = demand.copy()
        if mask & 4:
            changed = rng.choice(languages)
            published[changed] = max(0, demand[changed] - 1) if demand[changed] else 1
        sessions[session] = (roster, demand, published, receipt)
        lists[roster] = rows
    return sessions, lists


_SESSIONS, _LISTS = _fixtures()


def _coverage(session):
    roster, demand, _, _ = _SESSIONS[session]
    return {"open_seats": demand, "roster": roster, "policy": _RULE}


def _waitlist(roster):
    rows = list(_LISTS[roster].items())
    # Use a list so result serialization preserves source order instead of sorting by ID.
    return {"entries": [{"id": candidate, **row} for candidate, row in rows]}


def _candidate(roster, candidate):
    return _LISTS[roster][candidate]


def _published(session):
    return {"open_seats": _SESSIONS[session][2]}


def _rank(demand, rows):
    eligible = (
        candidate
        for candidate, row in rows.items()
        if row["confirmed"] and row["available"]
    )
    return sorted(
        eligible,
        key=lambda candidate: (
            -demand.get(rows[candidate]["offer"], 0),
            rows[candidate]["minute"],
            rows[candidate]["draw"],
        ),
    )


def _assign(session, candidate):
    roster, demand, _, receipt = _SESSIONS[session]
    rows = _LISTS[roster]
    rank = _rank(demand, rows)
    if not rank or rank[0] != candidate or not demand.get(rows[candidate]["offer"], 0):
        return {"status": "not held"}
    return {"status": "held", "receipt": receipt}


def _cases(rng, count, *, route=None):
    pool = []
    for session, (roster, demand, published, _) in _SESSIONS.items():
        rows = _LISTS[roster]
        order = _rank(demand, rows)
        scores = {
            candidate: demand.get(rows[candidate]["offer"], 0) for candidate in order
        }
        top = order[0] if order else ""
        decision = "hold" if scores.get(top, 0) else "leave"
        if route is not None and decision != route:
            continue
        diff = next((lang for lang in demand if demand[lang] != published[lang]), None)
        audit = (
            f"{diff}: live {demand[diff]}, published {published[diff]}"
            if diff
            else "all uncovered seat counts match"
        )
        ranking = (
            ", ".join(
                f"{candidate} ({rows[candidate]['offer']}: {scores[candidate]})"
                for candidate in order
            )
            or "no qualifying candidates"
        )
        reason = (
            "No one is both confirmed and available."
            if not order
            else "No qualifying candidate offers a language with open seats."
        )
        intake = "; ".join(
            f"{member} ({row['offer']}, minute {row['minute']}, draw {row['draw']}, "
            f"{'confirmed' if row['confirmed'] else 'unconfirmed'}, "
            f"{'available' if row['available'] else 'unavailable'})"
            for member, row in rows.items()
        )
        pool.append(
            {
                "session": session,
                "roster": roster,
                "candidate": rng.choice(tuple(rows)),
                "top": top,
                "ranked": ranking,
                "reason": reason,
                "audit": audit,
                "intake": intake,
            }
        )
    return rng.sample(pool, count)


SESSION = Parameter(("session", "exchange_ref"))
ROSTER = Parameter(("roster", "waitlist_ref"))
CANDIDATE = Parameter(("candidate", "member_ref"))
COVERAGE = Call("coverage", session="{session}", save_as="plan")
WAITLIST = Call("waitlist", roster="{plan.roster}", save_as="entries")
HOLD = User(
    (
        "For {session}, hold a seat for the top qualifying candidate under the documented coverage policy only if their offered language fills an open need. Otherwise leave the list alone.",
        "Use {session}'s wait-list ranking rules. Reserve a seat for its first qualifying candidate only if that offer covers a language with open seats; if nobody can, don't reserve anything.",
        "Fill one uncovered language seat for {session}: rank eligible offers by the session rules and hold a seat only for the winner with positive coverage. If none qualifies, make no changes.",
    )
)

SIMULATIONS = {
    "coverage": (direct_case, _coverage),
    "waitlist": (direct_case, _waitlist),
    "candidate": (direct_case, _candidate),
    "published": (direct_case, _published),
    "assign": (direct_case, _assign),
}

SCHEMA = Schema(
    id="language_exchange_waiting_list_language_coverage",
    offer_all_tools=True,
    tools=(
        Tool(
            "coverage",
            ("read_open_language_seats", "get_exchange_coverage_plan"),
            (
                "Read live language gaps, ranking policy and roster reference.",
                "Find unmet table demand and current wait-list rules.",
            ),
            (SESSION,),
        ),
        Tool(
            "waitlist",
            ("list_waiting_language_offers", "read_candidate_roster"),
            (
                "Read all candidates' offers, eligibility and tie-break fields.",
                "List wait-list entries in source order, not ranked.",
            ),
            (ROSTER,),
        ),
        Tool(
            "candidate",
            ("preview_waitlist_entry", "inspect_candidate_eligibility"),
            (
                "Read one candidate's recorded offer and eligibility fields.",
                "Preview one roster entry with no seat changes.",
            ),
            (ROSTER, CANDIDATE),
        ),
        Tool(
            "published",
            ("read_published_language_gaps", "get_noticeboard_coverage"),
            (
                "Read the independently published language vacancy counts.",
                "Look up the seat gaps displayed on the noticeboard.",
            ),
            (SESSION,),
        ),
        Tool(
            "assign",
            ("hold_waitlist_seat", "reserve_top_coverage_place"),
            (
                "Hold a seat for the qualifying winner with a positive coverage score.",
                "Record a local seat hold for the specified wait-list candidate.",
            ),
            (SESSION, CANDIDATE),
        ),
    ),
    tasks=(
        Task(
            "hold_covering_offer",
            (
                (
                    HOLD,
                    COVERAGE,
                    WAITLIST,
                    Call("assign", session="{session}", candidate="{top}"),
                    Assistant(
                        (
                            "Held a seat for {top}. Ranked qualifying offers: {ranked}. Receipt {result.receipt}.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="hold"),
        ),
        Task(
            "leave_when_uncovered",
            ((HOLD, COVERAGE, WAITLIST, Assistant(("Nothing held. {reason}",))),),
            partial(_cases, route="leave"),
        ),
        Task(
            "preview_ranking",
            (
                (
                    User(
                        (
                            "Show the qualifying wait-list candidates for {session} in policy order, with the gaps their offered languages cover. Don't hold a seat.",
                            "Rank the eligible people on {session}'s waiting list by its documented rules, including any who score zero. Read-only.",
                            "Preview the ranked qualifying offers for {session}, with open-seat scores. Leave the roster unchanged.",
                        )
                    ),
                    COVERAGE,
                    WAITLIST,
                    Assistant(
                        (
                            "Qualifying order by uncovered seats and policy tiebreaks: {ranked}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_candidate",
            (
                (
                    User(
                        (
                            "Preview {candidate}'s entry on roster {roster}: what's offered, and are they confirmed and available? Don't reserve anything.",
                            "On {roster}, show the qualification fields for {candidate} and their language offer. Not the ranking.",
                            "Read only {candidate}'s offer and readiness on {roster}.",
                        )
                    ),
                    Call("candidate", roster="{roster}", candidate="{candidate}"),
                    Assistant(
                        (
                            "Offer: {result.offer}. Confirmed: {result.confirmed}; available: {result.available}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_intake_order",
            (
                (
                    User(
                        (
                            "Give me the roster rows from {roster} exactly in their current order, not ranked.",
                            "Read roster {roster}'s raw candidate entries, keeping source order and qualification fields. No holds.",
                            "List the recorded offers and tiebreak fields on {roster} without applying the coverage policy.",
                        )
                    ),
                    Call("waitlist", roster="{roster}"),
                    Assistant(("In roster order: {intake}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_noticeboard",
            (
                (
                    User(
                        (
                            "Check the noticeboard counts for {session} against the live coverage plan. Is any language off?",
                            "Compare {session}'s published language gaps with its current open seats, without changing either.",
                            "Verify the published uncovered seats per language for {session} against the live plan.",
                        )
                    ),
                    Call("published", session="{session}", save_as="notice"),
                    COVERAGE,
                    Assistant(("Coverage comparison: {audit}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
