"""Compare an amenity outage with scoped alternatives and independently scheduled coverage."""

from datetime import date, timedelta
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


BRANCHES = (
    "no_impact",
    "no_candidate",
    "wrong_scope",
    "access_denied",
    "advertised_gap",
    "calendar_gap",
    "covered",
)


def _time(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _window(start, end):
    return f"{_time(start)}–{_time(end)}"


def _fixtures():
    rng = Random(220815)
    codes = iter(rng.sample(range(10000, 999999), len(BRANCHES) * 224 * 3))
    for branch in BRANCHES:
        for index in range(224):
            booking, notice, candidate = (str(next(codes)) for _ in range(3))
            site, other_site = rng.sample(("Ochre", "Flint", "Iris", "Pine"), 2)
            amenity, other_amenity = rng.sample(
                ("audio booth", "print bench", "photo bay", "craft table"), 2
            )
            day = date(2027, 1, 10) + timedelta(days=rng.randrange(240))
            start = rng.randrange(32, 64) * 15
            end = start + rng.randrange(3, 8) * 15
            off_start = start + rng.choice((-30, -15, 0, 15, 30))
            off_end = end + rng.choice((-15, 0, 15, 30))
            left, right = max(start, off_start), min(end, off_end)
            # Keep an impacted interval at least 15 minutes long before making a near miss.
            if right <= left:
                off_end = end
                right = end
            role = (
                "guest"
                if branch == "access_denied"
                else rng.choice(("guest", "member"))
            )
            reservation = {
                "site": site,
                "amenity": amenity,
                "date": day.isoformat(),
                "slot": _window(start, end),
                "role": role,
                "notice": notice,
            }
            bulletin = {
                "site": site,
                "amenity": amenity,
                "date": day.isoformat(),
                "offline": _window(off_start, off_end),
                "alternative": "none" if branch == "no_candidate" else candidate,
            }
            if branch == "no_impact":
                key = ("site", "amenity", "date", "offline")[index % 4]
                bulletin[key] = {
                    "site": other_site,
                    "amenity": other_amenity,
                    "date": (day + timedelta(days=1)).isoformat(),
                    "offline": _window(end, end + 30)
                    if (index // 4) % 2
                    else _window(start - 30, start),
                }[key]
            public_start = left - rng.choice((0, 15, 30))
            public_end = right + rng.choice((0, 15, 30))
            if branch == "advertised_gap":
                if index % 2:
                    public_start = left + 5
                else:
                    public_end = right - 5
            advertised = {
                "site": site,
                "amenity": amenity,
                "date": day.isoformat(),
                "advertised": _window(public_start, public_end),
            }
            if branch == "wrong_scope":
                key = ("site", "amenity", "date")[index % 3]
                advertised[key] = {
                    "site": other_site,
                    "amenity": other_amenity,
                    "date": (day + timedelta(days=1)).isoformat(),
                }[key]
            admits = (
                "members only"
                if branch == "access_denied" or (role == "member" and index % 2)
                else "guests and members"
            )
            # Operating hours come from the alternative's calendar, not its announcement.
            calendar_start = left - rng.choice((0, 10, 20))
            calendar_end = right + rng.choice((0, 10, 20))
            calendar_day = day
            if branch == "calendar_gap":
                if index % 3 == 0:
                    calendar_day += timedelta(days=1)
                elif index % 3 == 1:
                    calendar_start = left + 5
                else:
                    calendar_end = right - 5
            calendar = {
                "date": calendar_day.isoformat(),
                "open": _window(calendar_start, calendar_end),
            }
            yield (
                booking,
                (
                    branch,
                    reservation,
                    bulletin,
                    advertised,
                    admits,
                    calendar,
                    _window(left, right),
                    notice,
                    candidate,
                ),
            )


BOOKINGS = dict(_fixtures())
NOTICES = {row[7]: row[2] for row in BOOKINGS.values()}
ALTERNATIVES = {row[8]: (row[3], row[4], row[5]) for row in BOOKINGS.values()}


def _booking(booking):
    return BOOKINGS[booking][1]


def _notice(notice):
    return NOTICES[notice]


def _offer(alternative):
    return ALTERNATIVES[alternative][0]


def _access(alternative):
    return {"admits": ALTERNATIVES[alternative][1]}


def _calendar(alternative):
    return ALTERNATIVES[alternative][2]


def _cases(rng, count, *, branch=None):
    pool = [key for key, row in BOOKINGS.items() if branch is None or row[0] == branch]
    for booking in rng.sample(pool, count):
        _, reservation, bulletin, advertised, _, _, impact, notice, candidate = (
            BOOKINGS[booking]
        )
        reason = ""
        if branch in {"no_impact", "wrong_scope"}:
            record = bulletin if branch == "no_impact" else advertised
            reason = next(
                (
                    label
                    for key, label in (
                        ("site", "another site"),
                        ("amenity", "another amenity type"),
                        ("date", "another date"),
                    )
                    if record[key] != reservation[key]
                ),
                "a period outside the booking",
            )
        yield {
            "booking": booking,
            "notice": notice,
            "candidate": candidate,
            "impact": impact,
            "reason": reason,
        }


BOOKING = Call("booking", booking="{booking}", save_as="reservation")
NOTICE = Call("notice", notice="{reservation.notice}", save_as="bulletin")
OFFER = Call("offer", alternative="{bulletin.alternative}", save_as="offer")
ACCESS = Call("access", alternative="{bulletin.alternative}", save_as="eligibility")
CALENDAR = Call("calendar", alternative="{bulletin.alternative}", save_as="calendar")
REVIEW = User(
    (
        "Check whether the notice affects booking {booking}. If it does, can the same-site, same-type alternative cover the whole affected period for me? Verify any eligible offer in its calendar. Read only.",
        "Is {booking} hit by an outage? Only consider an alternative at the same site for the same amenity type, with access for my role and coverage for the full overlap. Confirm a qualifying offer against its calendar.",
        "For {booking}, compare my slot with the outage and check the proposed replacement only if there's overlap. I need a same-site, same-type option I can use for all affected minutes, verified in the calendar. No changes.",
    )
)


def _review(branch):
    trace = (REVIEW, BOOKING, NOTICE)
    if branch == "no_impact":
        reply = (
            "The outage notice covers {reason}, so this booking isn't affected by it."
        )
    elif branch == "no_candidate":
        reply = "Your booking overlaps the outage from {impact}. The notice doesn't propose an alternative."
    else:
        trace += (OFFER,)
        if branch == "wrong_scope":
            reply = "The outage affects {impact}. The proposed alternative covers {reason}, not the requested scope."
        elif branch == "advertised_gap":
            reply = "You need {impact}, but the proposed alternative is advertised for {offer.advertised}. It doesn't cover the full overlap."
        else:
            trace += (ACCESS,)
            if branch == "access_denied":
                reply = "The outage affects {impact}. The proposed alternative admits {eligibility.admits}; your booking is as a {reservation.role}, so it doesn't qualify."
            else:
                trace += (CALENDAR,)
                if branch == "calendar_gap":
                    reply = "The offer covers {impact} on {reservation.date}, but the calendar shows {calendar.open} on {calendar.date}. Full replacement coverage isn't confirmed."
                else:
                    reply = "Alternative {bulletin.alternative} fits your role, site and amenity type. Both its offer and its calendar cover {impact}; nothing was booked or changed."
    return trace + (Assistant((reply,)),)


ALT = Parameter(("alternative", "replacement_ref"))
SCHEMA = Schema(
    "coworking_amenity_outage_alternative_scope",
    (
        Tool(
            "booking",
            ("read_amenity_booking", "booking_slot"),
            (
                "Read booking time, scope, role and notice reference.",
                "Look up an amenity reservation and linked notice.",
            ),
            (Parameter(("booking", "reservation_ref")),),
        ),
        Tool(
            "notice",
            ("read_outage_bulletin", "amenity_offline_notice"),
            (
                "Read dated outage scope and proposed alternative.",
                "Open a timed amenity outage notice.",
            ),
            (Parameter(("notice", "bulletin_ref")),),
        ),
        Tool(
            "offer",
            ("read_alternative_offer", "advertised_replacement"),
            (
                "Read a replacement's advertised hours, site and type.",
                "Find nominal scope and hours for an alternative.",
            ),
            (ALT,),
        ),
        Tool(
            "access",
            ("alternative_eligibility", "replacement_access_rule"),
            (
                "Read the roles admitted by a replacement amenity.",
                "Get the proposed alternative's access rule.",
            ),
            (ALT,),
        ),
        Tool(
            "calendar",
            ("read_replacement_calendar", "alternative_open_hours"),
            (
                "Read calendar coverage independently of the offer.",
                "Check scheduled opening hours for an alternative.",
            ),
            (ALT,),
        ),
    ),
    tuple(
        Task(branch, (_review(branch),), partial(_cases, branch=branch))
        for branch in BRANCHES
    )
    + (
        Task(
            "notice_only",
            (
                (
                    User(
                        (
                            "What does outage bulletin {notice} say? Don't compare it with a booking.",
                            "Give me the notice scope and hours from {notice}, nothing about my reservation.",
                            "Read the outage announcement {notice} and tell me what is offline when.",
                        )
                    ),
                    Call("notice", notice="{notice}", save_as="bulletin"),
                    Assistant(
                        (
                            "{bulletin.amenity} at {bulletin.site}, {bulletin.date}, is listed offline {bulletin.offline}. Proposed alternative: {bulletin.alternative}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "access_only",
            (
                (
                    User(
                        (
                            "Who can use alternative {candidate}? Just check the access rule.",
                            "Read which roles alternative {candidate} admits; don't check hours.",
                            "Is offer {candidate} open to guests or only members? I don't need a booking.",
                        )
                    ),
                    Call("access", alternative="{candidate}", save_as="eligibility"),
                    Assistant(
                        ("Alternative {candidate} admits {eligibility.admits}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hours_only",
            (
                (
                    User(
                        (
                            "What hours are actually in the calendar for replacement {candidate}? No changes.",
                            "Read scheduled opening hours, not the advertisement, for alternative {candidate}.",
                            "Show me the calendar's open interval for {candidate} without booking it.",
                        )
                    ),
                    Call("calendar", alternative="{candidate}", save_as="calendar"),
                    Assistant(
                        (
                            "The calendar shows {calendar.open} on {calendar.date} for alternative {candidate}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("booking", _booking),
        ("notice", _notice),
        ("offer", _offer),
        ("access", _access),
        ("calendar", _calendar),
    )
}
