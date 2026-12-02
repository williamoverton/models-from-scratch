"""Draft one fictional volunteer reassignment from shifts, preferences and cover."""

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

OUTCOMES = (
    "ready",
    "touching",
    "no_preference",
    "split_preference",
    "late_cover",
    "unconfirmed_cover",
)
ROLES = (
    "Doors",
    "Programs",
    "Risers",
    "Water",
    "Check-in",
    "Tickets",
    "Greenroom",
    "Wayfinding",
)
NAMES = (
    "Neri Tallen",
    "Suri Derl",
    "Rian Cress",
    "Lark Orren",
    "Miko Bellin",
    "Wynn Dever",
    "Aya Kernil",
    "Rae Nivens",
    "Cato Fenn",
    "Tali Corven",
    "Ena Marden",
    "Tess Brove",
)


def _clock(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _catalog():
    rng = Random(68439)
    outcomes = list(OUTCOMES) * 196
    rng.shuffle(outcomes)
    assignments, prefs, shifts, cover = {}, {}, {}, {}
    ids = rng.sample(range(1000, 10000), len(outcomes) * 3)
    days = rng.sample(range(2200), len(outcomes))
    for i, outcome in enumerate(outcomes):
        card, note, rota = (f"V{n}" for n in ids[3 * i : 3 * i + 3])
        volunteer, first_cover, second_cover = rng.sample(NAMES, 3)
        first, second = rng.sample(ROLES, 2)
        start = rng.randrange(14 * 60, 19 * 60, 5)
        end = start + rng.randrange(25, 66, 5)
        second_start = end if outcome == "touching" else end - rng.randrange(5, 21, 5)
        spans = {
            first: (start, end),
            second: (second_start, second_start + rng.randrange(25, 66, 5)),
        }
        order = [first, second]
        rng.shuffle(order)
        keep, release = rng.sample(order, 2)
        wishes = (
            []
            if outcome == "no_preference"
            else order
            if outcome == "split_preference"
            else [keep]
        )
        day = date(2027, 1, 1) + timedelta(days=days[i])
        assignments[card] = (volunteer, order, rota, note, day)
        prefs[note] = wishes
        shifts[rota] = {role: spans[role] for role in order}
        for role, backup in zip(order, (first_cover, second_cover)):
            start, end = spans[role]
            # Other roles can also have imperfect cover; their data do not govern the requested move.
            state = (
                outcome
                if role == release
                else rng.choice(("ready", "late_cover", "unconfirmed_cover"))
            )
            start += (
                rng.randrange(5, 16, 5)
                if state == "late_cover"
                else -rng.randrange(0, 16, 5)
            )
            cover[card, role] = (
                backup,
                start,
                end + rng.randrange(0, 16, 5),
                state != "unconfirmed_cover",
            )
    return assignments, prefs, shifts, cover


ASSIGNMENTS, PREFS, SHIFTS, COVER = _catalog()


def _assignments(card):
    volunteer, roles, rota, note, day = ASSIGNMENTS[card]
    return {
        "volunteer": volunteer,
        "roles": roles,
        "rota": rota,
        "note": note,
        "day": str(day),
    }


def _shifts(rota):
    return {
        "hours": "; ".join(
            f"{role} {_clock(start)}–{_clock(end)}"
            for role, (start, end) in SHIFTS[rota].items()
        )
    }


def _prefs(note):
    return {"keep_requests": PREFS[note]}


def _cover(card, role):
    backup, start, end, accepted = COVER[card, role]
    return {
        "backup": backup,
        "availability": f"{_clock(start)}–{_clock(end)}",
        "accepted": accepted,
    }


def _overlap(spans):
    intervals = tuple(spans.values())
    return max(start for start, _ in intervals) < min(end for _, end in intervals)


def _coverage(card, role):
    _, _, rota, _, _ = ASSIGNMENTS[card]
    start, end = SHIFTS[rota][role]
    _, available, until, accepted = COVER[card, role]
    if available > start or until < end:
        return "late_cover"
    return "ready" if accepted else "unconfirmed_cover"


def _draft(card, role, backup):
    volunteer, roles, rota, note, _ = ASSIGNMENTS[card]
    wishes = PREFS[note]
    if (
        role not in roles
        or len(wishes) != 1
        or role == wishes[0]
        or not _overlap(SHIFTS[rota])
        or _coverage(card, role) != "ready"
        or COVER[card, role][0] != backup
    ):
        return {"status": "blocked"}
    return {
        "status": "draft only",
        "move": f"{backup} takes {role}; {volunteer} keeps {wishes[0]}",
    }


def _outcome(card):
    _, roles, rota, note, _ = ASSIGNMENTS[card]
    if not _overlap(SHIFTS[rota]):
        return "touching"
    wishes = PREFS[note]
    if not wishes:
        return "no_preference"
    if len(wishes) != 1:
        return "split_preference"
    return _coverage(card, next(role for role in roles if role != wishes[0]))


def _cases(rng, count, *, outcome=None):
    pool = [
        card for card in ASSIGNMENTS if outcome is None or _outcome(card) == outcome
    ]
    for card in rng.sample(pool, count):
        volunteer, roles, rota, note, day = ASSIGNMENTS[card]
        wishes = PREFS[note]
        release = next((role for role in roles if role not in wishes), roles[0])
        yield {
            "card": card,
            "volunteer": volunteer,
            "rota": rota,
            "note": note,
            "release": release,
            "first": roles[0],
            "second": roles[1],
            "day": str(day),
        }


RESOLVE = User(
    (
        "For {volunteer} on {card}, draft cover for only the role they're not keeping if the shifts clash, their preference is clear, and the backup accepted the whole shift. Don't apply it.",
        "Check double booking {card} for {volunteer}. Draft one handoff only for a real overlap with one stated keep-role and confirmed full-shift cover. Leave assignments alone.",
        "Can you draft a single replacement on {card}? Only if {volunteer}'s roles overlap, they clearly chose which to retain, and cover has accepted the full other shift. Don't save it.",
    )
)
FILINGS = Call("assignments", card="{card}", save_as="filing")
TIMES = Call("shifts", rota="{filing.rota}", save_as="times")
WISHES = Call("prefs", note="{filing.note}", save_as="wishes")
BACKUP = Call("cover", card="{card}", role="{release}", save_as="backup_record")
DRAFT = Call("draft", card="{card}", role="{release}", backup="{backup_record.backup}")
ENDINGS = {
    "ready": (
        WISHES,
        BACKUP,
        DRAFT,
        Assistant(("Draft only: {result.move}. No assignments changed.",)),
    ),
    "touching": (
        Assistant(
            (
                "The shifts meet at a boundary but don't overlap. There's nothing to reassign.",
            )
        ),
    ),
    "no_preference": (
        WISHES,
        Assistant(
            (
                "The shifts overlap, but there's no keep request. Which should {volunteer} keep: {first} or {second}? No draft made.",
            )
        ),
    ),
    "split_preference": (
        WISHES,
        Assistant(
            (
                "The shifts overlap and the notes say to keep both roles. Which one does {volunteer} want to retain? No draft made.",
            )
        ),
    ),
    "late_cover": (
        WISHES,
        BACKUP,
        Assistant(
            (
                "{backup_record.backup} starts too late to cover all of {release}. I didn't draft a partial handoff.",
            )
        ),
    ),
    "unconfirmed_cover": (
        WISHES,
        BACKUP,
        Assistant(
            (
                "{backup_record.backup} is available for {release} but hasn't accepted it. I didn't draft a handoff.",
            )
        ),
    ),
}
CARD = Parameter(("card", "assignment_ref"))
ROTA = Parameter(("rota", "schedule_ref"))
NOTE = Parameter(("note", "preference_ref"))
ROLE = Parameter(("role", "duty"))
BACKUP_NAME = Parameter(("backup", "stand_in"))

SCHEMA = Schema(
    id="choir_volunteer_role_conflict_resolution",
    offer_all_tools=True,
    tools=(
        Tool(
            "assignments",
            ("read_volunteer_assignments", "inspect_duty_card"),
            (
                "Read a volunteer's roles and linked records.",
                "Find assigned duties, rota and preference refs.",
            ),
            (CARD,),
        ),
        Tool(
            "shifts",
            ("read_shift_intervals", "lookup_duty_hours"),
            (
                "Read shift windows, ending exclusive.",
                "Show the same-day duty start and end times.",
            ),
            (ROTA,),
        ),
        Tool(
            "prefs",
            ("read_keep_role_notes", "inspect_role_preferences"),
            (
                "Read the participant's current keep requests.",
                "Get unsuperseded preference notes for this pair.",
            ),
            (NOTE,),
        ),
        Tool(
            "cover",
            ("read_role_cover_offer", "lookup_stand_in_window"),
            (
                "Read a backup's availability and acceptance for one duty.",
                "Inspect the offer for a specific role.",
            ),
            (CARD, ROLE),
        ),
        Tool(
            "draft",
            ("draft_duty_reassignment", "preview_volunteer_handoff"),
            (
                "Draft cover for one role only; do not assign it.",
                "Preview the identified stand-in replacing a single duty.",
            ),
            (CARD, ROLE, BACKUP_NAME),
        ),
    ),
    tasks=(
        *(
            Task(
                f"resolve_{outcome}",
                ((RESOLVE, FILINGS, TIMES, *ENDINGS[outcome]),),
                partial(_cases, outcome=outcome),
            )
            for outcome in OUTCOMES
        ),
        Task(
            "inspect_rota",
            (
                (
                    User(
                        (
                            "When are the duties on {day}'s rota {rota}? Don't move anyone.",
                            "Read the shift times for {day} from {rota}, not the preference notes.",
                            "What time windows are listed on {rota} for {day}? Schedule only.",
                        )
                    ),
                    Call("shifts", rota="{rota}"),
                    Assistant(("Shift windows: {result.hours}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_keep_requests",
            (
                (
                    User(
                        (
                            "What roles did {volunteer} ask to keep for {day} in note {note}? Don't move anyone.",
                            "Read {volunteer}'s preference notes {note} for the {day} shift pair.",
                            "List {volunteer}'s keep requests in {note} for {day}; leave both duties unchanged.",
                        )
                    ),
                    Call("prefs", note="{note}"),
                    Assistant(
                        (
                            "Current keep requests (empty means none): {result.keep_requests}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_cover_offer",
            (
                (
                    User(
                        (
                            "On {card}, read the offer to cover {first} on {day}; don't transfer the duty.",
                            "Is the {day} stand-in for {first} on {card} confirmed, and when are they available?",
                            "Show the backup's availability and acceptance for {first} on {day}, card {card}.",
                        )
                    ),
                    Call("cover", card="{card}", role="{first}"),
                    Assistant(
                        (
                            "{result.backup}: {result.availability}; accepted: {result.accepted}. No assignment changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "assignments": (direct_case, _assignments),
    "shifts": (direct_case, _shifts),
    "prefs": (direct_case, _prefs),
    "cover": (direct_case, _cover),
    "draft": (direct_case, _draft),
}
