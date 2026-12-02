"""Attribute audio spans to people only when independent evidence agrees."""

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

PEOPLE = ("Ana", "Bo", "Cy", "Dee", "Eli", "Flo", "Gus", "Hal")


def _fixtures():
    rng = Random(92351)
    files = {}
    for _ in range(720):
        book, roster = (f"{rng.getrandbits(44):011x}" for _ in range(2))
        solo, peer = rng.sample(PEOPLE, 2)
        start = rng.randrange(0, 50)
        end = start + rng.randrange(8, 23)
        lower = rng.choice((start, start + 4, end, end + 3))
        upper = lower + rng.randrange(8, 20)
        deck, hand, room, other = rng.sample(
            ("dash", "phone", "TV", "tablet", "speaker", "laptop"), 4
        )
        group = (solo, peer)
        participants = ((solo,), (peer,), group, ())
        solo_checkins = ((solo,), (solo,), (solo,), (peer,), ())
        party_choices = (group, group, *participants)
        keys = rng.sample("ABCDEFGHJK", 4)
        events = [
            (keys[0], deck, start, end, (solo,)),
            (keys[1], hand, lower, upper, (solo,)),
            (
                keys[2],
                room,
                end - 3,
                end + rng.randrange(5, 24),
                rng.choice(party_choices),
            ),
            (
                keys[3],
                other,
                upper - 5,
                upper + rng.randrange(3, 18),
                rng.choice(participants),
            ),
        ]
        checkins = [
            (keys[0], rng.choice(solo_checkins)),
            (keys[1], rng.choice(solo_checkins)),
            (keys[2], rng.choice(party_choices)),
            (keys[3], rng.choice(participants)),
        ]
        rng.shuffle(events)
        rng.shuffle(checkins)
        bookmarks = {person: rng.randrange(20, 130) for person in (solo, peer)}
        files[book] = (
            roster,
            solo,
            peer,
            events,
            checkins,
            bookmarks,
            rng.choice(("Juniper", "Saffron", "Gull", "Aster", "Finch")),
        )
    return files


FILES = _fixtures()
ROSTERS = {row[0]: row[4] for row in FILES.values()}


def _names(people):
    return "+".join(people) or "?"


def _events(book):
    roster, _, _, events, _, _, title = FILES[book]
    return {
        "roster": roster,
        "recording": title,
        "minutes": "; ".join(
            f"{key}:{device} {lo}–{hi} {_names(people)}"
            for key, device, lo, hi, people in events
        ),
    }


def _presence(roster):
    return {
        "check-ins": "; ".join(
            f"{key}:{_names(people)}" for key, people in ROSTERS[roster]
        )
    }


def _bookmark(book, listener):
    minutes = FILES[book][5].get(listener)
    return {"position": f"{minutes} min" if minutes is not None else "not recorded"}


def _members(book):
    _, solo, peer, _, _, _, _ = FILES[book]
    return {"profiles": f"{solo}, {peer}"}


def _recording(book):
    return {"edition": FILES[book][6]}


def _union(spans):
    end = total = 0
    for lo, hi in sorted(spans):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def _attribution(listener, events, checkins):
    spans, matched, shared, unknown, conflict = [], [], [], [], []
    attendance = dict(checkins)
    for key, _, lo, hi, labels in events:
        present = attendance.get(key, ())
        if listener in labels and listener in present:
            spans.append((lo, hi))
            matched.append(key)
            if len(set(labels).intersection(present)) > 1:
                shared.append(key)
        elif not labels or not present:
            unknown.append(key)
        elif (listener in labels) != (listener in present):
            conflict.append(key)
    details = (
        [f"Confirmed rows {', '.join(matched)} cover {_union(spans)} unique min."]
        if matched
        else ["No rows confirm this listener, so 0 min can be credited."]
    )
    if shared:
        details.append(f"Confirmed group listening is included: {', '.join(shared)}.")
    if unknown:
        details.append(f"Missing identity on {', '.join(unknown)}; not credited.")
    if conflict:
        details.append(
            f"Sources disagree about this listener on {', '.join(conflict)}; not credited."
        )
    return " ".join(details)


def _cases(rng, count):
    for book in rng.sample(tuple(FILES), count):
        roster, solo, peer, events, checkins, _, _ = FILES[book]
        listener = rng.choice((solo, peer))
        yield {
            "book": book,
            "roster": roster,
            "listener": listener,
            "summary": _attribution(listener, events, checkins),
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


BOOK = Parameter(("book", "shared_audio_log"))
SCHEMA = Schema(
    id="audiobook_multilistener_progress_attribution",
    offer_all_tools=True,
    tools=(
        Tool(
            "events",
            ("shared_device_play_rows", "read_listener_tags"),
            (
                "Read device spans, claimed listeners and linked roster ID.",
                "Fetch recording ranges and player-reported identities.",
            ),
            (BOOK,),
        ),
        Tool(
            "presence",
            ("listener_checkin_roster", "read_play_presence"),
            (
                "Read independent listener check-ins by play row.",
                "Look up observer-confirmed participants for each row.",
            ),
            (Parameter(("roster", "checkin_log")),),
        ),
        Tool(
            "bookmark",
            ("personal_resume_position", "read_listener_bookmark"),
            (
                "Read one person's stored bookmark, not household progress.",
                "Look up the existing profile-specific resume point.",
            ),
            (BOOK, Parameter(("listener", "profile"))),
        ),
        Tool(
            "members",
            ("shared_audio_profiles", "list_household_listeners"),
            (
                "List registered profiles, not session attendance.",
                "Read who has a profile in the shared audio file.",
            ),
            (BOOK,),
        ),
        Tool(
            "recording",
            ("shared_audio_recording", "read_household_edition"),
            (
                "Identify the recording tagged on the shared play log.",
                "Find the shared file's audio edition.",
            ),
            (BOOK,),
        ),
    ),
    tasks=(
        Task(
            "attribute",
            (
                (
                    User(
                        (
                            "How much unique audio can we credit to {listener} in {book}? Check actual participation, including group plays. Leave bookmarks alone.",
                            "Check which of {book}'s device ranges {listener} actually heard and count overlaps once. Don't update progress.",
                            "Count {listener}'s confirmed unique minutes in {book}, including confirmed group listening. No bookmark changes.",
                        )
                    ),
                    Call("events", save_as="plays", book="{book}"),
                    Call("presence", roster="{plays.roster}"),
                    Assistant(("{listener}: {summary} Bookmarks were not changed.",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "presence",
            (
                "Read independent attendance for roster {roster}.",
                "Who checked in for each play row in {roster}?",
                "List {roster}'s actual listener check-ins, not registered profiles.",
            ),
            "Check-ins by play row: {result.check-ins} (? means missing).",
            roster="{roster}",
        ),
        _lookup(
            "bookmark",
            (
                "Read {listener}'s saved bookmark in {book}.",
                "Where has {listener} saved a resume point in {book}?",
                "For {book}, just show {listener}'s existing bookmark, not inferred household progress.",
            ),
            "{listener}'s saved position: {result.position}.",
            book="{book}",
            listener="{listener}",
        ),
        _lookup(
            "members",
            (
                "Who has a registered profile in {book}?",
                "List the listener profiles associated with {book}.",
                "Read {book}'s membership list, not playback attendance.",
            ),
            "Registered profiles: {result.profiles}.",
            book="{book}",
        ),
        _lookup(
            "recording",
            (
                "Which recording are {book}'s play rows for?",
                "Read the catalog edition tagged in shared log {book}.",
                "Identify the audio edition in {book}; don't calculate personal progress.",
            ),
            "Recording: {result.edition}.",
            book="{book}",
        ),
    ),
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("events", _events),
        ("presence", _presence),
        ("bookmark", _bookmark),
        ("members", _members),
        ("recording", _recording),
    )
}
