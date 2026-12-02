"""Replay corroborated exhibit-card remounts without replacing earlier links."""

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


def _fixtures():
    rng = Random(61821)
    refs = iter(rng.sample(range(1000, 9999), 300 * 7))
    cards, walk_logs = {}, {}
    for _ in range(300):
        card = f"C{next(refs)}"
        walk = f"W{next(refs)}"
        earlier, old, middle, new, other = (f"M{next(refs)}" for _ in range(5))
        times = tuple(
            f"{minute // 60:02}:{minute % 60:02}"
            for minute in sorted(rng.sample(range(8 * 60, 18 * 60), 2))
        )
        photos = [(times[0], old, middle), (times[1], middle, new)]
        signed = photos.copy()
        outcome = rng.choice(
            ("complete", "complete", "unsigned", "conflict", "no photo")
        )
        if outcome == "unsigned":
            signed.pop()
        elif outcome == "conflict":
            signed[1] = (times[1], middle, other)
        elif outcome == "no photo":
            photos.pop()
        rng.shuffle(photos)
        rng.shuffle(signed)
        cards[card] = ((earlier, old), photos, signed, walk)
        # The post-session floor walk records its own observation, not a replay copy.
        walk_logs[walk] = rng.choice((new, new, middle, other, None))
    return cards, walk_logs


CARDS, WALKS = _fixtures()


def _entries(rows):
    return (
        "; ".join(f"{time} {before}→{after}" for time, before, after in rows) or "none"
    )


def _photo(card):
    return {"frames": _entries(CARDS[card][1])}


def _register(card):
    return {"signed": _entries(CARDS[card][2])}


def _prior(card):
    return {"opening_mount": CARDS[card][0][-1]}


def _projection(card):
    prior, photos, signed, walk = CARDS[card]
    chain = list(prior)
    accepted = []
    issue = "both sources agree"
    for time in sorted({row[0] for row in photos + signed}):
        frame = next((row for row in photos if row[0] == time), None)
        entry = next((row for row in signed if row[0] == time), None)
        if frame is None or entry is None:
            issue = f"{time} lacks {'a photo' if frame is None else 'a signature'}"
            break
        if frame != entry or frame[1] != chain[-1]:
            issue = f"{time} evidence conflicts"
            break
        chain.append(frame[2])
        accepted.append(time)
    return {
        "links": " → ".join(chain),
        "times": ", ".join(accepted),
        "status": issue,
        "walk": walk,
        "endpoint": chain[-1],
    }


def _walk(walk, endpoint):
    seen = WALKS[walk]
    if seen is None:
        return {"check": "Floor walk did not identify a mount."}
    relation = "matches" if seen == endpoint else "differs from"
    return {
        "check": f"Floor walk saw {seen}; it {relation} the last corroborated link."
    }


def _cases(rng, count):
    for card in rng.sample(tuple(CARDS), count):
        yield {"card": card}


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


CARD = Parameter(("card", "exhibit_card"))
REPLAY = Call("replay", card="{card}")
SCHEMA = Schema(
    id="loom_exhibit_sample_card_remount_sequence",
    tools=(
        Tool(
            "photo",
            ("read_remount_frames", "lookup_mount_photos"),
            (
                "Read photographed mount changes and their local times.",
                "List timed photo evidence for an exhibit card.",
            ),
            (CARD,),
        ),
        Tool(
            "register",
            ("read_mount_register", "list_remount_signatures"),
            (
                "Read signed remount entries and timestamps.",
                "List only the changes signed in the card register.",
            ),
            (CARD,),
        ),
        Tool(
            "prior",
            ("read_opening_mount", "lookup_prior_mount_link"),
            (
                "Read the mount linked to the card when this remount session opened.",
                "Find the session-opening mount without replaying changes.",
            ),
            (CARD,),
        ),
        Tool(
            "replay",
            ("replay_card_remounts", "build_mount_history_view"),
            (
                "Replay changes supported by photos and signed times; keep earlier links.",
                "Project a card's corroborated remount history and return its floor-walk reference.",
            ),
            (CARD,),
        ),
        Tool(
            "walk",
            ("compare_floor_walk", "verify_last_mount_link"),
            (
                "Check a replay endpoint against a separate floor-walk observation.",
                "Compare the replay endpoint with the mount observed in the linked floor walk.",
            ),
            (
                Parameter(("walk", "walk_ref")),
                Parameter(("endpoint", "replayed_mount")),
            ),
        ),
    ),
    tasks=(
        _task(
            "replay",
            (
                "Replay remounts for {card} using photos and signed times. Keep the older links.",
                "Reconstruct {card}'s mount sequence; stop where photos and signatures stop agreeing.",
                "Show the time-ordered, corroborated mount changes for {card}, including the session-opening link.",
            ),
            "{result.links}. Remount times: {result.times}. Evidence: {result.status}.",
            REPLAY,
        ),
        _task(
            "verify",
            (
                "Replay {card} from both sources, then check the last corroborated link against the floor walk.",
                "Build the mount sequence for {card} and independently compare its endpoint with the walk log.",
                "For {card}, keep the full corroborated chain and tell me if the floor walk agrees with its end.",
            ),
            "{result.links}. Remount times: {result.times}. {result.status}. {check.check}",
            REPLAY,
            Call(
                "walk",
                save_as="check",
                walk="{result.walk}",
                endpoint="{result.endpoint}",
            ),
        ),
        _task(
            "photos",
            (
                "Which moves does the photo sequence for {card} show? Photos only.",
                "Pull the timed frame evidence for {card}, not the signed register.",
                "What remounts can you see in {card}'s pictures, with their recorded times?",
            ),
            "Photographed changes: {result.frames}. These are not signed entries.",
            Call("photo", card="{card}"),
        ),
        _task(
            "signed",
            (
                "What remounts are actually signed for {card}? Include the times.",
                "Read {card}'s signed register, without using the photos.",
                "List signed moves for {card}; I only need the register extract.",
            ),
            "Signed entries: {result.signed}.",
            Call("register", card="{card}"),
        ),
        _task(
            "hold",
            (
                "I don't have proof of a remount for {card}. What mount was linked at the start of this session?",
                "Before any correction to {card}, tell me which mount it was on when this remount session opened.",
                "Recover the session-opening link for {card}; nothing in my note authorizes a new link.",
            ),
            "Session-opening link: {result.opening_mount}. No links changed.",
            Call("prior", card="{card}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "photo": (direct_case, _photo),
    "register": (direct_case, _register),
    "prior": (direct_case, _prior),
    "replay": (direct_case, _projection),
    "walk": (direct_case, _walk),
}
