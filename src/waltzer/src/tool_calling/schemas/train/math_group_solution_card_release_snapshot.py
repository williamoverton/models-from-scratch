"""Reconstruct historical release labels without exposing or releasing any answers."""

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


EDITIONS = ("Cedar", "Elm", "Yew")
LABELS = ("sealed", "scheduled", "eligible")
DAYS = range(1, 26)


def _anchor(card):
    rng = Random(f"snapshot/card-anchor/{card}")
    number = rng.randint(1, 20)
    choice, rival = rng.sample(EDITIONS, 2)
    scope = f"{choice}/{number}"
    if rng.randrange(4) == 0:
        return {"scope": f"{scope},{rival}/{number}", "anchor": "unresolved"}
    return {"scope": scope, "anchor": "confirmed"}


def _schedule(scope):
    rng = Random(f"snapshot/schedule/{scope}")
    days = (rng.randint(5, 8), rng.randint(11, 14), rng.randint(18, 21))
    return tuple(zip(days, rng.sample(LABELS, len(LABELS))))


def _events(number):
    # The journal is ordered by posting day, includes other editions, and can contain backdated edits.
    events = []
    for edition in EDITIONS:
        scope = f"{edition}/{number}"
        (early, first), (middle, second), (late, third) = _schedule(scope)
        events.extend(
            (
                (scope, early, early + 2, first),
                (scope, middle, early - 1, second),
                (scope, late, late + 1, third),
            )
        )
    return sorted(events, key=lambda event: event[2])


def _corrections(scope):
    _, number = scope.split("/")
    pieces = [
        f"{effective}/{posted}:{label}"
        for target, effective, posted, label in _events(number)
        if target == scope
    ]
    return {"baseline": "sealed", "effective_posted_label": ", ".join(pieces)}


def _replay(scope, day):
    _, number = scope.split("/")
    eligible = (
        (effective, label)
        for target, effective, _, label in _events(number)
        if target == scope and effective <= int(day)
    )
    effective, label = max(eligible, default=(0, "sealed"))
    return {
        "label": label,
        "effective": f"day {effective}" if effective else "baseline",
    }


def _manifest(scope, day, expected):
    cutoff = int(day)
    rng = Random(f"snapshot/manifest-captures/{scope}")
    # Captures reflect what reached the manifest, not what the correction journal later reports.
    missing_day = rng.choice((None, None, None, 0, 1, 2))
    label = "sealed"
    for index, (effective, status) in enumerate(_schedule(scope)):
        if index != missing_day and effective <= cutoff:
            label = status
    return {"label": label, "comparison": "matches" if label == expected else "differs"}


def _current(scope):
    rng = Random(f"snapshot/today-desk/{scope}")
    return {"label": rng.choice(LABELS)}


def _cases(rng, count, *, anchored=None):
    while count:
        card = f"R{rng.randrange(10000, 99999)}"
        anchor = _anchor(card)
        if anchored is not None and (anchor["anchor"] == "confirmed") != anchored:
            continue
        yield {
            "card": card,
            "scope": rng.choice(anchor["scope"].split(",")),
            "day": str(rng.choice(DAYS)),
        }
        count -= 1


CARD = Parameter(("card", "card_ref"))
SCOPE = Parameter(("scope", "edition_exercise"))
DAY = Parameter(("day", "effective_cutoff_day"))
REPLAY = User(
    (
        "For {card}, reconstruct the release label as of effective day {day}. Use the card's confirmed scope only.",
        "What release metadata applied to {card} at day {day}? Replay by effective date for the anchored scope.",
        "Read only: rebuild {card}'s release status at the end of effective day {day}; don't guess at the edition.",
    )
)
AUDIT = User(
    (
        "Rebuild {card}'s release label for effective day {day} and compare it with the archived manifest. No changes.",
        "For {card} at day {day}, does the historical manifest agree with the effective-time replay of its confirmed scope?",
        "Audit {card} as of day {day}: use its anchored scope, replay the corrections, then check the independent manifest.",
    )
)
HISTORY = User(
    (
        "Show the correction history for exact scope {scope}, with effective and posting days. Don't replay it.",
        "For {scope}, list the recorded corrections and their dates, not the current release label.",
        "Read the release journal for {scope}. I need the baseline and effective vs. posted dates, no changes.",
    )
)
CURRENT = User(
    (
        "Read today's desk label for exact scope {scope}. No historical reconstruction.",
        "What's the current recorded release metadata for {scope}? Don't open or change anything.",
        "Check today's desk status for {scope}, not an archived manifest or correction log.",
    )
)
SCOPE_READ = User(
    (
        "What edition and exercise does {card} anchor to? Just confirm or report competing scopes.",
        "Check the scope registry for {card}; don't inspect release labels.",
        "Show the scope evidence for {card}, even if the registry hasn't resolved it.",
    )
)

ANCHOR = Call("anchor", save_as="anchor", card="{card}")
REBUILD = Call("replay", save_as="replayed", scope="{anchor.scope}", day="{day}")
UNRESOLVED = Assistant(
    (
        "The registry hasn't resolved {anchor.scope}. I didn't replay either scope or change any release metadata.",
    )
)

SCHEMA = Schema(
    id="math_group_solution_card_release_snapshot",
    tools=(
        Tool(
            "anchor",
            ("resolve_card_release_scope", "read_card_edition_anchor"),
            (
                "Read the confirmed release scope or competing scopes for a card.",
                "Find the card's exact edition/exercise anchor.",
            ),
            (CARD,),
        ),
        Tool(
            "replay",
            ("rebuild_effective_release_label", "replay_card_scope_status"),
            (
                "Replay one scope's corrections through a day by effective time.",
                "Reconstruct historical release metadata, ignoring posting order.",
            ),
            (SCOPE, DAY),
        ),
        Tool(
            "corrections",
            ("read_release_corrections", "list_release_journal_entries"),
            (
                "Read the baseline and effective/posted dates of scoped corrections.",
                "Get one edition/exercise's correction history without replay.",
            ),
            (SCOPE,),
        ),
        Tool(
            "manifest",
            ("compare_historical_manifest", "check_archived_release_label"),
            (
                "Compare an archived manifest label for a scope and day to an expected label.",
                "Read the independent historical manifest and check a reconstructed status.",
            ),
            (SCOPE, DAY, Parameter(("expected", "replayed_label"))),
        ),
        Tool(
            "current",
            ("read_current_desk_release_label", "get_todays_scope_status"),
            (
                "Read today's release label at the desk for one scope.",
                "Get live metadata only, not a replay or archive.",
            ),
            (SCOPE,),
        ),
    ),
    tasks=(
        Task(
            "replay_anchored_history",
            (
                (
                    REPLAY,
                    ANCHOR,
                    REBUILD,
                    Assistant(
                        (
                            "{anchor.scope} was {replayed.label} at day {day}, from {replayed.effective}.",
                        )
                    ),
                ),
            ),
            partial(_cases, anchored=True),
        ),
        Task(
            "hold_replay_without_anchor",
            ((REPLAY, ANCHOR, UNRESOLVED),),
            partial(_cases, anchored=False),
        ),
        Task(
            "audit_anchored_snapshot",
            (
                (
                    AUDIT,
                    ANCHOR,
                    REBUILD,
                    Call(
                        "manifest",
                        scope="{anchor.scope}",
                        day="{day}",
                        expected="{replayed.label}",
                    ),
                    Assistant(
                        (
                            "At day {day}, replay says {replayed.label}; the historical manifest says {result.label}. It {result.comparison}.",
                        )
                    ),
                ),
            ),
            partial(_cases, anchored=True),
        ),
        Task(
            "hold_audit_without_anchor",
            ((AUDIT, ANCHOR, UNRESOLVED),),
            partial(_cases, anchored=False),
        ),
        Task(
            "read_exact_scope_history",
            (
                (
                    HISTORY,
                    Call("corrections", scope="{scope}"),
                    Assistant(
                        (
                            "Baseline: {result.baseline}. Effective/posted day and label: {result.effective_posted_label}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_current_desk_label",
            (
                (
                    CURRENT,
                    Call("current", scope="{scope}"),
                    Assistant(("Today's desk label for {scope} is {result.label}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_card_anchor",
            (
                (
                    SCOPE_READ,
                    Call("anchor", card="{card}"),
                    Assistant(("Scope evidence: {result.scope} ({result.anchor}).",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "anchor": (direct_case, _anchor),
    "replay": (direct_case, _replay),
    "corrections": (direct_case, _corrections),
    "manifest": (direct_case, _manifest),
    "current": (direct_case, _current),
}
