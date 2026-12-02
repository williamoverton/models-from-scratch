"""Keep leak observations, service visits, and subsequent checks distinct."""

from datetime import date, timedelta
from hashlib import blake2s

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


def _cases(rng, count, *, same_spot=True, later_reading=True):
    for index in range(count):
        spot, neighbor = rng.sample(
            ("pantry ceiling", "laundry wall", "entry trim", "hall baseboard"), 2
        )
        seen = date(2025, 1, 1) + timedelta(days=rng.randrange(355))
        visit = seen + timedelta(days=rng.randrange(1, 6))
        if later_reading:
            checked = visit + timedelta(days=rng.randrange(1, 12))
        else:
            checked = seen - timedelta(days=rng.randrange(1, 12) if index % 2 else 0)
        initial = rng.choice(("damp", "drips visible", "beaded"))
        condition = rng.choice(("dry", "damp", "drips visible", "beaded"))
        activity = rng.choice(("inspection", "seal checked", "meter reading"))
        target = spot if same_spot else neighbor
        yield {
            "spot": spot,
            "reported": f"{spot} / {seen} / {initial}",
            "visit": f"{visit}: {activity}",
            "checked": str(checked),
            "revisit": f"{checked}: {target} looked {condition}",
        }


def _other_spot_cases(rng, count):
    yield from _cases(rng, count, same_spot=False)


def _non_later_cases(rng, count):
    yield from _cases(rng, count, later_reading=False)


def _read_observation(note):
    day, detail = note.split(": ", 1)
    spot, condition = detail.split(" looked ")
    return {"observation": f"{spot} / {day} / {condition}"}


def _read_visit(visit):
    day, activity = visit.split(": ")
    return {"visit_day": day, "activity": activity, "later_condition": "not observed"}


def _compare_observations(prior, revisit):
    old_spot, old_day, old_condition = prior.split(" / ")
    spot, day, condition = revisit.split(" / ")
    if old_spot != spot:
        return {"assessment": f"The revisit was at {spot}, not {old_spot}."}
    if date.fromisoformat(day) <= date.fromisoformat(old_day):
        return {
            "assessment": f"The second note is dated {day}, which is not later than the {old_day} baseline."
        }
    return {
        "assessment": f"{old_condition} on {old_day}; {condition} on {day}.",
        "new_entry": revisit,
    }


def _append_observation(observation):
    key = blake2s(observation.encode(), digest_size=4).hexdigest()
    return {"entry": key, "category": "observation only"}


def _plan_revisit(spot, day):
    return {
        "check": f"On {day}, note the visible condition at {spot} and record the time; keep it separate from the service note."
    }


def _p(name, alias):
    return Parameter((name, alias))


TOOLS = (
    Tool(
        "observe",
        ("read_leak_observation", "extract_condition_note"),
        (
            "Extract spot, date and visible condition from a note.",
            "Read a dated condition without drawing repair conclusions.",
        ),
        (_p("note", "observation_text"),),
    ),
    Tool(
        "visit",
        ("read_leak_service_visit", "inspect_visit_record"),
        (
            "Read the visit date and recorded work.",
            "Summarize service activity independently of later conditions.",
        ),
        (_p("visit", "service_entry"),),
    ),
    Tool(
        "compare",
        ("compare_leak_observations", "check_revisit_timeline"),
        (
            "Compare dated conditions only for a later reading of the same spot.",
            "Check location and chronology between two observations.",
        ),
        (_p("prior", "baseline_reading"), _p("revisit", "new_reading")),
    ),
    Tool(
        "append",
        ("append_leak_observation", "log_condition_reading"),
        (
            "Append a verified dated observation, not a repair status.",
            "Add a same-spot revisit to the observation timeline.",
        ),
        (_p("observation", "confirmed_reading"),),
    ),
    Tool(
        "plan",
        ("plan_leak_revisit", "outline_condition_check"),
        (
            "Suggest a dated observation plan without booking service.",
            "Outline a visual revisit without making a repair entry.",
        ),
        (_p("spot", "location"), _p("day", "revisit_day")),
    ),
)

REVISIT = Call("observe", note="{revisit}", save_as="reading")
COMPARE = Call(
    "compare", prior="{reported}", revisit="{reading.observation}", save_as="check"
)
APPEND_IF_RELEVANT = User(
    (
        "Baseline: {reported}. New note: {revisit}. Append it only if it's a later reading of the same spot, not a repair update.",
        "Compare {revisit} with the baseline {reported}. Log a new observation only if it revisits the same location later.",
        "Add a dated observation, not a closure, if this note ({revisit}) is a later check of the spot in {reported}.",
    )
)
NO_APPEND = Assistant(
    ("{check.assessment} I didn't add it to this timeline or change repair status.",)
)

SCHEMA = Schema(
    "home_leak_observation_timeline",
    TOOLS,
    (
        Task(
            "read_dated_condition",
            (
                (
                    User(
                        (
                            "What did this note actually observe, and when? {revisit}.",
                            "Read the spot, date and condition from {revisit}; don't update the timeline.",
                            "Give me the dated reading in this note, not a repair status: {revisit}.",
                        )
                    ),
                    REVISIT,
                    Assistant(("Spot / date / condition: {reading.observation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "visit_only",
            (
                (
                    User(
                        (
                            "The leak service note is {visit}. Is that enough to mark it repaired?",
                            "Does this visit entry ({visit}) establish that the stain stopped growing?",
                            "Read {visit}. Should the leak status be closed on that alone?",
                        )
                    ),
                    Call("visit", visit="{visit}"),
                    Assistant(
                        (
                            "The visit on {result.visit_day} records {result.activity}, not a follow-up condition. I wouldn't mark this repaired without later evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "plan_an_observation",
            (
                (
                    User(
                        (
                            "What should I note when I revisit {spot} on {checked}? Don't book anything.",
                            "Give me a simple observation plan for {spot} on {checked}, no repairs or logging.",
                            "Help me plan a visual follow-up for {spot} on {checked}, separate from the service visit.",
                        )
                    ),
                    Call("plan", spot="{spot}", day="{checked}"),
                    Assistant(("{result.check}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "report_change",
            (
                (
                    User(
                        (
                            "Just compare the original reading {reported} and this note {revisit}. Don't add anything.",
                            "What changed between {reported} and {revisit}? Report observations only.",
                            "Read the follow-up {revisit} against {reported}; I want a comparison, not a repair verdict or an edit.",
                        )
                    ),
                    REVISIT,
                    COMPARE,
                    Assistant(
                        (
                            "{check.assessment} A dated reading doesn't establish a lasting repair.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "confirmed_revisit",
            (
                (
                    APPEND_IF_RELEVANT,
                    REVISIT,
                    COMPARE,
                    Call("append", observation="{check.new_entry}"),
                    Assistant(
                        (
                            "Added {result.entry} as an observation. {check.assessment} Repair status is unchanged.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "wrong_location",
            ((APPEND_IF_RELEVANT, REVISIT, COMPARE, NO_APPEND),),
            _other_spot_cases,
        ),
        Task(
            "non_later_observation",
            ((APPEND_IF_RELEVANT, REVISIT, COMPARE, NO_APPEND),),
            _non_later_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "observe": (direct_case, _read_observation),
    "visit": (direct_case, _read_visit),
    "compare": (direct_case, _compare_observations),
    "append": (direct_case, _append_observation),
    "plan": (direct_case, _plan_revisit),
}
