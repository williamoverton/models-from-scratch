"""Check an exhibit's observed mode before changing its visitor-facing motion claim."""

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


MODES = ("static", "rolling loop", "turntable display", "back-and-forth display")


def _build():
    rng = Random(28160)
    refs = iter(
        f"{n:07x}" for n in rng.sample(range(0x1000000, 0x10000000), 220 * 6 * 5)
    )
    specs, observations, copy, roster, by_spec, by_observation = {}, {}, {}, {}, {}, {}
    pools = {
        key: []
        for key in ("ready", "unsupported", "not_seen", "stale", "other_model", "draft")
    }
    for outcome, pool in pools.items():
        for _ in range(220):
            exhibit, model, other, spec, log = (next(refs) for _ in range(5))
            wanted = rng.choice(MODES[1:])
            alternatives = [mode for mode in MODES if mode != wanted]
            size = rng.randint(2, 3)
            modes = rng.sample(
                alternatives, size if outcome == "unsupported" else size - 1
            )
            if outcome != "unsupported":
                modes.append(wanted)
            rng.shuffle(modes)
            specs[exhibit] = {
                "entry": spec,
                "model": model,
                "modes": modes,
                "status": "draft" if outcome == "draft" else "filed",
            }
            observations[exhibit] = {
                "log": log,
                "model": other if outcome == "other_model" else model,
                "seen": rng.choice(alternatives) if outcome == "not_seen" else wanted,
                "shift": "previous" if outcome == "stale" else "current",
            }
            by_spec[spec] = specs[exhibit]
            by_observation[log] = (exhibit, observations[exhibit])
            copy[exhibit] = {
                "text": rng.choice(
                    (
                        "Toy rail collection",
                        "Model on display",
                        "See the details up close",
                    )
                )
            }
            roster[exhibit] = {
                "planned": rng.choice(MODES),
                "window": rng.choice(("opening hour", "lunchtime", "late afternoon")),
            }
            pool.append({"exhibit": exhibit, "mode": wanted})
    return specs, observations, copy, roster, by_spec, by_observation, pools


SPECS, OBSERVATIONS, COPY, ROSTER, BY_SPEC, BY_OBSERVATION, POOLS = _build()
ALL = tuple(case for pool in POOLS.values() for case in pool)


def _capability(exhibit):
    return SPECS[exhibit]


def _observe(exhibit):
    return OBSERVATIONS[exhibit]


def _copy(exhibit):
    return COPY[exhibit]


def _roster(exhibit):
    return ROSTER[exhibit]


def _publish(exhibit, mode, entry, log):
    specification = BY_SPEC[entry]
    observed_exhibit, sighting = BY_OBSERVATION[log]
    if (
        observed_exhibit != exhibit
        or sighting["model"] != specification["model"]
        or specification["status"] != "filed"
        or mode not in specification["modes"]
        or sighting["shift"] != "current"
        or sighting["seen"] != mode
    ):
        return {"updated": False}
    return {"text": mode}


def _cases(rng, count, *, outcome=None):
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _floor_cases(rng, count):
    for case in _cases(rng, count):
        exhibit = case["exhibit"]
        sighting = _observe(exhibit)
        display_model = _capability(exhibit)["model"]
        if sighting["model"] == display_model:
            summary = "That is the model on display."
        else:
            summary = f"The display lists {display_model}, so its observed mode is not confirmed."
        yield {**case, "floor_summary": summary}


def _task(key, request, calls, reply, outcome=None):
    return Task(
        key, ((request, *calls, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "display_ref"))
CAPABILITY = Call("capability", exhibit="{exhibit}", save_as="specification")
SIGHTING = Call("observe", exhibit="{exhibit}", save_as="sighting")
COPY_READ = Call("copy", exhibit="{exhibit}")
ROSTER_READ = Call("roster", exhibit="{exhibit}")
PUBLISH = Call(
    "publish",
    exhibit="{exhibit}",
    mode="{mode}",
    entry="{specification.entry}",
    log="{sighting.log}",
)
CHANGE = User(
    (
        'At {exhibit}, publish "{mode}" on the visitor card only if filed capability lists it and a current-shift log saw it on that same model.',
        'Use "{mode}" in the public copy at {exhibit} only when the filed spec supports it and this shift saw the same model in that mode.',
        'Change only the card at {exhibit} to "{mode}" if a filed record and a current observation on the same model both support the claim.',
    )
)

SCHEMA = Schema(
    "toy_train_exhibit_motion_claim_display_mode",
    (
        Tool(
            "capability",
            ("read_model_capability", "get_filed_mode_spec"),
            (
                "Read supported modes and filing status in the toy record.",
                "List recorded model capabilities, not actual display usage.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "observe",
            ("read_shift_observation", "get_floor_mode_log"),
            (
                "Read the last observed exhibit mode, model and shift.",
                "Get the floor sighting rather than a planned or supported mode.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "copy",
            ("read_visitor_card", "get_motion_card_copy"),
            (
                "Read the visitor card's current text.",
                "Get what the display sign already says.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "roster",
            ("read_mode_roster", "get_scheduled_display"),
            (
                "Read the display roster's planned mode and window.",
                "Get the planned presentation; this is not an observation.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "publish",
            ("publish_motion_card", "set_observed_mode_copy"),
            (
                "Set visitor card text using a mode, spec entry and observation log.",
                "Update the printed mode claim only; never operate the toy.",
            ),
            (
                EXHIBIT,
                Parameter(("mode", "card_text")),
                Parameter(("entry", "spec_ref")),
                Parameter(("log", "sighting_ref")),
            ),
        ),
    ),
    (
        _task(
            "design_capability",
            User(
                (
                    "Which modes does the spec for {exhibit} list, regardless of how it's shown?",
                    "Give me the documented capabilities and filing status for {exhibit}.",
                    "Read the mode options in the model record for {exhibit}; no edits.",
                )
            ),
            (CAPABILITY,),
            "The {specification.status} entry lists {specification.modes}.",
        ),
        Task(
            "floor_mode",
            (
                (
                    User(
                        (
                            "How was {exhibit} actually being shown at the last sighting?",
                            "Tell me the last observed mode at {exhibit} and which shift saw it.",
                            "At {exhibit}, read what they saw on the floor, not what the toy can do.",
                        )
                    ),
                    SIGHTING,
                    CAPABILITY,
                    Assistant(
                        (
                            "The {sighting.shift} shift log records {sighting.seen} for model {sighting.model}. {floor_summary}",
                        )
                    ),
                ),
            ),
            _floor_cases,
        ),
        _task(
            "published_copy",
            User(
                (
                    "What does the visitor sign at {exhibit} currently say?",
                    "Read the existing card at {exhibit} without changing it.",
                    "Get the actual public copy for {exhibit}, not the floor log.",
                )
            ),
            (COPY_READ,),
            'The visitor card reads "{result.text}".',
        ),
        _task(
            "planned_mode",
            User(
                (
                    "What's on the roster for {exhibit}, and during which window?",
                    "Read the scheduled display plan for {exhibit}, not the sighting.",
                    "What mode is planned at {exhibit} and when?",
                )
            ),
            (ROSTER_READ,),
            "The roster lists {result.planned} for {result.window}.",
        ),
        _task(
            "publish_claim",
            CHANGE,
            (CAPABILITY, SIGHTING, PUBLISH),
            'I updated the visitor card to "{result.text}".',
            "ready",
        ),
        _task(
            "hold_unlisted_mode",
            CHANGE,
            (CAPABILITY, SIGHTING),
            "No change: the filed spec does not list {mode}.",
            "unsupported",
        ),
        _task(
            "hold_other_mode",
            CHANGE,
            (CAPABILITY, SIGHTING),
            "No change: this shift observed {sighting.seen}, not {mode}.",
            "not_seen",
        ),
        _task(
            "hold_previous_shift",
            CHANGE,
            (CAPABILITY, SIGHTING),
            "No change: the observation is from a previous shift.",
            "stale",
        ),
        _task(
            "hold_other_model",
            CHANGE,
            (CAPABILITY, SIGHTING),
            "No change: the floor log names a different model than the spec.",
            "other_model",
        ),
        _task(
            "hold_draft_spec",
            CHANGE,
            (CAPABILITY, SIGHTING),
            "No change: the capability entry is a draft, not filed.",
            "draft",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("capability", _capability),
        ("observe", _observe),
        ("copy", _copy),
        ("roster", _roster),
        ("publish", _publish),
    )
}
