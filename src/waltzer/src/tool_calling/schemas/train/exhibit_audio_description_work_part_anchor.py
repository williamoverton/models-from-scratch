"""Scope narration edits to exact installed parts and keep adjacent material intact."""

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


_PARTS = (
    ("hinged wing", "fixed wing"),
    ("upper rail", "lower rail"),
    ("front fin", "rear fin"),
    ("center leaf", "left leaf"),
    ("inner ring", "outer ring"),
    ("entry panel", "exit panel"),
    ("top spindle", "bottom spindle"),
    ("shallow tray", "deep tray"),
    ("short arm", "long arm"),
    ("small vane", "large vane"),
    ("north shutter", "south shutter"),
    ("outer arch", "inner arch"),
)
_WORKS = (
    "Pivot",
    "Threshold",
    "Undertow",
    "Intervals",
    "Paper City",
    "Refrain",
    "Sounding",
    "West Light",
)
_TRAITS = (
    "has a narrow seam",
    "tilts slightly forward",
    "has three worn edges",
    "sits above its mount",
    "catches the light",
    "ends in a shallow curl",
    "is ribbed along the middle",
)


def _registry():
    rng = Random(63471)
    segments, surveys, receipts, players = {}, {}, {}, {}
    keys = iter(rng.sample(range(0x10000, 0x100000), 13 * 4 * 480))
    for scenario in ("exclude", "shared", "mounted", "old_survey"):
        for i in range(480):
            (
                segment,
                neighbor,
                survey,
                player,
                receipt,
                part,
                adjacent_part,
                run,
                earlier_run,
            ) = (f"{next(keys):05x}" for _ in range(9))
            name, adjacent = rng.choice(_PARTS)
            if rng.randrange(2):
                name, adjacent = adjacent, name
            work = rng.choice(_WORKS)
            description = f"The {name} {rng.choice(_TRAITS)}."
            shared = scenario == "shared"
            if shared:
                description += f" Beside it, the {adjacent} {rng.choice(_TRAITS)}."
            segments[segment] = {
                "work": work,
                "line": description,
                "part": part,
                "part_name": name,
                "also_describes": adjacent if shared else None,
                "adjacent_segment": neighbor,
                "survey": survey,
                "install_run": run,
            }
            adjacent_observation = (
                "absent" if scenario == "mounted" and i % 3 else "mounted"
            )
            rows = [
                (part, name, "mounted" if scenario == "mounted" else "absent"),
                (adjacent_part, adjacent, adjacent_observation),
            ]
            rng.shuffle(rows)
            surveys[survey] = {
                "install_run": earlier_run if scenario == "old_survey" else run,
                "parts": rows,
            }
            receipts[receipt] = {
                "player": player,
                "excluded": segment,
                "preserved": neighbor,
            }
            target_active, neighbor_active = (
                (False, True),
                (False, True),
                (True, True),
                (False, False),
            )[i % 4]
            observed = [
                s
                for s, enabled in (
                    (segment, target_active),
                    (neighbor, neighbor_active),
                )
                if enabled
            ]
            total_active = rng.randrange(3, 5)
            observed.extend(
                f"{next(keys):05x}" for _ in range(total_active - len(observed))
            )
            rng.shuffle(observed)
            players[player] = {"active_segments": observed}
    return segments, surveys, receipts, players


_SEGMENTS, _SURVEYS, _RECEIPTS, _PLAYERS = _registry()


def _segment(segment):
    return _SEGMENTS[segment]


def _survey(survey):
    return _SURVEYS[survey]


def _receipt(receipt):
    return _RECEIPTS[receipt]


def _playback(player):
    return _PLAYERS[player]


def _disposition(record):
    survey = _SURVEYS[record["survey"]]
    if record["also_describes"] is not None:
        return "shared"
    if survey["install_run"] != record["install_run"]:
        return "old_survey"
    absent = any(
        part == record["part"] and observation == "absent"
        for part, _, observation in survey["parts"]
    )
    return "exclude" if absent else "mounted"


def _exclude(segment, part):
    record = _SEGMENTS[segment]
    if part != record["part"] or _disposition(record) != "exclude":
        return {"status": "not saved"}
    return {
        "status": "saved",
        "disabled": segment,
        "unchanged": record["adjacent_segment"],
    }


def _cases(rng, count, *, scenario=None):
    pool = [
        segment
        for segment, entry in _SEGMENTS.items()
        if scenario is None or _disposition(entry) == scenario
    ]
    for segment in rng.sample(pool, count):
        entry = _SEGMENTS[segment]
        yield {"segment": segment, "survey": entry["survey"]}


def _playback_cases(rng, count):
    return ({"player": player} for player in rng.sample(list(_PLAYERS), count))


def _verify_cases(rng, count, *, agrees):
    pool = []
    for receipt, entry in _RECEIPTS.items():
        active = _PLAYERS[entry["player"]]["active_segments"]
        target_still_active = entry["excluded"] in active
        neighbor_active = entry["preserved"] in active
        if (not target_still_active and neighbor_active) == agrees:
            observed = (
                "the excluded segment is still active"
                if target_still_active
                else "the neighboring segment is missing"
            )
            pool.append({"receipt": receipt, "observed_mismatch": observed})
    return rng.sample(pool, count)


_EDIT = User(
    (
        "Disable {segment} only if it describes one exact part and the survey for this install run records that part absent. Leave neighboring audio alone.",
        "For {segment}, exclude only a single-part segment whose own part is absent on the current installation survey. Preserve all other segments.",
        "Check {segment} against its install run. Hide just that segment if it covers only one part and the current survey shows that part is missing.",
    )
)
_VERIFY = User(
    (
        "Verify receipt {receipt} against the player's actual active list. Did the named exclusion leave its neighbor active?",
        "For {receipt}, compare the intended one-segment exclusion with actual playback. Both the excluded and preserved entries matter.",
        "Check whether current playback matches {receipt}: one named segment out, its neighbor still in. Don't change either.",
    )
)
_SEGMENT = Call("segment", segment="{segment}", save_as="entry")
_SURVEY = Call("survey", survey="{entry.survey}", save_as="survey_data")


def _edit_task(scenario, tail, reply):
    return Task(
        scenario,
        ((_EDIT, _SEGMENT, *tail, Assistant((reply,))),),
        partial(_cases, scenario=scenario),
    )


def _verify_task(agrees, reply):
    return Task(
        "verify_matches" if agrees else "verify_drift",
        (
            (
                _VERIFY,
                Call("receipt", receipt="{receipt}", save_as="expected"),
                Call("playback", player="{expected.player}"),
                Assistant((reply,)),
            ),
        ),
        partial(_verify_cases, agrees=agrees),
    )


_SEGMENT_ID = Parameter(("segment", "narration_segment"))
SCHEMA = Schema(
    id="exhibit_audio_description_work_part_anchor",
    offer_all_tools=True,
    tools=(
        Tool(
            "segment",
            ("read_segment_part_scope", "get_narration_part_anchor"),
            (
                "Read exact part coverage, narration, and its installation survey link.",
                "Get the segment's part, adjacent segment, and bound install run.",
            ),
            (_SEGMENT_ID,),
        ),
        Tool(
            "survey",
            ("read_installation_survey", "inspect_mounted_parts"),
            (
                "Read the surveyed run and part observations: [part ID, name, state].",
                "Get exact mounted or absent observations by part ID for one install run.",
            ),
            (Parameter(("survey", "installation_sheet")),),
        ),
        Tool(
            "exclude",
            ("exclude_single_part_segment", "disable_absent_part_audio"),
            (
                "Disable one segment for an absent exact part, without altering any neighbor.",
                "Save a segment-only exclusion against its exact installed part reference.",
            ),
            (_SEGMENT_ID, Parameter(("part", "exact_part"))),
        ),
        Tool(
            "receipt",
            ("read_segment_edit_receipt", "get_recorded_exclusion_scope"),
            (
                "Read intended excluded and preserved segments and the linked player.",
                "Fetch the intended scope from a recorded narration edit.",
            ),
            (Parameter(("receipt", "edit_record")),),
        ),
        Tool(
            "playback",
            ("read_active_description_segments", "inspect_player_segment_list"),
            (
                "Read the player's actual active segment list.",
                "Get the currently enabled narration segments from playback.",
            ),
            (Parameter(("player", "playback_unit")),),
        ),
    ),
    tasks=(
        Task(
            "narration_scope",
            (
                (
                    User(
                        (
                            "What does {segment} say and which parts does it cover? Don't disable it.",
                            "Show me the line and part scope for {segment}, as written.",
                            "Read narration segment {segment} and tell me if it also describes another part.",
                        )
                    ),
                    _SEGMENT,
                    Assistant(
                        (
                            "{entry.line} Primary part: {entry.part_name}. Also describes: {entry.also_describes}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "survey_only",
            (
                (
                    User(
                        (
                            "Read which individual parts were mounted or missing on survey {survey}.",
                            "Which install run is {survey} for, and what did it observe?",
                            "Copy the part observations in installation survey {survey}. No audio edits.",
                        )
                    ),
                    Call("survey", survey="{survey}"),
                    Assistant(("Run {result.install_run}: {result.parts}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "playback_only",
            (
                (
                    User(
                        (
                            "Which narration segments are active on player {player}?",
                            "Show the current playback list for {player}, not the edit history.",
                            "Read active segments directly from {player}; don't change them.",
                        )
                    ),
                    Call("playback", player="{player}"),
                    Assistant(("Active on {player}: {result.active_segments}.",)),
                ),
            ),
            _playback_cases,
        ),
        _edit_task(
            "exclude",
            (_SURVEY, Call("exclude", segment="{segment}", part="{entry.part}")),
            "The current survey records the {entry.part_name} absent. I disabled only {result.disabled}; {result.unchanged} was left as is.",
        ),
        _edit_task(
            "shared",
            (),
            "{segment} also describes the {entry.also_describes}. It isn't a single-part segment, so I left it alone.",
        ),
        _edit_task(
            "mounted",
            (_SURVEY,),
            "The current survey shows the exact {entry.part_name} mounted. No segment was disabled.",
        ),
        _edit_task(
            "old_survey",
            (_SURVEY,),
            "The survey covers run {survey_data.install_run}, not {entry.install_run}. I couldn't confirm absence for this installation and made no edit.",
        ),
        _verify_task(
            True,
            "Playback agrees: {expected.excluded} is out and {expected.preserved} is still active.",
        ),
        _verify_task(
            False,
            "Playback disagrees: {observed_mismatch}. The receipt calls for {expected.excluded} out and {expected.preserved} in.",
        ),
    ),
)
SIMULATIONS = {
    "segment": (direct_case, _segment),
    "survey": (direct_case, _survey),
    "exclude": (direct_case, _exclude),
    "receipt": (direct_case, _receipt),
    "playback": (direct_case, _playback),
}
