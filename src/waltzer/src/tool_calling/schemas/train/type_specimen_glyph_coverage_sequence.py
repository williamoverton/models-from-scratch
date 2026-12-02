"""Distinguish cmap coverage from observed shaping in archived specimens."""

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


SAMPLES = (
    ("Arabic", "بت", "cursive join"),
    ("Devanagari", "क्ष", "conjunct form"),
    ("Bengali", "ক্ত", "conjunct form"),
    ("Hebrew", "שׁ", "dot over right arm of shin"),
)


def _observe(rng, expected):
    if rng.randrange(5) == 0:
        return "no record"
    if rng.randrange(7) == 0:
        return "failed" if expected == "seen" else "seen"
    return expected


def _fixtures():
    rng = Random(285102)
    ids = iter(rng.sample(range(10000, 99999), 1536))
    for _ in range(512):
        specimen, capture, replay = (f"G{next(ids)}" for _ in range(3))
        script, text, criterion = rng.choice(SAMPLES)
        codepoints = [f"U+{ord(char):04X}" for char in text]
        cmap = {
            "A": rng.choice(
                (
                    "all mapped",
                    "all mapped",
                    "no record",
                    f"unmapped: {rng.choice(codepoints)}",
                )
            ),
            "B": rng.choice(
                (
                    "all mapped",
                    "all mapped",
                    "no record",
                    f"unmapped: {rng.choice(codepoints)}",
                )
            ),
        }
        expected = [rng.choice(("seen", "seen", "failed")) for _ in range(2)]
        first = [_observe(rng, value) for value in expected]
        second = [_observe(rng, value) for value in expected]
        engine, other_engine = rng.sample(
            ("HarfBuzz 8.3", "HarfBuzz 9.0", "CoreText"), 2
        )
        script_language = {
            "Arabic": "ar",
            "Devanagari": "hi",
            "Bengali": "bn",
            "Hebrew": "he",
        }[script]
        language, other_language = rng.sample(("default language", script_language), 2)
        features, other_features = rng.sample(
            ("standard features", "editorial features"), 2
        )
        control_modes = rng.choices(
            ("match", "engine", "language", "features", "unknown"), (8, 1, 1, 1, 1), k=2
        )
        mode, replay_mode = control_modes
        b_settings = (
            other_engine if mode == "engine" else engine,
            other_language if mode == "language" else language,
            other_features if mode == "features" else features,
        )
        controls = {
            "fixed": f"{script}, same sample, direction and font builds per face, no fallback",
            "A": f"{engine}, {language}, {features}",
            "B": "not recorded" if mode == "unknown" else ", ".join(b_settings),
            "replay_vs_each_original": {
                "match": "matched",
                "engine": "engine changed",
                "language": "language changed",
                "features": "features changed",
                "unknown": "unknown",
            }[replay_mode],
        }
        mapping = {
            "sequence": text,
            "codepoints": codepoints,
            **cmap,
            "capture": capture,
        }
        original = {
            "criterion": criterion,
            "A": first[0],
            "B": first[1],
            "replay": replay,
        }
        duplicate = {"criterion": criterion, "A": second[0], "B": second[1]}
        index = {"script": script, "sequence": text, "capture": capture}
        yield specimen, (mapping, index, controls, original, duplicate)


SPECIMENS = dict(_fixtures())
CAPTURES = {row[1]["capture"]: row[3] for row in SPECIMENS.values()}
REPLAYS = {row[3]["replay"]: row[4] for row in SPECIMENS.values()}


def _cmap(specimen):
    return SPECIMENS[specimen][0]


def _index(specimen):
    return SPECIMENS[specimen][1]


def _controls(specimen):
    return SPECIMENS[specimen][2]


def _capture(capture):
    return CAPTURES[capture]


def _replay(replay):
    return REPLAYS[replay]


def _report(mapping, original, replay, controls):
    comparison = (
        "Original A/B controls match."
        if controls["A"] == controls["B"]
        else "Original A/B controls are undocumented."
        if controls["B"] == "not recorded"
        else "Original A/B has a control mismatch; don't rank the faces from it."
    )
    replay_control = controls["replay_vs_each_original"]
    if replay_control == "matched":
        verdicts = (
            "not verifiable"
            if "no record" in (original[face], replay[face])
            else "agrees"
            if original[face] == replay[face]
            else "disagrees"
            for face in ("A", "B")
        )
        verification = "; ".join(
            f"{face} {verdict}" for face, verdict in zip(("A", "B"), verdicts)
        )
    else:
        verification = f"not comparable ({replay_control})"
    conflict = [
        face
        for face in ("A", "B")
        if mapping[face].startswith("unmapped")
        and (original[face] == "seen" or replay[face] == "seen")
    ]
    caveat = (
        f" Reconcile apparent coverage/shaping conflict for {' and '.join(conflict)}."
        if conflict
        else ""
    )
    return (
        f"Cmap: A {mapping['A']}; B {mapping['B']}. "
        f"{original['criterion'].capitalize()} A/B: original {original['A']}/{original['B']}; "
        f"replay {replay['A']}/{replay['B']}. {comparison} Replay check: {verification}.{caveat}"
    )


def _cases(rng, count):
    for specimen in rng.sample(tuple(SPECIMENS), count):
        mapping, _, controls, original, replay = SPECIMENS[specimen]
        yield {
            "specimen": specimen,
            "replay_ref": original["replay"],
            "report": _report(mapping, original, replay, controls),
        }


SPECIMEN = Parameter(("specimen", "sample_ref"))
CMAP = Call("cmap", specimen="{specimen}", save_as="mapping")
INDEX = Call("index", specimen="{specimen}", save_as="index")
CONTROLS = Call("controls", specimen="{specimen}", save_as="controls")


def _task(name, prompts, calls, reply):
    return Task(name, [(User(prompts), *calls, Assistant((reply,)))], _cases)


SCHEMA = Schema(
    "type_specimen_glyph_coverage_sequence",
    tools=(
        Tool(
            "cmap",
            ("read_cmap_coverage", "codepoint_inventory"),
            (
                "Read A/B cmap coverage and linked capture ref.",
                "Fetch mappings and the shaping archive link, not shaping results.",
            ),
            (SPECIMEN,),
        ),
        Tool(
            "index",
            ("lookup_shaping_capture", "sequence_index"),
            (
                "Find a specimen's script, sequence and primary capture ref.",
                "Look up the archived shaping capture for a specimen.",
            ),
            (SPECIMEN,),
        ),
        Tool(
            "controls",
            ("read_shaping_controls", "shaper_job_settings"),
            (
                "Read A/B shaping settings and replay control status.",
                "Check engine, language and feature comparability.",
            ),
            (SPECIMEN,),
        ),
        Tool(
            "capture",
            ("read_shaping_capture", "sequence_observation"),
            (
                "Read primary shaping observations and replay ref.",
                "Fetch captured results for the sequence criterion.",
            ),
            (Parameter(("capture", "capture_ref")),),
        ),
        Tool(
            "replay",
            ("read_shaping_replay", "independent_shaping"),
            (
                "Read independently captured A/B sequence results.",
                "Fetch the replay's observations by archive ref.",
            ),
            (Parameter(("replay", "replay_ref")),),
        ),
    ),
    tasks=(
        _task(
            "assess_sequence",
            (
                "On {specimen}, separate codepoint coverage from actual A/B shaping. Check controls and compare the independent replay.",
                "Can I trust the shaping comparison for {specimen}? Report cmap evidence separately and check the capture against its replay.",
                "Review {specimen}'s A/B sequence: which evidence is about mappings, which about shaping, and does the replay verify it under matching controls?",
            ),
            (
                CMAP,
                Call("capture", capture="{mapping.capture}", save_as="original"),
                CONTROLS,
                Call("replay", replay="{original.replay}", save_as="duplicate"),
            ),
            "{report}",
        ),
        _task(
            "coverage_only",
            (
                "For {specimen}, read only cmap coverage for the sample characters.",
                "What codepoints and A/B mappings are recorded on {specimen}? Don't infer shaping.",
                "I might install a different font later. For now just check the codepoint coverage on {specimen}.",
            ),
            (CMAP,),
            "{mapping.sequence} {mapping.codepoints}: A {mapping.A}; B {mapping.B}. This is cmap evidence only.",
        ),
        _task(
            "capture_location",
            (
                "Find the indexed script, sequence and capture ref for {specimen}; don't open the capture.",
                "Which script and sequence are indexed for {specimen}, and what capture is linked?",
                "I need the script, exact sample string and capture reference for {specimen}, not the outcome.",
            ),
            (INDEX,),
            "{index.script} sample {index.sequence}; primary capture {index.capture}.",
        ),
        _task(
            "controls_only",
            (
                "Read the shaping job controls for {specimen}, including the replay comparison settings.",
                "On {specimen}, list A/B shaping settings and whether the replay used those controls. No results needed.",
                "What shaping controls were documented on {specimen} and its replay?",
            ),
            (CONTROLS,),
            "{controls.fixed}. A: {controls.A}; B: {controls.B}. Replay vs each original: {controls.replay_vs_each_original}.",
        ),
        _task(
            "replay_only",
            (
                "What did shaping replay {replay_ref} actually observe? Leave the original capture out.",
                "Read A/B findings from the replay archive record {replay_ref}.",
                "Give the criterion and A/B outcome from independent replay {replay_ref} alone.",
            ),
            (Call("replay", replay="{replay_ref}", save_as="duplicate"),),
            "Replay criterion: {duplicate.criterion}. A: {duplicate.A}; B: {duplicate.B}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("cmap", _cmap),
        ("index", _index),
        ("controls", _controls),
        ("capture", _capture),
        ("replay", _replay),
    )
}
