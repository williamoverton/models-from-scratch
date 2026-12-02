from decimal import Decimal
from hashlib import blake2s

from ...schema_types import Assistant, Call, Schema, Task, Tool, User, direct_case
from ...schema_types import Parameter as P


# These are fictional house profiles, not universal platform standards.
PROFILES = {
    "Harbor": (-16, -1, "stereo"),
    "Juniper": (-19, -2, "mono"),
    "Slate": (-23, -1, "5.1"),
    "Cedar": (-18, -2, "stereo"),
}
LAYOUTS = {"stereo": "L,R", "mono": "M", "5.1": "L,R,C,LFE,Ls,Rs"}
PROFILE_NAMES = tuple(PROFILES)


def read_spec(profile):
    loudness, ceiling, layout = PROFILES[profile]
    return {
        "profile": profile,
        "target": loudness,
        "ceiling": ceiling,
        "layout": layout,
    }


def fixture(number):
    profile, mode, level, channel = blake2s(
        str(number).encode(), digest_size=4
    ).digest()
    return PROFILE_NAMES[profile % len(PROFILES)], mode % 5, level % 7 + 1, channel


def source_measurements(number):
    profile, mode, offset, channel = fixture(number)
    target, ceiling, layout = PROFILES[profile]
    if mode == 0:
        return target, ceiling - offset, layout
    if mode == 1:
        return target - offset, ceiling - offset - 1, layout
    if mode == 2:
        return target, ceiling + 1 + offset % 2, layout
    if mode == 3:
        other = tuple(item for item in LAYOUTS if item != layout)
        return target, ceiling - offset, other[channel % len(other)]
    return target - offset, ceiling, layout


def meter(asset):
    number = int(asset.removeprefix("M-"))
    source = number if number < 50000 else (number - 50000) // len(PROFILES) + 10000
    loudness, peak, layout = source_measurements(source)
    reading = {"asset": asset, "lufs": loudness, "dbtp": peak, "layout": layout}
    if number >= 50000:
        profile = PROFILE_NAMES[(number - 50000) % len(PROFILES)]
        target, ceiling, expected = PROFILES[profile]
        pre_limit_peak = peak + target - loudness
        # Some hard-limited test copies lose integrated level; grade the remeasurement.
        residual = int(pre_limit_peak - ceiling >= 4)
        peak = min(pre_limit_peak, ceiling)
        loudness = target - residual
        reading.update(
            lufs=loudness,
            dbtp=peak,
            status=(
                "passes"
                if loudness == target and peak <= ceiling and layout == expected
                else "still misses"
            ),
        )
    return reading


def labels(asset):
    return LAYOUTS[meter(asset)["layout"]]


def plan(profile, lufs, dbtp, layout):
    target, ceiling, expected = PROFILES[profile]
    gain = target - Decimal(lufs)
    limit = Decimal(dbtp) + gain > ceiling
    if layout != expected:
        return {
            "recommendation": f"get an approved {layout}-to-{expected} channel map first"
        }
    changes = []
    if gain:
        changes.append(f"apply {gain:+g} dB gain")
    if limit:
        changes.append(f"limit true peak to {ceiling} dBTP")
    return {"recommendation": ", then ".join(changes) or "leave the mix unchanged"}


def render(asset, profile):
    source = int(asset.removeprefix("M-"))
    target, ceiling, expected = PROFILES[profile]
    loudness, peak, layout = source_measurements(source)
    if layout != expected or (target == loudness and peak <= ceiling):
        return {"status": "no authorized level correction applies"}
    number = 50000 + (source - 10000) * len(PROFILES) + PROFILE_NAMES.index(profile)
    return {"copy": f"M-{number}", "status": "offline level correction only"}


def cases(modes):
    def generate(rng, count):
        for _ in range(count):
            while True:
                number = rng.randrange(10000, 20000)
                profile, mode, _, _ = fixture(number)
                if mode in modes:
                    break
            yield {"asset": f"M-{number}", "profile": profile}

    return generate


AUDIT = User(
    (
        "Check mix {asset} against {profile}. If it misses the spec, give me a fix to consider; don't render anything.",
        "Does {asset} meet the {profile} handoff? If not, recommend a correction without creating a copy.",
        "Review {asset} for {profile} delivery. I want advice for any failures, not a new file.",
    )
)
SHIP = User(
    (
        "For {asset} under {profile}, simulate a level-only correction on a copy if needed and if the layout already matches. Retest any copy; do not remap.",
        "Can {asset} go out under {profile}? If only levels fail, make and remeasure a simulated copy. Leave channel mapping alone.",
        "Use {profile} to check {asset}. You may simulate and meter a corrected copy for level problems only, never change its channel layout.",
    )
)
SPEC = Call("spec", save_as="specification", profile="{profile}")
METER = Call("meter", save_as="reading", asset="{asset}")
PLAN = Call(
    "plan",
    profile="{specification.profile}",
    lufs="{reading.lufs}",
    dbtp="{reading.dbtp}",
    layout="{reading.layout}",
)
PASS = Assistant(
    (
        "{asset} meets {profile}: {reading.lufs} LUFS, {reading.dbtp} dBTP and {reading.layout}. No correction needed.",
    )
)
LAYOUT_HOLD = Assistant(
    (
        "{asset} is {reading.layout}; {profile} needs {specification.layout}. No copy made. A channel map needs approval.",
    )
)

SCHEMA = Schema(
    id="audio_mix_delivery_diagnosis",
    offer_all_tools=True,
    tools=(
        Tool(
            "spec",
            ("read_delivery_profile", "lookup_audio_spec"),
            (
                "Read a house loudness target, true-peak ceiling and layout.",
                "Get the audio delivery limits for a named profile.",
            ),
            (P(("profile", "delivery_profile")),),
        ),
        Tool(
            "meter",
            ("meter_mix", "measure_audio_copy"),
            (
                "Measure LUFS, dBTP and layout of a source or offline copy.",
                "Read integrated loudness, true peak and layout by asset ID.",
            ),
            (P(("asset", "mix_id")),),
        ),
        Tool(
            "plan",
            ("propose_mix_adjustment", "advise_delivery_fix"),
            (
                "Recommend, but do not apply, corrections using a profile and measured LUFS, dBTP and layout.",
                "Suggest a delivery fix from measurements; creates no copy.",
            ),
            (
                P(("profile", "delivery_profile")),
                P(("lufs", "integrated_loudness")),
                P(("dbtp", "true_peak")),
                P(("layout", "channels")),
            ),
        ),
        Tool(
            "render",
            ("simulate_level_render", "make_level_test_copy"),
            (
                "Simulate gain and limiting on a copy for a house profile; no remapping.",
                "Create an offline copy with level correction only; returns its ID.",
            ),
            (P(("asset", "mix_id")), P(("profile", "delivery_profile"))),
        ),
        Tool(
            "labels",
            ("read_channel_order", "inspect_mix_labels"),
            (
                "Read ordered channel labels, not loudness or peaks.",
                "List the channel labels on a mix in stream order.",
            ),
            (P(("asset", "mix_id")),),
        ),
    ),
    tasks=(
        Task("audit_a", ((AUDIT, METER, SPEC, PASS),), cases((0,))),
        Task(
            "audit_b",
            (
                (
                    AUDIT,
                    METER,
                    SPEC,
                    PLAN,
                    Assistant(
                        (
                            "Measured {reading.lufs} LUFS, {reading.dbtp} dBTP, {reading.layout}. For {profile}: {result.recommendation}. No copy made.",
                        )
                    ),
                ),
            ),
            cases((1, 2, 3, 4)),
        ),
        Task("handoff_a", ((SHIP, SPEC, METER, LAYOUT_HOLD),), cases((3,))),
        Task(
            "handoff_b",
            (
                (
                    SHIP,
                    SPEC,
                    METER,
                    Call(
                        "render",
                        save_as="rendered",
                        asset="{reading.asset}",
                        profile="{specification.profile}",
                    ),
                    Call("meter", asset="{rendered.copy}"),
                    Assistant(
                        (
                            "Retest: {result.asset} {result.status} {profile} at {result.lufs} LUFS, {result.dbtp} dBTP and {result.layout}. The source is unchanged.",
                        )
                    ),
                ),
            ),
            cases((1, 2, 4)),
        ),
        Task("handoff_c", ((SHIP, SPEC, METER, PASS),), cases((0,))),
        Task(
            "profile_reference",
            (
                (
                    User(
                        (
                            "What's the LUFS target, dBTP ceiling and channel layout for {profile}? I don't have a mix yet.",
                            "Send the written audio limits for {profile}, not measurements of any file.",
                            "Open the {profile} delivery profile. I need its integrated level, true-peak cap and layout.",
                        )
                    ),
                    SPEC,
                    Assistant(
                        (
                            "{profile}: {specification.target} LUFS, up to {specification.ceiling} dBTP, {specification.layout}.",
                        )
                    ),
                ),
            ),
            cases((0, 1, 2, 3, 4)),
        ),
        Task(
            "patch_sheet",
            (
                (
                    User(
                        (
                            "What order are the channels in on {asset}? Updating the patch sheet, not checking levels.",
                            "Read the channel labels on {asset} in stream order. Don't move them.",
                            "I need the ordered audio channel labels for {asset}, no render.",
                        )
                    ),
                    Call("labels", asset="{asset}"),
                    Assistant(("Channel order on {asset}: {result}.",)),
                ),
            ),
            cases((0, 1, 2, 3, 4)),
        ),
    ),
)

SIMULATIONS = {
    "spec": (direct_case, read_spec),
    "meter": (direct_case, meter),
    "plan": (direct_case, plan),
    "render": (direct_case, render),
    "labels": (direct_case, labels),
}
