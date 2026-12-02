"""Read the canonical audio fragments for one agenda segment on a common clock."""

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


STATES = ("contiguous", "gap", "overlap", "uncertain")
ITEMS = (
    "Garden signs",
    "Market stalls",
    "Studio hours",
    "Bike lockers",
    "Rain barrels",
    "Tool library",
    "Park benches",
    "School mural",
)


def _fixtures():
    rng = Random(19581)
    states = list(STATES) * 192
    rng.shuffle(states)
    records = {}
    pools = {state: [] for state in STATES}
    # IDs share a distribution across recordings, fragments and all four outcomes.
    ids = iter(rng.sample(range(0x10000, 0x100000), 5 * len(states)))
    for state in states:
        recording, first, second, backup, asset = (f"{next(ids):x}" for _ in range(5))
        start = rng.randrange(30, 1300)
        cut = start + rng.randrange(12, 38)
        end = cut + rng.randrange(12, 45)
        shift = rng.randrange(1, 10)
        if state == "uncertain":
            right = cut + rng.choice((-shift, 0, shift))
            quality = rng.choice(
                ("left end estimated", "right start estimated", "both edges estimated")
            )
        else:
            right = cut + {"contiguous": 0, "gap": shift, "overlap": -shift}[state]
            quality = "both join edges exact"
        pair = [first, second]
        rng.shuffle(pair)
        records[recording] = dict(
            item=rng.choice(ITEMS),
            asset=asset,
            pair=pair,
            backup=backup,
            first=first,
            second=second,
            start=start,
            cut=cut,
            right=right,
            end=end,
            quality=quality,
            seconds=abs(right - cut),
            low=min(cut, right),
            high=max(cut, right),
            cue=rng.choice(
                (
                    "chair introduces the item",
                    "staff report begins",
                    "presenter opens discussion",
                )
            ),
            codec=rng.choice(("FLAC", "AAC", "Opus")),
            tracks=rng.choice(("mono", "stereo")),
        )
        pools[state].append(recording)
    return records, pools


RECORDS, POOLS = _fixtures()


def _cases(rng, count, *, state=None):
    for recording in rng.sample(POOLS[state] if state else tuple(RECORDS), count):
        row = RECORDS[recording]
        yield {"recording": recording, **row}


def _index(recording, item):
    row = RECORDS[recording]
    if row["item"] != item:
        return "No segment indexed for that item."
    return {
        "window": f"[{row['start']},{row['end']}) s",
        "room_a": row["pair"][0],
        "room_b": row["pair"][1],
        "backup": row["backup"],
    }


def _timing(recording, fragment_a, fragment_b):
    row = RECORDS[recording]
    ranges = {
        row["first"]: f"[{row['start']},{row['cut']})",
        row["second"]: f"[{row['right']},{row['end']})",
        row["backup"]: f"[{row['start']},{row['end']})",
    }
    result = {ref: ranges.get(ref, "not indexed") for ref in (fragment_a, fragment_b)}
    result["join"] = (
        row["quality"]
        if {fragment_a, fragment_b} == set(row["pair"])
        else "not a room-feed join"
    )
    return result


def _cue(recording, item):
    row = RECORDS[recording]
    return {"opening": row["cue"]} if row["item"] == item else "No cue for that item."


def _asset(recording):
    row = RECORDS[recording]
    return {"asset": row["asset"], "codec": row["codec"]}


def _channels(recording):
    return {"layout": RECORDS[recording]["tracks"]}


RECONSTRUCT = User(
    (
        "Reconstruct the {item} segment of recording {recording} from the room feed. Are the pieces continuous?",
        "For recording {recording}, lay out the {item} room audio in order and flag any join issue.",
        "What exact room-audio sequence covers {item} in {recording}? Don't fill missing audio from the backup.",
    )
)
FINDINGS = {
    "contiguous": "Room feed: {first} [{start},{cut}), then {second} [{right},{end}) s. The join at {cut} s is contiguous.",
    "gap": "Room feed: {first} [{start},{cut}), then {second} [{right},{end}) s. Audio is missing in [{low},{high}) s ({seconds} s).",
    "overlap": "Room feed: {first} [{start},{cut}), then {second} [{right},{end}) s. Their overlap is [{low},{high}) s ({seconds} s); don't count it twice.",
    "uncertain": "Nominal room-feed order: {first} [{start},{cut}), then {second} [{right},{end}) s. The join isn't exact ({timing.join}); continuity is unverified.",
}


def _sequence(state):
    return Task(
        f"sequence_{state}",
        (
            (
                RECONSTRUCT,
                Call(
                    "index", save_as="segment", recording="{recording}", item="{item}"
                ),
                Call(
                    "timing",
                    save_as="timing",
                    recording="{recording}",
                    fragment_a="{segment.room_a}",
                    fragment_b="{segment.room_b}",
                ),
                Assistant((FINDINGS[state],)),
            ),
        ),
        partial(_cases, state=state),
    )


def _read(tool, prompts, reply, **arguments):
    return Task(
        f"lookup_{tool}",
        ((User(prompts), Call(tool, **arguments), Assistant((reply,))),),
        _cases,
    )


RECORDING = Parameter(("recording", "recording_id"))
ITEM = Parameter(("item", "agenda_heading"))
SCHEMA = Schema(
    "meeting_record_fragment_sequence",
    (
        Tool(
            "index",
            ("segment_index", "find_recorded_segment"),
            (
                "List an item's indexed audio window and feed fragment IDs.",
                "Find room and backup audio refs for an agenda item.",
            ),
            (RECORDING, ITEM),
        ),
        Tool(
            "timing",
            ("fragment_intervals", "read_fragment_timing"),
            (
                "Read two fragment ranges on the meeting clock and join precision.",
                "Get half-open audio bounds in seconds and edge accuracy.",
            ),
            (
                RECORDING,
                Parameter(("fragment_a", "clip_one")),
                Parameter(("fragment_b", "clip_two")),
            ),
        ),
        Tool(
            "cue",
            ("transcript_opening", "segment_opening_cue"),
            (
                "Read the opening transcript cue for one agenda item.",
                "Find how the item's recorded discussion starts.",
            ),
            (RECORDING, ITEM),
        ),
        Tool(
            "asset",
            ("recording_asset", "get_audio_asset"),
            (
                "Read an audio asset's archive ID and encoding.",
                "Look up the stored audio master and codec.",
            ),
            (RECORDING,),
        ),
        Tool(
            "channels",
            ("audio_channels", "read_channel_layout"),
            (
                "Read the recording's channel layout.",
                "Tell whether the meeting audio is mono or stereo.",
            ),
            (RECORDING,),
        ),
    ),
    (
        *(_sequence(state) for state in STATES),
        _read(
            "index",
            (
                "Which room and backup fragment IDs are indexed for {item} in {recording}?",
                "Give me the audio index window and feed refs for {item}, recording {recording}.",
                "Find the indexed window and room/backup clips for {item} in {recording}; no timing audit.",
            ),
            "Indexed window: {result.window}. Room: {result.room_a}, {result.room_b}; backup: {result.backup}.",
            recording="{recording}",
            item="{item}",
        ),
        _read(
            "cue",
            (
                "What is the opening transcript cue for {item} in {recording}?",
                "How does the {item} discussion start in recording {recording}?",
                "Find the first transcript cue under {item} in {recording}.",
            ),
            "The opening cue is: {result.opening}.",
            recording="{recording}",
            item="{item}",
        ),
        _read(
            "asset",
            (
                "What audio asset and codec does recording {recording} use?",
                "Find the archived master ID and encoding for {recording}.",
                "Which stored audio master and format go with {recording}?",
            ),
            "Archive asset {result.asset} uses {result.codec}.",
            recording="{recording}",
        ),
        _read(
            "channels",
            (
                "Is recording {recording} mono or stereo?",
                "Look up the channel layout of recording {recording}.",
                "How is the audio for {recording} laid out? I only need the channels.",
            ),
            "Its channel layout is {result.layout}.",
            recording="{recording}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "timing": (direct_case, _timing),
    "cue": (direct_case, _cue),
    "asset": (direct_case, _asset),
    "channels": (direct_case, _channels),
}
