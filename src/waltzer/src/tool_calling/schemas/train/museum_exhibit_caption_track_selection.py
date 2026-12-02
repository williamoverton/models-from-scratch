"""Select only the explicitly requested caption track or the configured default."""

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


TRACKS = ("en", "fr", "es", "de", "it", "pt")


def _catalog():
    rng = Random(764309)
    players, manifests, readings = {}, {}, {}
    refs = iter(rng.sample(range(0x100000, 0x1000000), 70000))
    for _ in range(7000):
        player, manifest, neighbor, audit_receipt = (
            f"{next(refs):06x}" for _ in range(4)
        )
        requested, default = rng.choices(TRACKS, k=2)
        available = tuple(sorted(rng.sample(TRACKS, rng.randrange(1, len(TRACKS) + 1))))
        prior = rng.choice((*available, "off"))
        placement = rng.choice(("lower edge", "upper edge", "separate caption panel"))
        operations = {}
        players[player] = (
            manifest,
            neighbor,
            default,
            requested,
            operations,
            audit_receipt,
            placement,
        )
        manifests[manifest] = available
        for track in TRACKS:
            receipt = f"{next(refs):06x}"
            if track in available:
                operations[track] = receipt
                readings[receipt] = (player, track if rng.randrange(5) else prior)
        readings[audit_receipt] = (player, prior)
    return players, manifests, readings


PLAYERS, MANIFESTS, READINGS = _catalog()


def _profile(player):
    manifest, _, default, *_ = PLAYERS[player]
    return {"manifest": manifest, "default": default}


def _inventory(manifest):
    return {"available": ", ".join(MANIFESTS[manifest])}


def _select(player, track):
    operations = PLAYERS[player][4]
    if track not in operations:
        return {"status": "track unavailable"}
    return {"status": "accepted", "receipt": operations[track]}


def _readback(player, receipt):
    reading = READINGS.get(receipt)
    if reading is None or reading[0] != player:
        return {"track": "not recorded"}
    return {"track": reading[1]}


def _layout(player):
    return {"placement": PLAYERS[player][-1]}


def _outcome(player, explicit):
    _, _, default, requested, operations, _, _ = PLAYERS[player]
    track = requested if explicit else default
    if track not in operations:
        return "unavailable"
    if READINGS[operations[track]][1] != track:
        return "readback_differs"
    if explicit and track == default:
        return "matches_default"
    return "confirmed"


def _cases(rng, count, *, explicit=False, outcome=None):
    pool = [
        player
        for player in PLAYERS
        if outcome is None or _outcome(player, explicit) == outcome
    ]
    for player in rng.sample(pool, count):
        manifest, neighbor, default, requested, _, receipt, _ = PLAYERS[player]
        yield {
            "player": player,
            "neighbor": neighbor,
            "manifest": manifest,
            "wanted": requested,
            "track_to_set": requested if explicit else default,
            "receipt": receipt,
        }


PLAYER = Parameter(("player", "exhibit_player"))
MANIFEST = Parameter(("manifest", "caption_manifest"))
RECEIPT = Parameter(("receipt", "caption_operation"))
PROFILE = Call("profile", player="{player}", save_as="profile")
TRACK_LIST = Call("inventory", manifest="{profile.manifest}", save_as="tracks")
EXPLICIT = User(
    (
        "Use caption track {wanted} on {player} if it's available and verify it. Leave neighboring player {neighbor} alone; don't substitute a track.",
        "On {player} only, select {wanted} captions if playable and check the decoder. Don't fall back; {neighbor} is a separate display.",
        "I want exactly {wanted} captions on {player}, not on {neighbor}. Confirm the rendered track if you can set it; leave things as-is if it's unavailable.",
    )
)
DEFAULT = User(
    (
        "Turn on captions on {player} only. I have no track preference, so use its configured default if available and verify it. Leave {neighbor} alone.",
        "Set {player} to its default captions if playable and check the decoder. I haven't picked a track. Don't touch {neighbor}.",
        "I don't have a caption choice for {player}; select and verify the default there if it is available. No changes on {neighbor}.",
    )
)


def _selection_task(explicit, outcome):
    trace = (EXPLICIT if explicit else DEFAULT, PROFILE, TRACK_LIST)
    chosen = "{wanted}" if explicit else "{profile.default}"
    if outcome == "unavailable":
        reply = f"{'Requested' if explicit else 'Default'} track {chosen} isn't available on {{player}}. Available: {{tracks.available}}. I made no change."
    else:
        trace += (
            Call(
                "select", player="{player}", track="{track_to_set}", save_as="command"
            ),
            Call(
                "readback",
                player="{player}",
                receipt="{command.receipt}",
                save_as="decoded",
            ),
        )
        if outcome == "readback_differs":
            reply = f"{{player}} accepted {chosen}, but the decoder reports {{decoded.track}}. I can't confirm the requested change; {{neighbor}} received no command."
        else:
            reply = f"The decoder confirms {'your chosen' if explicit else 'the default'} track {{decoded.track}} on {{player}}. No command was sent to {{neighbor}}."
    intent = "explicit" if explicit else "default"
    return Task(
        f"{intent}_{outcome}",
        (trace + (Assistant((reply,)),),),
        partial(_cases, explicit=explicit, outcome=outcome),
    )


SCHEMA = Schema(
    id="museum_exhibit_caption_track_selection",
    offer_all_tools=True,
    tools=(
        Tool(
            "profile",
            ("read_player_caption_profile", "get_caption_default_and_manifest"),
            (
                "Read the player's configured default and its manifest ref.",
                "Get the intended default track and linked caption inventory key.",
            ),
            (PLAYER,),
        ),
        Tool(
            "inventory",
            ("list_playable_caption_tracks", "read_caption_manifest"),
            (
                "List caption tracks available to play on this manifest.",
                "Read the playable caption track codes from the specified inventory.",
            ),
            (MANIFEST,),
        ),
        Tool(
            "select",
            ("set_player_caption_track", "request_exhibit_caption_track"),
            (
                "Request a caption track on one player; return an operation receipt.",
                "Submit a track choice for a single player and return its command key.",
            ),
            (PLAYER, Parameter(("track", "track_code"))),
        ),
        Tool(
            "readback",
            ("read_rendered_caption_track", "verify_caption_decoder_track"),
            (
                "Read the decoder's observed track for a player and receipt.",
                "Get actual rendered caption track from a recorded operation.",
            ),
            (PLAYER, RECEIPT),
        ),
        Tool(
            "layout",
            ("read_caption_placement", "get_caption_display_layout"),
            (
                "Read where a player's captions are displayed.",
                "Look up the configured on-screen or separate-panel caption placement.",
            ),
            (PLAYER,),
        ),
    ),
    tasks=(
        *(
            _selection_task(True, outcome)
            for outcome in (
                "confirmed",
                "matches_default",
                "unavailable",
                "readback_differs",
            )
        ),
        *(
            _selection_task(False, outcome)
            for outcome in ("confirmed", "unavailable", "readback_differs")
        ),
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "What caption tracks can I pick from manifest {manifest}? I haven't made a choice.",
                            "Read the playable track list for {manifest}; don't select one yet.",
                            "Show the installed caption choices in {manifest}, with no playback change.",
                        )
                    ),
                    Call("inventory", manifest="{manifest}"),
                    Assistant(
                        (
                            "Playable tracks on {manifest}: {result.available}. I didn't change the selection.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_rendered_track",
            (
                (
                    User(
                        (
                            "For caption receipt {receipt}, which track did the decoder report on {player}?",
                            "Check what really rendered on {player} for {receipt}. No new command.",
                            "Inspect the caption readback for {player}, receipt {receipt}; don't change the selection.",
                        )
                    ),
                    Call("readback", player="{player}", receipt="{receipt}"),
                    Assistant(
                        (
                            "The decoder's reading for {player} at {receipt}: {result.track}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "display_placement",
            (
                (
                    User(
                        (
                            "Where are captions displayed for player {player}? I don't need a track selected.",
                            "Find the caption placement on {player}; keep the current track as-is.",
                            "Do subtitles on {player} appear on the image or on a separate panel? Just read the layout.",
                        )
                    ),
                    Call("layout", player="{player}"),
                    Assistant(("Caption placement for {player}: {result.placement}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "profile": (direct_case, _profile),
    "inventory": (direct_case, _inventory),
    "select": (direct_case, _select),
    "readback": (direct_case, _readback),
    "layout": (direct_case, _layout),
}
