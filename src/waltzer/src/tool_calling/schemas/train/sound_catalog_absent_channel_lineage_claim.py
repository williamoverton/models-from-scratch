"""Keep proven parent identity separate from channel and mix lineage claims."""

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


def _files():
    rng = Random(372846)
    numbers = rng.sample(range(1000, 10000), 520)
    parents = iter(rng.sample(range(1000, 10000), len(numbers) * 2))
    for number in numbers:
        original, other = (f"src-{next(parents)}" for _ in range(2))
        proposed = rng.choice((original, original, original, other, "unlisted"))
        witnessed = rng.choice(
            (original, original, original, original, other, "no match")
        )
        path_parent = rng.choice((original, original, original, other))
        path = rng.choice(
            (
                "stereo summed to mono",
                "left channel copied alone",
                "right channel copied alone",
                "no routing entry",
            )
        )
        yield (
            f"clip-{number}",
            (
                rng.choice(
                    (
                        "page turn",
                        "coffee grinder hum",
                        "squeaky sign",
                        "cloth rustle",
                        "spring rain",
                    )
                ),
                {
                    "parent": proposed,
                    "tag": rng.choice(
                        ("left channel only", "mono mix", "mono, origin unclear")
                    ),
                },
                {"parent": witnessed, "ref": f"T{rng.randrange(10000, 90000)}"},
                {
                    "delivered": "one mono channel",
                    "second": rng.choice(("never inventoried", "not retained")),
                },
                {"parent": path_parent, "path": path},
            ),
        )


FILES = dict(_files())


def _intake(clip):
    return FILES[clip][1]


def _transfer(clip):
    return FILES[clip][2]


def _channels(clip):
    return FILES[clip][3]


def _routing(clip, parent):
    route = FILES[clip][4]
    path = route["path"] if parent == route["parent"] else "no routing entry"
    return {"path": path}


def _record(clip, parent, transfer):
    observed = _transfer(clip)
    if (
        parent == _intake(clip)["parent"] == observed["parent"]
        and parent != "unlisted"
        and transfer == observed["ref"]
    ):
        return {"recorded_parent": parent}
    return {"recorded_parent": "none"}


def _outcome(clip):
    proposed = _intake(clip)["parent"]
    if proposed == "unlisted":
        return "unlisted"
    observed = _transfer(clip)["parent"]
    if proposed != observed:
        return "unconfirmed"
    if _routing(clip, observed)["path"] == "no routing entry":
        return "parent_only"
    return "route_known"


def _cases(rng, count, *, outcome=None):
    pool = [clip for clip in FILES if outcome is None or _outcome(clip) == outcome]
    for clip in rng.choices(pool, k=count):
        sound, intake, transfer, _, route = FILES[clip]
        candidates = [
            parent
            for parent in (intake["parent"], transfer["parent"], route["parent"])
            if parent not in ("unlisted", "no match")
        ]
        yield {"clip": clip, "sound": sound, "query": rng.choice(candidates)}


CLIP = Parameter(("clip", "item_id"))
INTAKE = Call("intake", clip="{clip}", save_as="intake")
TRANSFER = Call("transfer", clip="{clip}", save_as="transfer")
REVIEW = User(
    (
        "Only mono was delivered for {clip} ({sound}). Save just the parent if intake and independent transfer match. For that verified pair report documented routing; never save a transform.",
        "Review single-channel {clip}: confirm the intake parent against the transfer log before saving that link alone. For a confirmed pair, tell me whether routing documents a mix or a channel copy.",
        "Check {clip} ({sound}), which has no second channel. Save only a parent named on both intake and transfer; for a matching pair report documented routing separately. Do not save a mix or channel label.",
    )
)


def _conditional(outcome):
    trace = (REVIEW, INTAKE)
    if outcome == "unlisted":
        reply = "Intake names no parent to confirm. Its “{intake.tag}” tag establishes neither identity nor routing. Nothing saved."
    else:
        trace += (TRANSFER,)
        if outcome == "unconfirmed":
            reply = "Nothing saved. Intake names {intake.parent}; independent transfer reports {transfer.parent}. The intake tag does not prove routing."
        else:
            trace += (
                Call(
                    "record",
                    clip="{clip}",
                    parent="{transfer.parent}",
                    transfer="{transfer.ref}",
                    save_as="link",
                ),
                Call("routing", clip="{clip}", parent="{link.recorded_parent}"),
            )
            if outcome == "parent_only":
                reply = "Saved only parent {link.recorded_parent}. No routing entry for that pair; the intake tag “{intake.tag}” does not establish mix or channel provenance."
            else:
                reply = "Saved only parent {link.recorded_parent}. Separate routing evidence says {result.path}; no transform was saved."
    return Task(
        outcome, (trace + (Assistant((reply,)),),), partial(_cases, outcome=outcome)
    )


SCHEMA = Schema(
    id="sound_catalog_absent_channel_lineage_claim",
    tools=(
        Tool(
            "intake",
            ("read_intake_card", "lookup_source_suggestion"),
            (
                "Read the intake parent suggestion and unverified audio tag.",
                "Get the cataloged source proposal, not proof.",
            ),
            (CLIP,),
        ),
        Tool(
            "transfer",
            ("read_transfer_witness", "lookup_transfer_parent"),
            (
                "Find the independently logged direct parent and reference.",
                "Check parent identity in the separate ingest transfer log.",
            ),
            (CLIP,),
        ),
        Tool(
            "channels",
            ("inventory_delivered_channels", "read_channel_inventory"),
            (
                "Read delivered and missing channel inventory, not signal routing.",
                "Show which channels are inventoried for the delivered copy.",
            ),
            (CLIP,),
        ),
        Tool(
            "routing",
            ("read_pair_routing", "lookup_signal_path"),
            (
                "Find documented routing for an exact child-parent pair.",
                "Look up whether the pair has a mix or channel-copy routing entry.",
            ),
            (CLIP, Parameter(("parent", "source_id"))),
        ),
        Tool(
            "record",
            ("save_parent_link", "file_verified_source"),
            (
                "Save only a corroborated parent link with its transfer reference.",
                "File verified source identity, without changing transform tags.",
            ),
            (
                CLIP,
                Parameter(("parent", "source_id")),
                Parameter(("transfer", "transfer_ref")),
            ),
        ),
    ),
    tasks=(
        Task(
            "delivered_channels",
            (
                (
                    User(
                        (
                            "For {clip} ({sound}), which channels are in the delivered inventory? Do not infer the source or mix.",
                            "Show the channel inventory on {clip}; I only need what is delivered and what happened to the second slot.",
                            "Read the delivered channel inventory for {clip}, not the parent or routing notes.",
                        )
                    ),
                    Call("channels", clip="{clip}"),
                    Assistant(
                        (
                            "Delivered: {result.delivered}; second channel: {result.second}. That is not routing evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "transfer_note",
            (
                (
                    User(
                        (
                            "Who is named as the direct parent of {clip} in the transfer log, and what is the reference?",
                            "Show the independent transfer witness for {clip}, not the original intake suggestion.",
                            "Read the transfer log for {clip} ({sound}); give me its observed parent and reference without filing anything.",
                        )
                    ),
                    Call("transfer", clip="{clip}"),
                    Assistant(("Transfer {result.ref}: {result.parent}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_routing",
            (
                (
                    User(
                        (
                            "Look up just the routing entry from {query} into {clip}; no changes or parent claim.",
                            "For the proposed pair {query} → {clip}, is a mix or single-channel route documented? Do not change the catalog.",
                            "Check the signal path for {clip} from {query}, not whether the parent link is approved.",
                        )
                    ),
                    Call("routing", clip="{clip}", parent="{query}"),
                    Assistant(("Routing for that exact pair: {result.path}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_claim",
            (
                (
                    User(
                        (
                            "What parent and sound-source tag does intake suggest for {clip}? Do not verify or change them.",
                            "Read only the intake claims for {clip} ({sound}), even if unconfirmed.",
                            "Pull the original source suggestion and descriptive tag for {clip}, not the transfer or routing log.",
                        )
                    ),
                    INTAKE,
                    Assistant(
                        (
                            "Intake suggests parent {intake.parent} and tags the sound “{intake.tag}”; these are unverified claims.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        *(
            _conditional(outcome)
            for outcome in ("unlisted", "unconfirmed", "parent_only", "route_known")
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("intake", _intake),
        ("transfer", _transfer),
        ("channels", _channels),
        ("routing", _routing),
        ("record", _record),
    )
}
