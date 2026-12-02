"""Crosswalk versioned segment maps by half-open source codepoint offsets."""

from functools import partial
from itertools import product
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

_START = (
    "I thought",
    "once again",
    "before dawn",
    "she asked",
    "after class",
    "he said",
    "we heard",
    "not today",
    "near noon",
    "they hoped",
    "just then",
    "at last",
    "on Tuesday",
    "over there",
    "you know",
    "this morning",
)
_END = (
    "the bell rang",
    "there was frost",
    "a door opened",
    "nobody stopped",
    "the rain eased",
    "it went quiet",
    "they went back",
    "the lights dimmed",
    "we could wait",
    "the latch slipped",
    "the kettle clicked",
    "he stayed put",
    "she turned left",
    "the lift arrived",
    "a bird called",
    "something moved",
)


def _render(parts):
    return ", ".join(f"[{start},{end})" for start, end in parts)


def _covers(parts, start, stop):
    cursor = start
    for left, right in parts:
        if cursor != left or not left < right <= stop:
            return False
        cursor = right
    return cursor == stop


def _fixtures():
    rng = Random(88167)
    grid = list(product(range(4), _START, _END))
    rng.shuffle(grid)
    clips, drafts, ledger = {}, {}, {}
    for case, opening, ending in grid:
        clip, candidate, receipt = (f"{rng.getrandbits(40):010x}" for _ in range(3))
        revision, other_revision = (f"R{n}" for n in rng.sample(range(2, 27), 2))
        left_edition, right_edition, alternate = (
            f"E{n}" for n in rng.sample(range(3, 49), 3)
        )
        start = rng.randrange(200)
        stop = start + len(opening) + 2 + len(ending)
        cut = start + len(opening) + rng.choice((0, 2))
        single, double = ((start, stop),), ((start, cut), (cut, stop))
        left, right = (
            (single, double) if rng.choice((True, False)) else (double, single)
        )
        right_source = revision
        if case == 0:
            faults = (
                ("source", "first", "last", "gap")
                if len(right) == 2
                else ("source", "first", "last")
            )
            fault = rng.choice(faults)
            if fault == "source":
                right_source = other_revision
            elif fault == "first":
                right = ((right[0][0] + 1, right[0][1]), *right[1:])
            elif fault == "gap":
                right = ((start, cut), (cut + 1, stop))
            else:
                right = (*right[:-1], (right[-1][0], right[-1][1] - 1))
        clips[clip] = {
            "text": f"{opening}; {ending}",
            "start": start,
            "stop": stop,
            "source": revision,
            "versions": {
                left_edition: (revision, left),
                right_edition: (right_source, right),
            },
            "left": left_edition,
            "right": right_edition,
            "candidate": candidate,
        }
        drafts[candidate] = clip, receipt
        # Registry observations are distinct from the source segmentation maps.
        observed_right = right_edition
        observed_revision = revision
        if case == 1:
            if rng.choice((True, False)):
                observed_right = alternate
            else:
                observed_revision = other_revision
        ledger[receipt] = {
            "source": observed_revision,
            "from": left_edition,
            "to": observed_right,
            "mapping": f"{_render(left)} → {_render(right)}",
        }
    return clips, drafts, ledger


_CLIPS, _DRAFTS, _LEDGER = _fixtures()


def _read_source(clip):
    row = _CLIPS[clip]
    return {
        "revision": row["source"],
        "range": f"[{row['start']},{row['stop']})",
        "text": row["text"],
    }


def _read_map(clip, edition):
    source, parts = _CLIPS[clip]["versions"][edition]
    return {"source": source, "bounds": _render(parts)}


def _compare(clip, earlier, later):
    row = _CLIPS[clip]
    if (earlier, later) != (row["left"], row["right"]):
        return {
            "from": earlier,
            "to": later,
            "finding": "This ordered edition pair is not supported.",
        }
    left_source, left = row["versions"][earlier]
    right_source, right = row["versions"][later]
    start, stop = row["start"], row["stop"]
    result = {
        "source": row["source"],
        "target": f"[{start},{stop})",
        "from": earlier,
        "to": later,
        "map_sources": f"{left_source} → {right_source}",
        "mapping": f"{_render(left)} → {_render(right)}",
    }
    if left_source != right_source or left_source != row["source"]:
        result["finding"] = (
            f"Map source revisions are {left_source} and {right_source}; both must be {row['source']}."
        )
    elif not (_covers(left, start, stop) and _covers(right, start, stop)):
        result["finding"] = f"The maps do not both cover [{start},{stop}) exactly."
    else:
        result["shape"] = "Split" if len(left) < len(right) else "Merge"
        result["finding"] = (
            f"{result['shape']}: both maps cover the exact span at {left_source}."
        )
        result["candidate"] = row["candidate"]
    return result


def _submit(candidate):
    clip, receipt = _DRAFTS[candidate]
    row = _CLIPS[clip]
    if _compare(clip, row["left"], row["right"]).get("candidate") != candidate:
        return {"status": "not linked"}
    return {"receipt": receipt}


def _audit(receipt):
    return _LEDGER[receipt]


def _cases(rng, count, intent):
    pool = {}
    for clip, row in _CLIPS.items():
        earlier, later = row["left"], row["right"]
        if intent == "source":
            pool[row["text"]] = {"clip": clip}
            continue
        if intent == "map":
            edition = rng.choice((earlier, later))
            pool[row["versions"][edition]] = {"clip": clip, "edition": edition}
            continue
        fields = {"clip": clip, "earlier": earlier, "later": later}
        if intent == "inspect":
            pool[(row["text"], row["start"], row["source"])] = fields
            continue
        comparison = _compare(clip, earlier, later)
        if "candidate" not in comparison:
            if intent == "blocked":
                pool[row["text"]] = fields
            continue
        receipt = _DRAFTS[row["candidate"]][1]
        audit = _audit(receipt)
        if intent == "receipt":
            pool[tuple(audit.values())] = {"receipt": receipt}
        else:
            state = (
                "confirmed"
                if all(audit[key] == comparison[key] for key in audit)
                else "discrepancy"
            )
            if intent == state:
                pool[(row["text"], row["start"], row["source"])] = fields
    yield from rng.sample(tuple(pool.values()), count)


_LINK = User(
    (
        "For {clip}, register the crosswalk {earlier} to {later} only if both maps cover the exact same source span at its revision. Verify the link; no resegmentation.",
        "Link {earlier} → {later} on {clip} if both maps give complete, gapless coverage at the pinned source revision. Check the registry without editing either map.",
        "Compare {clip}'s {earlier} and {later} maps in that order. Only file the split or merge if their coverage matches the whole pinned span; then verify.",
    )
)
_COMPARE = Call(
    "compare", clip="{clip}", earlier="{earlier}", later="{later}", save_as="match"
)
_FILE = Call("submit", candidate="{match.candidate}", save_as="write")
_CHECK = Call("audit", receipt="{write.receipt}", save_as="registry")

_CLIP = Parameter(("clip", "span_id"))
SCHEMA = Schema(
    "linguistics_transcript_segmentation_crosswalk",
    (
        Tool(
            "source",
            ("read_segmentation_source", "read_immutable_span"),
            (
                "Read verbatim source, revision and exact codepoint range.",
                "Get source text and its half-open offsets.",
            ),
            (_CLIP,),
        ),
        Tool(
            "map",
            ("read_segment_edition", "inspect_boundaries"),
            (
                "Read one edition's ordered intervals and source revision.",
                "Fetch the specified segment map, including its pinned source version.",
            ),
            (_CLIP, Parameter(("edition", "map_version"))),
        ),
        Tool(
            "compare",
            ("compare_segment_maps", "preview_boundary_crosswalk"),
            (
                "Compare ordered editions against the source range and revision.",
                "Check whether two maps can be linked by exact split or merge coverage.",
            ),
            (
                _CLIP,
                Parameter(("earlier", "from_edition")),
                Parameter(("later", "to_edition")),
            ),
        ),
        Tool(
            "submit",
            ("register_segment_crosswalk", "file_map_link"),
            (
                "Register an eligible crosswalk; never edits segments.",
                "Write a map link from a candidate and return its registry receipt.",
            ),
            (Parameter(("candidate", "map_link_key")),),
        ),
        Tool(
            "audit",
            ("read_crosswalk_registry", "inspect_map_link_receipt"),
            (
                "Read independently observed registry mapping and versions by receipt.",
                "Retrieve the persisted link's source, editions and offset map.",
            ),
            (Parameter(("receipt", "registry_token")),),
        ),
    ),
    (
        Task(
            "source-offsets",
            (
                (
                    User(
                        (
                            "Give me the original text and exact offsets for {clip}, including the source revision.",
                            "What does the immutable span {clip} contain, and what is its pinned character range?",
                            "Read the source behind {clip}. Show its literal text, revision and half-open bounds.",
                        )
                    ),
                    Call("source", clip="{clip}"),
                    Assistant(
                        ("Source {result.revision} {result.range}: {result.text!r}.",)
                    ),
                ),
            ),
            partial(_cases, intent="source"),
        ),
        Task(
            "edition-boundaries",
            (
                (
                    User(
                        (
                            "List the segment bounds in edition {edition} for {clip} and name its source revision.",
                            "Which intervals does {edition} actually store for {clip}, and against which character source revision?",
                            "Read only {clip}'s {edition} map: keep the range order and give the pinned source revision.",
                        )
                    ),
                    Call("map", clip="{clip}", edition="{edition}"),
                    Assistant(
                        (
                            "{edition} on source {result.source}, in map order: {result.bounds}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="map"),
        ),
        Task(
            "inspect-crosswalk",
            (
                (
                    User(
                        (
                            "Explain how {earlier} maps to {later} on {clip}. Include any coverage or revision blocker, and don't register anything.",
                            "For {clip}, compare the bounds in {earlier} and {later} in that order. Diagnose any gap, split or merge without filing a link.",
                            "Dry run only: can {earlier} crosswalk to {later} for {clip}? Show both offset maps and point out any gaps or revision mismatch.",
                        )
                    ),
                    _COMPARE,
                    Assistant(
                        ("{match.mapping}. {match.finding} No link registered.",)
                    ),
                ),
            ),
            partial(_cases, intent="inspect"),
        ),
        Task(
            "registry-receipt",
            (
                (
                    User(
                        (
                            "Which source revision, editions and mapping are actually stored under crosswalk receipt {receipt}?",
                            "Read crosswalk receipt {receipt}, including its recorded offset intervals in order.",
                            "Look up the registry entry for {receipt}. Give me the source and directional map as stored, without filing another link.",
                        )
                    ),
                    Call("audit", receipt="{receipt}"),
                    Assistant(
                        (
                            "Registry on {result.source}: {result.from} → {result.to}; {result.mapping}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "ineligible-crosswalk",
            (
                (
                    _LINK,
                    _COMPARE,
                    Assistant(
                        (
                            "{match.finding} I didn't register a link or change the segments.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "confirmed-crosswalk",
            (
                (
                    _LINK,
                    _COMPARE,
                    _FILE,
                    _CHECK,
                    Assistant(
                        (
                            "{match.shape} verified on {registry.source}, {registry.from} → {registry.to}: {registry.mapping}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="confirmed"),
        ),
        Task(
            "unconfirmed-crosswalk",
            (
                (
                    _LINK,
                    _COMPARE,
                    _FILE,
                    _CHECK,
                    Assistant(
                        (
                            "I can't verify the link: the registry shows {registry.source}, {registry.from} → {registry.to}, but the {match.shape} preview required {match.source}, {match.from} → {match.to}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="discrepancy"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "source": (direct_case, _read_source),
    "map": (direct_case, _read_map),
    "compare": (direct_case, _compare),
    "submit": (direct_case, _submit),
    "audit": (direct_case, _audit),
}
