"""Check a nested seam against its linked points before previewing a grade."""

from functools import partial
from itertools import product
import random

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


_TARGET_SIZES = tuple(str(size) for size in range(28, 64, 2))


def _records():
    rng = random.Random(416)
    axes = list(
        product(
            range(42, 60), range(13, 33), ("matched", "missing", "reversed", "foreign")
        )
    )
    refs = rng.sample(range(10000, 99999), 3 * len(axes))
    for i, (lead, gap, variant) in enumerate(axes):
        seam, walk, registry = (str(n) for n in refs[3 * i : 3 * i + 3])
        points = rng.sample(list("ABCDEFGHJKLMNPQRSTVWXYZ"), 4)
        a, b, c, d = points
        # All distances run from the marked origin, regardless of drawing direction.
        source = [(a, lead), (b, lead + gap)]
        mate_lead = lead + rng.randrange(-3, 4)
        mate_gap = gap + rng.randrange(-2, 3)
        mate = [(c, mate_lead), (d, mate_lead + mate_gap)]
        if variant == "missing":
            mate.pop(rng.randrange(2))
        elif variant == "reversed":
            mate = [(d, mate_lead), (c, mate_lead + mate_gap)]
        labels = rng.sample(("front", "back", "facing", "yoke", "gusset", "lining"), 3)
        left, right, other = labels
        owners = {a: left, b: left, c: right, d: right}
        if variant == "foreign":
            owners[rng.choice(points)] = other
        links = [(a, c), (b, d)]
        rng.shuffle(links)
        rng.shuffle(source)
        rng.shuffle(mate)
        sizes = tuple(sorted(rng.sample(_TARGET_SIZES, 2)))
        yield seam, (walk, registry, left, right, links, source, mate, owners, sizes)


_SEAMS = dict(_records())
_WALKS = {row[0]: row for row in _SEAMS.values()}
_REGISTRIES = {row[1]: row for row in _SEAMS.values()}


def _links(seam):
    walk, registry, left, right, links, *_ = _SEAMS[seam]
    pairs = " ".join(f"{a}:{b}" for a, b in links)
    return {
        "panels": f"{left}/{right}",
        "links": pairs,
        "walk": walk,
        "registry": registry,
    }


def _walk(walk):
    _, _, _, _, _, source, mate, _, _ = _WALKS[walk]
    return {
        key: " ".join(f"{p}@{mm}" for p, mm in points)
        for key, points in (("source_mm", source), ("mate_mm", mate))
    }


def _owners(registry):
    return {"owners": _REGISTRIES[registry][7]}


def _sizes(seam):
    return {"sizes": "/".join(_SEAMS[seam][8])}


def _status(row):
    _, _, left, right, links, measured_source, measured_mate, owners, _ = row
    pairs = dict(links)
    observed_source = tuple(
        p for p, _ in sorted(measured_source, key=lambda point: point[1])
    )
    observed_mate = tuple(
        p for p, _ in sorted(measured_mate, key=lambda point: point[1])
    )
    if pairs.keys() != set(observed_source) or set(pairs.values()) != set(
        observed_mate
    ):
        return "missing"
    if tuple(pairs[p] for p in observed_source) != observed_mate:
        return "reversed"
    if any(
        owners[p] != owner
        for points, owner in ((pairs, left), (pairs.values(), right))
        for p in points
    ):
        return "foreign"
    return "matched"


def _preview(seam, size):
    row = _SEAMS[seam]
    if _status(row) != "matched" or size not in row[8]:
        return {"status": "ineligible"}
    return {"status": "preview ready; seam only"}


def _cases(rng, count, *, status):
    target_status = "matched" if status == "size_unavailable" else status
    eligible = [
        (seam, row) for seam, row in _SEAMS.items() if _status(row) == target_status
    ]
    for seam, row in rng.sample(eligible, count):
        sizes = row[8]
        if status == "size_unavailable":
            # Request from the same catalog, independent of the measured walk.
            sizes = tuple(size for size in _TARGET_SIZES if size not in sizes)
        size = rng.choice(sizes)
        yield {"seam": seam, "walk": row[0], "size": size}


SEAM = Parameter(("seam", "seam_ref"))
WALK = Parameter(("walk", "walk_ref"))
REGISTRY = Parameter(("registry", "point_register"))
SIZE = Parameter(("size", "target_size"))
GRADE = User(
    (
        "Preview grading seam {seam} to size {size} only if the linked points agree by order and panel and the size is supported.",
        "Can you preview a supported size {size} grade for seam {seam}? Require the right points on both panels in linked order.",
        "Check point order, ownership, and size support for seam {seam}. If they check out, preview that seam at size {size}.",
    )
)
LINKS = Call("links", seam="{seam}", save_as="linked")
MEASURE = Call("walk", walk="{linked.walk}", save_as="measured")
OWNERS = Call("owners", registry="{linked.registry}", save_as="registered")
SIZES = Call("sizes", seam="{seam}", save_as="targets")


def _grade_trace(status):
    if status == "missing":
        return (
            GRADE,
            LINKS,
            MEASURE,
            Assistant(
                ("A linked notch is missing from the measured walk. No grade preview.",)
            ),
        )
    if status == "reversed":
        return (
            GRADE,
            LINKS,
            MEASURE,
            Assistant(
                (
                    "Both mate notches are present, but their order is reversed. No grade preview.",
                )
            ),
        )
    if status == "foreign":
        return (
            GRADE,
            LINKS,
            MEASURE,
            OWNERS,
            Assistant(
                (
                    "The walk matches in order, but a registered point belongs to a different panel. No preview.",
                )
            ),
        )
    if status == "size_unavailable":
        return (
            GRADE,
            LINKS,
            MEASURE,
            OWNERS,
            SIZES,
            Assistant(
                (
                    "The points check out, but size {size} isn't supported. Available: {targets.sizes}. No preview.",
                )
            ),
        )
    return (
        GRADE,
        LINKS,
        MEASURE,
        OWNERS,
        SIZES,
        Call("preview", seam="{seam}", size="{size}"),
        Assistant(
            (
                "Prepared the size {size} preview for seam {seam} only. Nothing was applied.",
            )
        ),
    )


SIMULATIONS = {
    "links": (direct_case, _links),
    "walk": (direct_case, _walk),
    "owners": (direct_case, _owners),
    "sizes": (direct_case, _sizes),
    "preview": (direct_case, _preview),
}
SCHEMA = Schema(
    id="garment_grade_nested_seam_correspondence",
    tools=(
        Tool(
            "links",
            ("read_seam_links", "seam_point_map"),
            (
                "Read intended source:mate links and record references.",
                "Read source/mate panels and point pairings for a seam.",
            ),
            (SEAM,),
        ),
        Tool(
            "walk",
            ("read_walk", "measure_notch_walk"),
            (
                "Read measured point@mm positions from marked origins.",
                "Get source and mate notch distances from their origins.",
            ),
            (WALK,),
        ),
        Tool(
            "owners",
            ("point_owners", "read_point_registry"),
            (
                "Read independently registered panel ownership.",
                "Look up the recorded panel for each point ID.",
            ),
            (REGISTRY,),
        ),
        Tool(
            "sizes",
            ("list_grade_sizes", "seam_size_options"),
            (
                "Read eligible target sizes for a seam.",
                "List the seam's configured size targets.",
            ),
            (SEAM,),
        ),
        Tool(
            "preview",
            ("preview_seam_grade", "stage_seam_grade"),
            (
                "Preview one seam at a target size without applying it.",
                "Prepare a seam-only grade preview.",
            ),
            (SEAM, SIZE),
        ),
    ),
    tasks=(
        *(
            Task(
                f"preview_{status}",
                (_grade_trace(status),),
                partial(_cases, status=status),
            )
            for status in (
                "matched",
                "missing",
                "reversed",
                "foreign",
                "size_unavailable",
            )
        ),
        Task(
            "inspect_walk",
            (
                (
                    User(
                        (
                            "Read notch walk {walk}; I need observed positions, not the planned pairings.",
                            "Where did the notches land on both sides in walk {walk}?",
                            "Give me the mm positions on walk {walk}, measured from the marked origins.",
                        )
                    ),
                    Call("walk", walk="{walk}"),
                    Assistant(("Source: {result.source_mm}. Mate: {result.mate_mm}.",)),
                ),
            ),
            partial(_cases, status="reversed"),
        ),
        Task(
            "size_needed",
            (
                (
                    User(
                        (
                            "I'd like to grade seam {seam}, but I haven't picked a target size. What are my choices?",
                            "Which sizes can I choose for seam {seam}? Don't prepare anything yet.",
                            "Before I choose a grade for seam {seam}, tell me its supported sizes.",
                        )
                    ),
                    Call("sizes", seam="{seam}"),
                    Assistant(
                        (
                            "Sizes: {result.sizes}. Which should I use? No preview was prepared.",
                        )
                    ),
                ),
            ),
            partial(_cases, status="matched"),
        ),
    ),
    offer_all_tools=True,
)
