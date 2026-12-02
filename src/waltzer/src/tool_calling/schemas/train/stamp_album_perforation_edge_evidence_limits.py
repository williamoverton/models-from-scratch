"""Test fictional perforation classes against observed edges only."""

from random import Random
from itertools import product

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


CATALOG = {}
SCANS = {}
GAUGES = {}
NOTES = {}
EDGES = ("top", "right", "bottom", "left")


def _populate():
    rng = Random(4726)
    families = (
        f"{name}-{edition:02}"
        for name in ("Reed", "Fen", "Lark", "Ash", "Bramble", "Alder", "Moss", "Sorrel")
        for edition in range(1, 33)
    )
    for family, (horizontal, right, left) in zip(
        families, rng.sample(list(product(range(8, 17), repeat=3)), 256), strict=True
    ):
        CATALOG[family] = {
            f"{family}-A": (horizontal, right, horizontal, left),
            f"{family}-B": (horizontal, right + 1, horizontal, left + 1),
            f"{family}-C": (horizontal + 1, right, horizontal + 1, left),
        }
    numbers = rng.sample(range(1000, 9999), 256)
    gauges = rng.sample(range(10**7, 10**8), len(numbers))
    slots = rng.sample(range(512), len(numbers))
    for number, gauge_id, slot in zip(numbers, gauges, slots, strict=True):
        scan, gauge = f"S{number}", f"G{gauge_id}"
        family = rng.choice(tuple(CATALOG))
        pattern = rng.choice(tuple(CATALOG[family].values()))
        visible = [index for index in range(4) if rng.random() < 0.65] or [
            rng.randrange(4)
        ]
        observed = {EDGES[i]: pattern[i] for i in visible}
        if rng.random() < 0.18:
            suspect = rng.choice(tuple(observed))
            observed[suspect] += rng.choice((-1, 1))
        edge = rng.choice(tuple(observed))
        independent = pattern[EDGES.index(edge)] + rng.choice((0, 0, 0, -1, 1))
        GAUGES[gauge] = {"edge": edge, "pitch": independent}
        SCANS[scan] = {
            "family": family,
            "edges": ",".join(f"{k}:{v}" for k, v in observed.items()),
            "gauge": gauge,
        }
        mount = rng.choice(
            ("hinge retained", "loose mount", "black backing", "lower corner folded")
        )
        NOTES[scan] = f"Leaf {1 + slot // 8}, pocket {1 + slot % 8}; {mount}"


_populate()


def _scan(scan):
    return SCANS[scan]


def _catalog(family):
    patterns = "; ".join(
        f"{code}: {'/'.join(map(str, row))}" for code, row in CATALOG[family].items()
    )
    return {"order": "/".join(EDGES), "patterns": patterns}


def _compare(family, observed_edges):
    observed = {
        edge: int(pitch)
        for edge, pitch in (pair.split(":") for pair in observed_edges.split(","))
    }
    possible, incompatible = [], []
    for code, pitches in CATALOG[family].items():
        bucket = (
            possible
            if all(
                pitches[EDGES.index(edge)] == pitch for edge, pitch in observed.items()
            )
            else incompatible
        )
        bucket.append(code)
    missing = [edge for edge in EDGES if edge not in observed]
    return {
        "possible": ", ".join(possible) or "none",
        "incompatible": ", ".join(incompatible) or "none",
        "unseen": ", ".join(missing) or "none",
        "recommendation": f"Recommend {possible[0]}."
        if not missing and len(possible) == 1
        else "Leave the classification unset.",
    }


def _gauge(gauge):
    return GAUGES[gauge]


def _note(scan):
    return NOTES[scan]


def _cases(rng, count):
    for scan in rng.sample(tuple(SCANS), count):
        row = SCANS[scan]
        gauge = GAUGES[row["gauge"]]
        photo_pitch = int(
            dict(pair.split(":") for pair in row["edges"].split(","))[gauge["edge"]]
        )
        yield {
            "scan": scan,
            "photo_pitch": photo_pitch,
            "agreement": "agree" if photo_pitch == gauge["pitch"] else "disagree",
        }


def _catalog_cases(rng, count):
    for family in rng.sample(tuple(CATALOG), count):
        yield {"family": family}


SCAN = Parameter(("scan", "scan_ref"))
FAMILY = Parameter(("family", "series"))
PHOTO = Call("scan", scan="{scan}", save_as="photo")
COMPARE = User(
    (
        "For {scan}, separate possible perforation classes from ruled-out ones using only seen edges. Recommend a class only if all four edges support exactly one.",
        "Which catalog classes still fit scan {scan}, and which fail? Leave it unset if any edge is unseen or more than one class fits.",
        "Screen {scan} against its catalog: list compatible and incompatible classes, name unseen edges, and recommend a class only on a complete unique match.",
    )
)
SCHEMA = Schema(
    id="stamp_album_perforation_edge_evidence_limits",
    tools=(
        Tool(
            "scan",
            ("read_edge_scan", "inspect_perforations"),
            (
                "Read visible edge pitches and linked gauge reference.",
                "Load the scan's observed perforations and gauge link.",
            ),
            (SCAN,),
        ),
        Tool(
            "catalog",
            ("list_perforation_patterns", "read_series_gauges"),
            (
                "Give all edge patterns for a catalog family.",
                "Read the fictional series' expected pitches by edge.",
            ),
            (FAMILY,),
        ),
        Tool(
            "compare",
            ("screen_edge_patterns", "filter_perforation_classes"),
            (
                "Separate possible and incompatible classes for observed edge:pitch pairs.",
                "Match supplied edge measurements to a family's patterns; omit unseen edges.",
            ),
            (FAMILY, Parameter(("observed_edges", "edge_pitches"))),
        ),
        Tool(
            "gauge",
            ("read_hand_gauge", "get_bench_pitch"),
            (
                "Read an independent hand-gauge measurement.",
                "Retrieve the bench observer's edge and pitch.",
            ),
            (Parameter(("gauge", "gauge_ref")),),
        ),
        Tool(
            "note",
            ("read_mount_note", "get_holder_annotation"),
            (
                "Read the existing mount note for a scan.",
                "Retrieve how this copy was mounted.",
            ),
            (SCAN,),
        ),
    ),
    tasks=(
        Task(
            "compare_observations",
            (
                (
                    COMPARE,
                    PHOTO,
                    Call(
                        "compare",
                        family="{photo.family}",
                        observed_edges="{photo.edges}",
                    ),
                    Assistant(
                        (
                            "Possible: {result.possible}. Incompatible: {result.incompatible}. Unseen: {result.unseen}. {result.recommendation}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "scan_only",
            (
                (
                    User(
                        (
                            "Read just the visible edge pitches on {scan}.",
                            "Which edges and pitches does {scan} actually show?",
                            "Pull the observed perforations from {scan}; don't classify it.",
                        )
                    ),
                    PHOTO,
                    Assistant(("Visible edges and pitches: {photo.edges}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog_only",
            (
                (
                    User(
                        (
                            "What are the three fictional patterns for {family}?",
                            "List {family}'s expected catalog pitches by edge.",
                            "Pull the {family} perforation standards, not measurements from a copy.",
                        )
                    ),
                    Call("catalog", family="{family}"),
                    Assistant(("In {result.order} order: {result.patterns}.",)),
                ),
            ),
            _catalog_cases,
        ),
        Task(
            "independent_gauge",
            (
                (
                    User(
                        (
                            "Does the linked hand gauge agree with the same edge in scan {scan}?",
                            "Check {scan} against its bench measurement; give both pitches for that edge.",
                            "Compare the photographed and independently gauged pitch on {scan}'s rechecked edge.",
                        )
                    ),
                    PHOTO,
                    Call("gauge", gauge="{photo.gauge}"),
                    Assistant(
                        (
                            "On the {result.edge} edge, the photo reads {photo_pitch} and the hand gauge reads {result.pitch}; they {agreement}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "mount_note_only",
            (
                (
                    User(
                        (
                            "Read the mounting note attached to {scan}.",
                            "What's the holder annotation for {scan}?",
                            "For {scan}, tell me only what's filed about its mount.",
                        )
                    ),
                    Call("note", scan="{scan}"),
                    Assistant(("Mount note: {result}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "scan": (direct_case, _scan),
    "catalog": (direct_case, _catalog),
    "compare": (direct_case, _compare),
    "gauge": (direct_case, _gauge),
    "note": (direct_case, _note),
}
