"""Identify loose label fragments by independently recorded tear evidence."""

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


def _records():
    rng = Random(949253)
    ids = iter(rng.sample(range(10000, 96000), 8400))
    intake, casts, comparisons, impressions = {}, {}, {}, {}
    profiles = tuple(
        f"{edge}/{thread}"
        for edge in ("fork", "notch", "scallop", "slant", "hook")
        for thread in ("red fibre", "blue fibre", "double fibre", "no fibre")
    )
    for i in range(1400):
        fragment, other, cast, comparison, left, right = (
            f"{p}{next(ids)}" for p in "FFCWLL"
        )
        ink = rng.choice(("Baskerville", "Caslon", "Garamond", "Century"))
        shape, wrong_shape = rng.sample(profiles, 2)
        offsets = rng.sample(range(11, 99), 3)
        # Cast and host records carry an overlay registration, not just a shape class.
        profile = f"{shape} @{offsets[0] / 10:.1f} mm"
        miss_a = f"{shape} @{offsets[1] / 10:.1f} mm"
        miss_b = f"{rng.choice((shape, wrong_shape))} @{offsets[2] / 10:.1f} mm"
        route = i % 5
        intake[fragment] = {"type": ink, "cast": cast, "worksheet": comparison}
        casts[cast] = {"fragment": other if route == 4 else fragment, "edge": profile}
        comparisons[comparison] = {
            "left": left,
            "left_edge": profile if route in (0, 2, 4) else miss_a,
            "right": right,
            "right_edge": profile if route in (1, 2) else miss_b,
        }
        impressions[fragment] = {"type": ink, "labels": f"{left}, {right}"}
    return intake, casts, comparisons, impressions


_INTAKE, _CASTS, _COMPARISONS, _IMPRESSIONS = _records()


def _intake(fragment):
    return _INTAKE[fragment]


def _cast(cast):
    return _CASTS[cast]


def _worksheet(worksheet):
    return _COMPARISONS[worksheet]


def _same_type(fragment):
    return _IMPRESSIONS[fragment]


def _verdict(fragment, cast, worksheet):
    if cast["fragment"] != fragment:
        return "foreign_cast"
    sides = tuple(
        side for side in ("left", "right") if worksheet[f"{side}_edge"] == cast["edge"]
    )
    if len(sides) == 1:
        return sides[0]
    return "ambiguous" if sides else "no_fit"


def _link(fragment, label):
    intake = _INTAKE[fragment]
    worksheet = _COMPARISONS[intake["worksheet"]]
    side = _verdict(fragment, _CASTS[intake["cast"]], worksheet)
    if side not in ("left", "right") or worksheet[side] != label:
        return {"status": "refused"}
    return {"status": "linked"}


def _cases(rng, count, *, outcome=None):
    eligible = []
    for fragment, entry in _INTAKE.items():
        cast, worksheet = entry["cast"], entry["worksheet"]
        if outcome is None or outcome == _verdict(
            fragment, _CASTS[cast], _COMPARISONS[worksheet]
        ):
            eligible.append(
                {"fragment": fragment, "cast": cast, "worksheet": worksheet}
            )
    return rng.sample(eligible, count)


FRAGMENT = Parameter(("fragment", "tear_piece"))
CAST = Parameter(("cast", "edge_record"))
WORKSHEET = Parameter(("worksheet", "bench_sheet"))
LABEL = Parameter(("label", "host_leaf"))
INTAKE = Call("intake", fragment="{fragment}", save_as="entry")
REVIEW = User(
    (
        "Find where fragment {fragment} came from. Compare its cited cast with the host edges on the worksheet; record a link only for one exact physical match.",
        "Please check the contour, fibre and overlay offset for {fragment} against the host edges. Link it only if its own cast matches exactly one candidate.",
        "Can we assign {fragment} to a label? Use the intake's cast and the bench worksheet, not the type name. Save a link only if the physical evidence is unique.",
    )
)


def _review(outcome):
    steps = (
        REVIEW,
        INTAKE,
        Call("cast", cast="{entry.cast}", save_as="piece"),
        Call("worksheet", worksheet="{entry.worksheet}", save_as="bench"),
    )
    if outcome in ("left", "right"):
        label = "{bench." + outcome + "}"
        return (
            *steps,
            Call("link", fragment="{fragment}", label=label),
            Assistant(
                (
                    "Linked {fragment} to "
                    + label
                    + ": its recorded contour/fibre profile {piece.edge} matches only that leaf.",
                )
            ),
        )
    return (
        *steps,
        Assistant(
            (
                {
                    "ambiguous": "No link. Both {bench.left} and {bench.right} match {piece.edge}; the recorded evidence doesn't distinguish them.",
                    "no_fit": "No link. Neither edge on the worksheet matches the fragment's recorded profile {piece.edge}.",
                    "foreign_cast": "No link. The cited cast belongs to {piece.fragment}, not {fragment}, even if a host edge looks like it fits.",
                }[outcome],
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("intake", _intake),
        ("cast", _cast),
        ("worksheet", _worksheet),
        ("same_type", _same_type),
        ("link", _link),
    )
}

SCHEMA = Schema(
    id="letterpress_label_unattached_fragment_identity",
    offer_all_tools=True,
    tools=(
        Tool(
            "intake",
            ("read_fragment_intake", "get_loose_piece_record"),
            (
                "Read the fragment's type and cited physical records.",
                "Find the cast and host worksheet referenced at intake.",
            ),
            (FRAGMENT,),
        ),
        Tool(
            "cast",
            ("read_tear_cast", "get_fragment_edge"),
            (
                "Read the fragment ID and its captured contour/fibre profile.",
                "Look up the independent cast of a fragment edge.",
            ),
            (CAST,),
        ),
        Tool(
            "worksheet",
            ("read_host_edge_sheet", "get_candidate_edges"),
            (
                "Read contour/fibre profiles measured on candidate labels.",
                "Get the two host leaf IDs and their recorded edges.",
            ),
            (WORKSHEET,),
        ),
        Tool(
            "same_type",
            ("find_labels_by_impression", "list_type_matches"),
            (
                "Find labels printed in the fragment's type; no tear evidence.",
                "Look up typographic candidates, not physical identification.",
            ),
            (FRAGMENT,),
        ),
        Tool(
            "link",
            ("record_fragment_link", "assign_fragment_host"),
            (
                "Register provenance for a uniquely matched fragment and host leaf.",
                "Save the verified link to the parent label.",
            ),
            (FRAGMENT, LABEL),
        ),
    ),
    tasks=(
        *(
            Task(outcome, (_review(outcome),), partial(_cases, outcome=outcome))
            for outcome in (
                "left",
                "right",
                "ambiguous",
                "no_fit",
                "foreign_cast",
            )
        ),
        Task(
            "find_intake_references",
            (
                (
                    User(
                        (
                            "Which cast and host worksheet does intake cite for {fragment}? Don't assign it yet.",
                            "Pull the paperwork references on fragment {fragment}, not the actual comparisons.",
                            "Read the intake for {fragment}; I need the cast and comparison IDs for a later check.",
                        )
                    ),
                    INTAKE,
                    Assistant(
                        (
                            "Intake cites cast {entry.cast} and host worksheet {entry.worksheet}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_cast_only",
            (
                (
                    User(
                        (
                            "What fragment and edge profile were captured in cast {cast}? No host search.",
                            "Read the contour and fibre entry in cast {cast}, including which piece it came from.",
                            "Give me the edge record {cast} as measured; don't match it to a leaf.",
                        )
                    ),
                    Call("cast", cast="{cast}"),
                    Assistant(
                        (
                            "Cast {cast} records {result.edge} for fragment {result.fragment}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_host_edges_only",
            (
                (
                    User(
                        (
                            "Which labels were measured on host sheet {worksheet}, and what tear profiles did they show?",
                            "Read profiles for both host candidates in {worksheet}; don't compare them with a fragment.",
                            "I need the two leaf and edge pairs from worksheet {worksheet}, not an identity decision.",
                        )
                    ),
                    Call("worksheet", worksheet="{worksheet}"),
                    Assistant(
                        (
                            "{result.left}: {result.left_edge}; {result.right}: {result.right_edge}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "type_candidates_only",
            (
                (
                    User(
                        (
                            "What labels share {fragment}'s type? Only save a provenance link if this type search itself proves a physical fit.",
                            "Look up printing-style matches for {fragment} first. Don't assign it based on the shared face.",
                            "Use the impression index alone for {fragment}. Which labels are candidates, without claiming a tear match?",
                        )
                    ),
                    Call("same_type", fragment="{fragment}"),
                    Assistant(
                        (
                            "{result.labels} share the {result.type} type. No link saved; the impression index doesn't establish a physical fit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
