"""Compare per-copy insert requirements with copy-attributed image evidence."""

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


def _records():
    rng = random.Random(3810)
    copy_ids = iter(rng.sample(range(1000, 9900), 1400))
    image_ids = iter(rng.sample(range(10000, 99000), 2800))
    variants = ("map", "errata", "price slip", "score")
    for edition in rng.sample(range(1000, 9900), 700):
        copies = {}
        for number in (next(copy_ids), next(copy_ids)):
            copy = f"C{number}"
            insert = rng.choice(variants)
            sides = rng.choice(("front", "front, back"))
            claim = rng.choice(("complete", "incomplete"))
            observed_insert = rng.choice((insert, insert, insert, *variants))
            captures = {
                side: f"I{frame}"
                for side, frame in zip(
                    ("front", "back"), (next(image_ids), next(image_ids))
                )
                if rng.random() < 0.65
            }
            copies[copy] = (insert, sides, claim, observed_insert, captures)
        loose = (
            f"L{rng.randint(100, 999)}",
            rng.choice(tuple(row[0] for row in copies.values())),
            rng.choice(("front", "back")),
            rng.choice(("no copy mark", "copy mark cropped", "copy mark illegible")),
        )
        yield f"E{edition}", (copies, loose)


_EDITIONS = dict(_records())
_COPIES = {key: row for copies, _ in _EDITIONS.values() for key, row in copies.items()}


def _register(edition):
    copies, _ = _EDITIONS[edition]
    return {
        slot: {"copy": copy, "insert": insert, "sides": sides, "claim": claim}
        for slot, (copy, (insert, sides, claim, _, _)) in zip(
            ("a", "b"), copies.items()
        )
    }


def _audit(copy, insert, sides, claim):
    _, _, _, observed_insert, captures = _COPIES[copy]
    observed = captures if observed_insert == insert else {}
    missing = [side for side in sides.split(", ") if side not in observed]
    actual = "incomplete" if missing else "complete"
    return {
        "status": actual,
        "missing": ", ".join(missing) or "none",
        "comparison": "agrees" if actual == claim else "disagrees",
    }


def _inventory(copy):
    _, _, _, insert, captures = _COPIES[copy]
    return {
        "insert": insert if captures else "not observed",
        "images": ", ".join(f"{side}: {frame}" for side, frame in captures.items())
        or "none",
    }


def _loose(edition):
    _, (image, insert, side, reason) = _EDITIONS[edition]
    return {"image": image, "appearance": f"{insert}, {side}", "limit": reason}


def _collation(copy):
    insert, sides, *_ = _COPIES[copy]
    return {"variant": insert, "expected_sides": sides}


def _cases(rng, count):
    for edition in rng.sample(tuple(_EDITIONS), count):
        copies, _ = _EDITIONS[edition]
        yield {"edition": edition, "copy": rng.choice(tuple(copies))}


EDITION = Parameter(("edition", "printing"))
COPY = Parameter(("copy", "copy_id"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("register", _register),
        ("audit", _audit),
        ("inventory", _inventory),
        ("loose", _loose),
        ("collation", _collation),
    )
}

SCHEMA = Schema(
    "archive_booklet_scan_copy_variant_coverage",
    (
        Tool(
            "register",
            ("read_edition_copy_register", "get_copy_claims"),
            (
                "Read each copy's insert plan and logged claim.",
                "Get copy IDs, required insert sides and operator entries.",
            ),
            (EDITION,),
        ),
        Tool(
            "audit",
            ("verify_copy_insert", "audit_attributed_images"),
            (
                "Compare attributed images with that copy's requirements and claim.",
                "Check a single copy's scan coverage against its register.",
            ),
            (
                COPY,
                Parameter(("insert", "variant")),
                Parameter(("sides", "required_faces")),
                Parameter(("claim", "logged_status")),
            ),
        ),
        Tool(
            "inventory",
            ("list_copy_insert_images", "read_attributed_frames"),
            (
                "List actual insert scans attributed to a copy.",
                "Show a copy's captured insert faces and image IDs.",
            ),
            (COPY,),
        ),
        Tool(
            "loose",
            ("read_loose_image_review", "get_unassigned_insert_scan"),
            (
                "Read the unassigned scan and its attribution limit.",
                "Find a loose image and why it lacks a copy link.",
            ),
            (EDITION,),
        ),
        Tool(
            "collation",
            ("read_copy_collation", "get_physical_insert_plan"),
            (
                "Read one physical copy's required insert and sides.",
                "Get the insert requirement from the copy collation record.",
            ),
            (COPY,),
        ),
    ),
    (
        Task(
            "verify_each_copy",
            (
                (
                    User(
                        (
                            "Audit both copies of {edition} separately. Do the logged insert statuses match their attributed scans? List gaps.",
                            "Check {edition}'s copy entries against their own scan evidence, not the other copy's. What is missing?",
                            "Are the insert coverage claims for {edition} right? Give each copy's result and any missing sides.",
                        )
                    ),
                    Call("register", edition="{edition}", save_as="index"),
                    Call(
                        "audit",
                        copy="{index.a.copy}",
                        insert="{index.a.insert}",
                        sides="{index.a.sides}",
                        claim="{index.a.claim}",
                        save_as="a",
                    ),
                    Call(
                        "audit",
                        copy="{index.b.copy}",
                        insert="{index.b.insert}",
                        sides="{index.b.sides}",
                        claim="{index.b.claim}",
                        save_as="b",
                    ),
                    Assistant(
                        (
                            "{index.a.copy}: {a.status}; missing {a.missing}; {a.comparison} with its log. "
                            "{index.b.copy}: {b.status}; missing {b.missing}; {b.comparison} with its log.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_attributed_inventory",
            (
                (
                    User(
                        (
                            "List the insert frame IDs actually assigned to copy {copy} and their sides.",
                            "What insert images are on file for {copy} itself? Include the face each shows.",
                            "Show me the actual scans for {copy}'s insert, not its requirements or status.",
                        )
                    ),
                    Call("inventory", copy="{copy}"),
                    Assistant(
                        (
                            "{copy}, {result.insert}: attributed images by side: {result.images}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_bulk_attachment",
            (
                (
                    User(
                        (
                            "Can we file the loose scan against a copy of {edition}? Check whether there's enough to identify which one.",
                            "Someone wants {edition}'s unassigned image attached to a copy. Find out what's known about its owner first.",
                            "Check the copy attribution on {edition}'s loose insert image before filing it anywhere.",
                        )
                    ),
                    Call("loose", edition="{edition}"),
                    Assistant(
                        (
                            "Image {result.image} shows {result.appearance}, but has {result.limit}. I left it unassigned; appearance alone does not identify the copy.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_physical_variant",
            (
                (
                    User(
                        (
                            "What insert and sides are required by the physical collation of {copy}?",
                            "Check the insert spec for {copy} itself; don't infer it from another copy's scans.",
                            "Read the physical copy record for {copy}: which insert belongs there and which faces are required?",
                        )
                    ),
                    Call("collation", copy="{copy}"),
                    Assistant(
                        (
                            "The collation for {copy} requires {result.variant}: {result.expected_sides}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_logged_statuses",
            (
                (
                    User(
                        (
                            "Show the two operator-entered insert statuses for {edition} as written, without verifying them.",
                            "What does {edition}'s current register claim for each copy? I only need the recorded status.",
                            "Read the logged completeness claims for both copies of {edition}; no image review yet.",
                        )
                    ),
                    Call("register", edition="{edition}"),
                    Assistant(
                        (
                            "The register says {result.a.copy}: {result.a.claim}; {result.b.copy}: {result.b.claim}. These are unverified entries.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
