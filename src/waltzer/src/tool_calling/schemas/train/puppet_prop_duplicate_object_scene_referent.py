"""Keep same-name paper props distinct when resolving a scene reference."""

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


def _fixtures():
    rng = Random(24601)
    ids = iter(rng.sample(range(10000, 99999), 8800))
    shows, scenes, objects, audits = {}, {}, {}, {}
    for _ in range(950):
        show, scene, other = (str(next(ids)) for _ in range(3))
        name = rng.choice(
            ("Paper Crown", "Paper Fan", "Paper Moon", "Paper Ship", "Paper Letter")
        )
        a, b = rng.sample(
            ("Window", "Bridge", "Market", "Parlor", "Garden", "Library"), 2
        )
        at_anchor = rng.choice((0, 1, 2))
        refs = tuple(str(next(ids)) for _ in range(3))
        shows[show] = {"name": name, "refs": refs, "scenes": {a: scene, b: other}}
        scenes[scene] = (name, a, refs[:at_anchor])
        scenes[other] = (name, b, refs[at_anchor:])
        for offset, ref in enumerate(refs):
            audit = str(next(ids))
            declared = a if offset < at_anchor else b
            objects[ref] = {
                "name": name,
                "scene": declared,
                "audit": audit,
                "mark": rng.choice(("dot", "stripe", "stamp", "star", "ring")),
            }
            audits[audit] = {
                "observed": rng.choice(
                    (declared, declared, b if declared == a else a, "not noted")
                )
            }
    return shows, scenes, objects, audits


_SHOWS, _SCENES, _OBJECTS, _AUDITS = _fixtures()


def _name(show, name):
    row = _SHOWS[show]
    return {"ids": ", ".join(row["refs"]) if row["name"] == name else "none"}


def _match(scene, name):
    registered, label, refs = _SCENES[scene]
    hits = refs if registered == name else ()
    return {"scene": label, "ids": ", ".join(hits) or "none", "count": len(hits)}


def _object(object_id):
    return _OBJECTS[object_id]


def _audit(audit):
    return _AUDITS[audit]


def _index(show):
    return {
        "scenes": ", ".join(
            f"{label} ({ref})" for label, ref in _SHOWS[show]["scenes"].items()
        )
    }


def _cases(rng, count, *, unique=None):
    rows = []
    for show, row in _SHOWS.items():
        for label, scene in row["scenes"].items():
            hits = _match(scene, row["name"])["count"]
            if unique is not None and unique != (hits == 1):
                continue
            obj = rng.choice(row["refs"])
            declared = _OBJECTS[obj]["scene"]
            observed = _AUDITS[_OBJECTS[obj]["audit"]]["observed"]
            rows.append(
                {
                    "show": show,
                    "name": row["name"],
                    "scene": scene,
                    "label": label,
                    "object": obj,
                    "verdict": "Not verifiable"
                    if observed == "not noted"
                    else "Match"
                    if declared == observed
                    else "Mismatch",
                    "resolution": "No matching object"
                    if hits == 0
                    else "Multiple matching objects",
                }
            )
    return rng.sample(rows, count)


SHOW = Parameter(("show", "production_ref"))
NAME = Parameter(("name", "exact_prop_name"))
SCENE = Parameter(("scene", "scene_anchor"))
OBJECT = Parameter(("object_id", "prop_id"))
AUDIT = Parameter(("audit", "sighting_ref"))
MATCH = Call("match", scene="{scene}", name="{name}", save_as="matches")
RESOLVE = User(
    (
        "Which object is '{name}' in {label}, scene {scene}? Give its ID and mark only if there's one exact match.",
        "Resolve the '{name}' reference at scene {scene} ({label}). If unique, give ID and mark; otherwise say why not.",
        "I need the object ID and mark for '{name}' at {label} ({scene}); don't pick one if the anchor doesn't settle it.",
    )
)

SIMULATIONS = {
    "name": (direct_case, _name),
    "match": (direct_case, _match),
    "object": (direct_case, _object),
    "audit": (direct_case, _audit),
    "index": (direct_case, _index),
}

SCHEMA = Schema(
    id="puppet_prop_duplicate_object_scene_referent",
    offer_all_tools=True,
    tools=(
        Tool(
            "name",
            ("find_prop_name", "list_same_label"),
            (
                "List object IDs sharing an exact name in a show.",
                "Find all exact-label prop IDs across the production.",
            ),
            (SHOW, NAME),
        ),
        Tool(
            "match",
            ("find_prop_at_scene", "match_scene_name"),
            (
                "Match an exact prop name within a scene anchor.",
                "List IDs with this label on the specified scene sheet.",
            ),
            (SCENE, NAME),
        ),
        Tool(
            "object",
            ("read_prop_register", "lookup_object_id"),
            (
                "Read one registered object's mark, scene and audit link.",
                "Retrieve the register record for a single prop ID.",
            ),
            (OBJECT,),
        ),
        Tool(
            "audit",
            ("read_sighting", "lookup_prop_audit"),
            (
                "Read an independently observed scene by audit ref.",
                "Retrieve the scene recorded by the sighting desk.",
            ),
            (AUDIT,),
        ),
        Tool(
            "index",
            ("list_scene_anchors", "read_show_scene_index"),
            (
                "List scene titles and their anchors for a show.",
                "Look up scene references within a production.",
            ),
            (SHOW,),
        ),
    ),
    tasks=(
        Task(
            "resolve_unique",
            (
                (
                    RESOLVE,
                    MATCH,
                    Call("object", object_id="{matches.ids}"),
                    Assistant(
                        (
                            "{result.name} in {matches.scene} is object {matches.ids}, marked {result.mark}.",
                        )
                    ),
                ),
            ),
            partial(_cases, unique=True),
        ),
        Task(
            "retain_open_reference",
            (
                (
                    RESOLVE,
                    MATCH,
                    Assistant(
                        (
                            "{resolution} for '{name}' at {matches.scene} (IDs: {matches.ids}). No ID or mark selected.",
                        )
                    ),
                ),
            ),
            partial(_cases, unique=False),
        ),
        Task(
            "all_namesakes",
            (
                (
                    User(
                        (
                            "List every ID named '{name}' anywhere in show {show}.",
                            "Across production {show}, which IDs share the exact label '{name}'?",
                            "Give me the full list of '{name}' duplicates in {show}; don't narrow by scene.",
                        )
                    ),
                    Call("name", show="{show}", name="{name}"),
                    Assistant(("Exact-label IDs: {result.ids}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_object_by_id",
            (
                (
                    User(
                        (
                            "What mark and scene are registered for object {object}?",
                            "Read the register card for prop ID {object}.",
                            "Give me the register's name, scene and identifying mark for {object}.",
                        )
                    ),
                    Call("object", object_id="{object}"),
                    Assistant(
                        (
                            "{object}: {result.name}, {result.scene}, mark {result.mark}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_scene_assignment",
            (
                (
                    User(
                        (
                            "Does object {object}'s registered scene agree with its sighting audit?",
                            "Cross-check the scene assignment for prop ID {object} against the observed scene.",
                            "Compare the register and the independent sighting for {object}; tell me if they're consistent.",
                        )
                    ),
                    Call("object", object_id="{object}", save_as="card"),
                    Call("audit", audit="{card.audit}"),
                    Assistant(
                        (
                            "{verdict}: {object} is registered at {card.scene}; audit observation: {result.observed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "find_scene_refs",
            (
                (
                    User(
                        (
                            "What scene anchors are available for production {show}?",
                            "List the title-to-scene-ref index for {show}.",
                            "Show me the scene titles and anchor IDs for show {show}.",
                        )
                    ),
                    Call("index", show="{show}"),
                    Assistant(("Scene anchors: {result.scenes}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
