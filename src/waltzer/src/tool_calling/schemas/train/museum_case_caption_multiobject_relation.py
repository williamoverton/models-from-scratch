"""Place a relationship caption only on a mount with the exact documented coverage."""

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
    rng = Random(85110)
    records = {}
    for index, key in enumerate(rng.sample(range(1000, 9999), 1000)):
        first, second, third = (f"A{n}" for n in rng.sample(range(100, 999), 3))
        pair = (first, second)
        trio = (first, second, third)
        ids = tuple(f"P{n}" for n in rng.sample(range(10, 99), 3))
        branch = index % 5
        subjects = (first,) if branch == 2 else pair
        first_only, second_only = (first, third), (second, third)
        footprints = (
            (pair, trio, second_only),
            (first_only, pair[::-1], (second,)),
            (pair, trio, (third,)),
            (first_only, second_only, trio),
            (pair, pair[::-1], trio),
        )[branch]
        mounts = list(zip(ids, footprints))
        rng.shuffle(mounts)
        records[f"R{key}"] = (
            subjects,
            branch != 2,
            tuple(mounts),
            rng.choice(
                (
                    "Used as a pair",
                    "Brought in together",
                    "Made in the same workshop",
                    "Shown opposite each other",
                    "From the same teaching set",
                )
            ),
        )
    return records


RECORDS = _records()


def _archive(ref):
    subjects, complete, _, wording = RECORDS[ref]
    return {
        "subjects": ",".join(subjects),
        "list": "complete" if complete else "fragment",
        "wording": wording,
    }


def _mounts(ref):
    entries = sorted(RECORDS[ref][2])
    return {"mounts": "; ".join(f"{mount}: {','.join(ids)}" for mount, ids in entries)}


def _footprint(ref, mount):
    ids = dict(RECORDS[ref][2]).get(mount)
    return {"covers": ",".join(ids) if ids is not None else "not on the plan"}


def _matches(ref):
    subjects, complete, mounts, _ = RECORDS[ref]
    return (
        [mount for mount, ids in mounts if set(ids) == set(subjects)]
        if complete
        else []
    )


def _place(ref, mount):
    if _matches(ref) != [mount]:
        return {"status": "refused"}
    return {"placed_at": mount, "collection": "unchanged"}


def _policy(ref):
    return {
        "rule": "One mount must cover all and only the caption's documented accessions. No object records change."
    }


def _cases(rng, count, *, branch=None):
    def state(ref):
        if not RECORDS[ref][1]:
            return "fragment"
        return {0: "conflict", 1: "exact", 2: "multiple"}[len(_matches(ref))]

    pool = [ref for ref in RECORDS if branch is None or state(ref) == branch]
    for ref in rng.sample(pool, count):
        matches = _matches(ref)
        yield {
            "ref": ref,
            "mount": rng.choice(RECORDS[ref][2])[0],
            "exact": matches[0] if len(matches) == 1 else "",
        }


PLACE = User(
    (
        "For {ref}, place the historical relationship caption only if one mount covers exactly its documented accessions. Don't change the collection.",
        "Check the archive and mount footprints in {ref}. Post the relation caption at a unique exact match or leave it unplaced; no collection edits.",
        "In {ref}, assign the relationship wording only at a single location covering all and only the documented objects. Leave accession records alone.",
    )
)


def _placement(branch, answer):
    trace = (PLACE, Call("archive", ref="{ref}", save_as="archive"))
    if branch != "fragment":
        trace += (
            (Call("mounts", ref="{ref}"),)
            if branch != "exact"
            else (
                Call("mounts", ref="{ref}", save_as="plan"),
                Call("place", ref="{ref}", mount="{exact}"),
            )
        )
    return Task(
        branch, ((*trace, Assistant((answer,))),), partial(_cases, branch=branch)
    )


def _read(name, call, prompts, answer):
    return Task(name, ((User(prompts), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "case_id"))
MOUNT = Parameter(("mount", "label_site"))
SCHEMA = Schema(
    "museum_case_caption_multiobject_relation",
    (
        Tool(
            "archive",
            ("read_relation_note", "historical_pairing"),
            (
                "Read the relation caption and accession list.",
                "Inspect archived wording and subject evidence.",
            ),
            (REF,),
        ),
        Tool(
            "mounts",
            ("list_label_coverage", "read_caption_plan"),
            (
                "List candidate mounts and their physical coverage.",
                "Read the case plan's mount-to-accession map.",
            ),
            (REF,),
        ),
        Tool(
            "footprint",
            ("read_mount_footprint", "inspect_label_site"),
            (
                "Read one mount's accession footprint.",
                "Find which objects a specific mount covers.",
            ),
            (REF, MOUNT),
        ),
        Tool(
            "place",
            ("place_relation_caption", "post_pair_label"),
            (
                "Post archival wording at one mount; never edit objects.",
                "Place a display caption without changing the collection.",
            ),
            (REF, MOUNT),
        ),
        Tool(
            "policy",
            ("read_relation_policy", "caption_coverage_rule"),
            (
                "Read the scope rule for relation captions.",
                "Check required coverage before posting.",
            ),
            (REF,),
        ),
    ),
    (
        _placement(
            "exact",
            "Placed the caption at {result.placed_at}, which covers exactly {archive.subjects}. No collection changes.",
        ),
        _placement(
            "conflict",
            "No mount in the plan covers exactly {archive.subjects}. I left the caption unplaced and the collection untouched.",
        ),
        _placement(
            "fragment",
            "The note is fragmentary; {archive.subjects} isn't a complete subject list. I didn't place the caption.",
        ),
        _placement(
            "multiple",
            "More than one mount covers exactly {archive.subjects}. I didn't pick one or change the collection.",
        ),
        _read(
            "sites",
            Call("mounts", ref="{ref}"),
            (
                "List mount coverage in {ref}, not the historical caption.",
                "What objects does each caption mount in {ref} cover?",
                "Show the mount-to-object map for {ref}. Don't place anything.",
            ),
            "Mount coverage: {result.mounts}.",
        ),
        _read(
            "site",
            Call("footprint", ref="{ref}", mount="{mount}"),
            (
                "Which accessions are in the footprint of {mount} in {ref}?",
                "Check only mount {mount} in {ref}. What does it cover?",
                "Look up the existing coverage for {ref}, mount {mount}; no posting.",
            ),
            "Mount {mount} covers {result.covers}.",
        ),
        _read(
            "policy",
            Call("policy", ref="{ref}"),
            (
                "Check the placement rule for {ref}; is a shared relation caption allowed to cover unrelated objects?",
                "For {ref}, what's the local rule for caption footprints? Don't place one.",
                "Before I work on {ref}, look up the exact coverage requirement.",
            ),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("archive", _archive),
        ("mounts", _mounts),
        ("footprint", _footprint),
        ("place", _place),
        ("policy", _policy),
    )
}
