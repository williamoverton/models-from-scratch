"""Keep artifact, later accessory, and display replica dates on their own records."""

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

OBJECTS = (
    ("ticket printer", "printed fare tickets", "paper tray", "held ticket stock"),
    (
        "slide viewer",
        "displayed mounted slides",
        "carrying case",
        "protected the viewer in transit",
    ),
    ("card sorter", "sorted index cards", "catch bin", "collected sorted cards"),
    (
        "page embosser",
        "made raised lettering",
        "copy stand",
        "held pages for reference",
    ),
    (
        "map wheel",
        "measured route length on maps",
        "desk cradle",
        "held the wheel between uses",
    ),
)


def _fixtures():
    rng = Random(281401)
    refs = iter(rng.sample(range(10000, 99000), 4800))
    objects, accessories, replicas, archives = {}, {}, {}, {}
    for _ in range(1200):
        obj, accessory, replica, archive = (f"MT{next(refs)}" for _ in range(4))
        name, function, attachment, purpose = rng.choice(OBJECTS)
        made = rng.randint(1906, 1970)
        archive_year = rng.choice((made, made, made - rng.randint(1, 4), None))
        objects[obj] = {
            "kind": name,
            "function": function,
            "build_year": str(made),
            "source": "object tag",
            "accessory": accessory,
            "replica": replica,
            "archive": archive,
        }
        accessories[accessory] = {
            "kind": attachment,
            "purpose": purpose,
            "purchase_year": str(made + rng.randint(5, 24)),
            "source": "accessory receipt",
        }
        replicas[replica] = {
            "build_year": str(rng.randint(1996, 2024)),
            "source": "replica workshop log",
        }
        archives[archive] = archive_year
    return objects, accessories, replicas, archives


OBJECT_RECORDS, ACCESSORIES, REPLICAS, ARCHIVES = _fixtures()


def _cases(rng, count):
    for obj in rng.sample(tuple(OBJECT_RECORDS), count):
        record = OBJECT_RECORDS[obj]
        yield {
            "obj": obj,
            "accessory": record["accessory"],
            "replica": record["replica"],
            "archive": record["archive"],
        }


def _object(obj):
    return OBJECT_RECORDS[obj]


def _accessory(accessory):
    return ACCESSORIES[accessory]


def _replica(replica):
    return REPLICAS[replica]


def _archive(archive):
    year = ARCHIVES[archive]
    return {
        "date": str(year) if year is not None else "not recorded",
        "source": "factory inventory",
    }


def _compare(archive, tag_year):
    year = ARCHIVES[archive]
    if year is None:
        return {
            "finding": "Factory inventory has no build year; the tag date remains unverified."
        }
    relation = "agrees with" if str(year) == tag_year else "conflicts with"
    return {
        "finding": f"Factory inventory lists {year}; it {relation} the object tag ({tag_year})."
    }


def _task(task_id, prompts, *calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "museum_technology_object_function_date_scope",
    (
        Tool(
            "object",
            ("read_object_tag", "artifact_record"),
            (
                "Read artifact function, tagged build year and related refs.",
                "Get the object tag and its source links.",
            ),
            (Parameter(("obj", "artifact_ref")),),
        ),
        Tool(
            "accessory",
            ("read_accessory_receipt", "accessory_history"),
            (
                "Read later accessory purchase date and purpose.",
                "Find an attachment's receipt, not the artifact's date.",
            ),
            (Parameter(("accessory", "receipt_ref")),),
        ),
        Tool(
            "replica",
            ("read_replica_log", "display_copy_date"),
            (
                "Read when the display copy was made.",
                "Look up the replica workshop's build date.",
            ),
            (Parameter(("replica", "copy_ref")),),
        ),
        Tool(
            "archive",
            ("read_factory_inventory", "factory_build_entry"),
            (
                "Read the factory inventory's artifact build date.",
                "Get the original build year from the factory entry.",
            ),
            (Parameter(("archive", "factory_ref")),),
        ),
        Tool(
            "compare",
            ("check_object_tag_date", "verify_tag_year"),
            (
                "Compare a tag year with the factory inventory.",
                "Check a supplied tag date against an independent build entry.",
            ),
            (
                Parameter(("archive", "factory_ref")),
                Parameter(("tag_year", "printed_year")),
            ),
        ),
    ),
    (
        _task(
            "object_caption",
            (
                "I'm writing the tag caption for {obj}. What did it do, and what year does its own tag give?",
                "Read {obj}'s object tag for purpose and year, leaving out accessories and replicas.",
                "For {obj}, pull the object's historical function and its tag date only.",
            ),
            Call("object", obj="{obj}"),
            reply="The {result.kind} {result.function}. Its {result.source} lists a build year of {result.build_year}.",
        ),
        _task(
            "accessory_only",
            (
                "For {obj}, what is accessory {accessory} and when was it purchased?",
                "Read receipt {accessory}. I need the later attachment's purchase date and purpose.",
                "On {obj}'s timeline keep the purchase separate. What does {accessory} say about the attachment?",
            ),
            Call("accessory", accessory="{accessory}"),
            reply="The {result.kind} {result.purpose} and was bought in {result.purchase_year} ({result.source}).",
        ),
        _task(
            "replica_only",
            (
                "How old is the display copy {replica}, not the original {obj}? Give the build year.",
                "What year was teaching replica {replica} made?",
                "Read the workshop log {replica} for the replica's own date.",
            ),
            Call("replica", replica="{replica}"),
            reply="Replica build year: {result.build_year} ({result.source}).",
        ),
        _task(
            "inventory_only",
            (
                "Look up factory entry {archive}. Does it record a build year for the original?",
                "What's the original build date in inventory record {archive}, if any? No exhibit tag needed.",
                "Read source {archive} as filed, without substituting any date from the gallery.",
            ),
            Call("archive", archive="{archive}"),
            reply="Factory inventory build date: {result.date}.",
        ),
        _task(
            "verify_object_year",
            (
                "Check whether {obj}'s tag date agrees with its linked factory inventory. Don't revise the label.",
                "Can you independently verify the year on {obj}'s object tag? Report any discrepancy.",
                "Cross-check the artifact date for {obj} using its tag and linked factory record.",
            ),
            Call("object", save_as="tag", obj="{obj}"),
            Call("compare", archive="{tag.archive}", tag_year="{tag.build_year}"),
            reply="{result.finding}",
        ),
        _task(
            "separate_dates",
            (
                "Build a sourced timeline note for {obj}: object tag, later accessory purchase and display copy build.",
                "Separate the three dates on {obj}'s gallery timeline using its linked accessory and replica records.",
                "For {obj}, list tag year, attachment purchase year and replica build year without treating them as interchangeable.",
            ),
            Call("object", save_as="tag", obj="{obj}"),
            Call("accessory", save_as="receipt", accessory="{tag.accessory}"),
            Call("replica", replica="{tag.replica}"),
            reply="Object: built {tag.build_year} ({tag.source}). "
            "{receipt.kind}: purchased {receipt.purchase_year} ({receipt.source}). "
            "Replica: built {result.build_year} ({result.source}).",
        ),
        _task(
            "hold_redating",
            (
                "Someone copied the year from replica log {replica} onto a draft for {obj}. Check only that source; don't change the object's date.",
                "Look at {replica}: can its date alone justify redating original {obj}? No edit authorized.",
                "I only have display-copy evidence {replica} for a proposed correction to {obj}. Read it, but leave the object entry alone.",
            ),
            Call("replica", replica="{replica}"),
            reply="The workshop log dates the copy to {result.build_year}. It cannot date the original; no change made.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "object": (direct_case, _object),
    "accessory": (direct_case, _accessory),
    "replica": (direct_case, _replica),
    "archive": (direct_case, _archive),
    "compare": (direct_case, _compare),
}
