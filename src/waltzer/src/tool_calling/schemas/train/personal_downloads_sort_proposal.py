"""Propose destinations for fictional local downloads without moving them."""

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


POLICY = {
    "receipt": ("Files/Receipts", "proof of a completed payment"),
    "manual": ("Files/Manuals", "instructions for operating a product"),
    "ticket": ("Files/Tickets", "an issued event or trip admission"),
}
SAMPLES = {
    "receipt": (
        "Paid total and card reference",
        "Payment received with itemized charges",
    ),
    "manual": (
        "Filter replacement steps and parts diagram",
        "Mixer setup and care instructions",
    ),
    "ticket": (
        "Confirmed admission, row and seat",
        "Rail boarding code and confirmed departure",
    ),
    "uncertain": (
        "Price list and no payment or admission record",
        "Title page only, no usable category evidence",
    ),
    "unreadable": (
        "Built-in reader could not decode the file",
        "Built-in reader reports a damaged PDF",
    ),
}


def _content(filename):
    rng = Random(f"document text {filename}")
    kind = rng.choice(tuple(SAMPLES))
    return {"category": kind, "finding": rng.choice(SAMPLES[kind])}


def _policy(category):
    folder, rule = POLICY[category]
    return {"folder": folder, "rule": rule}


def _destination(folder, filename):
    occupied = Random(f"filesystem listing {folder}/{filename}").getrandbits(1)
    return {"status": "occupied" if occupied else "free"}


def _metadata(filename):
    rng = Random(f"file stat {filename}")
    return {"size_kb": rng.randrange(60, 8900), "format": "PDF"}


def _saved(filename):
    # The old proposal was captured separately from the current content assessment.
    rng = Random(f"previous proposal {filename}")
    return {"folder": rng.choice(tuple(POLICY.values()))[0]}


def _cases(rng, count, *, route=None, match=None, unclassified=False):
    for _ in range(count):
        while True:
            stem = rng.choice(("scan", "download", "attachment", "item"))
            filename = f"{stem}-{rng.randrange(100000, 999999)}.pdf"
            category = _content(filename)["category"]
            folder = POLICY[category][0] if category in POLICY else None
            if route is not None and route != (
                _destination(folder, filename)["status"] if folder else category
            ):
                continue
            if match is not None and (
                folder is None or (_saved(filename)["folder"] == folder) != match
            ):
                continue
            if unclassified and folder is not None:
                continue
            yield {
                "filename": filename,
                "category": rng.choice(tuple(POLICY)),
                "folder": rng.choice(tuple(POLICY.values()))[0],
            }
            break


FILE = Parameter(("filename", "download_name"))
CATEGORY = Parameter(("category", "file_kind"))
FOLDER = Parameter(("folder", "target_folder"))
INSPECT = Call("inspect", filename="{filename}", save_as="content")
POLICY_LOOKUP = Call("policy", category="{content.category}", save_as="policy")
DESTINATION = Call("destination", folder="{policy.folder}", filename="{filename}")
SORT = User(
    (
        "Propose where to sort {filename} from Downloads using its contents and the folder rules. Leave it unsorted if unreadable, unclear or the name is taken. Don't move anything.",
        "Where should {filename} go? Use what's inside it and check the target name. Keep unreadable, ambiguous and colliding files in Downloads. Proposal only.",
        "Review {filename} for a possible move, without moving it. Propose a policy folder only if the content is readable and clear and its filename is free there.",
    )
)
AUDIT = User(
    (
        "Does the saved folder proposal for {filename} fit what the file contains and today's category policy? Don't move it or check name availability.",
        "Check the old suggested folder for {filename} against the contents and current sort rule. I'm only asking about categorization, not whether the path is free.",
        "Verify the category of the saved proposal for {filename}. Leave files and the proposal unchanged; don't check for collisions in this audit.",
    )
)
SAVED = Call("saved", filename="{filename}", save_as="saved")

SCHEMA = Schema(
    id="personal_downloads_sort_proposal",
    offer_all_tools=True,
    tools=(
        Tool(
            "inspect",
            ("inspect_download_contents", "read_file_sample"),
            (
                "Read a local download sample and its category evidence.",
                "Inspect fictional file contents and report ambiguous or unreadable files.",
            ),
            (FILE,),
        ),
        Tool(
            "policy",
            ("read_sort_rule", "folder_for_category"),
            (
                "Read a category's destination and placement rule.",
                "Look up where a recognized file category belongs.",
            ),
            (CATEGORY,),
        ),
        Tool(
            "destination",
            ("check_destination_name", "inspect_target_path"),
            (
                "Check for an existing filename in the given folder.",
                "Read whether a proposed folder and basename collide.",
            ),
            (FOLDER, FILE),
        ),
        Tool(
            "metadata",
            ("stat_download", "read_download_metadata"),
            (
                "Read size in KB and file format without opening contents.",
                "Inspect basic local file properties only.",
            ),
            (FILE,),
        ),
        Tool(
            "saved",
            ("read_saved_sort_proposal", "lookup_prior_folder"),
            (
                "Read the previously proposed folder without reclassifying the file.",
                "Get the destination in the old sort proposal.",
            ),
            (FILE,),
        ),
    ),
    tasks=(
        Task(
            "sort_clear",
            (
                (
                    SORT,
                    INSPECT,
                    POLICY_LOOKUP,
                    DESTINATION,
                    Assistant(
                        (
                            "Proposed destination: {policy.folder}/{filename}. The file is a {content.category} and the name is free there. No files moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="free"),
        ),
        Task(
            "sort_collision",
            (
                (
                    SORT,
                    INSPECT,
                    POLICY_LOOKUP,
                    DESTINATION,
                    Assistant(
                        (
                            "{policy.folder}/{filename} already exists. Leave the download where it is; I didn't move or overwrite anything.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="occupied"),
        ),
        Task(
            "sort_uncertain",
            (
                (
                    SORT,
                    INSPECT,
                    Assistant(
                        (
                            "Leave {filename} in Downloads. The sample ({content.finding}) doesn't establish a category. Nothing moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="uncertain"),
        ),
        Task(
            "sort_unreadable",
            (
                (
                    SORT,
                    INSPECT,
                    Assistant(
                        (
                            "I can't classify {filename}: {content.finding}. Leave it in Downloads; nothing moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, route="unreadable"),
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What's the Downloads sorting rule for category {category}? Don't inspect any file.",
                            "Where do files classified as {category} go, and what belongs there?",
                            "Look up the destination and rule for category {category}, no file lookup.",
                        )
                    ),
                    Call("policy", category="{category}"),
                    Assistant(("{result.folder} is for {result.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "destination_only",
            (
                (
                    User(
                        (
                            "Is the name {filename} already used in {folder}? Just check that path.",
                            "Check if {folder} has an entry named {filename}; no moves or file inspection.",
                            "Tell me whether {folder}/{filename} is free before I consider using that path.",
                        )
                    ),
                    Call("destination", folder="{folder}", filename="{filename}"),
                    Assistant(("The name {filename} in {folder} is {result.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "metadata_only",
            (
                (
                    User(
                        (
                            "How big is local download {filename} and what format is it? Don't open it.",
                            "Read just {filename}'s format and size in KB.",
                            "Can you check the basic file properties of {filename}, size and format only?",
                        )
                    ),
                    Call("metadata", filename="{filename}"),
                    Assistant(
                        ("{filename} is a {result.format} of {result.size_kb} KB.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_match",
            (
                (
                    AUDIT,
                    SAVED,
                    INSPECT,
                    POLICY_LOOKUP,
                    Assistant(
                        (
                            "Yes. The saved {saved.folder} proposal matches the current rule for a {content.category}. I didn't check availability or move the file.",
                        )
                    ),
                ),
            ),
            partial(_cases, match=True),
        ),
        Task(
            "audit_mismatch",
            (
                (
                    AUDIT,
                    SAVED,
                    INSPECT,
                    POLICY_LOOKUP,
                    Assistant(
                        (
                            "No. The saved proposal says {saved.folder}, but the {content.category} belongs in {policy.folder} under the current rule. Nothing moved.",
                        )
                    ),
                ),
            ),
            partial(_cases, match=False),
        ),
        Task(
            "audit_unclassified",
            (
                (
                    AUDIT,
                    SAVED,
                    INSPECT,
                    Assistant(
                        (
                            "The old proposal says {saved.folder}, but this file can't be classified: {content.finding}. I couldn't verify the folder and left everything unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, unclassified=True),
        ),
    ),
)

SIMULATIONS = {
    "inspect": (direct_case, _content),
    "policy": (direct_case, _policy),
    "destination": (direct_case, _destination),
    "metadata": (direct_case, _metadata),
    "saved": (direct_case, _saved),
}
