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


# Shelfmark, title, queue stage, existing copy, rights for public reuse.
_ITEMS = {
    "LH-17": ("Map box B4", "Canal survey", "queued", "none", "public domain"),
    "LH-28": (
        "Map box B4",
        "Lock sketches",
        "scanning",
        "reading-room reference JPEG",
        "permission needed",
    ),
    "LH-33": (
        "Map box C2",
        "Canal survey",
        "quality review",
        "staff-only draft TIFF",
        "permission needed",
    ),
    "LH-42": (
        "Photo drawer A1",
        "Mill opening",
        "complete",
        "public TIFF",
        "public domain",
    ),
    "LH-56": (
        "Photo drawer A1",
        "Market day",
        "queued",
        "reading-room reference JPEG",
        "rights unclear",
    ),
    "LH-69": ("Print box F3", "Mill opening", "queued", "none", "permission needed"),
    "LH-81": ("Print box F3", "Market day", "not queued", "none", "rights unclear"),
    "LH-96": (
        "Map box C2",
        "Lock sketches",
        "complete",
        "staff-only TIFF",
        "permission needed",
    ),
}


def _item_cases(rng, count):
    for _ in range(count):
        yield {"item": rng.choice(tuple(_ITEMS))}


def _shelf_cases(rng, count):
    for _ in range(count):
        shelf, title, *_ = rng.choice(tuple(_ITEMS.values()))
        yield {"shelf": shelf, "title": title}


def _priority_cases(rng, count):
    for _ in range(count):
        yield {
            "item": rng.choice(tuple(_ITEMS)),
            "reason": rng.choice(
                (
                    "Friday's school workshop",
                    "the canal exhibit deadline",
                    "Monday's research visit",
                )
            ),
        }


def _queued_shelf_cases(rng, count):
    queued = tuple(row for row in _ITEMS.values() if row[2] == "queued")
    for _ in range(count):
        shelf, title, *_ = rng.choice(queued)
        yield {
            "shelf": shelf,
            "title": title,
            "reason": rng.choice(
                ("the heritage fair", "the caption print deadline", "the library talk")
            ),
        }


def _stage(item):
    return f"{item}: {_ITEMS[item][2]}."


def _existing_copy(item):
    copy = _ITEMS[item][3]
    return (
        f"No digital copy on file for {item}."
        if copy == "none"
        else f"{item} has a {copy} on file."
    )


def _rights(item):
    return f"Public reuse of {item}: {_ITEMS[item][4]}."


def _accession(shelf, title):
    item = next(item for item, row in _ITEMS.items() if row[:2] == (shelf, title))
    return {"item": item, "summary": f"{title} in {shelf} is {item}."}


def _prioritize(item, reason):
    stage = _ITEMS[item][2]
    if stage != "queued":
        return f"Priority unchanged for {item}: status is {stage}. Only waiting jobs can be moved up."
    return f"{item} moved to the front of the waiting queue. Reason recorded: {reason}."


SCHEMA = Schema(
    id="local_history_digitization",
    tools=(
        Tool(
            "stage",
            ("scan_queue_stage", "digitization_job_status"),
            (
                "Read the current digitization queue stage for an item.",
                "Look up whether an item is waiting, in progress, complete or not queued.",
            ),
            (Parameter(("item", "accession_id")),),
        ),
        Tool(
            "copy",
            ("find_existing_scan", "lookup_digital_copy"),
            (
                "Look for an existing digital copy and report its access tier.",
                "Read what scan file is already on record for an item.",
            ),
            (Parameter(("item", "item_code")),),
        ),
        Tool(
            "rights",
            ("digitization_reuse_rights", "item_publication_policy"),
            (
                "Read the public reuse rights for an item.",
                "Look up whether public reproduction needs permission.",
            ),
            (Parameter(("item", "holding_id")),),
        ),
        Tool(
            "accession",
            ("find_shelved_item", "accession_by_shelf_title"),
            (
                "Resolve a shelfmark and title to an item ID.",
                "Look up the accession code for a title at a specific shelf location.",
            ),
            (Parameter(("shelf", "shelfmark")), Parameter(("title", "item_title"))),
        ),
        Tool(
            "priority",
            ("move_scan_job_to_front", "raise_digitization_priority"),
            (
                "Move a waiting scan job to the front and log a reason.",
                "Set next-in-queue priority for a waiting accession using the supplied justification.",
            ),
            (Parameter(("item", "job_item")), Parameter(("reason", "justification"))),
        ),
    ),
    tasks=(
        Task(
            "queue_stage",
            (
                (
                    User(
                        (
                            "Where is {item} in the digitization process?",
                            "Is {item} still waiting, being worked on, or done?",
                            "What's the present queue status for {item}? Please don't change it.",
                        )
                    ),
                    Call("stage"),
                    Assistant(("{result}",)),
                ),
            ),
            _item_cases,
        ),
        Task(
            "existing_copy",
            (
                (
                    User(
                        (
                            "Is there already a digital file for {item}, even a reference copy?",
                            "Check what's already been scanned for {item}; I don't need its place in the queue.",
                            "For {item}, is there an existing copy I can ask to see? What kind?",
                        )
                    ),
                    Call("copy"),
                    Assistant(("{result}",)),
                ),
            ),
            _item_cases,
        ),
        Task(
            "reuse_permission",
            (
                (
                    User(
                        (
                            "Could we reproduce {item} in a public exhibit, or do we need permission?",
                            "What are the public reuse rights on {item}?",
                            "Before sharing {item} in the newsletter, tell me its publication rights.",
                        )
                    ),
                    Call("rights"),
                    Assistant(("{result}",)),
                ),
            ),
            _item_cases,
        ),
        Task(
            "identify_holding",
            (
                (
                    User(
                        (
                            "What accession number belongs to {title} in {shelf}?",
                            "The slip says {shelf}, {title}. Which item ID is that?",
                            "Match the title {title} on the {shelf} label to its catalog code.",
                        )
                    ),
                    Call("accession"),
                    Assistant(("{result.summary}",)),
                ),
            ),
            _shelf_cases,
        ),
        Task(
            "explicit_priority",
            (
                (
                    User(
                        (
                            "Move {item} to the front of the scanning queue for {reason}.",
                            "Please put {item} first among waiting scan jobs. Reason: {reason}.",
                            "Give {item} top scan priority and log the reason as '{reason}'.",
                        )
                    ),
                    Call("priority"),
                    Assistant(("{result}",)),
                ),
            ),
            _priority_cases,
        ),
        Task(
            "identify_then_prioritize",
            (
                (
                    User(
                        (
                            "I only have the label {title}, in {shelf}. What's its item number?",
                            "Which ID goes with {title} from {shelf}?",
                            "Please identify the catalog item for {title} in {shelf}.",
                        )
                    ),
                    Call(
                        "accession", shelf="{shelf}", title="{title}", save_as="holding"
                    ),
                    Assistant(("{holding.summary}",)),
                    User(
                        (
                            "Thanks. Move that one to the front of the scan queue for {reason}.",
                            "Make that the next waiting job to scan. The reason is {reason}.",
                            "Please put that item first among the waiting scans and record '{reason}'.",
                        )
                    ),
                    Call("priority", item="{holding.item}", reason="{reason}"),
                    Assistant(("{result}",)),
                ),
            ),
            _queued_shelf_cases,
        ),
        Task(
            "copy_and_reuse",
            (
                (
                    User(
                        (
                            "Do we already have {item} in digital form, and could we reproduce it publicly?",
                            "For {item}, check both the file on hand and the permission to publish it.",
                            "Tell me what scan exists for {item} and whether public reuse needs permission.",
                        )
                    ),
                    Call("copy", item="{item}", save_as="scan"),
                    Call("rights", item="{item}"),
                    Assistant(("{scan} {result}",)),
                ),
            ),
            _item_cases,
        ),
    ),
)

SIMULATIONS = {
    "stage": (direct_case, _stage),
    "copy": (direct_case, _existing_copy),
    "rights": (direct_case, _rights),
    "accession": (direct_case, _accession),
    "priority": (direct_case, _prioritize),
}
