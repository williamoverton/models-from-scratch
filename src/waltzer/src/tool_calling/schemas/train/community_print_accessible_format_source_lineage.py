"""Select the approved accessible copy for an exact format and source pin."""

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


_FORMATS = (
    "large print PDF",
    "tagged PDF",
    "braille BRF",
    "plain text",
    "reflowable EPUB",
)
_BRANCHES = {
    "attach": "",
    "not_nominated": "No copy was nominated for {format}. Nothing attached.",
    "wrong_format": "{index.copy} is {copy.format}, not {format}. Nothing attached.",
    "wrong_source": "{index.copy} comes from {copy.source}; the pin is {pin.source}. Nothing attached.",
    "not_approved": "{index.copy} is {copy.review}, not approved. Nothing attached.",
}


def _fixtures():
    rng = Random(43219)
    branches = list(_BRANCHES) * 211
    rng.shuffle(branches)
    jobs = rng.sample(range(10000, 99999), len(branches))
    sources = rng.sample(range(10000, 99999), 3 * len(branches))
    copies = rng.sample(range(10000, 99999), 2 * len(branches))
    pins, nominations, derivatives, attachments, cases = {}, {}, {}, {}, []
    for i, branch in enumerate(branches):
        job = f"J{jobs[i]}"
        pin, preceding, later = (f"S{sources[3 * i + offset]}" for offset in range(3))
        copy, backup = (f"D{copies[2 * i + offset]}" for offset in (0, 1))
        fmt, other = rng.sample(_FORMATS, 2)
        edition = rng.randint(3, 15)
        pins[job] = {
            "source": pin,
            "edition": str(edition),
            "latest": rng.choice((pin, later)),
        }
        nominations[job, fmt] = {"copy": "none" if branch == "not_nominated" else copy}
        nominations[job, other] = {"copy": backup}
        derivatives[copy] = {
            "format": other if branch == "wrong_format" else fmt,
            "source": rng.choice((preceding, later))
            if branch == "wrong_source"
            else pin,
            "review": rng.choice(("draft", "in review", "rejected"))
            if branch == "not_approved"
            else "approved",
        }
        derivatives[backup] = {
            "format": other,
            "source": rng.choice((pin, preceding, later)),
            "review": "approved",
        }
        attachments[job] = {"attached": rng.choice(("none", f"{other}: {backup}"))}
        cases.append((branch, dict(job=job, format=fmt, ref=copy)))
    return pins, nominations, derivatives, attachments, cases


_PINS, _NOMINATIONS, _DERIVATIVES, _ATTACHMENTS, _CASES = _fixtures()


def _cases(rng, count, *, branch=None):
    return rng.sample(
        [case for kind, case in _CASES if branch is None or kind == branch], count
    )


def _pin(job):
    return _PINS[job]


def _nomination(job, format):
    return _NOMINATIONS[job, format]


def _copy(ref):
    return _DERIVATIVES[ref]


def _attachments(job):
    return _ATTACHMENTS[job]


def _attach(job, ref, format, source):
    expected = {"format": format, "source": source, "review": "approved"}
    if (
        _PINS[job]["source"] != source
        or _NOMINATIONS[job, format]["copy"] != ref
        or _DERIVATIVES.get(ref) != expected
    ):
        return {"status": "refused"}
    return {"status": "attached"}


JOB = Parameter(("job", "print_job"))
FORMAT = Parameter(("format", "medium"))
REF = Parameter(("ref", "copy_id"))
SOURCE = Parameter(("source", "source_snapshot"))
PIN = Call("pin", job="{job}", save_as="pin")
INDEX = Call("nomination", job="{job}", format="{format}", save_as="index")
REVIEW = User(
    (
        "For {job}, attach its nominated {format} copy only if approved for that exact format and made from the pinned source.",
        "Add the nominated {format} to {job} if its own record confirms the format, approval and the job's exact source pin.",
        "Attach the nominated {format} to {job}, but only if approved, actually {format}, and from the pinned source snapshot.",
    )
)


def _review(branch, answer):
    steps = (REVIEW, INDEX)
    if branch != "not_nominated":
        steps += (PIN, Call("copy", ref="{index.copy}", save_as="copy"))
    if branch == "attach":
        steps += (
            Call(
                "attach",
                job="{job}",
                ref="{index.copy}",
                format="{format}",
                source="{pin.source}",
            ),
        )
        answer = (
            "{index.copy}: {result.status} as {format} from pinned source {pin.source}."
        )
    return Task(
        branch, (steps + (Assistant((answer,)),),), partial(_cases, branch=branch)
    )


SIMULATIONS = {
    key: (direct_case, fn)
    for key, fn in (
        ("pin", _pin),
        ("nomination", _nomination),
        ("copy", _copy),
        ("attachments", _attachments),
        ("attach", _attach),
    )
}
SCHEMA = Schema(
    "community_print_accessible_format_source_lineage",
    (
        Tool(
            "pin",
            ("read_source_pin", "job_source_snapshot"),
            (
                "Read the pinned and latest source snapshots.",
                "Find the source edition locked to the job.",
            ),
            (JOB,),
        ),
        Tool(
            "nomination",
            ("find_format_nominee", "get_copy_nomination"),
            (
                "Read the nominated copy for a job and format.",
                "Look up the copy suggested in the format index.",
            ),
            (JOB, FORMAT),
        ),
        Tool(
            "copy",
            ("read_copy_record", "derivative_lineage"),
            (
                "Read actual format, source and review state.",
                "Inspect an accessible copy's lineage and approval.",
            ),
            (REF,),
        ),
        Tool(
            "attachments",
            ("read_handout_attachments", "list_package_copies"),
            (
                "List the copies attached to the handout package.",
                "See attached format copies, not nominees.",
            ),
            (JOB,),
        ),
        Tool(
            "attach",
            ("attach_approved_copy", "select_handout_copy"),
            (
                "Attach the approved nominee for the exact format and source.",
                "Select a reviewed copy for a pinned handout, without publishing.",
            ),
            (JOB, REF, FORMAT, SOURCE),
        ),
    ),
    tuple(_review(branch, answer) for branch, answer in _BRANCHES.items())
    + (
        Task(
            "read_pin",
            (
                (
                    User(
                        (
                            "Which source is pinned to {job}, not just the newest?",
                            "Read {job}'s locked source edition and snapshot.",
                            "What's the source pin for {job}?",
                        )
                    ),
                    PIN,
                    Assistant(
                        (
                            "{job} is pinned to {pin.source}, edition {pin.edition}. The latest is {pin.latest}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_nominee",
            (
                (
                    User(
                        (
                            "What does the nomination index list for {job}'s {format}?",
                            "Look up the suggested {format} for {job}; don't attach it.",
                            "What's the nominated copy ID for {format} on {job}? Just the index entry.",
                        )
                    ),
                    INDEX,
                    Assistant(("Nomination for {format}: {index.copy}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_lineage",
            (
                (
                    User(
                        (
                            "What actual format, source and review state are recorded for {ref}?",
                            "Get {ref}'s provenance and approval state.",
                            "Which source made {ref}, what format is it and is it approved?",
                        )
                    ),
                    Call("copy", ref="{ref}"),
                    Assistant(
                        (
                            "{ref}: {result.format} from {result.source}; {result.review}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_attachment",
            (
                (
                    User(
                        (
                            "Which accessible copies are already attached to {job}?",
                            "List {job}'s current handout attachments, not the nominated copies.",
                            "What format copies did we actually attach to {job}? Don't change them.",
                        )
                    ),
                    Call("attachments", job="{job}"),
                    Assistant(("Current attachments for {job}: {result.attached}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
