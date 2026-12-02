"""Keep repeated exhibit numbers scoped to paper, mount, and sample registers."""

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


NAMESPACES = ("paper", "mount", "sample")


def _fixtures():
    rng = Random(35723)
    numbers = rng.sample(range(120, 980), 280)
    refs = iter(rng.sample(range(1000, 9999), len(numbers) * 10))
    index, dockets = {}, {}
    for number in map(str, numbers):
        docket = f"D{next(refs)}"
        indexed, original = {}, {}
        for namespace in NAMESPACES:
            possible = tuple(f"A{next(refs)}" for _ in range(3))
            indexed[namespace] = frozenset(
                rng.sample(possible, rng.choice((0, 1, 1, 1, 2)))
            )
            if rng.randrange(4) == 0:
                original[namespace] = frozenset(
                    rng.sample(possible, rng.choice((0, 1, 1, 2)))
                )
            else:
                original[namespace] = indexed[namespace]
        index[number] = (indexed, docket)
        dockets[docket] = (number, original if rng.randrange(7) else None)
    return index, dockets


INDEX, DOCKETS = _fixtures()


def _accessions(found):
    return ", ".join(sorted(found)) or "none"


def _all(number):
    indexed, docket = INDEX[number]
    return {
        **{namespace: _accessions(indexed[namespace]) for namespace in NAMESPACES},
        "docket": docket,
    }


def _paper(number):
    return {"accessions": _accessions(INDEX[number][0]["paper"])}


def _mount(number):
    return {"accessions": _accessions(INDEX[number][0]["mount"])}


def _sample(number):
    return {"accessions": _accessions(INDEX[number][0]["sample"])}


def _original(docket):
    number, original = DOCKETS[docket]
    if original is None:
        return {"finding": "No available ledger transcription; index not verified."}
    indexed = INDEX[number][0]
    differences = [
        f"{namespace}: {_accessions(original[namespace])}"
        for namespace in NAMESPACES
        if indexed[namespace] != original[namespace]
    ]
    finding = (
        "Ledger differs; its rows for affected namespaces are "
        + "; ".join(differences)
        + "."
        if differences
        else "Independent ledger agrees in all three namespaces."
    )
    return {"finding": finding}


def _cases(rng, count):
    for number in rng.sample(tuple(INDEX), count):
        yield {"number": number}


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


NUMBER = Parameter(("number", "registration_number"))
ALL = Call("all", number="{number}")
INDEX_REPLY = "Paper: {result.paper}; mount: {result.mount}; sample: {result.sample}."
SCHEMA = Schema(
    id="loom_exhibit_sample_duplicate_number_namespace",
    tools=(
        Tool(
            "all",
            ("find_all_number_namespaces", "lookup_unqualified_exhibit_number"),
            (
                "List all paper, mount and sample candidates separately for a bare number.",
                "Search all three number indexes and return a ledger docket reference.",
            ),
            (NUMBER,),
        ),
        Tool(
            "paper",
            ("read_paper_pattern_number", "find_pattern_register_rows"),
            (
                "Search numbered paper patterns only.",
                "Return all paper-register candidates for the given number.",
            ),
            (NUMBER,),
        ),
        Tool(
            "mount",
            ("read_mount_registration", "find_numbered_mounts"),
            (
                "Search exhibit mount numbers only.",
                "List mount-register rows for this number, even if repeated.",
            ),
            (NUMBER,),
        ),
        Tool(
            "sample",
            ("read_sample_registration", "find_numbered_samples"),
            (
                "Search woven sample registrations, not mount or paper numbers.",
                "Read all matching sample-register accessions.",
            ),
            (NUMBER,),
        ),
        Tool(
            "original",
            ("verify_number_docket", "compare_independent_ledger"),
            (
                "Use the docket reference to verify the three indexes against original-ledger transcriptions.",
                "Compare indexed candidates with the separate ledger; report any namespace differences.",
            ),
            (Parameter(("docket", "ledger_ref")),),
        ),
    ),
    tasks=(
        _task(
            "unqualified",
            (
                "I only have #{number}. Before I propose a correction, show every candidate in each register.",
                "Look up bare number {number} across paper, mount and sample. Don't decide which one to edit.",
                "The note says {number} without a register. Which records might it mean? No changes yet.",
            ),
            f"{INDEX_REPLY} Nothing changed; a bare number doesn't establish identity.",
            ALL,
        ),
        _task(
            "verify",
            (
                "List all three register hits for {number} and compare them with the independent ledger.",
                "Check paper, mount and sample indexes for #{number}; verify them against the linked ledger docket.",
                "Find all candidates for {number}, then tell me where the original ledger differs.",
            ),
            f"{INDEX_REPLY} {{check.finding}}",
            ALL,
            Call("original", save_as="check", docket="{result.docket}"),
        ),
        _task(
            "paper",
            (
                "Find every paper-pattern accession numbered {number}; this isn't a mount or sample query.",
                "What does number {number} identify in the paper pattern register only?",
                "Give me all paper-pattern entries filed under {number}, even if there's more than one.",
            ),
            "Paper-pattern candidates: {result.accessions}.",
            Call("paper", number="{number}"),
        ),
        _task(
            "mount",
            (
                "Which mount records carry number {number}? Search only the mount register.",
                "Find exhibit mount #{number}; don't fill gaps from the paper or sample register.",
                "List the mount accessions for {number}; leave multiple matches unresolved.",
            ),
            "Mount candidates: {result.accessions}.",
            Call("mount", number="{number}"),
        ),
        _task(
            "sample",
            (
                "Look up woven sample registration {number}. I don't mean its mount number.",
                "List all sample-register hits for #{number}, ignoring paper and mounts.",
                "Is {number} on any sample records? Only use the sample namespace.",
            ),
            "Sample candidates: {result.accessions}.",
            Call("sample", number="{number}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "all": (direct_case, _all),
    "paper": (direct_case, _paper),
    "mount": (direct_case, _mount),
    "sample": (direct_case, _sample),
    "original": (direct_case, _original),
}
