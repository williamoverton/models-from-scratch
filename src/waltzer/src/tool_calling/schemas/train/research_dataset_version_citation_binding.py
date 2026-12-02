"""Bind a draft citation to a reproducible, non-biological data snapshot."""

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


SUBJECTS = (
    "bike counts",
    "bus times",
    "street grades",
    "rail fares",
    "canal levels",
    "road widths",
    "parking fees",
    "bridge spans",
    "tram speeds",
    "curb lengths",
)
AREAS = (
    "Alder",
    "Birch",
    "Cedar",
    "Elm",
    "Fir",
    "Hazel",
    "Larch",
    "Maple",
    "Pine",
    "Willow",
)
OUTCOMES = ("verified", "digest", "manifest", "series", "registry")


def _fixtures():
    rng = Random(40512)
    refs = iter(rng.sample(range(10000, 99000), 3840))
    rows = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for area, subject, zone in rng.sample(
            [(a, s, z) for a in AREAS for s in SUBJECTS for z in range(1, 9)], 256
        ):
            draft = f"d{next(refs)}"
            dataset = f"{area} {subject} zone {zone}"
            rev = rng.randrange(8)
            release = f"r{rev + 2}"
            neighbor = f"r{(rev + rng.choice((-1, 1))) % 8 + 2}"
            analyzed, other = (
                f"{n:06x}" for n in rng.sample(range(0x100000, 0xFFFFFF), 2)
            )
            doi, prior = (f"10.5555/{next(refs)}" for _ in range(2))
            wrong_dataset = outcome == "registry" and rng.choice((True, False))
            indexed_data = dataset
            if wrong_dataset:
                other_area = rng.choice([name for name in AREAS if name != area])
                indexed_data = f"{other_area} {subject} zone {zone}"
            rows[draft] = {
                "run": {"data": dataset, "release": release, "sum": analyzed},
                "manifest": {
                    "release": neighbor if outcome == "manifest" else release,
                    "sum": other if outcome == "digest" else analyzed,
                    "doi": doi,
                },
                "registry": {
                    "scope": "series" if outcome == "series" else "release",
                    "data": indexed_data,
                    "release": ""
                    if outcome == "series"
                    else neighbor
                    if outcome == "registry" and not wrong_dataset
                    else release,
                },
                "current": {
                    "doi": prior,
                    "style": rng.choice(("APA", "IEEE", "Chicago")),
                },
            }
            pools[outcome].append(draft)
    return rows, pools


ROWS, POOLS = _fixtures()
# A draft scopes its archived deposit; several drafts can cite different deposits of the same release.
REGISTRY = {row["manifest"]["doi"]: row["registry"] for row in ROWS.values()}


def _run(draft):
    return ROWS[draft]["run"]


def _manifest(draft, release):
    row = ROWS[draft]
    return (
        row["manifest"]
        if release == row["run"]["release"]
        else {"error": "no archived manifest"}
    )


def _registry(doi):
    return REGISTRY[doi]


def _citation(draft):
    return ROWS[draft]["current"]


def _bind(draft, doi):
    row = ROWS[draft]
    run, manifest = row["run"], row["manifest"]
    target = REGISTRY.get(doi)
    if (
        doi != manifest["doi"]
        or manifest["release"] != run["release"]
        or manifest["sum"] != run["sum"]
        or target
        != {
            "scope": "release",
            "data": run["data"],
            "release": run["release"],
        }
    ):
        return {"error": "release not established"}
    return {"bound": doi}


def _cases(rng, count, *, outcome):
    for draft in rng.sample(POOLS[outcome], count):
        row = ROWS[draft]
        yield {
            "draft": draft,
            "release": row["run"]["release"],
            "doi": row["manifest"]["doi"],
        }


BIND = User(
    (
        "Update the data citation in {draft} only if the DOI identifies the exact analyzed release.",
        "For manuscript {draft}, bind the analysis dataset DOI if the saved release evidence agrees.",
        "Fix the data citation in {draft} if you can verify the analyzed snapshot; otherwise leave it alone.",
    )
)
RUN = Call("run", save_as="analysis", draft="{draft}")
MANIFEST = Call(
    "manifest", save_as="deposit", draft="{draft}", release="{analysis.release}"
)
REGISTRATION = Call("registry", save_as="registration", doi="{deposit.doi}")
FINDINGS = {
    "digest": "The run checksum {analysis.sum} does not match the deposit checksum {deposit.sum}. I left the citation alone.",
    "manifest": "The archive labels this deposit {deposit.release}, but the run used {analysis.release}. I left the citation alone.",
    "series": "{deposit.doi} identifies the series, not the analyzed {analysis.release} snapshot. I left the citation alone.",
    "registry": "The DOI is registered for {registration.data} {registration.release}, not the run's {analysis.data} {analysis.release}. No change.",
}


def _binding(outcome):
    if outcome == "verified":
        tail = (
            Call("bind", draft="{draft}", doi="{deposit.doi}"),
            Assistant(
                (
                    "Bound {result.bound} to the analyzed {analysis.data} {analysis.release} release.",
                )
            ),
        )
    else:
        tail = (Assistant((FINDINGS[outcome],)),)
    return Task(
        f"bind_{outcome}",
        ((BIND, RUN, MANIFEST, REGISTRATION, *tail),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply, outcome, *, suffix=""):
    return Task(
        f"read_{tool}{suffix}",
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _tool(id, names, descriptions, *parameters):
    return Tool(
        id, names, descriptions, tuple(Parameter(names) for names in parameters)
    )


DRAFT = ("draft", "manuscript")
DOI = ("doi", "data_doi")
REGISTRY_PROMPTS = (
    "Check whether {doi} targets a release or the whole data series.",
    "What scope is registered for data DOI {doi}?",
    "Look up the registered target of {doi}.",
)
SCHEMA = Schema(
    "research_dataset_version_citation_binding",
    (
        _tool(
            "run",
            ("analyzed_snapshot", "run_data_pin"),
            ("Read the analysis input pin.", "Get run release and checksum."),
            DRAFT,
        ),
        _tool(
            "manifest",
            ("deposit_manifest", "archived_release"),
            (
                "Read the saved deposit manifest.",
                "Get deposit label, checksum and DOI.",
            ),
            DRAFT,
            ("release", "revision"),
        ),
        _tool(
            "registry",
            ("doi_registration", "lookup_data_doi"),
            ("Read DOI registration scope.", "Look up the registered data target."),
            DOI,
        ),
        _tool(
            "citation",
            ("current_data_cite", "read_bibliography_entry"),
            (
                "Read the citation currently in a draft.",
                "Get the manuscript's existing data citation.",
            ),
            DRAFT,
        ),
        _tool(
            "bind",
            ("bind_data_cite", "replace_snapshot_doi"),
            ("Set a verified release DOI in a draft.", "Update the draft's data DOI."),
            DRAFT,
            DOI,
        ),
    ),
    (
        *(_binding(outcome) for outcome in OUTCOMES),
        _lookup(
            "run",
            (
                "Which data snapshot did {draft} analyze?",
                "Read the saved input pin for {draft}.",
                "What release and checksum are recorded in the run for {draft}?",
            ),
            Call("run", draft="{draft}"),
            "The run used {result.data} {result.release}, checksum {result.sum}.",
            "digest",
        ),
        _lookup(
            "manifest",
            (
                "Read the archived deposit manifest for {draft} {release}.",
                "What label, checksum and DOI are filed under {draft}'s {release} deposit?",
                "Show the deposit record for revision {release} in {draft}.",
            ),
            Call("manifest", draft="{draft}", release="{release}"),
            "The manifest says {result.release}, checksum {result.sum}, DOI {result.doi}.",
            "manifest",
        ),
        _lookup(
            "registry",
            REGISTRY_PROMPTS,
            Call("registry", doi="{doi}"),
            "{doi} identifies the {result.data} series, not a particular release.",
            "series",
            suffix="_series",
        ),
        _lookup(
            "registry",
            REGISTRY_PROMPTS,
            Call("registry", doi="{doi}"),
            "{doi} identifies {result.data} release {result.release}.",
            "verified",
            suffix="_release",
        ),
        _lookup(
            "citation",
            (
                "Show the current data DOI in {draft}; do not change it.",
                "What is {draft} citing right now?",
                "Look up the draft citation and style in {draft}.",
            ),
            Call("citation", draft="{draft}"),
            "{draft} currently cites {result.doi} in {result.style} style.",
            "verified",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "run": (direct_case, _run),
    "manifest": (direct_case, _manifest),
    "registry": (direct_case, _registry),
    "citation": (direct_case, _citation),
    "bind": (direct_case, _bind),
}
