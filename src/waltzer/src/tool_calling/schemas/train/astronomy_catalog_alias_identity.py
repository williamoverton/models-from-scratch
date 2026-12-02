"""Resolve catalog-scoped aliases without equating labels with identities."""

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


CATALOGS = ("Meridian", "Sidereal")


def _build_indexes():
    rng = Random(74219)
    outcomes = [
        ["agree", "disagree", "unresolved", "ambiguous", "wrong_source"] * 100
        for _ in CATALOGS
    ]
    for catalog_outcomes in outcomes:
        rng.shuffle(catalog_outcomes)
    codes = iter(map(str, rng.sample(range(1000, 10000), len(outcomes[0]) * 10)))
    aliases, records, mappings, plates = {}, {}, {}, {}
    for pair in zip(*outcomes):
        label, first, second, anchor, *keys = (next(codes) for _ in range(10))
        entries = (keys[:3], keys[3:])
        for slot, (catalog, source, outcome) in enumerate(
            zip(CATALOGS, (first, second), pair)
        ):
            ref, draft, alternate = entries[slot]
            aliases[catalog, label] = source
            records[source] = (
                catalog,
                label,
                rng.randint(1990, 2025),
                rng.randint(5, 90) / 100,
            )
            # Each catalog can link the same alias to a different component.
            primary, secondary = rng.choice(((anchor, alternate), (alternate, anchor)))
            candidates = (primary,)
            if outcome == "ambiguous":
                components = (primary, secondary, entries[1 - slot][2])
                candidates = tuple(rng.sample(components, rng.choice((2, 3))))
            solution = {"disagree": secondary, "unresolved": None}.get(outcome, primary)
            mappings[catalog, label] = candidates, ref, draft
            method = rng.choice(("CCD plate fit", "rescan centroid fit", "mosaic fit"))
            details = (
                {
                    "fit_issue": rng.choice(
                        ("blended images", "faint centroid", "saturated core")
                    )
                }
                if solution is None
                else {"residual_arcsec": rng.randint(3, 45) / 100}
            )
            fit_source = (second, first)[slot] if outcome == "wrong_source" else source
            plates[ref] = fit_source, solution, method, details
    return aliases, records, mappings, plates


ALIASES, RECORDS, MAPPINGS, PLATES = _build_indexes()


def _alias(catalog, label):
    return {"record": ALIASES[catalog, label]}


def _record(record):
    catalog, label, epoch, error = RECORDS[record]
    return {"catalog": catalog, "alias": label, "epoch": epoch, "error_arcsec": error}


def _crosswalk(catalog, label):
    source = ALIASES[catalog, label]
    candidates, ref, _ = MAPPINGS[catalog, label]
    if len(candidates) != 1:
        return {
            "source": source,
            "entries": ", ".join(candidates),
            "status": "ambiguous",
        }
    return {"source": source, "entries": candidates[0], "plate": ref}


def _plate(ref):
    source, target, method, details = PLATES[ref]
    return {
        "source": source,
        "component": target or "unresolved",
        "method": method,
        **details,
    }


def _outcome(catalog, label):
    mapping = _crosswalk(catalog, label)
    if "plate" not in mapping:
        return "ambiguous"
    plate = _plate(mapping["plate"])
    if plate["source"] != mapping["source"]:
        return "wrong_source"
    if plate["component"] == "unresolved":
        return "unresolved"
    if plate["component"] == mapping["entries"]:
        return "agree"
    return "disagree"


def _stage(catalog, label, target, ref):
    candidates, expected_ref, draft = MAPPINGS[catalog, label]
    if (
        candidates != (target,)
        or ref != expected_ref
        or _outcome(catalog, label) != "agree"
    ):
        return {"error": "No independently supported crosswalk"}
    return {"proposal": draft, "merged": False}


def _cases(rng, count, outcome=None):
    pool = tuple(
        key for key in MAPPINGS if outcome is None or _outcome(*key) == outcome
    )
    for catalog, label in rng.sample(pool, count):
        yield {
            "catalog": catalog,
            "label": label,
            "record": ALIASES[catalog, label],
            "ref": MAPPINGS[catalog, label][1],
        }


SCOPE = (Parameter(("catalog", "namespace")), Parameter(("label", "alias")))
REF = Parameter(("ref", "plate_key"))
CROSSWALK = Call("crosswalk", catalog="{catalog}", label="{label}", save_as="mapping")
PROPOSE = (
    User(
        (
            "Stage a merge proposal for alias {label} in {catalog} only if the crosswalk is unique and an independent plate fit identifies the same component. Don't merge anything.",
            "For {catalog} alias {label}, can we prepare a merge proposal? Only stage it if there is one crosswalk target and the plate solution corroborates it. No actual merge.",
            "Check {label} in {catalog} for a merge proposal. Stage it only when the single crosswalk entry agrees with the independent astrometry; leave records separate.",
        )
    ),
    CROSSWALK,
)
WITH_PLATE = PROPOSE + (Call("plate", ref="{mapping.plate}", save_as="fit"),)

SCHEMA = Schema(
    "astronomy_catalog_alias_identity",
    tools=(
        Tool(
            "alias",
            ("resolve_catalog_alias", "scoped_alias_lookup"),
            (
                "Find the source record for an alias within one catalog.",
                "Resolve a local name; do not link catalogs.",
            ),
            SCOPE,
        ),
        Tool(
            "record",
            ("read_catalog_record", "source_astrometry_metadata"),
            (
                "Read the original label, epoch and uncertainty by source record ID.",
                "Inspect a catalog record's astrometric metadata.",
            ),
            (Parameter(("record", "source_id")),),
        ),
        Tool(
            "crosswalk",
            ("lookup_catalog_crosswalk", "read_alias_links"),
            (
                "Read scoped crosswalk candidate IDs and, if unique, locate a plate fit.",
                "Find catalog-specific identity candidates, not a merge decision.",
            ),
            SCOPE,
        ),
        Tool(
            "plate",
            ("read_independent_plate_fit", "astrometric_component_fit"),
            (
                "Read which component an independent astrometric fit identifies by plate key.",
                "Look up the independently fitted component or unresolved result.",
            ),
            (REF,),
        ),
        Tool(
            "stage",
            ("stage_identity_proposal", "draft_catalog_merge"),
            (
                "Stage a supported scoped merge proposal without merging records.",
                "Save an independently corroborated draft identity link.",
            ),
            SCOPE + (Parameter(("target", "component_id")), REF),
        ),
    ),
    tasks=(
        Task(
            "local_alias",
            (
                (
                    User(
                        (
                            "What source record does {label} name in {catalog}? Don't look for a shared identity.",
                            "Resolve {label} inside the {catalog} catalog only. The same label appears elsewhere.",
                            "Find the local record for {catalog} alias {label}; I don't want cross-catalog links.",
                        )
                    ),
                    Call("alias", catalog="{catalog}", label="{label}"),
                    Assistant(
                        (
                            "Within {catalog}, {label} names source record {result.record}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "source_metadata",
            (
                (
                    User(
                        (
                            "Read the published epoch and positional uncertainty of source record {record}.",
                            "For record {record}, what epoch and error bar are actually recorded? No identity inference.",
                            "Check the original astrometry metadata on {record} before I compare it to anything else.",
                        )
                    ),
                    Call("record", record="{record}"),
                    Assistant(
                        (
                            "{result.catalog} lists {result.alias} at epoch {result.epoch}, with {result.error_arcsec} arcsec uncertainty.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "crosswalk_only",
            (
                (
                    User(
                        (
                            "Someone wants to merge records for {catalog} alias {label}. Just show the crosswalk entries; no proposal or merge.",
                            "List the crosswalk candidates for {label} within {catalog}. Keep the records separate.",
                            "What IDs does the {catalog} crosswalk suggest for {label}? I only want the lookup, not an identity assertion.",
                        )
                    ),
                    CROSSWALK,
                    Assistant(
                        (
                            "Scoped crosswalk for source {mapping.source}: {mapping.entries}. This is not a verified identity.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_plate",
            (
                (
                    User(
                        (
                            "What did independent plate fit {ref} identify? Just read the fit, not the crosswalk.",
                            "Look up the fitted component in plate note {ref}; don't make an identity proposal.",
                            "Does astrometry record {ref} actually resolve a component? Give me its own finding.",
                        )
                    ),
                    Call("plate", ref="{ref}"),
                    Assistant(
                        (
                            "The {result.method} result for source {result.source} is {result.component}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "proposal_supported",
            (
                WITH_PLATE
                + (
                    Call(
                        "stage",
                        catalog="{catalog}",
                        label="{label}",
                        target="{mapping.entries}",
                        ref="{mapping.plate}",
                    ),
                    Assistant(
                        (
                            "The crosswalk and independent fit identify component {fit.component}. Staged proposal {result.proposal}; no records merged.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agree"),
        ),
        Task(
            "proposal_conflicting",
            (
                WITH_PLATE
                + (
                    Assistant(
                        (
                            "The crosswalk suggests {mapping.entries}, but the independent fit identifies {fit.component}. No proposal staged and no merge.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="disagree"),
        ),
        Task(
            "proposal_fit_for_different_source",
            (
                WITH_PLATE
                + (
                    Assistant(
                        (
                            "The fit identifies component {fit.component}, but it used source {fit.source}, not {mapping.source}. No proposal staged and no merge.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="wrong_source"),
        ),
        Task(
            "proposal_unresolved",
            (
                WITH_PLATE
                + (
                    Assistant(
                        (
                            "The crosswalk suggests {mapping.entries}, but the plate fit couldn't resolve the component ({fit.fit_issue}). No proposal or merge.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="unresolved"),
        ),
        Task(
            "proposal_ambiguous",
            (
                PROPOSE
                + (
                    Assistant(
                        (
                            "The crosswalk gives more than one candidate: {mapping.entries}. I didn't stage a proposal or merge records.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="ambiguous"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "alias": (direct_case, _alias),
    "record": (direct_case, _record),
    "crosswalk": (direct_case, _crosswalk),
    "plate": (direct_case, _plate),
    "stage": (direct_case, _stage),
}
