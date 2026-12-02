"""Trace still-image parentage from execution records, not filenames."""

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
    rng = Random(21743)
    records = {}
    for number in rng.sample(range(10000, 99000), 384):
        asset = f"P{number}"
        master, stage, rival, other_master = (
            f"I{n}" for n in rng.sample(range(10000, 99999), 4)
        )
        prior_name, current_name = (
            f"still-{n}.jpg" for n in rng.sample(range(10, 999), 2)
        )
        prior_digest, replacement = (f"{n:08x}" for n in rng.sample(range(1 << 31), 2))
        rename_only = rng.randrange(3) == 0
        recipes = ("resize 1200px", "convert to sRGB", "crop 4:5", "JPEG Q82")
        recipe = rng.choice(recipes)
        executed_recipe = rng.choice(recipes) if rng.randrange(5) == 0 else recipe
        logged_parent = rival if rng.randrange(4) == 0 else stage
        changed = not rename_only or rng.randrange(4) == 0
        records[asset] = {
            "master": master,
            "stage_parent": other_master if rng.randrange(6) == 0 else master,
            "export_parent": stage,
            "journal_parent": logged_parent,
            "stage_recipe": rng.choice(
                ("rotate 90°", "invert negative", "crop scan border")
            ),
            "export_recipe": recipe,
            "journal_recipe": executed_recipe,
            "change": "rename only"
            if rename_only
            else f"regenerate: {executed_recipe}",
            "prior_name": prior_name,
            "current_name": current_name,
            "prior_digest": prior_digest,
            "current_digest": replacement if changed else prior_digest,
            "catalog_parent": rival if rng.randrange(3) == 0 else stage,
        }
    return records


STILLS = _fixtures()


def _cases(rng, count):
    for asset in rng.choices(tuple(STILLS), k=count):
        yield {"asset": asset, "run": f"{asset}/export"}


def _catalog(asset):
    row = STILLS[asset]
    return {
        "filename": row["current_name"],
        "parent_hint": row["catalog_parent"],
        "comparison": f"{asset}/bytes",
    }


def _export(asset):
    row = STILLS[asset]
    return {
        "parent": row["export_parent"],
        "recipe": row["export_recipe"],
        "run": f"{asset}/export",
    }


def _journal(run):
    row = STILLS[run.removesuffix("/export")]
    return {
        "input": row["journal_parent"],
        "recipe": row["journal_recipe"],
        "revision_event": row["change"],
        "old_name": row["prior_name"],
        "new_name": row["current_name"],
    }


def _trace(run):
    asset = run.removesuffix("/export")
    row = STILLS[asset]
    parent, executed_parent = row["export_parent"], row["journal_parent"]
    recipe, executed_recipe = row["export_recipe"], row["journal_recipe"]
    master, stage_parent = row["master"], row["stage_parent"]
    rename_only = row["change"] == "rename only"
    archived, current = row["prior_digest"], row["current_digest"]
    bytes_conflict = rename_only and archived != current
    if parent != executed_parent:
        finding = (
            f"export parent conflict: manifest {parent}, execution {executed_parent}"
        )
    elif recipe != executed_recipe:
        finding = f"export recipe conflict for {parent}: manifest {recipe}, execution {executed_recipe}"
    elif master != stage_parent:
        finding = (
            f"stage {parent} parent conflict: intake {master}, execution {stage_parent}"
        )
    else:
        chain = f"{master} → [{row['stage_recipe']}] → {parent} → [{recipe}] → {asset}"
        finding = (
            f"historical export only: {chain}"
            if bytes_conflict
            else f"current derivative: {chain}"
        )
    records_conflict = (
        parent != executed_parent or recipe != executed_recipe or master != stage_parent
    )
    if bytes_conflict:
        evidence = f"rename-only claim conflicts with digests: archived {archived}, current {current}"
    elif rename_only:
        evidence = f"rename-only claim corroborated by matching archived and current digest {current}"
    else:
        evidence = f"current revision logged as {row['change']}"
    if records_conflict or bytes_conflict:
        evidence += "; exact current provenance unresolved"
    return {"chain": finding, "evidence": evidence}


def _byte_check(comparison):
    row = STILLS[comparison.removesuffix("/bytes")]
    same = row["prior_digest"] == row["current_digest"]
    return {
        "logged": row["change"],
        "archived": row["prior_digest"],
        "current": row["current_digest"],
        "finding": "identical bytes" if same else "different bytes",
        "assessment": (
            "rename-only record agrees"
            if same
            else "rename-only record conflicts with byte evidence"
        )
        if row["change"] == "rename only"
        else "logged regeneration agrees with changed bytes",
    }


ASSET = Parameter(("asset", "still_id"))
RUN = Parameter(("run", "export_run"))

SCHEMA = Schema(
    id="photo_scan_master_derivative_generation_chain",
    tools=(
        Tool(
            "catalog",
            ("read_still_catalog", "get_derivative_entry"),
            (
                "Read current filename and catalog parent hint.",
                "Look up derivative naming and its byte-comparison reference.",
            ),
            (ASSET,),
        ),
        Tool(
            "export",
            ("read_export_manifest", "find_generation_record"),
            (
                "Read declared parent and recipe in the export manifest.",
                "Find the export run and declared source of a still.",
            ),
            (ASSET,),
        ),
        Tool(
            "journal",
            ("read_execution_journal", "export_operation_history"),
            (
                "Read recorded run input and later operations.",
                "Find actual execution input and filename or regeneration events.",
            ),
            (RUN,),
        ),
        Tool(
            "trace",
            ("trace_still_generation", "resolve_master_lineage"),
            (
                "Join execution and manifest edges to a master, reporting conflicts.",
                "Trace verified parent and recipe edges for an export run.",
            ),
            (RUN,),
        ),
        Tool(
            "bytes",
            ("compare_derivative_bytes", "verify_rename_only"),
            (
                "Compare independent pre-change and current fingerprints with the change log.",
                "Check whether derivative bytes agree with the naming or regeneration record.",
            ),
            (Parameter(("comparison", "comparison_ref")),),
        ),
    ),
    tasks=(
        Task(
            "catalog_hint",
            (
                (
                    User(
                        (
                            "For still {asset}, give me the current filename and parent listed in the catalog, not verified lineage.",
                            "What's {asset} called now, and what source does its catalog entry suggest?",
                            "Read the catalog entry for derivative {asset}: filename and tentative parent only.",
                        )
                    ),
                    Call("catalog", asset="{asset}"),
                    Assistant(
                        (
                            "{result.filename}; catalog parent hint {result.parent_hint}, not verified.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "declared_source",
            (
                (
                    User(
                        (
                            "What input and recipe did the export manifest declare for {asset}?",
                            "Read {asset}'s export declaration; I want the declared source and transform.",
                            "Show the manifest's parent and generation settings for derivative {asset}.",
                        )
                    ),
                    Call("export", asset="{asset}"),
                    Assistant(
                        ("Declared input {result.parent}; recipe: {result.recipe}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "operation_history",
            (
                (
                    User(
                        (
                            "Open journal {run}. What input was used and what revision event was logged?",
                            "For {run}, report the execution input, recipe and the recorded rename or regeneration.",
                            "Read operation history for {run}, including the old and new names and recorded input.",
                        )
                    ),
                    Call("journal", run="{run}"),
                    Assistant(
                        (
                            "Execution input {result.input}; recipe {result.recipe}. Revision event: {result.revision_event} ({result.old_name} → {result.new_name}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "master_chain",
            (
                (
                    User(
                        (
                            "Trace {asset}'s exact parent and transform chain back to a master. If sources conflict, don't infer a link.",
                            "Follow the actual generation records for derivative {asset}, not its name; leave a disputed master unset.",
                            "Which master and recorded transformations led to {asset}? Flag any competing parent evidence; no edits.",
                        )
                    ),
                    Call("export", save_as="manifest", asset="{asset}"),
                    Call("trace", run="{manifest.run}"),
                    Assistant(
                        ("Generation: {result.chain}. Evidence: {result.evidence}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_change",
            (
                (
                    User(
                        (
                            "Do the before and after bytes of {asset} agree with its reported rename or regeneration?",
                            "Verify whether {asset} really just changed names or its file content changed too.",
                            "Compare archived and current fingerprints for {asset} against the change record. Don't fix links.",
                        )
                    ),
                    Call("catalog", save_as="catalog", asset="{asset}"),
                    Call("bytes", comparison="{catalog.comparison}"),
                    Assistant(
                        (
                            "Logged: {result.logged}. Archived {result.archived}, current {result.current}: {result.finding}. {result.assessment}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "catalog": (direct_case, _catalog),
    "export": (direct_case, _export),
    "journal": (direct_case, _journal),
    "trace": (direct_case, _trace),
    "bytes": (direct_case, _byte_check),
}
