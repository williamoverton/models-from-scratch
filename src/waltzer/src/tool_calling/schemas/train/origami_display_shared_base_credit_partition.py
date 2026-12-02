"""Partition common plinth credit from separately attested origami makers."""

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
    rng = Random(33365)
    names = (
        "Lio Brennick",
        "Ona Trevett",
        "Mira Vennel",
        "Paz Darnow",
        "Eri Fonell",
        "Ivo Pellin",
    )
    works = (
        "Kite Finch",
        "Glass Hare",
        "Paper Wren",
        "Dune Moth",
        "River Fox",
        "Tall Ibis",
    )
    rows = {}
    for stand, folder, layout in zip(
        rng.sample(range(100, 900), 28),
        rng.sample(range(1000, 9900), 28),
        rng.sample(range(1000, 9900), 28),
    ):
        base, maker1, maker2 = rng.sample(names, 3)
        first, second = rng.sample(works, 2)
        agreement = rng.choice((base, base, None))
        tags = {first: maker1, second: maker2}
        signed = {first: maker1, second: rng.choice((maker2, maker2, None, base))}
        proof = {first: rng.choice((maker1, maker1, base))}
        printed_second = rng.choice((maker2, maker2, base, None))
        if printed_second:
            proof[second] = printed_second
        proof_base = rng.choice((base, base, base, None, maker1))
        rows[f"S{stand}"] = (
            f"F{folder}",
            f"L{layout}",
            agreement,
            tags,
            signed,
            proof_base,
            proof,
        )
    return rows


STANDS = _fixtures()
FOLDERS = {row[0]: row for row in STANDS.values()}
LAYOUTS = {row[1]: row for row in STANDS.values()}


def _cases(rng, count):
    for stand in rng.choices(tuple(STANDS), k=count):
        yield {"stand": stand}


def _agreement(stand):
    folder, _, installer, *_ = STANDS[stand]
    return {"plinth": installer or "not signed", "folder": folder}


def _model_evidence(stand):
    _, _, _, tags, signed, *_ = STANDS[stand]
    return {"tags": tags, "accessions": signed}


def _supported(row):
    return {
        work: maker for work, maker in row[4].items() if maker and row[3][work] == maker
    }


def _partition(folder):
    row = FOLDERS[folder]
    supported = _supported(row)
    return {
        "plinth": row[2] or "unconfirmed",
        "makers": supported,
        "hold": ", ".join(work for work in row[3] if work not in supported) or "none",
        "layout": row[1],
    }


def _preview(layout):
    row = LAYOUTS[layout]
    lines = [f"Plinth installation: {row[2]}"] if row[2] else []
    lines.extend(f"{work} — {maker}" for work, maker in _supported(row).items())
    return {"lines": "; ".join(lines)}


def _proof(stand):
    row = STANDS[stand]
    supported = _supported(row)
    issues = ["plinth line"] if row[5] != row[2] else []
    issues.extend(work for work in row[3] if row[6].get(work) != supported.get(work))
    return {
        "proof_plinth": row[5] or "none",
        "proof_makers": row[6],
        "mismatches": ", ".join(issues) or "none",
    }


STAND = Parameter(("stand", "display_stand"))
SCHEMA = Schema(
    id="origami_display_shared_base_credit_partition",
    tools=(
        Tool(
            "base",
            ("read_plinth_agreement", "get_installation_credit"),
            (
                "Read signed shared-plinth credit and its linked evidence folder.",
                "Look up installation attribution, not model makers.",
            ),
            (STAND,),
        ),
        Tool(
            "models",
            ("read_model_credits", "show_maker_sources"),
            (
                "Read model tags and signed accession maker lines separately.",
                "List the two model-level credit sources.",
            ),
            (STAND,),
        ),
        Tool(
            "partition",
            ("partition_verified_credits", "reconcile_credit_roles"),
            (
                "Separate supported install and maker credits by evidence folder.",
                "Review role-specific attribution and flag unconfirmed makers.",
            ),
            (Parameter(("folder", "credit_folder")),),
        ),
        Tool(
            "preview",
            ("preview_split_credit", "render_credit_proof"),
            (
                "Render supported credit lines from a reviewed layout; do not publish.",
                "Preview a reviewed layout with unsupported lines omitted.",
            ),
            (Parameter(("layout", "layout_ref")),),
        ),
        Tool(
            "verify",
            ("audit_printed_credits", "check_credit_proof"),
            (
                "Compare independently transcribed printer proof to supported credits.",
                "Find unsupported or missing lines on the printer's proof.",
            ),
            (STAND,),
        ),
    ),
    tasks=(
        Task(
            "installation_only",
            (
                (
                    User(
                        (
                            "Who has the signed plinth installation credit at {stand}?",
                            "Read the shared base agreement for {stand}, not the model tags.",
                            "Is there a signed shared installation credit on {stand}?",
                        )
                    ),
                    Call("base"),
                    Assistant(("The plinth installation credit is {result.plinth}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_transcription",
            (
                (
                    User(
                        (
                            "What do the model tags and accession records at {stand} each say?",
                            "Read both maker sources for {stand} without reconciling them.",
                            "For {stand}, show the tag claims beside the accession claims.",
                        )
                    ),
                    Call("models"),
                    Assistant(
                        (
                            "Tags: {result.tags}. Signed accessions: {result.accessions}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "attribute_roles",
            (
                (
                    User(
                        (
                            "Separate the verified plinth and model credits at {stand}; hold uncertain names.",
                            "Who can we credit for what at {stand}, given the signed evidence?",
                            "Reconcile {stand}'s credits without carrying the installer name onto the models.",
                        )
                    ),
                    Call("base", save_as="base"),
                    Call("partition", folder="{base.folder}"),
                    Assistant(
                        (
                            "Plinth: {result.plinth}. Verified makers: {result.makers}. Hold: {result.hold}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_only",
            (
                (
                    User(
                        (
                            "Preview supported credit lines for {stand}; leave unsupported ones out.",
                            "Show a draft for {stand} with installation and verified maker lines separate.",
                            "Give me a print preview for {stand}, verified roles only. Don't publish.",
                        )
                    ),
                    Call("base", save_as="base"),
                    Call("partition", save_as="split", folder="{base.folder}"),
                    Call("preview", layout="{split.layout}"),
                    Assistant(
                        (
                            "Draft: {result.lines}. Unconfirmed model credits: {split.hold}. Nothing published.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_print",
            (
                (
                    User(
                        (
                            "Does the printer's proof for {stand} match the supported credits?",
                            "Audit {stand}'s actual proof for missing or unsupported credit lines.",
                            "Check the proof for {stand} against the documented installation and maker claims.",
                        )
                    ),
                    Call("verify"),
                    Assistant(
                        (
                            "Proof plinth: {result.proof_plinth}. Proof makers: {result.proof_makers}. Mismatches: {result.mismatches}.",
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
    "base": (direct_case, _agreement),
    "models": (direct_case, _model_evidence),
    "partition": (direct_case, _partition),
    "preview": (direct_case, _preview),
    "verify": (direct_case, _proof),
}
