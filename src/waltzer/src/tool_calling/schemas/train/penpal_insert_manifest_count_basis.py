"""Keep physical pieces, folded panels, and loose inserts on distinct count bases."""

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

BASIS = {
    "pieces": "Each folded item and each loose insert counts as one physical piece.",
    "panels": "Count readable panels on folded items only; loose inserts do not count.",
    "loose": "Count loose inserts only; folded items do not count.",
}


def _lots():
    rng = Random(59033)
    ids = iter(rng.sample(range(10000, 99999), 2400))
    for _ in range(800):
        manifest, desk, bench = (str(next(ids)) for _ in range(3))
        folds, panels, loose = (
            rng.randint(2, 13),
            rng.choice((2, 3, 4, 6)),
            rng.randint(2, 10),
        )
        basis = rng.choice((*BASIS, "unspecified"))
        # Independently recorded by the bench clerk; tally drift need not affect every basis.
        extra_folds, extra_panels, extra_loose = rng.choice(
            ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1))
        )
        yield (
            manifest,
            (
                basis,
                desk,
                bench,
                (folds, panels, loose),
                (folds + extra_folds, panels + extra_panels, loose + extra_loose),
            ),
        )


LOTS = dict(_lots())
DESK = {row[1]: row[3] for row in LOTS.values()}
BENCH = {row[2]: row[4] for row in LOTS.values()}


def _quantity(notes, basis):
    folded, panels_each, loose = notes
    return {"pieces": folded + loose, "panels": folded * panels_each, "loose": loose}[
        basis
    ]


def _on_file(manifest):
    basis, desk, bench, *_ = LOTS[manifest]
    return (
        {"basis": basis, "desk": desk, "bench": bench}
        if basis in BASIS
        else {"basis": basis}
    )


def _line(notes, basis):
    folded, panels, loose = notes
    return {
        "notes": f"{folded} folded pieces, {panels} readable panels each; {loose} loose inserts",
        "count": str(_quantity(notes, basis)),
    }


def _desk(desk, basis):
    return _line(DESK[desk], basis)


def _bench(bench, basis):
    return _line(BENCH[bench], basis)


def _basis(basis):
    return {"definition": BASIS[basis]}


def _record(manifest, count):
    basis, _, _, desk, bench = LOTS[manifest]
    if (
        basis not in BASIS
        or count != str(_quantity(desk, basis))
        or count != str(_quantity(bench, basis))
    ):
        return {"entry": "Count not recorded"}
    return {"entry": f"Recorded {count} on the {basis} basis"}


def _cases(rng, count, branch=None):
    options = []
    for manifest, row in LOTS.items():
        basis, _, _, desk, bench = row
        status = (
            "unknown"
            if basis not in BASIS
            else "agrees"
            if _quantity(desk, basis) == _quantity(bench, basis)
            else "differs"
        )
        if branch is None or branch == status:
            options.append(manifest)
    for manifest in rng.choices(options, k=count):
        basis, desk, bench, *_ = LOTS[manifest]
        yield {
            "manifest": manifest,
            "desk": desk,
            "bench": bench,
            "basis": basis,
            "asked_basis": rng.choice(tuple(BASIS)),
        }


PROCESS = User(
    (
        "Finalize the count on manifest {manifest} only if both observations agree in its declared unit.",
        "Use the unit declared on {manifest}; enter a count only if desk and bench back the same total.",
        "If the two readings agree on the manifest's own basis, save the count on {manifest}. Otherwise hold it.",
    )
)
MANIFEST = Call("manifest", save_as="file", manifest="{manifest}")
DESK_COUNT = Call("desk", save_as="primary", desk="{file.desk}", basis="{file.basis}")
BENCH_COUNT = Call("bench", save_as="check", bench="{file.bench}", basis="{file.basis}")
MANIFEST_REF = Parameter(("manifest", "manifest_id"))
UNIT = Parameter(("basis", "unit"))

SCHEMA = Schema(
    id="penpal_insert_manifest_count_basis",
    offer_all_tools=True,
    tools=(
        Tool(
            "manifest",
            ("read_count_manifest", "get_declared_count_unit"),
            (
                "Read a manifest's declared count basis and linked observations.",
                "Find the required unit and the two tally references.",
            ),
            (MANIFEST_REF,),
        ),
        Tool(
            "desk",
            ("count_desk_notes", "read_desk_tally"),
            (
                "Count one basis (pieces, panels or loose) from the desk inventory notes.",
                "Compute the requested unit from the desk's physical tally.",
            ),
            (Parameter(("desk", "desk_ref")), UNIT),
        ),
        Tool(
            "bench",
            ("count_bench_observation", "read_independent_tally"),
            (
                "Count pieces, panels or loose from an independent bench observation.",
                "Get a count on the requested basis from the separate bench tally.",
            ),
            (Parameter(("bench", "bench_ref")), UNIT),
        ),
        Tool(
            "basis",
            ("define_manifest_basis", "explain_insert_unit"),
            (
                "Explain a manifest count basis (pieces, panels or loose).",
                "Read the local definition of one count unit.",
            ),
            (UNIT,),
        ),
        Tool(
            "record",
            ("file_verified_count", "finalize_insert_total"),
            (
                "Save a manifest count once both observations agree in the declared unit.",
                "Record the verified numeric total against a manifest.",
            ),
            (MANIFEST_REF, Parameter(("count", "total"))),
        ),
    ),
    tasks=(
        Task(
            "record_agreement",
            (
                (
                    PROCESS,
                    MANIFEST,
                    DESK_COUNT,
                    BENCH_COUNT,
                    Call("record", manifest="{manifest}", count="{primary.count}"),
                    Assistant(("{result.entry}.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "agrees"),
        ),
        Task(
            "hold_disagreement",
            (
                (
                    PROCESS,
                    MANIFEST,
                    DESK_COUNT,
                    BENCH_COUNT,
                    Assistant(
                        (
                            "On the {file.basis} basis the desk got {primary.count}, but the bench got {check.count}. I left the manifest unchanged.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "differs"),
        ),
        Task(
            "hold_unspecified_basis",
            (
                (
                    PROCESS,
                    MANIFEST,
                    Assistant(
                        (
                            "The manifest doesn't say which unit to count. Should I use physical pieces, readable folded panels, or loose inserts? Nothing was recorded.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "unknown"),
        ),
        Task(
            "answer_desk_tally",
            (
                (
                    User(
                        (
                            "From desk sheet {desk}, count on the {asked_basis} basis.",
                            "How many are on desk record {desk}, using {asked_basis} as the unit?",
                            "Use only desk notes {desk}; give the {asked_basis} count.",
                        )
                    ),
                    Call("desk", desk="{desk}", basis="{asked_basis}"),
                    Assistant(
                        (
                            "The desk count on the {asked_basis} basis is {result.count}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "answer_independent_tally",
            (
                (
                    User(
                        (
                            "What {asked_basis} count did bench record {bench} support?",
                            "Use bench observation {bench}, not the desk manifest, for the {asked_basis} count.",
                            "Give me the count in {asked_basis} from independent bench sheet {bench}.",
                        )
                    ),
                    Call("bench", bench="{bench}", basis="{asked_basis}"),
                    Assistant(
                        (
                            "The bench count on the {asked_basis} basis is {result.count}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "explain_unit",
            (
                (
                    User(
                        (
                            "What is included in the manifest unit '{asked_basis}'?",
                            "How do we count '{asked_basis}' on these manifests?",
                            "Read me the definition of the {asked_basis} basis.",
                        )
                    ),
                    Call("basis", basis="{asked_basis}"),
                    Assistant(("{result.definition}",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "manifest": (direct_case, _on_file),
    "desk": (direct_case, _desk),
    "bench": (direct_case, _bench),
    "basis": (direct_case, _basis),
    "record": (direct_case, _record),
}
