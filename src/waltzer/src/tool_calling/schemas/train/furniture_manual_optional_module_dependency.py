"""Classify edition-specific document dependencies for boxed furniture modules."""

from functools import partial
from itertools import product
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


_MODULES = (
    "drawer",
    "riser",
    "door",
    "divider",
    "end cap",
    "shelf",
    "back panel",
    "tray",
)
_MODELS = ("Alder", "Cove", "Linden", "Plover", "Reed", "Wren")
_TITLES = (
    "Module drawings index",
    "Part identification key",
    "Module labels glossary",
    "Illustration and symbol index",
)


def _fixtures():
    """Create packaging and source records with independent edition, stock and archive variation."""
    rng = Random(30981)
    design = list(
        product(
            _MODULES,
            _MODELS,
            range(2, 6),
            (False, True),
            (False, True),
            ("prerequisite", "optional branch"),
            (False, True),
        )
    )
    refs = iter(rng.sample(range(0x100000, 0x1000000), len(design) * 4))
    kits, indexes, archive, titles, cases = {}, {}, {}, {}, []
    for module, model, edition, same_edition, included, role, agrees in design:
        kit, declaration, scan, title = (f"{next(refs):06X}" for _ in range(4))
        alternative = rng.choice(tuple(name for name in _MODULES if name != module))
        parts = [module, alternative] if included else [alternative]
        rng.shuffle(parts)
        doc_edition = edition if same_edition else edition + 1
        printed_edition = doc_edition if agrees else doc_edition + rng.choice((-1, 1))
        kits[kit] = model, edition, tuple(parts)
        indexes[declaration] = model, doc_edition, module, role, scan
        archive[scan] = model, printed_edition, module, role, title
        titles[title] = rng.choice(_TITLES)
        cases.append(
            (
                {"kit": kit, "declaration": declaration},
                same_edition,
                included,
                role,
                agrees,
            )
        )
    return kits, indexes, archive, titles, cases


_KITS, _INDEXES, _ARCHIVE, _TITLES_BY_REF, _FIXTURES = _fixtures()


def _read_kit(kit):
    """Read recorded package contents and edition, without opening any documents."""
    model, edition, modules = _KITS[kit]
    return {"kit": f"{model} ed. {edition}", "modules": ", ".join(modules)}


def _declaration(model, edition, module, role):
    """Format one documented dependency claim."""
    return f"{model} ed. {edition}, {module}: {role}"


def _read_index(declaration):
    """Read the relationship as declared for the cited edition only."""
    model, edition, module, role, _ = _INDEXES[declaration]
    return {"record": _declaration(model, edition, module, role)}


def _preview(kit, declaration):
    """Resolve whether a dependency claim applies to this package."""
    kit_model, kit_edition, modules = _KITS[kit]
    model, edition, module, role, scan = _INDEXES[declaration]
    common = {**_read_kit(kit), **_read_index(declaration)}
    if (kit_model, kit_edition) != (model, edition):
        return {**common, "finding": "Declaration is for a different model or edition"}
    if module not in modules:
        return {**common, "finding": f"The box does not include the {module} module"}
    return {
        **common,
        "finding": f"Dependency for the supplied {module}: {role}",
        **({"scan": scan} if role == "prerequisite" else {}),
    }


def _scan(scan):
    """Read the separate printed declaration and the title reference it carries."""
    model, edition, module, role, title = _ARCHIVE[scan]
    return {"printed": _declaration(model, edition, module, role), "title_ref": title}


def _title(title_ref):
    """Open only the linked document's title, not procedural content."""
    return {"title": _TITLES_BY_REF[title_ref]}


def _cases(rng, count, *, same_edition=None, included=None, role=None, agrees=None):
    """Sample unique package/document pairs in the selected evidentiary stratum."""
    return rng.sample(
        [
            fields
            for fields, edition, stock, relation, audit in _FIXTURES
            if (same_edition is None or same_edition == edition)
            and (included is None or included == stock)
            and (role is None or role == relation)
            and (agrees is None or agrees == audit)
        ],
        count,
    )


def _task(task_id, prompt, reply, *calls, **criteria):
    """Bind the shared wording of an intent to one evidence path."""
    return Task(
        task_id, ((prompt, *calls, Assistant((reply,))),), partial(_cases, **criteria)
    )


_KIT = Parameter(("kit", "package_ref"))
_DECLARATION = Parameter(("declaration", "dependency_ref"))
_PREVIEW = Call("preview", save_as="index", kit="{kit}", declaration="{declaration}")
_SCAN = Call("scan", save_as="print", scan="{index.scan}")
_CLASSIFY = User(
    (
        "For kit {kit}, is dependency {declaration} a prerequisite or an optional branch? Use the index only.",
        "Preview whether declaration {declaration} applies to the contents and edition of {kit}, and what relationship it states.",
        "Compare {kit} with {declaration}; report the dependency type if applicable, without opening a document.",
    )
)
_READ_TITLE = User(
    (
        "For {kit}, open the title linked from {declaration} only if it is a prerequisite for a supplied module and the print agrees.",
        "Check {declaration} against {kit}. Read the linked title only for an applicable prerequisite confirmed by its printed claim.",
        "For kit {kit}, open the title under {declaration} only if the printed claim confirms a prerequisite for the supplied module.",
    )
)

SCHEMA = Schema(
    "furniture_manual_optional_module_dependency",
    (
        Tool(
            "kit",
            ("read_kit_contents", "lookup_packed_modules"),
            (
                "Read the packed modules and documented kit edition.",
                "Find the contents and edition on one box record.",
            ),
            (_KIT,),
        ),
        Tool(
            "index",
            ("read_dependency_declaration", "lookup_module_cross_reference"),
            (
                "Read one edition-specific declared document relationship.",
                "Look up the claim as indexed, without checking a box.",
            ),
            (_DECLARATION,),
        ),
        Tool(
            "preview",
            ("preview_dependency_scope", "classify_box_dependency"),
            (
                "Compare box contents and edition with a dependency; matching prerequisites carry a print reference.",
                "Resolve whether a document is a prerequisite or optional for this box, without opening it.",
            ),
            (_KIT, _DECLARATION),
        ),
        Tool(
            "scan",
            ("read_printed_dependency", "lookup_archived_claim"),
            (
                "Read the separately printed dependency and title reference from the deposit.",
                "Retrieve the archived wording linked by an applicable prerequisite.",
            ),
            (Parameter(("scan", "print_ref")),),
        ),
        Tool(
            "title",
            ("read_linked_title", "open_document_heading"),
            (
                "Open only a linked document's title by its opaque reference.",
                "Retrieve the title linked by the printed claim.",
            ),
            (Parameter(("title_ref", "heading_ref")),),
        ),
    ),
    (
        _task(
            "kit_contents",
            User(
                (
                    "What modules and edition are recorded for kit {kit}?",
                    "Read the box contents from {kit}; don't infer any dependencies.",
                    "I have {kit} and no citation. Which modules does its package record list?",
                )
            ),
            "{result.kit} lists: {result.modules}.",
            Call("kit", kit="{kit}"),
        ),
        _task(
            "declaration_only",
            User(
                (
                    "Read dependency claim {declaration}, without comparing it to a kit.",
                    "What relation does {declaration} state, and for which edition?",
                    "Show the indexed declaration {declaration}; I don't know the package yet.",
                )
            ),
            "Indexed claim: {result.record}.",
            Call("index", declaration="{declaration}"),
        ),
        _task(
            "preview",
            _CLASSIFY,
            "{index.finding}. Kit: {index.kit}; claim: {index.record}.",
            _PREVIEW,
        ),
        _task(
            "title_confirmed",
            _READ_TITLE,
            "The print confirms {print.printed}. Title: {result.title}.",
            _PREVIEW,
            _SCAN,
            Call("title", title_ref="{print.title_ref}"),
            same_edition=True,
            included=True,
            role="prerequisite",
            agrees=True,
        ),
        _task(
            "title_conflict",
            _READ_TITLE,
            "Index: {index.record}. Print: {print.printed}. Editions disagree, so I did not open the title.",
            _PREVIEW,
            _SCAN,
            same_edition=True,
            included=True,
            role="prerequisite",
            agrees=False,
        ),
        _task(
            "title_optional",
            _READ_TITLE,
            "{index.finding}, not a prerequisite. No title opened.",
            _PREVIEW,
            same_edition=True,
            included=True,
            role="optional branch",
        ),
        _task(
            "title_module_absent",
            _READ_TITLE,
            "{index.finding}. No title opened.",
            _PREVIEW,
            same_edition=True,
            included=False,
        ),
        _task(
            "title_edition_mismatch",
            _READ_TITLE,
            "{index.finding}: {index.kit} versus {index.record}. No title opened.",
            _PREVIEW,
            same_edition=False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("kit", _read_kit),
        ("index", _read_index),
        ("preview", _preview),
        ("scan", _scan),
        ("title", _title),
    )
}
