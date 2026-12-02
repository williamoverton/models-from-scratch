"""Expand documented nested components and keep unresolved options bounded."""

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


_BRANCHES = ("selected", "excluded", "open", "filed_conflict")


def _records():
    rng = Random(90413)
    refs = iter(rng.sample(range(1000, 9999), 3 * 240 * len(_BRANCHES)))
    branches = list(_BRANCHES) * 240
    rng.shuffle(branches)
    for branch in branches:
        bom, module, option = (str(next(refs)) for _ in range(3))
        part = rng.choice(("cleat", "spacer", "brace", "stop block"))
        fitted, spare, loose, each, extra = (
            rng.randint(low, high)
            for low, high in ((2, 6), (1, 3), (1, 5), (1, 4), (1, 3))
        )
        picked = (
            None
            if branch == "open"
            else 0
            if branch == "excluded"
            else rng.randint(1, fitted)
        )
        fixed = loose + (fitted + spare) * each
        bounds = (
            (fixed, fixed + fitted * extra)
            if picked is None
            else (fixed + picked * extra,) * 2
        )
        filed = (bounds[0] + 1,) * 2 if branch == "filed_conflict" else bounds
        yield (
            bom,
            (
                module,
                option,
                part,
                fitted,
                spare,
                loose,
                each,
                extra,
                picked,
                filed,
                branch,
            ),
        )


_BOMS = dict(_records())
_MODULES = {(record[0], record[2]): record[6] for record in _BOMS.values()}
_OPTIONS = {(record[1], record[2]): record[7:9] for record in _BOMS.values()}


def _tree(bom, part):
    module, option, named, fitted, spare, loose, *_ = _BOMS[bom]
    return {
        "module": module,
        "fitted": fitted,
        "spare": spare,
        "loose": loose if part == named else 0,
        "option": option,
    }


def _module(module, part):
    return {"each": _MODULES.get((module, part), 0)}


def _option(option, part):
    extra, picked = _OPTIONS[option, part]
    return {
        "extra": extra,
        "fitted_selected": picked
        if picked is not None
        else "open: any subset of fitted modules",
    }


def _filing(bom, part):
    record = _BOMS[bom]
    if part != record[2]:
        return {"pieces": "No filed count"}
    low, high = record[9]
    return {"pieces": str(low) if low == high else f"{low}–{high}"}


def _policy(bom):
    return {
        "note": "Fitted and spare modules both include the standard contents. Options apply only to fitted modules.",
        "option": _BOMS[bom][1],
    }


def _cases(rng, count, *, branch=None):
    eligible = [
        bom for bom, record in _BOMS.items() if branch is None or record[-1] == branch
    ]
    for bom in rng.sample(eligible, count):
        module, option, part, fitted, spare, loose, each, extra, picked, _, _ = _BOMS[
            bom
        ]
        fixed = loose + (fitted + spare) * each
        yield {
            "bom": bom,
            "module": module,
            "option": option,
            "part": part,
            "fixed": fixed,
            "maximum": fixed + fitted * extra,
            "selected_extra": (picked or 0) * extra,
            "total": fixed + (picked or 0) * extra,
        }


_BOM = Parameter(("bom", "assembly_bom"))
_PART = Parameter(("part", "component"))
_MODULE = Parameter(("module", "subassembly_ref"))
_OPTION = Parameter(("option", "selection_ref"))
_TREE = Call("tree", bom="{bom}", part="{part}", save_as="tree")
_FILED = Call("filed", bom="{bom}", part="{part}", save_as="filed")
_AUDIT = User(
    (
        "Expand the {part} count for BOM {bom} including repeats, spares and documented options. Compare to the filed estimate; give bounds if selection is open.",
        "Reconcile the filed {part} quantity for {bom} against its nested BOM and option record. If choices are incomplete, report the feasible range.",
        "Check {bom}'s estimate for {part}: count every documented occurrence and check fitted options. Give the min and max if there isn't one exact total.",
    )
)
_REPLIES = {
    "selected": "{fixed} required plus {selected_extra} optional: {total} {part} pieces. The filed count agrees.",
    "excluded": "{fixed} {part} pieces including spares. No fitted modules have the option selected; the filed count agrees.",
    "open": "{part}: {fixed}–{maximum} pieces, in increments of {selection.extra}. The bounds match the filing; the exact count depends on the fitted selections.",
    "filed_conflict": "{fixed} required plus {selected_extra} optional: {total} {part} pieces. The filing says {filed.pieces}; it disagrees.",
}

SIMULATIONS = {
    name: (direct_case, reader)
    for name, reader in (
        ("tree", _tree),
        ("module", _module),
        ("option", _option),
        ("filed", _filing),
        ("policy", _policy),
    )
}

SCHEMA = Schema(
    id="woodworking_cutlist_shared_component_bom_expansion",
    offer_all_tools=True,
    tools=(
        Tool(
            "tree",
            ("read_assembly_bom_links", "read_parent_cutlist"),
            (
                "Read fitted and spare repeats, loose units and child refs.",
                "Get an assembly's direct quantity and nested BOM links.",
            ),
            (_BOM, _PART),
        ),
        Tool(
            "module",
            ("read_nested_part_quantity", "get_per_module_qty"),
            (
                "Read standard units of one part per module.",
                "Look up a component's count in one child assembly.",
            ),
            (_MODULE, _PART),
        ),
        Tool(
            "option",
            ("read_fitted_option_selection", "get_bom_option_record"),
            (
                "Read fitted selection and added units per selected module.",
                "Get this part's optional increment and selection count.",
            ),
            (_OPTION, _PART),
        ),
        Tool(
            "filed",
            ("read_filed_bom_estimate", "read_recorded_part_total"),
            (
                "Read the recorded quantity or bounds without recomputing.",
                "Get the existing estimate for one BOM component.",
            ),
            (_BOM, _PART),
        ),
        Tool(
            "policy",
            ("read_bom_coverage_note", "read_spare_option_policy"),
            (
                "Read the BOM's scope note for spares and options.",
                "Get the note on which modules can carry options.",
            ),
            (_BOM,),
        ),
    ),
    tasks=(
        *(
            Task(
                branch,
                (
                    (
                        _AUDIT,
                        _TREE,
                        Call("module", module="{tree.module}", part="{part}"),
                        Call(
                            "option",
                            option="{tree.option}",
                            part="{part}",
                            save_as="selection",
                        ),
                        _FILED,
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, branch=branch),
            )
            for branch, reply in _REPLIES.items()
        ),
        Task(
            "parent_only",
            (
                (
                    User(
                        (
                            "For BOM {bom}, read loose {part} units and the module repeats. Don't expand the child list.",
                            "Copy the parent-level {part} count and fitted/spare repeat entries from {bom}.",
                            "How many {part} pieces are directly listed in {bom}, and what repeats are listed alongside them?",
                        )
                    ),
                    _TREE,
                    Assistant(
                        (
                            "Loose {part}: {tree.loose}. Module {tree.module}: {tree.fitted} fitted, {tree.spare} spare.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "one_module",
            (
                (
                    User(
                        (
                            "How many standard {part} pieces are in one module {module}, before options?",
                            "Read the per-module quantity for {part} from child list {module} only.",
                            "Look up {part} in module {module}; I need the count for just one standard module.",
                        )
                    ),
                    Call("module", module="{module}", part="{part}"),
                    Assistant(("{result.each} {part} pieces per standard module.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "coverage_note",
            (
                (
                    User(
                        (
                            "Read the note on whether BOM {bom}'s options apply to spare modules.",
                            "What does {bom} say the options cover? Quote the policy; no count needed.",
                            "Get the fitted-versus-spare coverage note for BOM {bom}.",
                        )
                    ),
                    Call("policy", bom="{bom}"),
                    Assistant(("{result.note}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "no_unapproved_total",
            (
                (
                    User(
                        (
                            "What's currently filed for {part} in {bom}? Someone suggested replacing it with one exact total, but no replacement was approved.",
                            "Read the recorded {part} estimate for {bom}; don't finalize anything, since I don't have a signed-off number.",
                            "Pull the filed count for {part} on {bom}. I'm not authorizing an overwrite or giving a substitute number.",
                        )
                    ),
                    _FILED,
                    Assistant(
                        (
                            "Filed {part} count: {filed.pieces}. No replacement was made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
