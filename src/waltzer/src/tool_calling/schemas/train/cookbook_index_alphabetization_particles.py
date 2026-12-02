"""Sort fictional cookbook headings using scoped particle and tie rules."""

from functools import partial
from itertools import product
from random import Random
from unicodedata import combining, normalize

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


_RULES = {
    "Keep Whole": "Keep leading de or van. Ignore case and accents; break equal keys by entry ID.",
    "File by Base": "Drop a marked leading de or van. Ignore case and accents; break equal keys by entry ID.",
}


def _fixtures():
    rng = Random(43400)
    names = (
        ("Ávila", "Avila", "Bram"),
        ("Élan", "Elan", "Flores"),
        ("Órta", "Orta", "Perry"),
    )
    # Cross printed orientation with source layouts, so neither observation predicts the other.
    worlds = (
        list(
            product(
                _RULES,
                ("uncertain", "marked"),
                ("de", "van"),
                names,
                range(3),
                range(2),
                range(2),
            )
        )
        * 6
    )
    rng.shuffle(worlds)
    scopes = rng.sample(range(1000, 9999), len(worlds))
    entries = iter(rng.sample(range(1000, 9999), 2 * len(scopes)))
    for scope, world in zip(scopes, worlds):
        (
            convention,
            status,
            particle,
            (marked, plain, neighbor),
            variant,
            id_side,
            print_side,
        ) = world
        pair = sorted((f"E{next(entries)}", f"E{next(entries)}"))
        two = (pair[id_side], pair[1 - id_side])
        second = (plain, neighbor, f"{particle} {plain}")[variant]
        rows = {
            two[0]: (f"{particle} {marked}", status),
            two[1]: (second, "marked" if " " in second else "none"),
        }
        galley = ", ".join((two[print_side], two[1 - print_side]))
        yield f"S{scope}", (convention, rows, galley)


_SCOPES = dict(_fixtures())


def _policy(scope):
    convention = _SCOPES[scope][0]
    return {"convention": convention, "rule": _RULES[convention]}


def _heading(scope, entry):
    title, particle = _SCOPES[scope][1][entry]
    return {"heading": title, "particle": particle}


def _sort(scope, convention):
    if convention != _SCOPES[scope][0]:
        return {"status": "convention out of scope"}
    keyed = []
    for entry, (title, particle) in _SCOPES[scope][1].items():
        if convention == "File by Base":
            if particle == "uncertain":
                return {"status": "uncertain", "entry": entry, "heading": title}
            if particle == "marked":
                title = title.split(" ", 1)[1]
        key = "".join(
            char for char in normalize("NFD", title.casefold()) if not combining(char)
        )
        keyed.append((key, entry))
    keyed.sort()
    return {
        "order": ", ".join(entry for _, entry in keyed),
        "keys": "; ".join(f"{entry}: {key}" for key, entry in keyed),
        "status": "tie by ID" if keyed[0][0] == keyed[1][0] else "by key",
    }


def _galley(scope):
    return {"order": _SCOPES[scope][2]}


def _stage(scope, convention, order):
    if _sort(scope, convention).get("order") != order:
        return {"status": "not saved"}
    return {"order": order}


def _cases(rng, count, *, branch=None):
    pool = []
    for scope, (convention, rows, galley) in _SCOPES.items():
        plan = _sort(scope, convention)
        order = plan.get("order")
        status = (
            "uncertain" if order is None else "match" if order == galley else "mismatch"
        )
        if branch == "known" and order is None:
            continue
        if branch not in (None, "known") and branch != status:
            continue
        pool.append(dict(scope=scope, entry=next(iter(rows))))
    return rng.sample(pool, count)


SCOPE = Parameter(("scope", "section_id"))
ENTRY = Parameter(("entry", "heading_id"))
CONVENTION = Parameter(("convention", "sort_style"))
ORDER = Parameter(("order", "ordered_ids"))
POLICY = Call("policy", scope="{scope}", save_as="policy")
SORT = Call("sort", scope="{scope}", convention="{policy.convention}", save_as="plan")
GALLEY = Call("galley", scope="{scope}", save_as="galley")
PREVIEW = User(
    (
        "Show the two headings' expected order and keys in {scope} under its own convention; don't save it.",
        "Preview the sort in {scope}. Include the normalized keys or tell me why there is no definite order.",
        "How should {scope} sort under its assigned rules, including ties? This is a preview only.",
    )
)
SAVE = User(
    (
        "Save the order for {scope} under its assigned sort convention only if both keys are definite.",
        "Apply the section's alphabetization in {scope}; don't save if a particle makes the key uncertain.",
        "Use the local rule to sort {scope} in the draft, but only if you can resolve the order.",
    )
)
VERIFY = User(
    (
        "Compare the actual galley order for {scope} against its assigned sort convention. Don't edit.",
        "Is {scope} typeset in the expected sequence? Compare the galley with the local sort keys.",
        "Audit {scope}'s galley ordering against the rule for that section, without changing it.",
    )
)
UNKNOWN = "{plan.entry} ({plan.heading}) has an uncertain particle boundary under {policy.convention}."


def _verify(branch):
    if branch == "uncertain":
        reply = "Galley: {galley.order}. Can't verify. " + UNKNOWN
    else:
        verdict = "They match." if branch == "match" else "They differ."
        reply = (
            "Galley: {galley.order}. Expected: {plan.order} ({plan.status}). " + verdict
        )
    return VERIFY, GALLEY, POLICY, SORT, Assistant((reply,))


SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("policy", _policy),
        ("heading", _heading),
        ("sort", _sort),
        ("galley", _galley),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="cookbook_index_alphabetization_particles",
    tools=(
        Tool(
            "policy",
            ("read_sort_policy", "section_sort_style"),
            (
                "Read the section's named convention and tie rule.",
                "Look up the local particle and normalization policy.",
            ),
            (SCOPE,),
        ),
        Tool(
            "heading",
            ("read_heading_card", "heading_source"),
            (
                "Read a heading's text and source particle mark.",
                "Inspect an exact entry's source annotation.",
            ),
            (SCOPE, ENTRY),
        ),
        Tool(
            "sort",
            ("preview_key_order", "sort_section_keys"),
            (
                "Preview keys and order under a section convention.",
                "Compute heading order or report an unresolved key.",
            ),
            (SCOPE, CONVENTION),
        ),
        Tool(
            "galley",
            ("read_galley_order", "typeset_sequence"),
            (
                "Read the order actually printed in the galley.",
                "Inspect the typeset section sequence.",
            ),
            (SCOPE,),
        ),
        Tool(
            "stage",
            ("save_heading_order", "draft_sort_order"),
            (
                "Save the resolved order for a section.",
                "Stage an ID sequence under its valid convention.",
            ),
            (SCOPE, CONVENTION, ORDER),
        ),
    ),
    tasks=(
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What sort convention and tie rule apply in {scope}?",
                            "Look up the documented alphabetization rules for {scope}; no preview needed.",
                            "Which named style governs {scope}, and how does it treat particles and ties?",
                        )
                    ),
                    POLICY,
                    Assistant(("{policy.convention}: {policy.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "Read the raw heading and particle annotation for {entry} in {scope}.",
                            "In {scope}, how is {entry} written on its source card, and what particle mark is recorded?",
                            "Show the original text and particle status for {scope}/{entry}, not a normalized sort key.",
                        )
                    ),
                    Call("heading", scope="{scope}", entry="{entry}"),
                    Assistant(("{result.heading}; particle: {result.particle}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview_known",
            (
                (
                    PREVIEW,
                    POLICY,
                    SORT,
                    Assistant(("{plan.keys}. Order: {plan.order} ({plan.status}).",)),
                ),
            ),
            partial(_cases, branch="known"),
        ),
        Task(
            "preview_uncertain",
            ((PREVIEW, POLICY, SORT, Assistant((UNKNOWN,))),),
            partial(_cases, branch="uncertain"),
        ),
        Task(
            "stage_known",
            (
                (
                    SAVE,
                    POLICY,
                    SORT,
                    Call(
                        "stage",
                        scope="{scope}",
                        convention="{policy.convention}",
                        order="{plan.order}",
                    ),
                    Assistant(
                        (
                            "Saved {result.order} under {policy.convention} ({plan.status}).",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="known"),
        ),
        Task(
            "stage_uncertain",
            ((SAVE, POLICY, SORT, Assistant(("I didn't save an order. " + UNKNOWN,))),),
            partial(_cases, branch="uncertain"),
        ),
        *(
            Task(f"verify_{branch}", (_verify(branch),), partial(_cases, branch=branch))
            for branch in ("match", "mismatch", "uncertain")
        ),
    ),
    offer_all_tools=True,
)
