"""Interpret shared-credit brackets and item exceptions as separate evidence."""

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

_TITLES = (
    "Field Mouse",
    "Hearth Light",
    "Duck Pond",
    "Sunday Ferry",
    "Old Orchard",
    "First Snow",
    "Lantern Fair",
)
_NAMES = (
    "Ada Vale",
    "Tom Reed",
    "June Pike",
    "Ivo Birch",
    "Bea Finch",
    "Nell Moss",
    "Sam Holt",
)
_ROLES = ("composer", "arranger")


def _fixtures():
    rng = Random(88215)
    programmes, proofs = {}, {}
    programme_refs, proof_refs = (
        rng.sample(range(10000, 99999), 460) for _ in range(2)
    )
    for programme_ref, proof_ref in zip(programme_refs, proof_refs, strict=True):
        programme, proof = f"B{programme_ref}", f"P{proof_ref}"
        items = tuple(rng.sample(_TITLES, 4))
        names = iter(rng.sample(_NAMES, 4))
        brackets = {}
        for role in _ROLES:
            start = rng.randrange(2)
            ends = rng.choice(((2,), (3,), (2, 3)))
            brackets[role] = (next(names), start, ends)
        exceptions = {}
        for role in _ROLES:
            item = rng.choice(items)
            exceptions[item, role] = rng.choice(("withhold", next(names)))
        programmes[programme] = (items, brackets, exceptions, proof)
        # The independently typeset index may assign a different credit or leave a line blank.
        proofs[proof] = {
            (item, role): rng.choice(
                (brackets[role][0], brackets[role][0], rng.choice(_NAMES), "blank")
            )
            for item in items
            for role in _ROLES
        }
    return programmes, proofs


_PROGRAMMES, _PROOFS = _fixtures()


def _items(programme):
    items, *_ = _PROGRAMMES[programme]
    return {"order": " → ".join(items)}


def _bracket(programme, role):
    items, brackets, _, _ = _PROGRAMMES[programme]
    name, start, ends = brackets[role]
    return {
        "name": name,
        "first": items[start],
        "end": " or ".join(items[end] for end in ends),
    }


def _exception(programme, item, role):
    _, _, exceptions, _ = _PROGRAMMES[programme]
    exception = exceptions.get((item, role))
    if exception == "withhold":
        text = "Do not print this credit for this item."
    elif exception is not None:
        text = f"Use {exception} for this item instead of any shared credit."
    else:
        text = "No item exception recorded for this role."
    return {"exception": text}


def _effective(programme, item, role):
    items, brackets, exceptions, proof = _PROGRAMMES[programme]
    name, start, ends = brackets[role]
    position = items.index(item)
    included = [start <= position <= end for end in ends]
    exception = exceptions.get((item, role))
    if exception == "withhold":
        credit, reason = (
            "withheld",
            "An item exception explicitly withholds the credit.",
        )
    elif exception is not None:
        credit, reason = exception, "An item exception supplies the credit."
    elif all(included):
        credit, reason = name, "The item is inside every recorded bracket reading."
    elif any(included):
        credit, reason = (
            "unresolved",
            f"The uncertain bracket endpoint may exclude this item from {name}'s credit.",
        )
    else:
        credit, reason = (
            "out of scope",
            "The item is outside the bracket, with no applicable exception.",
        )
    return {"credit": credit, "reason": reason, "proof": proof}


def _proof(proof, item, role):
    return {"entry": _PROOFS[proof][item, role]}


def _cases(rng, count):
    for programme in rng.sample(tuple(_PROGRAMMES), count):
        items, brackets, _, proof = _PROGRAMMES[programme]
        item, role = rng.choice(items), rng.choice(_ROLES)
        credit = _effective(programme, item, role)["credit"]
        entry = _PROOFS[proof][item, role]
        if credit == "unresolved":
            shared_name = brackets[role][0]
            if entry in (shared_name, "blank"):
                comparison = "The proof fits one reading, but the bracket scope remains unresolved."
            else:
                comparison = f"The proof conflicts with both readings ({shared_name} or blank). The bracket scope remains unresolved."
        elif credit in ("withheld", "out of scope"):
            comparison = (
                "The blank is consistent with not applying this credit."
                if entry == "blank"
                else "The proof prints a name the programme evidence does not authorize here."
            )
        else:
            comparison = (
                "The names agree."
                if entry == credit
                else "The proof does not match the authorized name."
            )
        yield {
            "programme": programme,
            "item": item,
            "role": role,
            "proof": proof,
            "comparison": comparison,
        }


_PARAMS = {
    "programme": ("programme", "programme_ref"),
    "item": ("item", "title"),
    "role": ("role", "credit_kind"),
    "proof": ("proof", "proof_ref"),
}


def _tool(key, alias, descriptions, *fields):
    return Tool(
        key,
        (key, alias),
        descriptions,
        tuple(Parameter(_PARAMS[field]) for field in fields),
    )


def _task(key, prompts, tool, answer, *fields):
    return Task(
        key,
        (
            (
                User(prompts),
                Call(tool, **{field: "{" + field + "}" for field in fields}),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    "folk_dance_programme_shared_music_credit_scope",
    (
        _tool(
            "read_item_order",
            "programme_title_sequence",
            ("Read printed items in order.", "List the programme sequence."),
            "programme",
        ),
        _tool(
            "read_bracket",
            "shared_credit_span",
            (
                "Show bracket endpoints by credit role.",
                "Read the scope marks for a shared credit.",
            ),
            "programme",
            "role",
        ),
        _tool(
            "read_item_exception",
            "credit_override_note",
            (
                "Read one item-level credit exception.",
                "Find the exception for an item and role.",
            ),
            "programme",
            "item",
            "role",
        ),
        _tool(
            "resolve_credit",
            "effective_music_credit",
            (
                "Apply bracket and item exception evidence.",
                "Derive one item's effective credit.",
            ),
            "programme",
            "item",
            "role",
        ),
        _tool(
            "read_proof_credit",
            "typeset_credit_line",
            (
                "Read a typeset proof's credit entry.",
                "Get the proof line for one item and role.",
            ),
            "proof",
            "item",
            "role",
        ),
    ),
    (
        _task(
            "order",
            (
                "List the items in {programme} in print order, not their credits.",
                "Give me the printed sequence for {programme}.",
                "What's the title order in programme {programme}?",
            ),
            "read_item_order",
            "Printed order: {result.order}.",
            "programme",
        ),
        _task(
            "bracket",
            (
                "Where does the {role} bracket start and end in {programme}? Leave the credits as printed.",
                "Before I fill the {role} lines in {programme}, show me the bracket itself, including unclear endpoints.",
                "Read the shared {role} bracket in {programme}; don't assign it to any item yet.",
            ),
            "read_bracket",
            "{result.name}: starts at {result.first}; ends at {result.end}. No credits changed.",
            "programme",
            "role",
        ),
        _task(
            "exception",
            (
                "For {item} in {programme}, is there a specific {role} exception?",
                "Read only the {role} exception for {item} in {programme}, not the shared bracket.",
                "Check the item-level note for the {role} line of {item} in {programme}.",
            ),
            "read_item_exception",
            "{result.exception}",
            "programme",
            "item",
            "role",
        ),
        _task(
            "credit",
            (
                "Resolve the {role} credit for {item} in {programme}; leave it unresolved if the evidence is unclear.",
                "What {role} credit, if any, applies to {item} in {programme}? Use both the bracket and exceptions.",
                "Does the evidence in {programme} support a {role} credit for {item}? Don't guess.",
            ),
            "resolve_credit",
            "{item}, {role}: {result.credit}. {result.reason}",
            "programme",
            "item",
            "role",
        ),
        _task(
            "proof",
            (
                "What {role} credit is actually typeset for {item} in proof {proof}?",
                "Read the {role} line for {item} from proof {proof}, even if it is blank.",
                "In {proof}, show me what the proof prints as the {role} for {item}.",
            ),
            "read_proof_credit",
            "The proof entry is {result.entry}.",
            "proof",
            "item",
            "role",
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Check the {role} credit for {item} in {programme} against its linked typeset proof.",
                            "For {item} in {programme}, compare the supported {role} credit with what the linked proof prints.",
                            "Reconcile {item}'s {role} line: use {programme} and its linked proof, without editing either.",
                        )
                    ),
                    Call(
                        "resolve_credit",
                        programme="{programme}",
                        item="{item}",
                        role="{role}",
                    ),
                    Call(
                        "read_proof_credit",
                        save_as="typeset",
                        proof="{result.proof}",
                        item="{item}",
                        role="{role}",
                    ),
                    Assistant(
                        (
                            "Programme: {result.credit}. Proof: {typeset.entry}. {comparison}",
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
    "read_item_order": (direct_case, _items),
    "read_bracket": (direct_case, _bracket),
    "read_item_exception": (direct_case, _exception),
    "resolve_credit": (direct_case, _effective),
    "read_proof_credit": (direct_case, _proof),
}
