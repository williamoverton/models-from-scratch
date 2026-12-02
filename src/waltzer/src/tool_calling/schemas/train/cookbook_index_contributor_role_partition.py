"""Partition fictional cookbook credits by exact identity and role."""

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


def _fixtures():
    rng = Random(43161)
    states = [
        (ambiguous, stale) for ambiguous in (False, True) for stale in (False, True)
    ] * 220
    rng.shuffle(states)
    books = rng.sample(range(1000, 9999), len(states))
    people = iter(rng.sample(range(1000, 9999), 3 * len(books)))
    for number, (ambiguous, stale) in zip(books, states):
        book = f"B{number}"
        first, similar, other = rng.choice(
            (
                ("Mara Venn", "Mara Ven", "Ivo Penn"),
                ("Noa Dell", "Noah Dell", "Bea Wynn"),
                ("Tess Rook", "Tess Roock", "Kit Shaw"),
            )
        )
        ids = [f"P{next(people)}" for _ in range(3)]
        names = dict(zip(ids, (first, first if ambiguous else similar, other)))
        role, adjacent = rng.sample(("author", "tester", "stylist"), 2)
        recipes = [f"R{n}" for n in rng.sample(range(12, 90), 4)]
        archived = rng.sample(recipes, rng.randint(1, 3))
        current = list(archived)
        if stale:
            if len(current) > 1 and rng.getrandbits(1):
                current.remove(rng.choice(current))
            else:
                current.append(
                    rng.choice([recipe for recipe in recipes if recipe not in archived])
                )
        credits = [(ids[0], recipe, role) for recipe in current]
        credits += [
            credits[0],
            (ids[0], recipes[-1], adjacent),
            (ids[1], recipes[0], role),
        ]
        if rng.getrandbits(1):
            credits.append((ids[2], recipes[1], role))
        rng.shuffle(credits)
        yield book, (names, credits, ids[0], role, len(archived))


_BOOKS = dict(_fixtures())


def _identity(book, name):
    names, *_ = _BOOKS[book]
    matches = [person for person, label in names.items() if label == name]
    if len(matches) == 1:
        return {"person": matches[0]}
    return {"candidates": ", ".join(matches) or "none"}


def _role_people(book, role):
    names, credits, *_ = _BOOKS[book]
    people = sorted({person for person, _, tag in credits if tag == role})
    return {
        "people": "; ".join(f"{names[person]} ({person})" for person in people),
        "total": len(people),
    }


def _count(book, person, role):
    _, credits, *_ = _BOOKS[book]
    recipes = sorted(
        {recipe for owner, recipe, tag in credits if owner == person and tag == role}
    )
    return {"recipes": ", ".join(recipes) or "none", "total": len(recipes)}


def _printed(book, person, role):
    _, _, printed_person, printed_role, printed = _BOOKS[book]
    if (person, role) != (printed_person, printed_role):
        return {"status": "not indexed"}
    return {"total": printed}


def _stage(book, person, role):
    return {"draft_total": _count(book, person, role)["total"]}


def _cases(rng, count, *, branch=None):
    pool = []
    for book, (names, _, person, role, printed) in _BOOKS.items():
        name = names[person]
        if branch in ("unique", "ambiguous"):
            if ("person" in _identity(book, name)) != (branch == "unique"):
                continue
        if branch in ("match", "mismatch"):
            if (_count(book, person, role)["total"] == printed) != (branch == "match"):
                continue
        pool.append(dict(book=book, name=name, person=person, role=role))
    return rng.sample(pool, count)


BOOK = Parameter(("book", "volume"))
NAME = Parameter(("name", "credit_line"))
PERSON = Parameter(("person", "contributor_id"))
ROLE = Parameter(("role", "credit_type"))
IDENTITY = Call("identity", book="{book}", name="{name}")
SCOPE = dict(book="{book}", person="{person}", role="{role}")
COUNT = Call("count", save_as="ledger", **SCOPE)
PRINTED = Call("printed", save_as="proof", **SCOPE)
VERIFY = User(
    (
        "In {book}, compare the printed {role} tally for {person} with the actual distinct recipe credits.",
        "Does the printed count for {person} in {book} agree with the deduplicated {role} credits?",
        "Reconcile the proof and credit ledger for {book}, {person}, {role} only. Count each recipe once.",
    )
)
SAVE = User(
    (
        "Find the exact credit name {name} in {book}. If it identifies one person, save their distinct {role} recipe total to the draft.",
        "Update the {book} draft with the number of different recipes credited to {name} as {role}, only if the exact name is unique.",
        "For {book}, draft a {role} recipe count for {name}. Do not save anything if the exact credit name matches multiple people.",
    )
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("identity", _identity),
        ("people", _role_people),
        ("count", _count),
        ("printed", _printed),
        ("stage", _stage),
    )
}
SCHEMA = Schema(
    id="cookbook_index_contributor_role_partition",
    tools=(
        Tool(
            "identity",
            ("find_credit_name", "exact_contributor"),
            (
                "Find IDs by exact credit name.",
                "Look up a printed name without merging people.",
            ),
            (BOOK, NAME),
        ),
        Tool(
            "people",
            ("list_role_people", "role_contributors"),
            (
                "List distinct people credited in one role.",
                "Return names and IDs for a single credit role.",
            ),
            (BOOK, ROLE),
        ),
        Tool(
            "count",
            ("count_recipe_credits", "distinct_credit_recipes"),
            (
                "Count unique recipes for one ID and role.",
                "Deduplicate a person's recipe credits within one role.",
            ),
            (BOOK, PERSON, ROLE),
        ),
        Tool(
            "printed",
            ("read_printed_tally", "proof_credit_total"),
            (
                "Read a tally from the typeset archive.",
                "Get the printed count, not the live ledger count.",
            ),
            (BOOK, PERSON, ROLE),
        ),
        Tool(
            "stage",
            ("save_credit_tally", "draft_contributor_total"),
            (
                "Save a person's role-specific recipe count in the draft.",
                "Stage the distinct-recipe total for the supplied ID and role.",
            ),
            (BOOK, PERSON, ROLE),
        ),
    ),
    tasks=(
        Task(
            "distinct_people",
            (
                (
                    User(
                        (
                            "How many different people have {role} credit in {book}? Give their names and IDs.",
                            "List the {role} contributors in {book}, counting people rather than recipes.",
                            "Give me the {book} headcount for {role}, with IDs so same-name people stay separate.",
                        )
                    ),
                    Call("people", book="{book}", role="{role}"),
                    Assistant(("{result.total} people: {result.people}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "distinct_recipes",
            (
                (
                    User(
                        (
                            "Count distinct recipes for {person} as {role} in {book}; list the recipe IDs.",
                            "In {book}, how many different {role} recipes belong to ID {person}, not other roles?",
                            "Deduplicate the {book} recipe credits for {person} in the {role} role and show what counted.",
                        )
                    ),
                    COUNT,
                    Assistant(("{ledger.total} recipes: {ledger.recipes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_proof",
            (
                (
                    User(
                        (
                            "What {role} tally did the proof print for {person} in {book}?",
                            "Read the typeset {book} count for {person}, role {role}; don't recalculate it.",
                            "I only need the archived proof number: {book}, {person}, {role}.",
                        )
                    ),
                    PRINTED,
                    Assistant(("The proof printed {proof.total}.",)),
                ),
            ),
            _cases,
        ),
        *(
            Task(
                f"verify_{branch}",
                (
                    (
                        VERIFY,
                        PRINTED,
                        COUNT,
                        Assistant(
                            (
                                f"{{proof.total}} printed; {{ledger.total}} distinct in the ledger. They {verdict}.",
                            )
                        ),
                    ),
                ),
                partial(_cases, branch=branch),
            )
            for branch, verdict in (("match", "agree"), ("mismatch", "differ"))
        ),
        Task(
            "save_unique",
            (
                (
                    SAVE,
                    IDENTITY,
                    Call(
                        "stage",
                        book="{book}",
                        person="{result.person}",
                        role="{role}",
                        save_as="draft",
                    ),
                    Assistant(
                        (
                            "Saved {draft.draft_total} {role} recipes for {result.person} in the draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="unique"),
        ),
        Task(
            "save_ambiguous",
            (
                (
                    SAVE,
                    IDENTITY,
                    Assistant(
                        (
                            "I didn't save a count: {name} matches {result.candidates}. Which ID did you mean?",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ambiguous"),
        ),
    ),
    offer_all_tools=True,
)
