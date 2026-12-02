"""Normalize multiple creator roles without treating a shared credit as one person."""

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


def _records():
    rng = Random(61823)
    names = ("Ada Vale", "Kit Neri", "Mika Chen", "Bela Kim", "Sol Diaz", "Nico Han")
    roles = ("cmp", "arr", "ed", "tx", "lyr", "rev")
    targets = ("composer", "arranger", "editor", "translator", "lyricist", "reviser")
    for i, serial in enumerate(rng.sample(range(10000, 99999), 640)):
        display, alternate = rng.sample(names, 2)
        a, b, c = (f"P{k}" for k in rng.sample(range(11, 99), 3))
        identity = {a: display, b: display, c: alternate}
        codes = rng.sample(roles, 3)
        crosswalk = {code: targets[roles.index(code)] for code in codes}
        if "tx" in crosswalk:
            crosswalk["tx"] = rng.choice(("translator", "text author"))
        if i % 2:
            del crosswalk[rng.choice(codes)]
        left, right = rng.sample((a, b, c), 2)
        shared, solo = rng.sample(("A", "B", "C", "D"), 2)
        credits = (
            (shared, left, codes[0]),
            (shared, right, codes[1]),
            (solo, rng.choice((left, right)), codes[2]),
        )
        uncredited = next(key for key in identity if key not in (left, right))
        filed = rng.choice(
            ((left, right), (right, left), (left,), (left, right, uncredited))
        )
        yield (
            f"M{serial}",
            (identity, credits, crosswalk, f"v{rng.randrange(2, 36)}", filed, display),
        )


RECORDS = dict(_records())


def _credits(score):
    people, credits, _, _, _, _ = RECORDS[score]
    entries = "; ".join(
        f"{credit} {key} ({people[key]}):{role}" for credit, key, role in credits
    )
    return {"entries": entries}


def _crosswalk(score):
    _, credits, roles, version, _, _ = RECORDS[score]
    return {
        "rev": version,
        "pairs": ", ".join(f"{key}={role}" for key, role in sorted(roles.items())),
        "unmapped": "/".join(sorted({role for _, _, role in credits} - roles.keys()))
        or "none",
    }


def _people(score, label):
    people, _, _, _, _, _ = RECORDS[score]
    return {
        "keys": "/".join(key for key, name in people.items() if name == label) or "none"
    }


def _preview(score, revision):
    _, credits, roles, version, _, _ = RECORDS[score]
    if revision != version:
        return {"credits": "Crosswalk revision mismatch"}
    entries = "; ".join(
        f"{credit} {key}:{roles.get(role, f'raw({role})')}"
        for credit, key, role in credits
    )
    return {"credits": entries}


def _audit(score, group, observed):
    _, credits, _, _, filed, _ = RECORDS[score]
    if group != credits[0][0]:
        return {"finding": "No independent sheet for that credit"}
    keys = "/".join(dict.fromkeys(filed))
    agrees = set(observed.split("/")) == set(filed)
    return {
        "finding": f"Filed {keys}: {'agrees' if agrees else f'differs from {observed}'}"
    }


def _cases(rng, count, complete=None):
    scores = [
        score
        for score, (_, _, crosswalk, _, _, _) in RECORDS.items()
        if complete is None or (len(crosswalk) == 3) == complete
    ]
    for score in rng.sample(scores, count):
        people, credits, _, _, _, display = RECORDS[score]
        _, left, _ = credits[0]
        _, right, _ = credits[1]
        yield {
            "score": score,
            "label": rng.choice((display, *people.values(), "Ira Moss")),
            "keys": f"{left}/{right}",
            "group": credits[0][0],
        }


def _complete(rng, count):
    return _cases(rng, count, True)


def _incomplete(rng, count):
    return _cases(rng, count, False)


SCORE = Parameter(("score", "staged_score"))
CREDITS = Call("credits", score="{score}", save_as="raw")
CROSSWALK = Call("crosswalk", score="{score}", save_as="roles")
PREVIEW = Call("preview", score="{score}", revision="{roles.rev}")
STRICT = User(
    (
        "Preview {score}'s keyed credits only if every source role is mapped.",
        "For {score}, give me a normalized credit preview only with a complete crosswalk.",
        "Dry-run the credits for {score} if no role needs guessing. Otherwise stop there.",
    )
)
SHOWN = Assistant(("Preview (credit, person key, role): {result.credits}.",))

SCHEMA = Schema(
    id="sheet_music_import_multivalue_creator_roles",
    offer_all_tools=True,
    tools=(
        Tool(
            "credits",
            ("read_source_credits", "staged_credits"),
            (
                "Read group, person key, name and raw role.",
                "Show unnormalized credit entries.",
            ),
            (SCORE,),
        ),
        Tool(
            "crosswalk",
            ("read_role_crosswalk", "role_dictionary"),
            (
                "Read the versioned role map and its coverage.",
                "Show allowed role translations and unmapped codes.",
            ),
            (SCORE,),
        ),
        Tool(
            "people",
            ("lookup_credit_name", "find_person_keys"),
            (
                "Find person keys for an exact printed name.",
                "Read identity keys behind a display label.",
            ),
            (SCORE, Parameter(("label", "printed_name"))),
        ),
        Tool(
            "preview",
            ("preview_creator_roles", "dry_run_credits"),
            (
                "Preview keyed credits; keep unmapped roles raw.",
                "Apply the specified role map in a non-writing preview.",
            ),
            (SCORE, Parameter(("revision", "map_version"))),
        ),
        Tool(
            "audit",
            ("audit_credit_members", "compare_credit_sheet"),
            (
                "Compare observed keys with the separate filed sheet.",
                "Check a credit group's members against its audit copy; pass slash-separated keys.",
            ),
            (
                SCORE,
                Parameter(("group", "credit_group")),
                Parameter(("observed", "person_keys")),
            ),
        ),
    ),
    tasks=(
        Task(
            "inspect_source",
            (
                (
                    User(
                        (
                            "Show the original keyed credits for {score}.",
                            "What did {score} actually submit for its creator credits?",
                            "Read {score}'s raw role entries, including who shares a credit.",
                        )
                    ),
                    CREDITS,
                    Assistant(("Source credits: {raw.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_map",
            (
                (
                    User(
                        (
                            "Which raw role codes map for {score}?",
                            "Read the role dictionary in force for {score}.",
                            "For {score}, list the role translations and anything the map misses.",
                        )
                    ),
                    CROSSWALK,
                    Assistant(
                        ("{roles.rev}: {roles.pairs}. Unmapped: {roles.unmapped}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_name",
            (
                (
                    User(
                        (
                            "In {score}, what keys use the printed name {label}?",
                            "Look up the exact name {label} in {score}'s identity roster.",
                            "Which person IDs sit behind {label} on {score}?",
                        )
                    ),
                    Call("people", score="{score}", label="{label}"),
                    Assistant(("Keys for {label}: {result.keys}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preserving_preview",
            (
                (
                    User(
                        (
                            "Preview {score}'s credits using only explicit mappings; keep any unknown role raw.",
                            "Dry-run creator roles for {score}. Keep person keys and don't guess unfamiliar codes.",
                            "Show a keyed credit preview for {score}; retain unlisted codes as supplied.",
                        )
                    ),
                    CROSSWALK,
                    PREVIEW,
                    SHOWN,
                ),
            ),
            _cases,
        ),
        Task("complete_preview", ((STRICT, CROSSWALK, PREVIEW, SHOWN),), _complete),
        Task(
            "incomplete_preview",
            (
                (
                    STRICT,
                    CROSSWALK,
                    Assistant(
                        ("No preview: {roles.unmapped} has no mapping in {roles.rev}.",)
                    ),
                ),
            ),
            _incomplete,
        ),
        Task(
            "audit_members",
            (
                (
                    User(
                        (
                            "The feed lists {keys} on {score}'s credit {group}; does the filed sheet agree?",
                            "Compare the filed roster for {score}, credit {group}, against source keys {keys}.",
                            "Independently verify {keys} as the members of credit {group} for {score}.",
                        )
                    ),
                    Call("audit", score="{score}", group="{group}", observed="{keys}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("credits", _credits),
        ("crosswalk", _crosswalk),
        ("people", _people),
        ("preview", _preview),
        ("audit", _audit),
    )
}
