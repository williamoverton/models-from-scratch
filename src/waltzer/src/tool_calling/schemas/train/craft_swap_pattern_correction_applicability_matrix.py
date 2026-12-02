"""Offline correction applicability with wildcard selectors and explicit exceptions."""

from itertools import product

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


def _selectors(text):
    return [tuple(item.split("/")) for item in text.split(",")] if text != "-" else []


def _matches(selector, target):
    return all(
        pattern == "*" or pattern == value for pattern, value in zip(selector, target)
    )


def _completions(target, selectors):
    # All unlisted values are equivalent to each other for a literal/wildcard rule.
    return product(
        *(
            {None} | {selector[i] for selector in selectors if selector[i] != "*"}
            if field == "?"
            else (field,)
            for i, field in enumerate(target.split("/"))
        )
    )


def _state(outcomes):
    states = set(outcomes)
    return "unknown" if len(states) > 1 else "yes" if True in states else "no"


def _eligible(include, except_for, copy):
    allow, block = _selectors(include), _selectors(except_for)
    return _state(
        any(_matches(rule, target) for rule in allow)
        and not any(_matches(rule, target) for rule in block)
        for target in _completions(copy, allow + block)
    )


def _single(include, except_for, copy):
    return {"applies": _eligible(include, except_for, copy)}


def _matrix(include, except_for, copies):
    return {
        "statuses": ",".join(
            _eligible(include, except_for, copy) for copy in copies.split(",")
        )
    }


def _selector(selector, copy):
    rules = _selectors(selector)
    return {
        "match": _state(
            any(_matches(rule, target) for rule in rules)
            for target in _completions(copy, rules)
        )
    }


def _exceptions(except_for, copy):
    certain, possible = [], []
    for rule in _selectors(except_for):
        selector = "/".join(rule)
        match = _selector(selector, copy)["match"]
        if match == "yes":
            certain.append(selector)
        elif match == "unknown":
            possible.append(selector)
    return {"certain": ",".join(certain) or "-", "possible": ",".join(possible) or "-"}


def _verify(calculated, desk_sheet):
    differences, unresolved = [], []
    for row, (audit, recorded) in enumerate(
        zip(calculated.split(","), desk_sheet.split(","), strict=True), 1
    ):
        if "unknown" in (audit, recorded):
            unresolved.append(str(row))
        elif audit != recorded:
            differences.append(str(row))
    return {
        "different": ",".join(differences) or "-",
        "unverified": ",".join(unresolved) or "-",
    }


def _cases(rng, count):
    for _ in range(count):
        edition, other = rng.sample(("r1", "r2", "r3", "r4"), 2)
        small, large = rng.sample(("S", "M", "L", "XL"), 2)
        view, alt = rng.sample(("A", "B", "C", "D"), 2)
        allow = [f"{edition}/*/{view}", f"*/{large}/{alt}"]
        block = [
            rng.choice(
                (f"{edition}/{small}/*", f"*/{small}/{view}", f"{other}/*/{alt}")
            )
        ]
        block.extend(rng.choice(([], [f"{edition}/*/{alt}"], [f"*/{large}/*"])))
        copies = [
            f"{edition}/{small}/{view}",
            f"{edition}/{large}/{view}",
            f"{other}/{large}/{alt}",
            rng.choice(
                (f"?/{large}/{view}", f"{edition}/?/{view}", f"{other}/{large}/?")
            ),
        ]
        rng.shuffle(copies)
        rng.shuffle(allow)
        rng.shuffle(block)
        yield {
            "include": ",".join(allow),
            "except_for": ",".join(block),
            "copy": rng.choice(copies),
            "copies": ",".join(copies),
            "selector": rng.choice(allow + block),
            "desk_sheet": ",".join(
                rng.choices(("yes", "no", "unknown"), weights=(4, 4, 1), k=len(copies))
            ),
        }


KEY = "Fields are edition/size/view; * means any value, ? unread."
RULES = "Notice includes {include} but excludes {except_for}. Exclusions win. " + KEY
MATRIX = Call(
    "matrix", include="{include}", except_for="{except_for}", copies="{copies}"
)


def _task(id, variants, calls, reply):
    return Task(id, ((User(variants), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "craft_swap_pattern_correction_applicability_matrix",
    (
        Tool(
            "matrix",
            ("apply_notice_matrix", "summarize_copy_applicability"),
            (
                "Evaluate correction applicability for each listed copy, in input order.",
                "Return yes, no or unknown per copy under inclusive selectors and overriding exceptions.",
            ),
            (
                Parameter(("include", "included")),
                Parameter(("except_for", "exclusions")),
                Parameter(("copies", "copy_list")),
            ),
        ),
        Tool(
            "single",
            ("check_copy_correction", "evaluate_notice_for_copy"),
            (
                "Evaluate a notice's include and exclude rules for one copy.",
                "Determine whether a correction applies to one edition/size/view.",
            ),
            (
                Parameter(("include", "included")),
                Parameter(("except_for", "exclusions")),
                Parameter(("copy", "pattern")),
            ),
        ),
        Tool(
            "selector",
            ("match_notice_selector", "test_copy_selector"),
            (
                "Test one wildcard selector against a copy, ignoring other rules.",
                "Classify a single selector match as yes, no or unknown.",
            ),
            (Parameter(("selector", "rule")), Parameter(("copy", "pattern"))),
        ),
        Tool(
            "exceptions",
            ("list_matching_exceptions", "inspect_notice_exclusions"),
            (
                "List certain and possible matching exclusion selectors for one copy.",
                "Inspect exception matches without deciding if the full notice applies.",
            ),
            (Parameter(("except_for", "exclusions")), Parameter(("copy", "pattern"))),
        ),
        Tool(
            "verify",
            ("check_desk_sheet", "compare_applicability_readings"),
            (
                "Compare ordered statuses with an independent desk sheet; report discordant and unresolved row numbers.",
                "Audit local applicability results against a separate assessment in the same row order.",
            ),
            (
                Parameter(("calculated", "computed")),
                Parameter(("desk_sheet", "independent")),
            ),
        ),
    ),
    (
        _task(
            "batch_summary",
            (
                RULES
                + " Make a local applicability matrix for {copies}, in that order.",
                "Which of these copies need the correction: {copies}? List yes, no or unknown in order. "
                + RULES,
                RULES + " Triage {copies} without changing or publishing anything.",
            ),
            (MATRIX,),
            "Applicability in input order: {result.statuses}. No copies changed.",
        ),
        _task(
            "one_copy",
            (
                RULES + " Does the correction apply to {copy}? Don't edit it.",
                "Before I mark {copy} for correction, tell me whether the notice applies. "
                + RULES,
                RULES + " Check {copy} alone; don't assume any unread value.",
            ),
            (
                Call(
                    "single",
                    include="{include}",
                    except_for="{except_for}",
                    copy="{copy}",
                ),
            ),
            "Applicability for {copy}: {result.applies}. No copy changed.",
        ),
        _task(
            "single_selector",
            (
                KEY
                + " Does selector {selector} match {copy}? Ignore the rest of the notice.",
                "Only test {selector} against copy {copy}. " + KEY,
                KEY
                + " Check membership of {copy} in {selector}, preserving uncertainty.",
            ),
            (Call("selector", selector="{selector}", copy="{copy}"),),
            "Selector match: {result.match}.",
        ),
        _task(
            "exception_evidence",
            (
                KEY
                + " Which exclusions from {except_for} definitely or possibly cover {copy}?",
                "For {copy}, inspect only the exception list {except_for}; separate sure and possible matches. "
                + KEY,
                KEY
                + " I need exclusion evidence, not final applicability. Copy {copy}; exceptions {except_for}.",
            ),
            (Call("exceptions", except_for="{except_for}", copy="{copy}"),),
            "Certain exceptions: {result.certain}. Possible only: {result.possible}.",
        ),
        _task(
            "independent_matrix",
            (
                RULES
                + " Copies in order: {copies}. A separate desk sheet says {desk_sheet}; verify against the notice.",
                "Check the independent readings {desk_sheet} for {copies}, in order, against your own calculation. "
                + RULES,
                RULES
                + " Audit the desk sheet ({desk_sheet}) for rows {copies} in that order. Which differ or can't be checked?",
            ),
            (
                MATRIX,
                Call(
                    "verify",
                    calculated="{result.statuses}",
                    desk_sheet="{desk_sheet}",
                    save_as="audit",
                ),
            ),
            "Computed: {result.statuses}. Different rows: {audit.different}. Unverified rows: {audit.unverified}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("matrix", _matrix),
        ("single", _single),
        ("selector", _selector),
        ("exceptions", _exceptions),
        ("verify", _verify),
    )
}
