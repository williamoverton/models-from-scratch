"""Link street-cleaning duplicates only on exact scope and explicit authorization."""

from functools import partial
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


STREETS = (
    "Alder",
    "Birch",
    "Dover",
    "Elm",
    "Grove",
    "Ivy",
    "Linden",
    "Maple",
    "Oak",
    "Willow",
)
JOBS = ("curb sweeping", "gutter flushing", "leaf clearing", "litter pickup")
WINDOWS = ("06:00–08:00", "07:00–09:00", "08:00–10:00", "09:00–11:00", "10:00–12:00")
HISTORY = (
    "crew photo filed",
    "resident callback logged",
    "crew note filed",
    "supervisor review open",
)


def _cases(rng, count, *, difference=""):
    scopes = list(product(STREETS, range(100, 1300, 100), range(3, 27)))
    refs = iter(rng.sample(range(0x100000, 0x1000000), 3 * count))
    for index, (street, block, day) in enumerate(rng.sample(scopes, count)):
        keep, other, alternate = (f"SR-{next(refs):06X}" for _ in range(3))
        place = f"{block} block {street} St"
        work = rng.choice(JOBS)
        hours = rng.choice(WINDOWS)
        interval = f"Nov {day} {hours}"
        other_place = place
        if difference == "location":
            if rng.choice((False, True)):
                other_street = rng.choice([name for name in STREETS if name != street])
                other_place = f"{block} block {other_street} St"
            else:
                other_block = rng.choice(
                    [n for n in range(100, 1300, 100) if n != block]
                )
                other_place = f"{other_block} block {street} St"
        other_work = (
            rng.choice([job for job in JOBS if job != work])
            if difference == "work"
            else work
        )
        other_interval = interval
        if difference == "interval":
            other_interval = (
                f"Nov {rng.choice([d for d in range(3, 27) if d != day])} {hours}"
                if rng.choice((False, True))
                else f"Nov {day} {rng.choice([window for window in WINDOWS if window != hours])}"
            )
        first, second = rng.sample(HISTORY, 2)
        kept_scope = [keep, place, work, interval]
        other_scope = [other, other_place, other_work, other_interval]
        if difference == "interval":
            if index % 4 == 0:
                other_scope.pop()
            elif index % 4 == 2:
                kept_scope[-1] = ""
                other_scope[-1] = interval
        yield {
            "keep": keep,
            "other": other,
            "kept_record": " | ".join(kept_scope),
            "other_record": " | ".join(other_scope),
            "history": f"Nov {day}, {first}; Nov {day + 1}, {second}",
            "receipt": f"{other} → {keep}",
            "register": f"{other} → {alternate if difference == 'register' else keep}",
        }


def _policy_cases(rng, count):
    scopes = list(product(STREETS, range(100, 1300, 100), JOBS))
    for street, block, work in rng.sample(scopes, count):
        yield {"place": f"{block} block {street} St", "work": work}


def _compare(kept_record, other_record):
    keeper, *kept_scope = kept_record.split(" | ")
    duplicate, *other_scope = other_record.split(" | ")
    if not all(
        len(scope) == 3 and all(field.strip() for field in scope)
        for scope in (kept_scope, other_scope)
    ):
        return {
            "finding": "Both requests must record the location, work and scheduled interval before they can be matched."
        }
    differences = [
        label
        for label, left, right in zip(
            ("location", "work", "interval"), kept_scope, other_scope
        )
        if left != right
    ]
    if differences:
        return {
            "finding": f"Different {' and '.join(differences)}; these scopes are not duplicates."
        }
    return {
        "keeper": keeper,
        "duplicate": duplicate,
        "finding": "Same location, work and interval.",
    }


def _link(keeper, duplicate):
    return f"Linked {duplicate} to {keeper}; both request histories retained."


def _history(request, entries):
    return f"{request}: {entries}. These entries stay with that request after linking."


def _verify(receipt, register):
    receipt_child, receipt_parent = receipt.split(" → ")
    register_child, register_parent = register.split(" → ")
    if (receipt_child, receipt_parent) != (register_child, register_parent):
        return f"Not verified: the register shows {register}, not {receipt}. Reconcile before relying on the link."
    return f"Verified in the register: {receipt_child} points to {receipt_parent}."


def _rule(place, work):
    return (
        f"For {work} at {place}, match the location, work and scheduled interval exactly; "
        "retain both histories and obtain permission to link."
    )


APPLY = User(
    (
        "If these cover exactly the same cleaning, link the second to the first, keeping both histories.\n{kept_record}\n{other_record}",
        "Keep {keep}. Link {other} to it only if the block, work and window match.\n{kept_record}\n{other_record}",
        "Please link the lower ticket to the upper one if they’re duplicates. Don’t delete either history.\n{kept_record}\n{other_record}",
    )
)
PREVIEW = User(
    (
        "Would these count as duplicates? Preview only.\n{kept_record}\n{other_record}",
        "Compare the cleaning scopes, but don’t link anything.\n{kept_record}\n{other_record}",
        "Just tell me whether these two could be linked as duplicates. Leave the records alone.\n{kept_record}\n{other_record}",
    )
)
AUDIT = User(
    (
        "Verify the link: crew receipt {receipt}; overnight relationship register {register}.",
        "Does the relationship register ({register}) confirm the crew’s link receipt ({receipt})?",
        "Reconcile the receipt {receipt} against this separate register export: {register}.",
    )
)
COMPARE = Call(
    "compare",
    save_as="scope",
    kept_record="{kept_record}",
    other_record="{other_record}",
)
NO_LINK = Assistant(("{scope.finding} No link made.",))
SHOW = Assistant(("{result}",))


def _review(task_id, prompt, difference, *, apply=False):
    if apply and not difference:
        steps = (
            Call("link", keeper="{scope.keeper}", duplicate="{scope.duplicate}"),
            SHOW,
        )
    else:
        steps = (NO_LINK,)
    return Task(
        task_id, ((prompt, COMPARE, *steps),), partial(_cases, difference=difference)
    )


SCHEMA = Schema(
    "municipal_service_duplicate_scope_merge",
    (
        Tool(
            "compare",
            ("compare_cleaning_scope", "check_duplicate_scope"),
            (
                "Compare two request extracts for the same block, work and interval.",
                "Check exact scope without editing either request.",
            ),
            (
                Parameter(("kept_record", "primary_extract")),
                Parameter(("other_record", "candidate_extract")),
            ),
        ),
        Tool(
            "link",
            ("link_duplicate_request", "attach_duplicate"),
            (
                "Link an authorized duplicate to the kept request; preserve both histories.",
                "Record a duplicate relationship without deleting either ticket.",
            ),
            (
                Parameter(("keeper", "parent_request")),
                Parameter(("duplicate", "child_request")),
            ),
        ),
        Tool(
            "history",
            ("inspect_request_history", "read_cleaning_log"),
            (
                "Summarize entries from one request's event export.",
                "Read a single cleaning ticket's existing history.",
            ),
            (Parameter(("request", "ticket")), Parameter(("entries", "event_log"))),
        ),
        Tool(
            "audit",
            ("verify_request_link", "reconcile_duplicate_register"),
            (
                "Check a link receipt against a separate relationship register entry.",
                "Compare recorded child and parent on receipt and register.",
            ),
            (
                Parameter(("receipt", "crew_receipt")),
                Parameter(("register", "register_entry")),
            ),
        ),
        Tool(
            "rule",
            ("read_duplicate_rule", "get_cleaning_match_policy"),
            (
                "Read the duplicate policy for a cleaning work type.",
                "Look up what must match before linking cleaning requests.",
            ),
            (Parameter(("place", "location")), Parameter(("work", "service_type"))),
        ),
    ),
    (
        _review("authorized_exact_scope", APPLY, "", apply=True),
        _review("authorized_other_block", APPLY, "location", apply=True),
        _review("authorized_other_work", APPLY, "work", apply=True),
        _review("authorized_unmatched_interval", APPLY, "interval", apply=True),
        _review("preview_matching_scope", PREVIEW, ""),
        _review("preview_different_scope", PREVIEW, "work"),
        Task(
            "inspect_retained_events",
            (
                (
                    User(
                        (
                            "What history stays with {other}? Here’s its export: {history}.",
                            "Read the event log for {other}: {history}. I don’t need a duplicate check.",
                            "Summarize what’s already on request {other}: {history}.",
                        )
                    ),
                    Call("history", request="{other}", entries="{history}"),
                    SHOW,
                ),
            ),
            _cases,
        ),
        Task(
            "verify_register_match",
            ((AUDIT, Call("audit", receipt="{receipt}", register="{register}"), SHOW),),
            _cases,
        ),
        Task(
            "verify_register_conflict",
            ((AUDIT, Call("audit", receipt="{receipt}", register="{register}"), SHOW),),
            partial(_cases, difference="register"),
        ),
        Task(
            "read_duplicate_standard",
            (
                (
                    User(
                        (
                            "What needs to match before we link {work} tickets for the {place}?",
                            "Look up the duplicate standard for {work} at the {place}.",
                            "Can you pull the rules on linking {work} requests at the {place}?",
                        )
                    ),
                    Call("rule", place="{place}", work="{work}"),
                    SHOW,
                ),
            ),
            _policy_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "compare": (direct_case, _compare),
    "link": (direct_case, _link),
    "history": (direct_case, _history),
    "audit": (direct_case, _verify),
    "rule": (direct_case, _rule),
}
