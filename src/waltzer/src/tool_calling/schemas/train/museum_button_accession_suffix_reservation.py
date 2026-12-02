"""Reserve a documentary suffix only within the applicable accession scope."""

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


def _candidate(low, high, used, retired, hold, policy):
    if policy == "unsigned":
        return None
    start = max(used) + 1 if policy == "append only" else low
    return next(
        (
            suffix
            for suffix in range(start, high + 1)
            if suffix not in used
            and suffix != hold
            and not retired <= suffix <= retired + 1
        ),
        None,
    )


def _records():
    rng = Random(932081)
    records = {}
    indexed = {}
    for number in rng.sample(range(1200, 9900), 420):
        low = rng.randint(2, 61)
        high = low + rng.randint(6, 9)
        used = sorted(rng.sample(range(low, high), rng.randint(2, 4)))
        retired = rng.randint(low, high - 1)
        hold = rng.randint(low, high)
        foreign = rng.randint(low, high)
        policy = rng.choice(("fill gaps", "append only", "unsigned"))
        if rng.randrange(4) == 0:
            used = [
                suffix
                for suffix in range(low, high + 1)
                if suffix not in (retired, retired + 1)
            ]
        accession = f"B-{number}"
        ticket = f"R{rng.randint(100, 999)}"
        records[accession] = (low, high, used, retired, hold, foreign, policy, ticket)
        # A separately maintained index can lag or retain an old ticket.
        candidate = _candidate(low, high, used, retired, hold, policy)
        observation = rng.choice(("current", "current", "lagging", "stale"))
        if candidate is not None and observation != "lagging":
            indexed[accession, str(candidate)] = (
                ticket if observation == "current" else "earlier request"
            )
    return records, indexed


RECORDS, INDEX = _records()


def _authority(accession):
    low, high, _, _, _, _, policy, ticket = RECORDS[accession]
    rules = {
        "fill gaps": "start at lower bound",
        "append only": "start after highest assigned",
        "unsigned": "not authorized",
    }
    return {
        "policy": policy,
        "start_rule": rules[policy],
        "bounds": [low, high],
        "request": ticket,
    }


def _register(accession):
    _, _, used, retired, hold, foreign, _, _ = RECORDS[accession]
    return {
        "assigned": used,
        "retired_inclusive": [retired, retired + 1],
        "held_here": hold,
        "held_other_accession": foreign,
    }


def _next(accession):
    low, high, used, retired, hold, _, policy, _ = RECORDS[accession]
    return _candidate(low, high, used, retired, hold, policy)


def _reserve(accession, request, suffix):
    candidate = _next(accession)
    if (
        candidate is None
        or request != _authority(accession)["request"]
        or suffix != str(candidate)
    ):
        return {"status": "refused"}
    return {"suffix": suffix, "reserved_for": request}


def _index(accession, suffix):
    return {"indexed_for": INDEX.get((accession, suffix), "no entry")}


def _hold(accession, suffix):
    _, _, _, _, held, foreign, _, _ = RECORDS[accession]
    scopes = [
        scope
        for scope, value in (("this accession", held), ("another accession", foreign))
        if suffix == str(value)
    ]
    return {"scope": " and ".join(scopes) or "not held"}


def _state(accession):
    candidate = _next(accession)
    rule = _authority(accession)
    if candidate is None:
        return "unsigned" if rule["policy"] == "unsigned" else "full"
    return (
        "posted"
        if _index(accession, str(candidate))["indexed_for"] == rule["request"]
        else "unverified"
    )


def _cases(rng, count, *, branch=None):
    pool = [ref for ref in RECORDS if branch is None or _state(ref) == branch]
    for accession in rng.choices(pool, k=count):
        low, high, _, _, hold, foreign, _, _ = RECORDS[accession]
        candidate = _next(accession)
        choices = [hold, foreign, rng.randint(low, high)]
        if candidate is not None:
            choices.append(candidate)
        yield {
            "accession": accession,
            "suffix": str(rng.choice(choices)),
            "next_suffix": str(candidate),
        }


ALLOCATE = User(
    (
        "Reserve the next eligible documentary suffix for {accession} under its filed policy. Verify any reservation in the index.",
        "For {accession}, check the allocation rules and exclusions, then hold the next allowed suffix if possible. Confirm it against the separate index.",
        "Find and reserve the next suffix the paperwork permits for {accession}; leave it unchanged if none qualifies. Check the index after a write.",
    )
)


def _allocate(branch, answer):
    steps = (
        ALLOCATE,
        Call("authority", accession="{accession}", save_as="rule"),
        Call("register", accession="{accession}", save_as="ledger"),
    )
    if branch in ("posted", "unverified"):
        steps += (
            Call(
                "reserve",
                accession="{accession}",
                request="{rule.request}",
                suffix="{next_suffix}",
            ),
            Call(
                "index",
                accession="{accession}",
                suffix="{result.suffix}",
                save_as="check",
            ),
        )
    return Task(
        branch, ((*steps, Assistant((answer,))),), partial(_cases, branch=branch)
    )


def _read(tool, prompts, answer, **arguments):
    return Task(
        f"read_{tool}",
        (
            (
                User(prompts),
                Call(tool, accession="{accession}", **arguments),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


ACCESSION = Parameter(("accession", "register_scope"))
SUFFIX = Parameter(("suffix", "suffix_number"))
SCHEMA = Schema(
    id="museum_button_accession_suffix_reservation",
    offer_all_tools=True,
    tools=(
        Tool(
            "authority",
            ("allocation_authority", "read_suffix_policy"),
            (
                "Read signed suffix policy, bounds and request.",
                "Find the allocation rule and documentary request.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "register",
            ("suffix_exclusions", "read_number_register"),
            (
                "Show assignments, retirements and scoped holds.",
                "List numbers blocked by the accession register.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "reserve",
            ("reserve_suffix", "enter_documentary_hold"),
            (
                "Journal one eligible suffix against the filed request.",
                "Record a documentary hold for the requested number.",
            ),
            (ACCESSION, Parameter(("request", "ticket")), SUFFIX),
        ),
        Tool(
            "index",
            ("indexed_hold", "check_reservation_index"),
            (
                "Check the separate index for a scoped suffix.",
                "Read the indexed owner of a suffix hold.",
            ),
            (ACCESSION, SUFFIX),
        ),
        Tool(
            "hold",
            ("hold_scope", "trace_existing_hold"),
            (
                "Show which accession scope an existing hold applies to.",
                "Look up preallocation hold scope for one number.",
            ),
            (ACCESSION, SUFFIX),
        ),
    ),
    tasks=(
        _allocate(
            "posted",
            "Reserved suffix {result.suffix} for {result.reserved_for}; the index independently lists {check.indexed_for}.",
        ),
        _allocate(
            "unverified",
            "The journal reserved suffix {result.suffix} for {result.reserved_for}, but the index shows {check.indexed_for}. The reservation is not verified.",
        ),
        _allocate(
            "unsigned",
            "No suffix reserved. The allocation policy is unsigned, so neither gap filling nor appending is authorized.",
        ),
        _allocate(
            "full",
            "No suffix reserved. No number within the filed bounds qualifies under the {rule.policy} policy and local exclusions.",
        ),
        _read(
            "authority",
            (
                "What suffix rule is on file for {accession}?",
                "Read the allocation policy and limits for {accession}; don't reserve.",
                "Which rule and request govern suffixes for {accession}?",
            ),
            "Policy: {result.policy} ({result.start_rule}). Bounds: {result.bounds}. Request: {result.request}.",
        ),
        _read(
            "register",
            (
                "For {accession}, show used numbers, retirements and holds.",
                "List the register exclusions for {accession}.",
                "Check the blocked suffix list for {accession}; read only.",
            ),
            "Assigned: {result.assigned}. Retired inclusive: {result.retired_inclusive}. Held here: {result.held_here}; held elsewhere: {result.held_other_accession}.",
        ),
        _read(
            "hold",
            (
                "Which accession scope holds suffix {suffix} when checking {accession}?",
                "Does the existing hold on {suffix} apply to {accession} or elsewhere?",
                "Look up the scope, not the policy, of hold {suffix} relative to {accession}.",
            ),
            "Hold scope for {suffix}: {result.scope}.",
            suffix="{suffix}",
        ),
        _read(
            "index",
            (
                "Check the independent index for {accession}, suffix {suffix}.",
                "For {accession}, who is indexed against suffix {suffix}?",
                "Read the indexed reservation on {accession}/{suffix}; no write.",
            ),
            "The index for suffix {suffix} shows {result.indexed_for}.",
            suffix="{suffix}",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("authority", _authority),
        ("register", _register),
        ("reserve", _reserve),
        ("index", _index),
        ("hold", _hold),
    )
}
