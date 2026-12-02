"""Preview category assignments under a canonical maker cap and partial priority order."""

from itertools import permutations
import random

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


_CATEGORIES = ("Clay", "Fiber", "Wood")
_ORDERS = tuple(permutations(_CATEGORIES))


def _records():
    rng = random.Random(3659)
    rounds = rng.sample(range(10_000, 100_000), 320)
    packets = rng.sample(range(10_000, 100_000), 320)
    for serial, packet_id in zip(rounds, packets):
        round_id, packet = f"r{serial}", f"n{packet_id}"
        entries = rng.sample(list("ABCDEF"), 6)
        slates = {
            name: tuple(entries[i : i + 2])
            for i, name in zip(range(0, 6, 2), _CATEGORIES)
        }
        left, middle, right = rng.sample(_CATEGORIES, 3)
        priority = rng.choice(
            (
                (),
                ((left, middle),),
                ((left, right), (middle, right)),
                ((left, middle), (middle, right)),
            )
        )
        cap = rng.choice((1, 1, 2))
        # Primary entries can share a maker; backups can consume that same cap too.
        pattern = rng.choice(
            (
                (0, 1, 0, 2, 0, 3),
                (0, 1, 0, 2, 3, 4),
                (0, 1, 2, 0, 2, 1),
                (0, 0, 0, 0, 1, 1),
                (0, 1, 2, 3, 4, 5),
                (0, 1, 2, 0, 3, 0),
            )
        )
        pairs = [pattern[i : i + 2] for i in range(0, 6, 2)]
        rng.shuffle(pairs)
        maker_ids = rng.sample(range(11, 99), 6)
        makers = {
            entry: f"M{maker_ids[i]}"
            for entry, i in zip(entries, (i for pair in pairs for i in pair))
        }
        # The desk draft has its own selections, rather than reading the allocator output.
        draft = {name: picks[0] for name, picks in slates.items()}
        for name, picks in slates.items():
            if rng.randrange(4) == 0:
                draft[name] = rng.choice((picks[1], "?", "-"))
        yield round_id, (packet, cap, priority, slates, makers, draft)


_ROUNDS = dict(_records())
_SLATES = {record[0]: record[3] for record in _ROUNDS.values()}


def _line(values):
    return "; ".join(f"{name} {values[name]}" for name in _CATEGORIES)


def _policy(round_id):
    packet, cap, priority, *_ = _ROUNDS[round_id]
    return {
        "slate": packet,
        "cap": cap,
        "priority": ", ".join(f"{first} before {second}" for first, second in priority)
        or "none recorded",
        "rule": "One slot per category. In priority order, take the first ranked entry whose canonical maker is below cap.",
    }


def _slate(slate):
    return {
        "ranked": _line(
            {name: " > ".join(picks) for name, picks in _SLATES[slate].items()}
        )
    }


def _identities(round_id):
    makers = _ROUNDS[round_id][4]
    groups = {}
    for entry, maker in sorted(makers.items()):
        groups.setdefault(maker, []).append(entry)
    return {
        "links": ", ".join(f"{entry}={makers[entry]}" for entry in sorted(makers)),
        "shared": "; ".join(
            "/".join(entries) for entries in groups.values() if len(entries) > 1
        )
        or "none",
    }


def _draft(round_id):
    return {"allocation": _line(_ROUNDS[round_id][-1]), "legend": "? held; - vacant"}


def _allocate(order, cap, slates, makers):
    counts, allocations = {}, {}
    for category in order:
        allocations[category] = "-"
        for entry in slates[category]:
            maker = makers[entry]
            if counts.get(maker, 0) < cap:
                allocations[category] = entry
                counts[maker] = counts.get(maker, 0) + 1
                break
    return allocations


def _preview(round_id, slate):
    packet, cap, priority, slates, makers, _ = _ROUNDS[round_id]
    if slate != packet:
        return {"error": "slate is not pinned to this round"}
    possible = {name: set() for name in _CATEGORIES}
    for order in _ORDERS:
        if all(order.index(first) < order.index(second) for first, second in priority):
            for name, entry in _allocate(order, cap, slates, makers).items():
                possible[name].add(entry)
    stable = {
        name: next(iter(options)) if len(options) == 1 else "?"
        for name, options in possible.items()
    }
    contested = "; ".join(
        f"{name}: {' or '.join(sorted(options))}"
        for name, options in possible.items()
        if len(options) > 1
    )
    return {
        "allocation": _line(stable),
        "options": contested or "no priority-dependent slots",
        "ranked": _slate(slate)["ranked"],
        "makers": _identities(round_id)["links"],
    }


def _cases(rng, count):
    for round_id in rng.sample(sorted(_ROUNDS), count):
        slate = _ROUNDS[round_id][0]
        preview, draft = _preview(round_id, slate), _draft(round_id)
        yield {
            "round": round_id,
            "slate": slate,
            "check": "agrees"
            if preview["allocation"] == draft["allocation"]
            else "disagrees",
            "status": "Hold the priority-dependent slots."
            if "?" in preview["allocation"]
            else "Every slot is invariant under the recorded priority constraints.",
        }


SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("policy", _policy),
        ("slate", _slate),
        ("makers", _identities),
        ("draft", _draft),
        ("preview", _preview),
    )
}
ROUND = Parameter(("round_id", "trophy_round"))
SLATE = Parameter(("slate", "nominee_packet"))
POLICY = Call("policy", round_id="{round}", save_as="policy")
PREVIEW = Call("preview", round_id="{round}", slate="{policy.slate}", save_as="preview")

SCHEMA = Schema(
    id="craft_trophy_category_cap_reallocation",
    tools=(
        Tool(
            "policy",
            ("category_cap_policy", "allocation_charter"),
            (
                "Read maker cap, category precedence and slate ref.",
                "Find cap terms and signed priorities for a round.",
            ),
            (ROUND,),
        ),
        Tool(
            "slate",
            ("category_candidate_order", "ranked_nominee_slates"),
            (
                "Read per-category rankings before the maker cap.",
                "Show candidate order without allocating awards.",
            ),
            (SLATE,),
        ),
        Tool(
            "makers",
            ("canonical_maker_links", "entrant_identity_register"),
            (
                "Read canonical maker identities by entry.",
                "Resolve which entries count against the same cap.",
            ),
            (ROUND,),
        ),
        Tool(
            "draft",
            ("desk_allocation_memo", "clerk_candidate_draft"),
            (
                "Read an independent draft assignment, not the allocator.",
                "Get the desk's copied picks, holds and vacancies.",
            ),
            (ROUND,),
        ),
        Tool(
            "preview",
            ("preview_cap_allocation", "priority_reassignment_preview"),
            (
                "Preview cap-constrained assignments across allowed priorities.",
                "Apply the maker cap; separate stable picks from unresolved slots.",
            ),
            (ROUND, SLATE),
        ),
    ),
    tasks=(
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Preview category picks for {round} under the maker cap. Where priority isn't resolved, show only stable picks and the possible alternatives.",
                            "For {round}, account for shared makers and reallocate down ranked slates. Hold anything that depends on an unsettled order; no awards.",
                            "Who could be nominated in {round} under the recorded cap and priorities? Separate definite preview picks from unresolved slots.",
                        )
                    ),
                    POLICY,
                    PREVIEW,
                    Assistant(
                        (
                            "Preview: {preview.allocation} (? held; - vacant). Alternatives: {preview.options}. {status} No awards made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_draft",
            (
                (
                    User(
                        (
                            "Compare the desk draft for {round} against a fresh cap-constrained preview. Check holds and vacancies as well as picks.",
                            "Does the copied slate for {round} match what the maker links and category priorities support? Don't modify it.",
                            "Cross-check {round}'s desk assignments under the recorded cap and priority constraints; preview only.",
                        )
                    ),
                    Call("draft", round_id="{round}", save_as="draft"),
                    POLICY,
                    PREVIEW,
                    Assistant(
                        (
                            "The draft {check} with the preview. Desk: {draft.allocation}. Preview: {preview.allocation} (? held; - vacant). No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "priority_only",
            (
                (
                    User(
                        (
                            "For {round}, read the actual maker cap and signed category precedence. Don't assume an order for everything else.",
                            "What does the charter for {round} record about cap and priority? No candidate selections.",
                            "Just show the allocation rules on {round}, including which category comes before which if recorded.",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "Cap: {policy.cap} per maker. Recorded precedence: {policy.priority}. {policy.rule}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "identity_only",
            (
                (
                    User(
                        (
                            "Which entries on {round} share a canonical maker? Read the links only; I haven't approved any allocation.",
                            "Show the registered maker IDs for {round}; don't infer identity from similar entry labels or pick candidates.",
                            "I need the entry-to-maker mapping for {round} before we discuss cap enforcement. No allocation yet.",
                        )
                    ),
                    Call("makers", round_id="{round}", save_as="makers"),
                    Assistant(
                        (
                            "Canonical links: {makers.links}. Shared groups: {makers.shared}. No allocation made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_slate",
            (
                (
                    User(
                        (
                            "Read the category rankings in {slate} before any maker-cap reallocation.",
                            "What is the raw ranked nominee list for {slate}? Don't skip or award anyone.",
                            "Show each category's order in {slate} as recorded, not the cap-adjusted picks.",
                        )
                    ),
                    Call("slate", slate="{slate}", save_as="slate_result"),
                    Assistant(
                        ("Recorded rankings: {slate_result.ranked}. No cap applied.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
