"""Allocate each fictional hint charge only when its linked owner is unique."""

from functools import partial
from hashlib import blake2s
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


_TEAMS = ("Ash", "Bee", "Crow", "Dune", "Fern", "Glen", "Hare", "Iris")
_LINKS = ((), (0,), (0,), (1,), (1,), (2,), (2,), (0, 1), (0, 1), (0, 2), (1, 2))
_OWNERSHIP_MODES = ("team", "attempt")


def _round(sheet):
    rng = Random(f"attempt ledger:{sheet}")
    team, rival = rng.sample(_TEAMS, 2)
    attempts = [
        (f"A{number}", owner, rng.randint(13, 38))
        for number, owner in zip(rng.sample(range(10, 40), 3), (team, team, rival))
    ]
    hints = []
    for number in rng.sample(range(10, 40), 3):
        candidates = list(rng.choice(_LINKS))
        rng.shuffle(candidates)
        hints.append(
            (f"H{number}", rng.randint(1, 7), tuple(attempts[i][0] for i in candidates))
        )
    rng.shuffle(attempts)
    return attempts, hints


def _attempt_rows(attempts):
    return ", ".join(f"{attempt}/{owner}:{gross}" for attempt, owner, gross in attempts)


def _hint_rows(hints):
    return ", ".join(
        f"{hint}:{cost}@{'/'.join(links) or '?'}" for hint, cost, links in hints
    )


def read_attempts(sheet):
    attempts, _ = _round(sheet)
    return _attempt_rows(attempts)


def read_hint_links(sheet):
    _, hints = _round(sheet)
    return _hint_rows(hints)


def _allocate(attempts, hints, ownership):
    owners = {
        attempt: team if ownership == "team" else attempt
        for attempt, team, _ in attempts
    }
    net = dict.fromkeys(owners.values(), 0)
    for attempt, _, gross in attempts:
        net[owners[attempt]] += gross
    charged = []
    unresolved = []
    for hint, cost, links in hints:
        candidates = tuple(dict.fromkeys(owners[link] for link in links))
        if len(candidates) == 1:
            (owner,) = candidates
            net[owner] -= cost
            charged.append(f"{hint}→{owner} -{cost}")
        else:
            unresolved.append(f"{hint} ({'/'.join(candidates) or 'missing link'})")
    return net, charged, unresolved


def _net(totals):
    return ", ".join(f"{owner} {score}" for owner, score in totals.items())


def preview_allocation(sheet, ownership):
    if ownership not in _OWNERSHIP_MODES:
        return {"error": "ownership must be team or attempt"}
    attempts, hints = _round(sheet)
    net, charged, unresolved = _allocate(attempts, hints, ownership)
    return {
        "attempts": _attempt_rows(attempts),
        "links": _hint_rows(hints),
        "charged": ", ".join(charged) or "none",
        "unresolved": ", ".join(unresolved) or "none",
        "net": "not settled" if unresolved else _net(net),
    }


def _receipt(sheet, ownership):
    return blake2s(f"{sheet}/{ownership}".encode(), digest_size=5).hexdigest()


def publish_allocation(sheet, ownership):
    if ownership not in _OWNERSHIP_MODES:
        return {"status": "not accepted"}
    attempts, hints = _round(sheet)
    _, _, unresolved = _allocate(attempts, hints, ownership)
    if unresolved:
        return {"status": "not accepted"}
    return {"status": "accepted", "receipt": _receipt(sheet, ownership)}


def publication_ledger(sheet, receipt):
    for ownership in _OWNERSHIP_MODES:
        if receipt == _receipt(sheet, ownership):
            break
    else:
        return {"posted": "receipt not found"}
    attempts, hints = _round(sheet)
    net, _, unresolved = _allocate(attempts, hints, ownership)
    if unresolved:
        return {"posted": "no entry"}
    rng = Random(f"posted allocation:{sheet}:{ownership}")
    shift = rng.choice((0, 0, 0, -1, 1, None))
    if shift is None:
        return {"posted": "not visible"}
    net[rng.choice(tuple(net))] += shift
    return {"posted": _net(net)}


def cases(rng, count, *, settled=None, view="allocation"):
    seen = set()
    for number in rng.sample(range(100000, 999999), 12000):
        sheet = f"S{number}"
        ownership = rng.choice(_OWNERSHIP_MODES)
        attempts, hints = _round(sheet)
        totals, _, unresolved = _allocate(attempts, hints, ownership)
        if settled is not None and (not unresolved) != settled:
            continue
        index = {row[0]: i for i, row in enumerate(attempts)}
        attempt_signature = tuple((team, score) for _, team, score in attempts)
        link_signature = tuple(
            (cost, tuple(index[link] for link in links)) for _, cost, links in hints
        )
        if view == "attempts":
            signature = attempt_signature
        elif view == "hints":
            signature = link_signature
        else:
            signature = ownership, attempt_signature, link_signature
        if signature in seen:
            continue
        seen.add(signature)
        fields = {"sheet": sheet, "ownership": ownership}
        if settled:
            posted = publication_ledger(sheet, _receipt(sheet, ownership))["posted"]
            fields["audit"] = (
                "The posting matches the preview."
                if posted == _net(totals)
                else "The ledger does not confirm the preview."
            )
        yield fields
        count -= 1
        if not count:
            return


_PREVIEW = Call(
    "allocate", save_as="allocation", sheet="{sheet}", ownership="{ownership}"
)
_CONDITIONAL = User(
    (
        "On {sheet}, score by {ownership}. Follow the recorded attempt links, count each hint once, and publish only if each hint identifies one owner. Verify the posting.",
        "Use one row per {ownership} in {sheet}; charge each hint once to the owner identified by its links. If every charge resolves, publish and check the ledger.",
        "For {sheet}, use {ownership} ownership and the exact hint-to-attempt links. Publish only if each hint can be charged once to a unique owner; then verify.",
    )
)

SCHEMA = Schema(
    id="puzzle_score_shared_penalty_allocation",
    offer_all_tools=True,
    tools=(
        Tool(
            "attempts",
            ("read_gross_attempt_scores", "list_team_attempt_rows"),
            (
                "Read attempt/team:gross rows before hint charges.",
                "List attempt owners and raw points in sheet order.",
            ),
            (Parameter(("sheet", "round_ref")),),
        ),
        Tool(
            "hints",
            ("read_recorded_hint_links", "list_hint_charge_sources"),
            (
                "Return hint:cost@attempt links; ? means missing.",
                "Read exact candidate attempts and point cost for each hint.",
            ),
            (Parameter(("sheet", "round_ref")),),
        ),
        Tool(
            "allocate",
            ("preview_shared_penalties", "allocate_hint_costs"),
            (
                "Preview one charge per hint under team or attempt ownership; flag nonunique links.",
                "Compute net rows only if every hint links to one owner in the requested mode.",
            ),
            (Parameter(("sheet", "round_ref")), Parameter(("ownership", "owner_mode"))),
        ),
        Tool(
            "publish",
            ("publish_settled_scores", "record_allocated_net"),
            (
                "Publish net scores if every hint has a unique owner; return a receipt.",
                "Accept a fully allocated team or attempt sheet.",
            ),
            (Parameter(("sheet", "round_ref")), Parameter(("ownership", "owner_mode"))),
        ),
        Tool(
            "ledger",
            ("read_published_net", "lookup_score_posting"),
            (
                "Read posted totals by sheet and publication receipt.",
                "Look up the independent publication ledger for an opaque receipt.",
            ),
            (Parameter(("sheet", "round_ref")), Parameter(("receipt", "posting_ref"))),
        ),
    ),
    tasks=(
        Task(
            "gross_intake",
            (
                (
                    User(
                        (
                            "Before I decide how to allocate charges on {sheet}, show the gross attempts and their team owners.",
                            "Pull attempt, team and raw points for {sheet}; no scoring changes yet.",
                            "What's on {sheet} before deducting hints? I just need the attempt roster and points.",
                        )
                    ),
                    Call("attempts", sheet="{sheet}"),
                    Assistant(("Attempt/team:gross: {result}. Nothing published.",)),
                ),
            ),
            partial(cases, view="attempts"),
        ),
        Task(
            "hint_trace",
            (
                (
                    User(
                        (
                            "Show each hint charge on {sheet} and exactly which attempts it links to. Don't assign owners yet.",
                            "Read the hint-to-attempt links for {sheet}, including gaps and each cost.",
                            "I need the source hint records on {sheet}, not the net scores.",
                        )
                    ),
                    Call("hints", sheet="{sheet}"),
                    Assistant(
                        ("Hint:cost@attempts: {result}. A ? is a missing link.",)
                    ),
                ),
            ),
            partial(cases, view="hints"),
        ),
        Task(
            "preview_net",
            (
                (
                    User(
                        (
                            "Preview {sheet} by {ownership}, deducting each hint once using only its attempt links. Flag ambiguity; don't publish.",
                            "For {sheet}, use {ownership} ownership and one charge per linked hint. Show the allocation without publishing.",
                            "If {sheet} is scored per {ownership}, where does each linked hint charge go? Leave ambiguous net scores unsettled.",
                        )
                    ),
                    _PREVIEW,
                    Assistant(
                        (
                            "Charged: {allocation.charged}. Unresolved: {allocation.unresolved}. Net: {allocation.net}. Nothing published.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "publish_settled",
            (
                (
                    _CONDITIONAL,
                    _PREVIEW,
                    Call(
                        "publish",
                        save_as="ack",
                        sheet="{sheet}",
                        ownership="{ownership}",
                    ),
                    Call("ledger", sheet="{sheet}", receipt="{ack.receipt}"),
                    Assistant(
                        (
                            "Publication accepted. Preview net: {allocation.net}. Ledger: {result.posted}. {audit}",
                        )
                    ),
                ),
            ),
            partial(cases, settled=True),
        ),
        Task(
            "publish_blocked",
            (
                (
                    _CONDITIONAL,
                    _PREVIEW,
                    Assistant(
                        (
                            "Nothing published. Unresolved under {ownership} ownership: {allocation.unresolved}. No final net scores.",
                        )
                    ),
                ),
            ),
            partial(cases, settled=False),
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, fn)
    for tool, fn in (
        ("attempts", read_attempts),
        ("hints", read_hint_links),
        ("allocate", preview_allocation),
        ("publish", publish_allocation),
        ("ledger", publication_ledger),
    )
}
