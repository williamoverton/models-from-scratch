"""Count fictional pottery-show grant links without counting duplicate mentions."""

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


SCOPES = ("award only", "award and exhibit", "award, exhibit and show")
KINDS = ("support", "acknowledgment")
TITLES = ("Surface", "Small Forms", "Vessels", "Form and Line", "New Work")


def _build():
    rng = Random(83443)
    awards, shows, ledgers, archive = {}, {}, {}, {}
    show_nums = rng.sample(range(1000, 10000), 440)
    award_nums = iter(rng.sample(range(1000, 10000), len(show_nums) * 3))
    for number in show_nums:
        show = f"S{number}"
        exhibit, other_exhibit = (f"X{n}" for n in rng.sample(range(10, 100), 2))
        selected_ids = tuple(f"A{next(award_nums)}" for _ in range(3))
        ledger = f"L{rng.getrandbits(28):07x}"
        title = rng.choice(TITLES)
        shows[show] = {
            "ledger": ledger,
            "awards": ", ".join(f"{award} ({title})" for award in selected_ids),
        }
        for award, owner in zip(
            selected_ids, (exhibit, exhibit, other_exhibit), strict=True
        ):
            awards[award] = {
                "award": award,
                "title": title,
                "exhibit": owner,
                "show": show,
            }
        ledgers[ledger] = {"show": show}
        keys = (*selected_ids, exhibit, other_exhibit, show)
        links = [f"g{x}" for x in rng.sample(range(10, 100), 6)]
        for kind in KINDS:
            groups = {
                key: rng.choices(links, k=rng.choice((0, 1, 2, 2, 3))) for key in keys
            }
            if rng.choice((True, False)):
                groups[exhibit].extend(links[:1])
                groups[show].extend(links[:1])
            ledgers[ledger][kind] = groups
            for award in selected_ids:
                for scope in SCOPES:
                    archive[award, kind, scope] = rng.choice((0, 1, 2, 2, 3, 4, 5))
    return awards, shows, ledgers, archive


AWARDS, SHOWS, LEDGERS, ARCHIVE = _build()


def _award(award):
    return AWARDS[award]


def _index(show):
    return {"awards": SHOWS[show]["awards"]}


def _ledger(show, kind):
    ledger = SHOWS[show]["ledger"]
    groups = LEDGERS[ledger][kind]
    return {
        "ledger": ledger,
        "links_by_target": {
            key: ",".join(links) for key, links in groups.items() if links
        },
    }


def _saved(award, kind, scope):
    return {"total": ARCHIVE[award, kind, scope]}


def _count(award, ledger, kind, scope):
    binding, register = AWARDS[award], LEDGERS[ledger]
    if binding["show"] != register["show"]:
        return {"finding": "Hold: wrong show ledger."}
    keys = [award]
    if scope in SCOPES[1:]:
        keys.append(binding["exhibit"])
    if scope == SCOPES[-1]:
        keys.append(binding["show"])
    groups = register[kind]
    links = sorted({link for key in keys for link in groups[key]})
    return {"total": len(links), "links": ", ".join(links) if links else "none"}


def _cases(rng, count):
    for award in rng.sample(tuple(AWARDS), count):
        binding = AWARDS[award]
        show = binding["show"]
        kind, scope = rng.choice(KINDS), rng.choice(SCOPES)
        observed = _count(award, SHOWS[show]["ledger"], kind, scope)["total"]
        comparison = (
            "matches" if observed == ARCHIVE[award, kind, scope] else "differs from"
        )
        yield {
            "award": award,
            "show": show,
            "kind": kind,
            "scope": scope,
            "comparison": comparison,
        }


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


AWARD = Parameter(("award", "award_id"))
SHOW = Parameter(("show", "show_id"))
KIND = Parameter(("kind", "link_class"))
SCOPE = Parameter(("scope", "inclusion_scope"))
FIND = Call("award", save_as="binding", award="{award}")
INDEX = Call("index", save_as="candidates", show="{show}")
DIRECT = Call("ledger", save_as="register", show="{show}", kind="{kind}")
LINKED = Call("ledger", save_as="register", show="{binding.show}", kind="{kind}")
SAVED = Call(
    "saved", save_as="archive", award="{award}", kind="{kind}", scope="{scope}"
)
COUNT = Call(
    "count",
    save_as="fresh",
    award="{binding.award}",
    ledger="{register.ledger}",
    kind="{kind}",
    scope="{scope}",
)
SCOPE_DESCRIPTION = "Scope: award only; award and exhibit; or award, exhibit and show."

SCHEMA = Schema(
    "pottery_show_acknowledgment_shared_support_allocation",
    (
        Tool(
            "award",
            ("read_award_scope_binding", "lookup_award_exhibit"),
            (
                "Find the exhibit and show for an exact award ID.",
                "Read an award's scope mapping, not its link count.",
            ),
            (AWARD,),
        ),
        Tool(
            "index",
            ("list_show_award_ids", "show_prize_index"),
            (
                "List award IDs and titles for a show.",
                "Find lookalike award titles and their distinct IDs.",
            ),
            (SHOW,),
        ),
        Tool(
            "ledger",
            ("read_scoped_link_register", "show_grant_links"),
            (
                "Read raw support or acknowledgment link IDs by target.",
                "Read a show's grant register by link class; repeats remain.",
            ),
            (SHOW, KIND),
        ),
        Tool(
            "saved",
            ("read_saved_link_tally", "archived_grant_count"),
            (
                f"Read a saved tally, without recounting. {SCOPE_DESCRIPTION}",
                f"Look up an archived count by award and link class. {SCOPE_DESCRIPTION}",
            ),
            (AWARD, KIND, SCOPE),
        ),
        Tool(
            "count",
            ("count_unique_scoped_links", "tally_award_grant_links"),
            (
                f"Deduplicate exact-award and included ancestor links. {SCOPE_DESCRIPTION}",
                f"Count distinct link IDs for an award using its show ledger. {SCOPE_DESCRIPTION}",
            ),
            (AWARD, Parameter(("ledger", "register_ref")), KIND, SCOPE),
        ),
    ),
    (
        _task(
            "binding_lookup",
            (
                "Which exhibit and show contain award {award}? No grant count.",
                "Map the exact award {award} to its exhibit and show.",
                "For award ID {award}, just give me the title and parent scopes.",
            ),
            (FIND,),
            "{binding.title} is in exhibit {binding.exhibit}, show {binding.show}.",
        ),
        _task(
            "missing_award_id",
            (
                "I haven't picked the exact award in {show}. List the IDs; don't count links yet.",
                "The award titles in {show} may repeat. Show the award IDs so I can choose a target.",
                "Before we allocate credits for {show}, pull its award list with IDs. No tally yet.",
            ),
            (INDEX,),
            "Award choices: {candidates.awards}. No award tally made.",
        ),
        _task(
            "raw_register",
            (
                "Read the raw {kind} register for {show}; preserve repeated IDs under each target.",
                "Show the {kind} entries by target for {show}, not a deduplicated tally.",
                "Look up {show}'s {kind} links, with the original target buckets and repeats.",
            ),
            (DIRECT,),
            "Register {register.ledger}; nonempty target buckets: {register.links_by_target}.",
        ),
        _task(
            "archived_tally",
            (
                "For {award}, what was the saved {kind} tally with scope '{scope}'? Don't recount.",
                "Read the prior count for {award}: {kind} links, scope '{scope}'.",
                "Show only the historical {kind} total on {award} for '{scope}'.",
            ),
            (SAVED,),
            "Saved tally: {archive.total}.",
        ),
        _task(
            "calculate",
            (
                "Count distinct {kind} links for {award} using scope '{scope}'. Don't count the same link twice.",
                "Give me a fresh deduplicated {kind} count for exact award {award}, scope '{scope}'.",
                "For {award}, tally unique {kind} links under '{scope}'. Use the mapped exhibit and show only if included.",
            ),
            (FIND, LINKED, COUNT),
            "{fresh.total} unique links: {fresh.links}.",
        ),
        _task(
            "audit",
            (
                "Audit {award}'s saved {kind} total for '{scope}' against a fresh unique link count.",
                "Does the old {kind} tally on {award} for '{scope}' match the grant register? Don't revise it.",
                "Compare the archive and a new deduplicated count for {award}: {kind}, scope '{scope}'.",
            ),
            (SAVED, FIND, LINKED, COUNT),
            "The saved tally of {archive.total} {comparison} the fresh count of {fresh.total}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("award", _award),
        ("index", _index),
        ("ledger", _ledger),
        ("saved", _saved),
        ("count", _count),
    )
}
