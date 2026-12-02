"""Resolve fictional specimen aliases from typed links and accession evidence."""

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


def _tables():
    rng = Random(7649)
    identifiers = rng.sample(range(1000, 9999), 800 * 5)
    slips = rng.sample(range(1000, 9999), 800)
    for i, slip in enumerate(slips):
        branch = i % 4
        a, b, c, d, e = (f"N{n}" for n in identifiers[5 * i : 5 * i + 5])
        identity = ((b, c),) if branch == 3 else ((a, b), (b, c))
        similarity = ((a, d), (d, e), (b, d))
        negative = ((a, c), (c, e)) if branch == 1 else ((b, e),)
        # Independent accession tags group by specimen, not by registry link.
        accession = (a,) if branch == 3 else (a, b, e) if branch == 2 else (a, b, c)
        former = rng.choice(((a, d), (a, b), (a, c, d)))
        anchor = a if branch == 3 else rng.choice((a, b, c))
        yield anchor, (f"C{slip}", identity, similarity, negative, accession, former)


_GRAPHS = dict(_tables())
_ACCESSIONS = {slip: accession for slip, _, _, _, accession, _ in _GRAPHS.values()}


def _format_members(members):
    return "+".join(sorted(members))


def _format_edges(edges):
    return ", ".join("/".join(sorted(edge)) for edge in sorted(edges)) or "none"


def _links(alias):
    _, identity, similarity, negative, _, _ = _GRAPHS[alias]
    return {
        "identity": _format_edges(identity),
        "similarity": _format_edges(similarity),
        "negative": _format_edges(negative),
    }


def _group(alias):
    slip, identity, _, negative, _, _ = _GRAPHS[alias]
    members = {alias}
    while True:
        expanded = members.union(
            *(edge for edge in identity if members.intersection(edge))
        )
        if expanded == members:
            break
        members = expanded
    conflicts = [edge for edge in negative if members.issuperset(edge)]
    return {
        "members": _format_members(members),
        "conflicts": _format_edges(conflicts),
        "slip": slip,
    }


def _accession(slip):
    return {"members": _format_members(_ACCESSIONS[slip])}


def _save(alias, members):
    submitted = members.split("+")
    names = set(submitted)
    if len(names) < 2 or len(names) != len(submitted) or "" in names:
        return {"status": "not stored"}
    canonical = _format_members(names)
    group = _group(alias)
    if (
        group["members"] != canonical
        or group["conflicts"] != "none"
        or _accession(group["slip"])["members"] != canonical
    ):
        return {"status": "not stored"}
    return {"status": "stored"}


def _history(alias):
    return {"withdrawn": _format_members(_GRAPHS[alias][-1])}


def _cases(rng, count, *, outcome=None):
    pool = []
    for alias, (slip, *_) in _GRAPHS.items():
        group = _group(alias)
        if group["conflicts"] != "none":
            branch = "conflict"
        elif "+" not in group["members"]:
            branch = "singleton"
        else:
            branch = (
                "agrees"
                if _accession(slip)["members"] == group["members"]
                else "differs"
            )
        if outcome is None or branch == outcome:
            pool.append({"alias": alias, "slip": slip})
    return rng.sample(pool, count)


ALIAS = Parameter(("alias", "anchor_name"))
SLIP = Parameter(("slip", "accession_ref"))
GROUP = Call("group", alias="{alias}", save_as="group")
CHECK = Call("accession", slip="{group.slip}", save_as="check")
CONFIRM = User(
    (
        "Store {alias}'s identity-link group only if it's non-singleton, has no internal negative link, and matches the independent accession list.",
        "Save the alias group for {alias} only if it contains multiple names, no members are linked as distinct, and the accession slip agrees.",
        "For {alias}, file an identity group of two or more only if there are no internal contradictions and the separate accession roster confirms it.",
    )
)

SIMULATIONS = {
    "links": (direct_case, _links),
    "group": (direct_case, _group),
    "accession": (direct_case, _accession),
    "save": (direct_case, _save),
    "history": (direct_case, _history),
}

SCHEMA = Schema(
    "glaze_registry_alias_nontransitive_evidence",
    (
        Tool(
            "links",
            ("alias_link_sheet", "show_edge_types"),
            (
                "List explicit identity, similarity and negative links.",
                "Read typed links as entered, without closure.",
            ),
            (ALIAS,),
        ),
        Tool(
            "group",
            ("identity_component", "group_explicit_aliases"),
            (
                "Follow identity links only; report internal negatives and slip ref.",
                "Find the identity component, conflicts, and accession reference.",
            ),
            (ALIAS,),
        ),
        Tool(
            "accession",
            ("read_accession_aliases", "tag_roster"),
            (
                "Read aliases sharing the independent accession tag.",
                "Get same-specimen names from an accession slip.",
            ),
            (SLIP,),
        ),
        Tool(
            "save",
            ("file_alias_group", "store_identity_names"),
            (
                "Store confirmed aliases as a + list.",
                "File a verified identity group of +-joined names.",
            ),
            (ALIAS, Parameter(("members", "name_set"))),
        ),
        Tool(
            "history",
            ("withdrawn_alias_group", "read_group_history"),
            (
                "Read the withdrawn alias group.",
                "Show past grouping, not current evidence.",
            ),
            (ALIAS,),
        ),
    ),
    (
        Task(
            "view_links",
            (
                (
                    User(
                        (
                            "Read the explicit link sheet around {alias}, including lookalikes and distinct links. Don't group anything.",
                            "Show me the typed edges for {alias} as entered, before following identity chains.",
                            "What does the raw link sheet for {alias} actually say? Separate the three kinds of links.",
                        )
                    ),
                    Call("links", alias="{alias}"),
                    Assistant(
                        (
                            "Identity: {result.identity}; similarity: {result.similarity}; distinct: {result.negative}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "resolve_identity",
            (
                (
                    User(
                        (
                            "Which aliases join {alias} by identity links, and are any members marked distinct? Don't save it.",
                            "For {alias}, follow identity chains, not resemblance. Report any contradictory negative links.",
                            "Show the identity component around {alias}, including internal conflicts, without filing it.",
                        )
                    ),
                    GROUP,
                    Assistant(
                        (
                            "Identity-link component: {group.members}; internal negative links: {group.conflicts}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_accession",
            (
                (
                    User(
                        (
                            "Read slip {slip}; which names share its accession tag?",
                            "Pull the independent accession roster from {slip}, not the link graph.",
                            "Which aliases are listed together on accession slip {slip}?",
                        )
                    ),
                    Call("accession", slip="{slip}"),
                    Assistant(("The accession roster lists {result.members}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_withdrawn",
            (
                (
                    User(
                        (
                            "What alias group for {alias} was withdrawn? Don't recompute it.",
                            "Look up {alias}'s superseded group rather than following current links.",
                            "Read the former grouping for {alias} from the archive only.",
                        )
                    ),
                    Call("history", alias="{alias}"),
                    Assistant(("The withdrawn group was {result.withdrawn}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "save_confirmed",
            (
                (
                    CONFIRM,
                    GROUP,
                    CHECK,
                    Call("save", alias="{alias}", members="{group.members}"),
                    Assistant(
                        (
                            "The links and accession slip agree on {group.members}, with no internal negatives. Group {result.status}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="agrees"),
        ),
        Task(
            "hold_accession_mismatch",
            (
                (
                    CONFIRM,
                    GROUP,
                    CHECK,
                    Assistant(
                        (
                            "Not stored. Identity links give {group.members}, but the independent roster gives {check.members}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="differs"),
        ),
        Task(
            "hold_internal_negative",
            (
                (
                    CONFIRM,
                    GROUP,
                    Assistant(
                        (
                            "Not stored. Identity links connect {group.members}, but {group.conflicts} are explicitly marked distinct.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
        Task(
            "hold_similarity_only",
            (
                (
                    CONFIRM,
                    GROUP,
                    Assistant(
                        (
                            "Not stored: {alias} has no identity-linked partners. Similarity isn't enough to add names.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="singleton"),
        ),
    ),
    offer_all_tools=True,
)
