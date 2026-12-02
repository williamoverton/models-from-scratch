"""Count printed entries, composition identities, and documented plays separately."""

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
    "Alder Reel",
    "Rain at Dusk",
    "Paper Lantern",
    "Low Bridge",
    "Copper Moon",
    "Winter Quay",
    "Orchard Air",
    "Blue Finch",
    "Salt Wind",
    "Late Ferry",
)


def _leaves(node):
    if isinstance(node, str):
        yield node
    else:
        for child in node:
            yield from _leaves(child)


def _notation(node):
    if isinstance(node, str):
        return node
    return "[" + ", ".join(map(_notation, node)) + "]"


def _fixtures():
    rng = Random(87362)
    programmes, logs = {}, {}
    programme_refs, log_refs = (rng.sample(range(10000, 99999), 480) for _ in range(2))
    for programme_ref, log_ref in zip(programme_refs, log_refs, strict=True):
        programme, log = f"M{programme_ref}", f"L{log_ref}"
        titles = rng.sample(_TITLES, rng.randint(3, 5))
        outer, inner, tail = titles[0], tuple(titles[1:-1]), titles[-1]
        reprise_is_printed = rng.choice((True, False))
        tree = (
            (outer, (*inner, outer), tail)
            if reprise_is_printed
            else (outer, (*inner, tail))
        )
        if rng.choice((True, False)):
            tree = (tree[0], (tree[1], *tree[2:]))
        leaves = tuple(_leaves(tree))
        printed = len(leaves)
        if reprise_is_printed:
            extra = 0
            evidence = f"{outer} has a second printed entry; there is no additional margin-only play."
        else:
            extra = rng.choice((0, 1, None))
            evidence = {
                0: f"{outer}: 'reprise' refers to a heading, not another play.",
                1: f"{outer}: margin confirms one extra play, not printed as an entry.",
                None: f"{outer}: margin says only 'reprise?' without confirmation.",
            }[extra]
        programmes[programme] = (tree, printed, len(set(leaves)), evidence, extra, log)
        # The stage log is a separate record of the evening, not another traversal of the print tree.
        # It can include an unlisted play or omit a planned one.
        logs[log] = rng.choice(
            (printed - 1, printed, printed, printed + 1, printed + 2)
        )
    return programmes, logs


_PROGRAMMES, _LOGS = _fixtures()


def _entries(programme):
    tree, printed, *_ = _PROGRAMMES[programme]
    return {"outline": _notation(tree), "entries": printed}


def _identities(programme):
    tree, _, distinct, *_ = _PROGRAMMES[programme]
    return {
        "compositions": "; ".join(dict.fromkeys(_leaves(tree))),
        "distinct": distinct,
    }


def _note(programme):
    return {"note": _PROGRAMMES[programme][3]}


def _occurrences(programme):
    _, printed, _, note, extra, log = _PROGRAMMES[programme]
    return {
        "printed": printed,
        "note": note,
        "confirmed": printed + (extra or 0),
        "scope": "minimum; possible additional play"
        if extra is None
        else "exact in the programme record",
        "log": log,
    }


def _log(log):
    return {"observed": _LOGS[log]}


def _cases(rng, count):
    for programme in rng.sample(tuple(_PROGRAMMES), count):
        _, printed, _, _, extra, log = _PROGRAMMES[programme]
        confirmed = printed + (extra or 0)
        observed = _LOGS[log]
        if extra is None:
            if observed < confirmed or observed > confirmed + 1:
                comparison = "The log is outside the range supported by the programme."
            else:
                comparison = "The log fits the possible range; the programme alone does not settle the reprise."
        else:
            comparison = (
                "The totals match." if observed == confirmed else "The totals differ."
            )
        yield {"programme": programme, "log": log, "comparison": comparison}


def _tool(key, alias, descriptions, parameter=("programme", "medley_ref")):
    return Tool(key, (key, alias), descriptions, (Parameter(parameter),))


def _task(key, prompts, tool, answer, field="programme"):
    return Task(
        key,
        (
            (
                User(prompts),
                Call(tool, **{field: "{" + field + "}"}),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    "folk_dance_programme_medley_item_count",
    (
        _tool(
            "count_entries",
            "medley_print_tally",
            ("Count printed leaves.", "Tally entries across nested medleys."),
        ),
        _tool(
            "list_compositions",
            "medley_title_register",
            ("Deduplicate compositions.", "List distinct works in a medley."),
        ),
        _tool(
            "read_reprise_note",
            "reprise_margin",
            ("Read the reprise annotation.", "Open the programme's reprise evidence."),
        ),
        _tool(
            "count_documented",
            "documented_play_total",
            (
                "Count plays supported by programme evidence.",
                "Tally printed and confirmed extra plays.",
            ),
        ),
        _tool(
            "read_stage_log",
            "stage_play_count",
            ("Read the independent stage tally.", "Get the logged number of plays."),
            ("log", "stage_ref"),
        ),
    ),
    (
        _task(
            "printed",
            (
                "How many printed entries are in {programme}, including nested ones?",
                "Count leaf entries only in programme {programme}.",
                "For {programme}, count each printed item, even a repeated title; don't count containers.",
            ),
            "count_entries",
            "There are {result.entries} printed entries, counting leaves rather than medley headings.",
        ),
        _task(
            "distinct",
            (
                "How many different works are in {programme}?",
                "For {programme}, give me the distinct compositions, not the number of entries.",
                "List the works in {programme} once each and give their count.",
            ),
            "list_compositions",
            "{result.distinct} distinct compositions: {result.compositions}.",
        ),
        _task(
            "annotation",
            (
                "What does the reprise annotation say in {programme}? Don't amend the tally.",
                "Before I edit {programme}, show me just the recorded reprise note.",
                "Read back the actual reprise evidence in {programme}; leave the count untouched.",
            ),
            "read_reprise_note",
            "The annotation says: {result.note} No count was changed.",
        ),
        _task(
            "documented",
            (
                "How many plays does {programme} document, counting only supported reprises?",
                "Give me the play count from {programme} itself; flag any uncertainty.",
                "For {programme}, count documented performances rather than distinct works or printed items.",
            ),
            "count_documented",
            "{result.confirmed} documented plays ({result.scope}). {result.note}",
        ),
        _task(
            "observed",
            (
                "How many plays did the stage crew record in {log}?",
                "Use stage log {log} for the play tally, not the printed medley.",
                "Give me the observed total from stage record {log}.",
            ),
            "read_stage_log",
            "The stage log recorded {result.observed} plays.",
            field="log",
        ),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Check the documented play count for {programme} against its linked stage log.",
                            "Compare {programme}'s play total with the crew's independent tally.",
                            "For {programme}, establish the programme count then check it against the stage record.",
                        )
                    ),
                    Call("count_documented", programme="{programme}"),
                    Call("read_stage_log", save_as="stage", log="{result.log}"),
                    Assistant(
                        (
                            "Programme: {result.confirmed} ({result.scope}). Stage: {stage.observed}. {comparison}",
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
    "count_entries": (direct_case, _entries),
    "list_compositions": (direct_case, _identities),
    "read_reprise_note": (direct_case, _note),
    "count_documented": (direct_case, _occurrences),
    "read_stage_log": (direct_case, _log),
}
