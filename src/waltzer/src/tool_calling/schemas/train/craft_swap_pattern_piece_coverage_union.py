"""Offline coverage of sewing-pattern tracings and a separately made checklist."""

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


def _pack(items):
    return ",".join(sorted(items)) or "-"


def _items(text):
    return set() if text == "-" else set(text.split(","))


def _bounds(tracings):
    definite, possible = set(), set()
    for tracing in tracings.split(","):
        choices = set(tracing.split("|"))
        possible.update(choices - {"?"})
        if len(choices) == 1 and "?" not in choices:
            definite.update(choices)
    return definite, possible


def _union(tracings):
    definite, possible = _bounds(tracings)
    alternatives = []
    for tracing in tracings.split(","):
        choices = {
            choice if choice not in definite else "?" for choice in tracing.split("|")
        }
        if len(choices) > 1:
            alternatives.append("|".join(sorted(choices)))
    return {
        "confirmed": _pack(definite),
        "uncertain": _pack(possible - definite),
        "options": ";".join(alternatives) or "-",
    }


def _view(tracings, view):
    definite, possible = _bounds(tracings)
    return {
        "confirmed": _pack(x for x in definite if x.endswith("/" + view)),
        "uncertain": _pack(x for x in possible - definite if x.endswith("/" + view)),
    }


def _identity(tracings, combo):
    definite, possible = _bounds(tracings)
    return {
        "identity": "confirmed"
        if combo in definite
        else "possible only"
        if combo in possible
        else "absent"
    }


def _checklist(checklist):
    return {
        "unique": _pack(_items(checklist)),
        "repeats": len(checklist.split(",")) - len(_items(checklist)),
    }


def _compare(confirmed, options, checklist):
    known, expected = _items(confirmed), _items(checklist)
    groups = (
        [group.split("|") for group in options.split(";")] if options != "-" else []
    )
    maybe = {choice for group in groups for choice in group} - {"?"}
    missing, extra = expected - known - maybe, known - expected
    if missing or extra:
        status = "different"
    else:
        worlds = {frozenset(known)}
        for group in groups:
            worlds = {
                world if choice == "?" else world | {choice}
                for world in worlds
                for choice in group
                if choice == "?" or choice in expected
            }
        status = (
            "no simultaneous match"
            if frozenset(expected) not in worlds
            else "unresolved"
            if groups
            else "match"
        )
    return {
        "status": status,
        "missing": _pack(missing),
        "extra": _pack(extra),
        "undecided": _pack(maybe),
    }


def _cases(rng, count):
    for _ in range(count):
        piece, other = rng.sample(
            ("cuff", "yoke", "gusset", "collar", "facing", "pocket"), 2
        )
        small, large = rng.choice((("S", "M"), ("8", "10"), ("12", "14")))
        one, two = rng.sample(("day", "evening", "short", "long"), 2)
        a, b, c, d = (
            f"{p}/{s}/{v}"
            for p, s, v in (
                (piece, small, one),
                (piece, large, one),
                (other, small, two),
                (other, large, two),
            )
        )
        marks = [
            a,
            a,
            rng.choice((b, f"{a}|{b}")),
            rng.choice((c, f"{c}|{d}", f"{c}|?")),
        ]
        sheet = rng.choice(
            ([a, b, c], [a, c], [a, b, d], [a, b, c, c], [a], [a, b, c, d])
        )[:]
        rng.shuffle(marks)
        rng.shuffle(sheet)
        yield {
            "tracings": ",".join(marks),
            "checklist": ",".join(sheet),
            "view": rng.choice((one, two)),
            "combo": rng.choice((a, b, c, d)),
        }


TRACINGS = "Tracings {tracings} are piece/size/view; '|' separates alternative IDs and ? means no identified match."
UNION = Call("union", tracings="{tracings}")


def _task(id, prompts, calls, reply):
    return Task(id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "craft_swap_pattern_piece_coverage_union",
    (
        Tool(
            "union",
            ("union_tracings", "merge_coverage"),
            (
                "Deduplicate tracing IDs into confirmed and possible coverage.",
                "Combine piece/size/view tracings without promoting alternatives.",
            ),
            (Parameter(("tracings", "marks")),),
        ),
        Tool(
            "view",
            ("coverage_for_view", "slice_tracings"),
            (
                "Find confirmed and possible coverage for one view.",
                "Filter tracing coverage to a single view.",
            ),
            (Parameter(("tracings", "marks")), Parameter(("view", "style"))),
        ),
        Tool(
            "identity",
            ("trace_for_combo", "qualify_piece_id"),
            (
                "Classify evidence for one whole piece/size/view ID.",
                "Check whether a specific tracing identity is definite, possible or absent.",
            ),
            (Parameter(("tracings", "marks")), Parameter(("combo", "piece_size_view"))),
        ),
        Tool(
            "checklist",
            ("inspect_cut_checklist", "dedupe_cut_sheet"),
            (
                "List unique checklist IDs and count repeats, ignoring tracings.",
                "Summarize duplicate entries on the cut checklist.",
            ),
            (Parameter(("checklist", "cut_sheet")),),
        ),
        Tool(
            "compare",
            ("compare_cut_coverage", "reconcile_cut_sheet"),
            (
                "Compare confirmed IDs and alternative groups with an independent checklist.",
                "Check whether a cut sheet can match the union without counting alternative IDs together.",
            ),
            (
                Parameter(("confirmed", "known")),
                Parameter(("options", "alternative_groups")),
                Parameter(("checklist", "cut_sheet")),
            ),
        ),
    ),
    (
        _task(
            "all_coverage",
            (
                TRACINGS
                + " What have I traced across all sizes and views, counting overlap once?",
                "Give me the full coverage union with possible IDs separate. "
                + TRACINGS,
                TRACINGS
                + " Which distinct combinations are covered for sure, and which are only candidates?",
            ),
            (UNION,),
            "Confirmed: {result.confirmed}. Possible only: {result.uncertain}.",
        ),
        _task(
            "single_view",
            (
                TRACINGS + " Show coverage for {view} only.",
                "I'm sorting the {view} envelope. Which IDs for that view are confirmed or possible? "
                + TRACINGS,
                TRACINGS
                + " Filter the coverage to view {view}, keeping the doubtful matches separate.",
            ),
            (Call("view", tracings="{tracings}", view="{view}"),),
            "For {view}, confirmed: {result.confirmed}; possible only: {result.uncertain}.",
        ),
        _task(
            "one_identity",
            (
                TRACINGS
                + " Can I mark {combo} complete? Only if a tracing confirms it; just tell me what the evidence says.",
                "Before I tick {combo}, tell me whether it is confirmed, possible, or missing. "
                + TRACINGS,
                TRACINGS + " Is {combo} definitely covered? Don't change my checklist.",
            ),
            (Call("identity", tracings="{tracings}", combo="{combo}"),),
            "{combo}: {result.identity}. No checklist entries changed.",
        ),
        _task(
            "checklist_repeats",
            (
                "Ignore the tracings. My hand checklist is {checklist}. List unique IDs and count repeated entries.",
                "How many entries in {checklist} are repeats, and what stays if I deduplicate?",
                "Audit only this piece/size/view checklist for duplicates: {checklist}. Give the unique set and repeat count.",
            ),
            (Call("checklist", checklist="{checklist}"),),
            "Unique: {result.unique}. Repeated entries: {result.repeats}.",
        ),
        _task(
            "verify_coverage",
            (
                TRACINGS
                + " Compare their union against a separate hand checklist: {checklist}.",
                "I wrote {checklist} before opening the tracing envelope. Do the tracings agree? "
                + TRACINGS,
                TRACINGS
                + " Check these against {checklist}, my independent cut list. Flag differences and uncertainty.",
            ),
            (
                UNION,
                Call(
                    "compare",
                    confirmed="{result.confirmed}",
                    options="{result.options}",
                    checklist="{checklist}",
                    save_as="comparison",
                ),
            ),
            "Coverage {comparison.status}. Missing: {comparison.missing}; extra: {comparison.extra}; undecided: {comparison.undecided}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("union", _union),
        ("view", _view),
        ("identity", _identity),
        ("checklist", _checklist),
        ("compare", _compare),
    )
}
