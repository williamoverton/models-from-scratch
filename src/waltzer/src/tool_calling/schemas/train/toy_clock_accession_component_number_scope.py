"""Reconcile component suffixes within a toy-clock accession, not its display."""

from functools import partial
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


_SUFFIXES = ("a", "b", "c", "d", "e", "f", "g", "h")
_PROPS = ("riser", "mirror", "plinth", "label block", "backdrop", "felt mat")


def _records():
    rng = random.Random(4928)
    refs = rng.sample(range(10000, 99999), 2400)
    for ref in refs:
        scope = sorted(rng.sample(_SUFFIXES, rng.randint(2, 4)))
        tray = scope.copy()
        index = rng.randrange(len(tray))
        mode = rng.randrange(4)
        if mode == 1:
            tray[index] = "?"
        elif mode == 2:
            tray[index] = rng.choice(
                tuple(suffix for suffix in _SUFFIXES if suffix not in scope)
            )
        elif mode == 3:
            tray.pop(index)
        props = sorted(rng.sample(_PROPS, rng.randint(0, 3)))
        yield f"TC{ref}", (scope, sorted(tray), props, rng.randint(1, 5))


_CLOCKS = dict(_records())


def _scope(clock):
    scope = _CLOCKS[clock][0]
    return {"suffixes": " ".join(scope), "count": str(len(scope))}


def _tray(clock):
    tray, props = _CLOCKS[clock][1:3]
    return {"marks": " ".join(tray), "props": ", ".join(props) or "none"}


def _props(clock):
    props = _CLOCKS[clock][2]
    return {"items": ", ".join(props) or "none", "count": len(props)}


def _card(clock):
    return {"count": _CLOCKS[clock][3]}


def _file(clock, count):
    scope, tray, _, _ = _CLOCKS[clock]
    if scope != tray or count != str(len(scope)):
        return "Count not filed: tray and registered scope must match."
    return f"Filed {count} accessioned components; display props excluded."


def _cases(rng, count, *, route=None):
    pool = []
    for clock, (scope, tray, _, _) in _CLOCKS.items():
        branch = "unclear" if "?" in tray else "file" if scope == tray else "mismatch"
        if route is None or route == branch:
            pool.append({"clock": clock})
    return rng.sample(pool, count)


CLOCK = Parameter(("clock", "accession"))
COUNT = Parameter(("count", "component_total"))
SCOPE = Call("scope", clock="{clock}", save_as="scope")
TRAY = Call("tray", clock="{clock}", save_as="tray")
REVIEW = User(
    (
        "For {clock}, file the accessioned component count only if the tray suffixes exactly match the registered scope and are all readable. Ignore display props.",
        "Reconcile {clock}'s registered suffixes with the tray. Record the count only on a clear exact match; don't count props or guess a suffix.",
        "Check the scope register and tray for {clock}. File the number of separately accessioned parts only if every suffix reads clearly and the lists match. Exclude props.",
    )
)


def _review(route):
    steps = (REVIEW, SCOPE, TRAY)
    if route == "unclear":
        return (
            *steps,
            Assistant(
                ("The tray has an unreadable suffix ({tray.marks}). No count filed.",)
            ),
        )
    if route == "mismatch":
        return (
            *steps,
            Assistant(
                (
                    "Register: {scope.suffixes}; tray: {tray.marks}. They differ, so no count was filed.",
                )
            ),
        )
    return (
        *steps,
        Call("file", clock="{clock}", count="{scope.count}"),
        Assistant(("{result}",)),
    )


SIMULATIONS = {
    "scope": (direct_case, _scope),
    "tray": (direct_case, _tray),
    "props": (direct_case, _props),
    "card": (direct_case, _card),
    "file": (direct_case, _file),
}

SCHEMA = Schema(
    id="toy_clock_accession_component_number_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "scope",
            ("read_suffix_register", "accessioned_scope"),
            (
                "List registered component suffixes and their count.",
                "Read which suffixes are separately accessioned.",
            ),
            (CLOCK,),
        ),
        Tool(
            "tray",
            ("read_tray_marks", "inspect_clock_tray"),
            (
                "Read observed suffixes (? if unclear) and separate props.",
                "Get the tray observations, including illegible marks and props.",
            ),
            (CLOCK,),
        ),
        Tool(
            "props",
            ("list_display_props", "display_fittings"),
            (
                "List and count display props, excluding clock parts.",
                "Read the display-only items from the tray log.",
            ),
            (CLOCK,),
        ),
        Tool(
            "card",
            ("read_component_count", "stored_part_total"),
            (
                "Read the existing catalog count without reconciliation.",
                "Show the count currently filed on the component card.",
            ),
            (CLOCK,),
        ),
        Tool(
            "file",
            ("file_component_count", "save_accessioned_total"),
            (
                "File a reconciled component count, excluding props.",
                "Record the verified number of accessioned components.",
            ),
            (CLOCK, COUNT),
        ),
    ),
    tasks=(
        *(
            Task(route, (_review(route),), partial(_cases, route=route))
            for route in ("file", "unclear", "mismatch")
        ),
        Task(
            "read_scope",
            (
                (
                    User(
                        (
                            "Which suffixes are separately accessioned under {clock}, according to the register?",
                            "Give me the registered suffix list and its count for {clock}; no tray check.",
                            "Look up {clock}'s official component scope, not what's on display.",
                        )
                    ),
                    SCOPE,
                    Assistant(
                        (
                            "Registered suffixes: {scope.suffixes} ({scope.count} components).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_tray",
            (
                (
                    User(
                        (
                            "What marks are visible in the tray for {clock}? Include unclear ones and list props separately.",
                            "Show the tray observation for {clock}, preserving unreadable suffixes.",
                            "Read what's physically logged in {clock}'s tray, not the register.",
                        )
                    ),
                    TRAY,
                    Assistant(
                        (
                            "Observed suffixes: {tray.marks}; props: {tray.props}. A ? means unreadable.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_props",
            (
                (
                    User(
                        (
                            "How many display props are logged for {clock}, and what are they? No clock parts.",
                            "List the display-only fittings for {clock} and their total.",
                            "For {clock}, count the props alone, not accessioned components.",
                        )
                    ),
                    Call("props", clock="{clock}"),
                    Assistant(("Display props ({result.count}): {result.items}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "What component count is already filed for {clock}? Don't reconcile it.",
                            "Look up the catalog's existing count for {clock}, without inspecting the tray.",
                            "Show what {clock}'s component count card says now. No updates.",
                        )
                    ),
                    Call("card", clock="{clock}"),
                    Assistant(
                        ("The catalog currently lists {result.count} components.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
