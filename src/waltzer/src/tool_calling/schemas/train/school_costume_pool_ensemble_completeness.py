"""Find complete costume sets from compatible pieces independently checked on the rack."""

from itertools import product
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


JACKETS = "JKL"
SASHES = "UVW"


def _inventory():
    rng = Random(765987)
    size = 240
    keys = iter(rng.sample(range(1000, 10000), 2 * size))
    shows, inspections, seen = {}, {}, set()
    while len(shows) < size:
        pieces = JACKETS + SASHES
        candidates = ";".join(
            "/".join(
                "".join(sorted(rng.sample(kind, rng.choice((1, 2, 3)))))
                for kind in (JACKETS, SASHES)
            )
            for _ in range(2)
        )
        ready, damaged, missing = [], [], []
        for piece in pieces:
            rng.choices((ready, damaged, missing), weights=(7, 2, 1))[0].append(piece)
        listed = "".join(
            piece for piece in pieces if (piece in ready) != (rng.random() < 0.14)
        )
        condition = tuple("".join(group) or "-" for group in (ready, damaged, missing))
        evidence = (candidates, listed, condition)
        if evidence in seen:
            continue
        seen.add(evidence)
        show, rack = f"E{next(keys)}", f"R{next(keys)}"
        shows[show] = (candidates, rack, listed or "-")
        inspections[rack] = condition
    return shows, inspections


SHOWS, INSPECTIONS = _inventory()


def _roster(show):
    choices, rack, _ = SHOWS[show]
    return {"choices": choices, "rack": rack}


def _catalog(show):
    _, rack, listed = SHOWS[show]
    return {"listed": listed, "rack": rack}


def _inspect(rack):
    ready, damaged, missing = INSPECTIONS[rack]
    return {"ready": ready, "damaged": damaged, "not_seen": missing}


def _compare(listed, ready):
    logged, verified = set(listed) - {"-"}, set(ready) - {"-"}
    if logged == verified:
        return {"finding": "the ready lists agree"}
    return {
        "finding": f"paper only: {''.join(sorted(logged - verified)) or 'none'}; "
        f"rack only: {''.join(sorted(verified - logged)) or 'none'}"
    }


def _ensembles(choices, ready):
    options = []
    for role in choices.split(";"):
        jackets, sashes = role.split("/")
        options.append(
            [""]
            + [
                jacket + sash
                for jacket, sash in product(jackets, sashes)
                if jacket in ready and sash in ready
            ]
        )
    best = -1
    winners = []
    for a, b in product(*options):
        if set(a).intersection(b):
            continue
        complete = bool(a) + bool(b)
        if complete > best:
            best = complete
            winners.clear()
        if complete == best:
            winners.append(f"A {a or 'none'}, B {b or 'none'}")
    return {
        "complete": best,
        "option_count": len(winners),
        "examples": "; or ".join(winners[:2]),
    }


def _cases(rng, count):
    for show in rng.sample(tuple(SHOWS), count):
        yield {"show": show, "rack": SHOWS[show][1]}


SHOW = Parameter(("show", "production"))
RACK = Parameter(("rack", "inspection_card"))
ROSTER = Call("roster", show="{show}", save_as="roles")
CATALOG = Call("catalog", show="{show}", save_as="paper")

SCHEMA = Schema(
    id="school_costume_pool_ensemble_completeness",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("read_ensemble_choices", "get_role_compatibility"),
            (
                "Read role A;B choices (jacket codes/sash codes) and the linked rack card.",
                "Get candidate jackets and sashes for each role, A then B, plus the inspection key.",
            ),
            (SHOW,),
        ),
        Tool(
            "catalog",
            ("read_wardrobe_availability", "view_costume_catalog"),
            (
                "Read stock marked ready on paper and find its rack reference.",
                "View the printed ready list and linked inspection card.",
            ),
            (SHOW,),
        ),
        Tool(
            "inspect",
            ("read_rack_inspection", "get_condition_check"),
            (
                "Read which rack pieces passed inspection, were damaged, or were not seen.",
                "Look up physically cleared, damaged and unseen pieces on a rack card.",
            ),
            (RACK,),
        ),
        Tool(
            "compare",
            ("compare_ready_lists", "reconcile_costume_stock"),
            (
                "Compare paper-listed and physically cleared piece codes, using '-' for none.",
                "Report which ready codes appear only on paper or only on the rack.",
            ),
            (Parameter(("listed", "paper_codes")), Parameter(("ready", "rack_codes"))),
        ),
        Tool(
            "solve",
            ("plan_complete_ensembles", "maximize_costume_sets"),
            (
                "Maximize complete non-overlapping sets from A;B jacket/sash choices and ready codes.",
                "Find best draft role combinations from jacket/sash; jacket/sash candidates and cleared codes.",
            ),
            (
                Parameter(("choices", "role_candidates")),
                Parameter(("ready", "cleared_codes")),
            ),
        ),
    ),
    tasks=(
        Task(
            "plan",
            (
                (
                    User(
                        (
                            "Maximize complete costumes for both roles in {show}: one jacket and one sash each, no shared piece, and only rack-cleared items. Show up to two best options; don't reserve them.",
                            "For {show}, use the role choices and physical condition check to fit as many whole outfits as possible. Show up to two alternatives. No double-use, damage, unseen items or holds.",
                            "Draft up to two best ensemble plans for {show}, keeping all other options open. Each complete role needs a jacket and sash, using each checked-ready piece at most once. Don't book anything.",
                        )
                    ),
                    ROSTER,
                    Call("inspect", rack="{roles.rack}", save_as="rack_check"),
                    Call(
                        "solve", choices="{roles.choices}", ready="{rack_check.ready}"
                    ),
                    Assistant(
                        (
                            "At most {result.complete}/2 complete roles ({result.option_count} best options): {result.examples}. No reservations.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "choices",
            (
                (
                    User(
                        (
                            "Which jackets and sashes can each role use in {show}? Just read the compatibility list.",
                            "For {show}, give me the jacket and sash alternatives by role, regardless of stock.",
                            "Read the role choices in {show} without choosing an outfit or checking condition.",
                        )
                    ),
                    ROSTER,
                    Assistant(
                        ("Role A then B (jacket codes/sash codes): {roles.choices}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "condition",
            (
                (
                    User(
                        (
                            "Which pieces passed inspection, were damaged or weren't seen on rack card {rack}?",
                            "Check the actual condition entries on {rack}, not the printed list.",
                            "Read the physical rack check {rack}; I only need its three condition groups.",
                        )
                    ),
                    Call("inspect", rack="{rack}"),
                    Assistant(
                        (
                            "Rack check: ready {result.ready}, damaged {result.damaged}, not seen {result.not_seen} ('-' means none).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "catalog",
            (
                (
                    User(
                        (
                            "Which codes are marked ready on {show}'s printed stock list? Don't verify in person.",
                            "For {show}, transcribe the paper-ready pieces only.",
                            "Read the listed ready stock for {show}, not rack condition or role suitability.",
                        )
                    ),
                    CATALOG,
                    Assistant(
                        (
                            "Paper lists these ready codes: {paper.listed} ('-' means none).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Does {show}'s paper-ready list agree with the linked rack check? Report differences; no holds yet.",
                            "Check {show}'s listed availability against what actually passed inspection. Leave every piece unreserved.",
                            "Compare the paper and linked physical ready lists for {show} before we decide anything. Don't reserve costumes.",
                        )
                    ),
                    CATALOG,
                    Call("inspect", rack="{paper.rack}", save_as="rack_check"),
                    Call(
                        "compare", listed="{paper.listed}", ready="{rack_check.ready}"
                    ),
                    Assistant(
                        ("Ready-list check: {result.finding}. Nothing reserved.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "role_unspecified",
            (
                (
                    User(
                        (
                            "Read the cleared pieces on rack card {rack}. Hold a complete outfit only if you can tell it suits the role; I don't have the role requirements.",
                            "Which pieces passed on {rack}? Can you put together and reserve a costume with no role spec?",
                            "Look up the ready items on {rack}. A hold needs a complete role outfit, but the compatible pieces haven't been specified yet.",
                        )
                    ),
                    Call("inspect", rack="{rack}"),
                    Assistant(
                        (
                            "Rack-cleared pieces: {result.ready} ('-' means none). That doesn't establish a complete role outfit without the role's requirements. Nothing reserved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "roster": (direct_case, _roster),
    "catalog": (direct_case, _catalog),
    "inspect": (direct_case, _inspect),
    "compare": (direct_case, _compare),
    "solve": (direct_case, _ensembles),
}
