"""Count only memberships supported by this edition's independent records."""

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


_MAIN, _ASSOCIATED, _UNKNOWN = "main", "associated", "unlisted"


def _records():
    rng = Random(663971)
    refs = iter(rng.sample(range(0x10000, 0x100000), 3 * 900))
    titles = (
        "Swell",
        "Nettle",
        "Weir",
        "Murmur",
        "Orchard",
        "Refrain",
        "Dawn",
        "Thicket",
        "Spindle",
    )
    for _ in range(900):
        issue, registry, exceptions = (f"{next(refs):05X}" for _ in range(3))
        entries = tuple(rng.sample(titles, rng.choice((3, 3, 4))))
        grid = tuple(
            rng.choice((_MAIN, _MAIN, _ASSOCIATED, _ASSOCIATED, _UNKNOWN))
            for _ in entries
        )
        registered = tuple(
            rng.choice((mark, mark, _MAIN, _ASSOCIATED, _UNKNOWN)) for mark in grid
        )
        rulings = tuple(
            rng.choice(
                (
                    "none",
                    "none",
                    "none",
                    "none",
                    "none",
                    "signed main",
                    "signed associated",
                    "pending main",
                    "two live rulings: main and associated",
                )
            )
            for _ in entries
        )
        sites = tuple(
            rng.choice(("Old Mill", "Gate Room", "Quay Stage", "Roof Hall"))
            for _ in entries
        )
        badges = tuple(
            rng.choice(
                ("festival partner", "festival commission", "guest artist", "no badge")
            )
            for _ in entries
        )
        yield (
            issue,
            registry,
            exceptions,
            entries,
            grid,
            registered,
            rulings,
            sites,
            badges,
        )


_ROWS = tuple(_records())
_ISSUES = {row[0]: row for row in _ROWS}
_REGISTRIES = {row[1]: row for row in _ROWS}
_EXCEPTIONS = {row[2]: row for row in _ROWS}


def _text(entries, values):
    return "; ".join(f"{entry}: {value}" for entry, value in zip(entries, values))


def _grid(issue):
    _, registry, exceptions, entries, marks, _, _, _, _ = _ISSUES[issue]
    return {
        "grid": _text(entries, marks),
        "register_ref": registry,
        "exceptions_ref": exceptions,
    }


def _registry(register):
    _, _, _, entries, _, marks, _, _, _ = _REGISTRIES[register]
    return {"register": _text(entries, marks)}


def _exceptions(docket):
    _, _, _, entries, _, _, rulings, _, _ = _EXCEPTIONS[docket]
    changes = [
        (entry, ruling) for entry, ruling in zip(entries, rulings) if ruling != "none"
    ]
    return {
        "rulings": "; ".join(f"{entry}: {ruling}" for entry, ruling in changes)
        or "none"
    }


def _venues(issue):
    _, _, _, entries, _, _, _, sites, _ = _ISSUES[issue]
    return {"venues": _text(entries, sites)}


def _badges(issue):
    _, _, _, entries, _, _, _, _, badges = _ISSUES[issue]
    return {"badges": _text(entries, badges)}


def _classification(entries, grid, register, rulings):
    categories = {_MAIN: [], _ASSOCIATED: [], "indeterminate": []}
    for entry, printed, registered, ruling in zip(entries, grid, register, rulings):
        if ruling == "signed main":
            categories[_MAIN].append(f"{entry} (signed exception)")
        elif ruling == "signed associated":
            categories[_ASSOCIATED].append(f"{entry} (signed exception)")
        elif ruling.startswith("two live"):
            categories["indeterminate"].append(f"{entry} (competing rulings)")
        elif printed == registered and printed != _UNKNOWN:
            categories[printed].append(entry)
        else:
            reason = (
                "missing evidence"
                if _UNKNOWN in (printed, registered)
                else "grid/register conflict"
            )
            categories["indeterminate"].append(f"{entry} ({reason})")

    def bounds(confirmed, uncertain):
        return (
            str(confirmed) if not uncertain else f"{confirmed}–{confirmed + uncertain}"
        )

    main, associated, unknown = categories.values()
    detail = "; ".join(
        f"{label}: {', '.join(names) or 'none'}" for label, names in categories.items()
    )
    return f"{detail}. Bounds: main {bounds(len(main), len(unknown))}, associated {bounds(len(associated), len(unknown))}."


def _cases(rng, count):
    for issue, registry, docket, entries, grid, registered, rulings, _, _ in rng.sample(
        _ROWS, count
    ):
        yield {
            "issue": issue,
            "register": registry,
            "docket": docket,
            "classification": _classification(entries, grid, registered, rulings),
        }


ISSUE = Parameter(("issue", "programme_edition"))
REGISTER = Parameter(("register", "series_register_ref"))
DOCKET = Parameter(("docket", "exception_ref"))
GRID = Call("grid", issue="{issue}", save_as="printed")

SIMULATIONS = {
    "grid": (direct_case, _grid),
    "registry": (direct_case, _registry),
    "exceptions": (direct_case, _exceptions),
    "venues": (direct_case, _venues),
    "badges": (direct_case, _badges),
}

SCHEMA = Schema(
    id="festival_programme_series_membership_exception",
    offer_all_tools=True,
    tools=(
        Tool(
            "grid",
            ("read_printed_series_grid", "programme_series_marks"),
            (
                "Read printed series marks and links to the register and exception docket.",
                "Get one edition's printed series column and evidence references.",
            ),
            (ISSUE,),
        ),
        Tool(
            "registry",
            ("read_series_register", "series_enrolment_list"),
            (
                "Read the separate series enrolment register.",
                "Get filed membership categories by register reference.",
            ),
            (REGISTER,),
        ),
        Tool(
            "exceptions",
            ("read_series_exception_docket", "series_ruling_notices"),
            (
                "Read signed, pending and conflicting membership exceptions.",
                "Get the current exception records, including unresolved rulings.",
            ),
            (DOCKET,),
        ),
        Tool(
            "venues",
            ("read_programme_venues", "edition_room_list"),
            (
                "List where each entry in an edition takes place.",
                "Get sites or rooms, not series classifications.",
            ),
            (ISSUE,),
        ),
        Tool(
            "badges",
            ("read_programme_badges", "edition_partner_marks"),
            (
                "Read artwork badges such as partner or commission marks.",
                "List displayed sponsorship and artist badges for an edition.",
            ),
            (ISSUE,),
        ),
    ),
    tasks=(
        Task(
            "transcribe_printed_marks",
            (
                (
                    User(
                        (
                            "Transcribe the printed series column for edition {issue}. No corrections or interpretation.",
                            "What series labels appear in the published grid for {issue}?",
                            "Read the programme's main and associated marks as printed for {issue}.",
                        )
                    ),
                    GRID,
                    Assistant(("Printed grid: {printed.grid}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_categories",
            (
                (
                    User(
                        (
                            "What memberships were filed in register {register}, before any exception rulings?",
                            "Please list the recorded categories in series register {register}.",
                            "Read the series enrolments from {register}, not the programme's printed labels.",
                        )
                    ),
                    Call("registry", register="{register}"),
                    Assistant(("Filed register: {result.register}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "see_exceptions",
            (
                (
                    User(
                        (
                            "Read docket {docket} for series exceptions. Include pending and competing rulings.",
                            "Which membership rulings are in {docket}? Don't classify the full edition.",
                            "Show me only the exception records filed under {docket}.",
                        )
                    ),
                    Call("exceptions", docket="{docket}"),
                    Assistant(("Exception docket: {result.rulings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "where_entries_take_place",
            (
                (
                    User(
                        (
                            "Where does each entry take place in edition {issue}? Leave out series status.",
                            "Give me the room or site for each programme item in {issue}.",
                            "List the venues in edition {issue}; no need to check membership.",
                        )
                    ),
                    Call("venues", issue="{issue}"),
                    Assistant(("Venues: {result.venues}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "badges_not_series",
            (
                (
                    User(
                        (
                            "For edition {issue}, read the artwork badges, not the series column.",
                            "What partner, guest or commission marks are shown in {issue}?",
                            "List the displayed badges in {issue}; do not enrol or reclassify anyone from artwork alone.",
                        )
                    ),
                    Call("badges", issue="{issue}"),
                    Assistant(
                        ("Printed badges: {result.badges}. No memberships changed.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "bounded_series_count",
            (
                (
                    User(
                        (
                            "Classify {issue} and bound both series counts. Require grid/register agreement unless a signed exception settles it; pending doesn't override. Leave unresolved entries open.",
                            "Audit edition {issue}: use the grid and register, applying only settled signed exceptions. List main, associated and unclear entries and give both counts as bounds.",
                            "How many main and associated entries can {issue} support? Require agreement or a signed ruling without a competing ruling. Report uncertainty; don't edit the records.",
                        )
                    ),
                    GRID,
                    Call(
                        "registry", register="{printed.register_ref}", save_as="filed"
                    ),
                    Call(
                        "exceptions",
                        docket="{printed.exceptions_ref}",
                        save_as="rulings",
                    ),
                    Assistant(("{classification}",)),
                ),
            ),
            _cases,
        ),
    ),
)
