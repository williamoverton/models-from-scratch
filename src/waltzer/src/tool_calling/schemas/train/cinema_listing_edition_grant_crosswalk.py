"""Bind a fictional listing to an exact granted edition using independent records."""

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


_TITLES = (
    "Blue Porch",
    "Winter Orchard",
    "Long Ferry",
    "Tin Boat",
    "Quiet Map",
    "Last Lantern",
    "Paper Stair",
    "South Window",
    "Red Bicycle",
    "Empty Platform",
    "Short Crossing",
    "Pale River",
)
_CUTS = ("festival", "theatrical", "restored", "director's")
_LISTINGS = {}
_CROSSWALK = {}
_GRANTS = {}
_NOTES = {}
_CATALOG = {}


def _populate():
    rng = random.Random(3512)
    refs = iter(map(str, rng.sample(range(1000, 9999), 1600)))
    for title in _TITLES:
        works = tuple(next(refs) for _ in range(2))
        cuts = tuple(tuple(rng.sample(_CUTS, 2)) for _ in works)
        _CATALOG[title] = tuple(zip(works, cuts))
    for _ in range(512):
        listing, code, grant = (next(refs) for _ in range(3))
        title = rng.choice(_TITLES)
        home, other = rng.sample(_CATALOG[title], 2)
        work, cuts = home
        other_work, other_cuts = other
        edition, other_edition = rng.sample(cuts, 2)
        label = rng.choice((edition, other_edition, "not stated"))
        _LISTINGS[listing] = (title, label, code, grant)
        _NOTES[listing] = (code, rng.choice((edition, other_edition, None)))
        _CROSSWALK[code] = rng.choice(
            ((work, edition), (work, edition), (work, None), (None, None))
        )
        _GRANTS[grant] = rng.choice(
            (
                (work, edition),
                (work, edition),
                (work, other_edition),
                (other_work, rng.choice(other_cuts)),
                (work, None),
                (None, None),
            )
        )


_populate()


def _listing(listing):
    title, label, code, grant = _LISTINGS[listing]
    return {"title": title, "label": label, "copy": code, "grant": grant}


def _identity(record):
    work, edition = record
    return {"work": work or "unknown", "cut": edition or "unknown"}


def _crosswalk(copy):
    return _identity(_CROSSWALK[copy])


def _grant(grant):
    return _identity(_GRANTS[grant])


def _catalog(title):
    return {
        "entries": "; ".join(
            f"{work}: {' / '.join(cuts)}" for work, cuts in _CATALOG[title]
        )
    }


def _note(listing):
    copy, cut = _NOTES[listing]
    return {"copy": copy, "cut": cut or "not stated"}


def _verdict(mapped, granted):
    for label, actual, expected in zip(("work", "cut"), mapped, granted):
        if actual is None or expected is None:
            sides = (
                "both records"
                if actual is None and expected is None
                else "the crosswalk"
                if actual is None
                else "the grant"
            )
            return f"unresolved: {label} missing from {sides}"
        if actual != expected:
            return f"not a match: different {label}"
    return "exact work and cut match"


def _cases(rng, count):
    for listing in rng.sample(tuple(_LISTINGS), count):
        title, _, copy, grant = _LISTINGS[listing]
        yield {
            "listing": listing,
            "title": title,
            "copy": copy,
            "grant": grant,
            "finding": _verdict(_CROSSWALK[copy], _GRANTS[grant]),
        }


LISTING = Parameter(("listing", "event_listing"))
COPY = Parameter(("copy", "print_code"))
GRANT = Parameter(("grant", "grant_ref"))
READ_LISTING = Call("listing", listing="{listing}", save_as="line")

SIMULATIONS = {
    "listing": (direct_case, _listing),
    "crosswalk": (direct_case, _crosswalk),
    "grant": (direct_case, _grant),
    "catalog": (direct_case, _catalog),
    "binding": (direct_case, _note),
}

SCHEMA = Schema(
    id="cinema_listing_edition_grant_crosswalk",
    offer_all_tools=True,
    tools=(
        Tool(
            "listing",
            ("read_screening_listing", "lookup_listing_copy"),
            (
                "Read the listing label, print code and grant ref.",
                "Find the announced cut and linked records for a listing.",
            ),
            (LISTING,),
        ),
        Tool(
            "crosswalk",
            ("resolve_print_code", "read_copy_crosswalk"),
            (
                "Map a print code to its independent work and cut.",
                "Read the archive's work and edition for a print code.",
            ),
            (COPY,),
        ),
        Tool(
            "grant",
            ("read_granted_edition", "grant_work_and_cut"),
            (
                "Read the exact work and cut named by a grant.",
                "Inspect the edition scope recorded in a fictional grant.",
            ),
            (GRANT,),
        ),
        Tool(
            "catalog",
            ("list_same_title_works", "search_edition_catalog"),
            (
                "List possible works and cuts for an exact title.",
                "Find same-title work IDs with their cataloged cuts.",
            ),
            (Parameter(("title", "exact_title")),),
        ),
        Tool(
            "binding",
            ("read_listing_binding_note", "prior_binding_note"),
            (
                "Read a prior intake note; it is not proof of edition.",
                "Read an earlier clerk's tentative edition note.",
            ),
            (LISTING,),
        ),
    ),
    tasks=(
        Task(
            "verify_exact_edition",
            (
                (
                    User(
                        (
                            "For listing {listing}, does the archive crosswalk identify the exact work and cut named in its grant? Compare independent records, not the entered label.",
                            "Verify {listing} against its fictional grant. Resolve the print code first, then match both identity fields; flag missing data.",
                            "Check whether the print behind listing {listing} matches the granted edition. Same title or a tentative cut label isn't enough.",
                        )
                    ),
                    READ_LISTING,
                    Call("crosswalk", copy="{line.copy}", save_as="archive"),
                    Call("grant", grant="{line.grant}"),
                    Assistant(
                        (
                            "Archive: {archive.work} / {archive.cut}. Grant: {result.work} / {result.cut}. Finding: {finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_listing",
            (
                (
                    User(
                        (
                            "Show the entered title and cut and the source references on listing {listing}; no matching.",
                            "What did the clerk enter on {listing}, and what print and grant refs were attached?",
                            "Read the listing row {listing} itself; don't verify it yet.",
                        )
                    ),
                    READ_LISTING,
                    Assistant(
                        (
                            "{line.title}, cut label: {line.label}; print {line.copy}, grant {line.grant}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_crosswalk",
            (
                (
                    User(
                        (
                            "What exact work and edition does the archive map print {copy} to?",
                            "Look up {copy} in the print crosswalk alone; report blanks as unknown.",
                            "Resolve print code {copy}. I only want the work ID and cut from the archive.",
                        )
                    ),
                    Call("crosswalk", copy="{copy}"),
                    Assistant(("Work {result.work}; cut {result.cut}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_grant",
            (
                (
                    User(
                        (
                            "What exact edition is recorded in grant {grant}? Don't infer anything from a listing.",
                            "Read grant {grant} and report its named work and cut only.",
                            "Inspect the work and edition fields in fictional grant {grant}; flag any missing field.",
                        )
                    ),
                    Call("grant", grant="{grant}"),
                    Assistant(("Grant work {result.work}; cut {result.cut}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_title_candidates",
            (
                (
                    User(
                        (
                            "What separate works and cuts does the catalog list under '{title}'? Don't pick one.",
                            "Inventory exact-title matches for '{title}', with the cuts grouped by work ID.",
                            "Find same-title catalog candidates for '{title}'; no listing or grant conclusions.",
                        )
                    ),
                    Call("catalog", title="{title}"),
                    Assistant(("Catalog candidates: {result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_intake_note",
            (
                (
                    User(
                        (
                            "Find the clerk's tentative edition note for {listing}. Just read it, without checking the grant.",
                            "What cut did intake tentatively record for {listing}, and for which print?",
                            "Show the earlier binding note on listing {listing}; don't resolve its print code.",
                        )
                    ),
                    Call("binding", listing="{listing}"),
                    Assistant(
                        (
                            "Intake note for print {result.copy}: {result.cut}. Not verified.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
