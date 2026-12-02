"""Reconcile a retired booth with two child addresses in a fictional print edition."""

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


_SELLERS = (
    "Kite Books",
    "Fern Press",
    "Pebble Pages",
    "Tin Folio",
    "Fig Books",
    "Tern Zines",
    "Juniper Print",
    "Orchard Editions",
    "Marsh Books",
    "Ash Leaf",
    "Dune Comics",
    "Oat Press",
)


def _fixtures():
    rng = Random("booth split print evidence")
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * 384))
    listings, editions, proofs, archive, runs = {}, {}, {}, {}, {}
    for _ in range(384):
        listing, edition, proof, old, run = (f"{next(refs):05X}" for _ in range(5))
        parent = f"{rng.choice('BCDF')}{rng.randint(7, 42)}"
        first, second, substitute, alternate = rng.sample(_SELLERS, 4)
        slots = [
            f"{zone}{number}"
            for zone, number in rng.sample(
                [(zone, number) for zone in "JKLM" for number in range(10, 40)], 3
            )
        ]
        listings[listing] = {
            "parent": parent,
            "stalls": [first, second],
            "edition": edition,
        }
        archive[old] = {
            "booth": parent,
            "occupant": rng.choice(_SELLERS),
            "edition": rng.choice(("early spring", "late spring", "autumn preview")),
        }
        runs[run] = {
            "edition": edition,
            "circulation": rng.choice(("desk copy", "proof only", "souvenir")),
        }
        occupants = rng.choice(
            (
                (first, second),
                (first, second),
                (first, None),
                (None, second),
                (first, substitute),
                (substitute, second),
                (None, None),
                (substitute, alternate),
            )
        )
        children = {
            stall: slot for stall, slot in zip(occupants, slots) if stall is not None
        }
        rows = list(children.items())
        rng.shuffle(rows)
        editions[edition, parent] = {"children": dict(rows), "proof": proof}
        proof_rows = dict(rows)
        if rng.randrange(3) == 0:
            changed = (
                rng.choice(list(proof_rows))
                if proof_rows
                else rng.choice((first, second))
            )
            proof_rows[changed] = slots[2]
        proofs[proof] = {"children": proof_rows}
    return listings, editions, proofs, archive, runs


_LISTINGS, _EDITIONS, _PROOFS, _ARCHIVE, _RUNS = _fixtures()


def _listing(listing):
    return _LISTINGS[listing]


def _edition(edition, parent):
    return _EDITIONS[edition, parent]


def _proof(proof):
    return _PROOFS[proof]


def _archive(record):
    return _ARCHIVE[record]


def _run(run):
    return _RUNS[run]


def _positions(rows):
    return "; ".join(f"{stall}: {position}" for stall, position in sorted(rows.items()))


def _cases(rng, count):
    for key, record, run in rng.sample(list(zip(_LISTINGS, _ARCHIVE, _RUNS)), count):
        listing = _listing(key)
        edition, parent = listing["edition"], listing["parent"]
        printout = _edition(edition, parent)
        observed = printout["children"]
        stalls = set(listing["stalls"])
        missing = stalls - observed.keys()
        unexpected = observed.keys() - stalls
        confirmed = {
            stall: position for stall, position in observed.items() if stall in stalls
        }
        if not missing:
            resolution = f"The listing and edition agree: {_positions(confirmed)}."
        else:
            supported = f"Confirmed: {_positions(confirmed)}. " if confirmed else ""
            resolution = (
                f"{supported}No confirmed position for {', '.join(sorted(missing))}."
            )
            if unexpected:
                resolution += (
                    f" The edition instead lists {', '.join(sorted(unexpected))}."
                )
        proof = _proof(printout["proof"])["children"]
        differences = [
            f"{stall} ({observed.get(stall, 'no address')} in the edition, "
            f"{proof.get(stall, 'no address')} in the proof)"
            for stall in sorted(observed.keys() | proof.keys())
            if observed.get(stall) != proof.get(stall)
        ]
        printed = _positions(observed) or "no child positions recorded"
        audit = (
            f"They differ for {'; '.join(differences)}."
            if differences
            else f"They agree: {printed}."
        )
        yield {
            "listing": key,
            "record": record,
            "run": run,
            "edition": edition,
            "parent": parent,
            "stalls": " and ".join(listing["stalls"]),
            "printed": printed,
            "resolution": resolution,
            "audit": audit,
        }


SCHEMA = Schema(
    id="book_fair_floorplan_booth_split_addressing",
    offer_all_tools=True,
    tools=(
        Tool(
            "listing",
            ("read_split_listing", "lookup_successor_stalls"),
            (
                "Read the retired parent, successor stalls and print edition from a listing.",
                "Get the listing's expected stall names and edition, not mapped addresses.",
            ),
            (Parameter(("listing", "listing_ref")),),
        ),
        Tool(
            "edition",
            ("read_edition_children", "lookup_printed_split"),
            (
                "Read printed child addresses for a parent in one edition; includes proof ref.",
                "Find stall-to-position entries in the exact edition under a retired booth.",
            ),
            (
                Parameter(("edition", "print_ref")),
                Parameter(("parent", "retired_booth")),
            ),
        ),
        Tool(
            "proof",
            ("read_typesetter_proof", "inspect_split_proof"),
            (
                "Read positions separately transcribed from the typesetter's proof.",
                "Retrieve the proof's stall addresses, independent of the released edition.",
            ),
            (Parameter(("proof", "proof_ref")),),
        ),
        Tool(
            "archive",
            ("read_original_booth", "lookup_archive_occupant"),
            (
                "Read who occupied the unsplit booth in a historical record.",
                "Look up the old edition and occupant before the split.",
            ),
            (Parameter(("record", "archive_ref")),),
        ),
        Tool(
            "run",
            ("read_print_circulation", "lookup_edition_run"),
            (
                "Read an edition run's circulation label.",
                "Look up who the print run was intended for.",
            ),
            (Parameter(("run", "run_ref")),),
        ),
    ),
    tasks=(
        Task(
            "resolve_split",
            (
                (
                    User(
                        (
                            "Listing {listing} refers to a split booth. What positions can you confirm for its two successors?",
                            "Match the successor stalls on {listing} to its edition's child addresses. Flag any gaps.",
                            "Reconcile the old booth on listing {listing} with the printed split; no directions needed.",
                        )
                    ),
                    Call("listing", save_as="entry", listing="{listing}"),
                    Call("edition", edition="{entry.edition}", parent="{entry.parent}"),
                    Assistant(("Retired parent {entry.parent}: {resolution}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "listing_only",
            (
                (
                    User(
                        (
                            "What successor stalls does listing {listing} claim, and under which parent?",
                            "Read the retired booth and listed stall names from {listing}, not the map.",
                            "On {listing}, who is named in the split and what booth is it replacing?",
                        )
                    ),
                    Call("listing", listing="{listing}"),
                    Assistant(
                        (
                            "The listing names {stalls} as successors to {result.parent} in edition {result.edition}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_proof",
            (
                (
                    User(
                        (
                            "For old booth {parent} in edition {edition}, compare printed addresses with the proof.",
                            "Does the proof match the split of {parent} as printed in {edition}?",
                            "Audit the printed child addresses for {parent}, edition {edition}, against the typesetter's proof.",
                        )
                    ),
                    Call(
                        "edition",
                        save_as="page",
                        edition="{edition}",
                        parent="{parent}",
                    ),
                    Call("proof", proof="{page.proof}"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_only",
            (
                (
                    User(
                        (
                            "What child addresses are printed for {parent} in edition {edition}?",
                            "Transcribe the stalls and addresses under {parent} in {edition} as printed.",
                            "Read the printed split for {parent} from {edition}; don't reconcile it.",
                        )
                    ),
                    Call("edition", edition="{edition}", parent="{parent}"),
                    Assistant(("As printed: {printed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "prior_occupant",
            (
                (
                    User(
                        (
                            "Who occupied the booth before it split? Use archive record {record}.",
                            "Read the old booth and its occupant in {record}, before the split.",
                            "From archival entry {record}, give me the former occupant and edition.",
                        )
                    ),
                    Call("archive", record="{record}"),
                    Assistant(
                        (
                            "The {result.edition} record shows {result.occupant} at unsplit booth {result.booth}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "circulation",
            (
                (
                    User(
                        (
                            "What was print run {run} intended for?",
                            "Read the circulation label on run {run}.",
                            "For print run {run}, which edition was it and how was it circulated?",
                        )
                    ),
                    Call("run", run="{run}"),
                    Assistant(
                        ("Edition {result.edition}, marked {result.circulation}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "listing": (direct_case, _listing),
    "edition": (direct_case, _edition),
    "proof": (direct_case, _proof),
    "archive": (direct_case, _archive),
    "run": (direct_case, _run),
}
