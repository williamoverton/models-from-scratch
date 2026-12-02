"""Distinguish a verified omission from an excerpt gap or an identity mismatch."""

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
    "Moor Light",
    "Oak Lane",
    "The Crossing",
    "Twilight Air",
    "Mill Door",
    "Rain Birds",
    "Shore Road",
)
_GROUPS = (
    "Westbank",
    "High Marsh",
    "Ash Hill",
    "Northmill",
    "Silver Brook",
    "Birch Lane",
)


def _fixtures():
    rng = Random(87625)
    sources, editions, ledgers = {}, {}, {}
    source_refs, edition_refs, ledger_refs = (
        rng.sample(range(10000, 99999), 460) for _ in range(3)
    )
    for source_ref, edition_ref, ledger_ref in zip(
        source_refs, edition_refs, ledger_refs, strict=True
    ):
        source, edition, ledger = f"B{source_ref}", f"E{edition_ref}", f"J{ledger_ref}"
        title = rng.choice(_TITLES)
        group, other_group = rng.sample(_GROUPS, 2)
        track, alternate = (f"T{code}" for code in rng.sample(range(100, 999), 2))
        full, comparable, appears = (rng.choice((True, False)) for _ in range(3))
        rows = [(track, other_group), (alternate, group)]
        if appears:
            rows.append((track, group))
        if rng.choice((True, False)):
            rows.pop(rng.randrange(2))  # Drop a title collision, never the exact row.
        rng.shuffle(rows)
        sources[source] = (title, track, group, edition)
        editions[edition] = (title, tuple(rows), full, comparable, ledger)
        # This editorial inventory was transcribed separately; not copied from the scan.
        ledgers[ledger] = {
            (track, group): rng.choice(("listed", "absent", "not checked"))
        }
    return sources, editions, ledgers


_SOURCES, _EDITIONS, _LEDGERS = _fixtures()


def _source(source, track, group):
    title, original_track, original_group, edition = _SOURCES[source]
    if (track, group) != (original_track, original_group):
        return {"earlier": "no matching entry"}
    return {"earlier": "listed", "title": title, "later": edition}


def _coverage(edition):
    _, _, full, comparable, _ = _EDITIONS[edition]
    return {
        "capture": "complete" if full else "excerpt",
        "scope": "same programme series" if comparable else "separate group supplement",
    }


def _evidence(edition, track, group):
    _, rows, full, _, ledger = _EDITIONS[edition]
    match = (track, group) in rows
    if match:
        finding = "listed"
    elif full:
        finding = "absent"
    else:
        finding = "unknown"
    return {
        "exact_row": "found" if match else "not seen",
        "finding": finding,
        **_coverage(edition),
        "ledger": ledger,
    }


def _title_rows(edition, title):
    printed_title, rows, *_ = _EDITIONS[edition]
    matches = (
        "; ".join(f"{track} / {group}" for track, group in rows)
        if title == printed_title
        else ""
    )
    return {"rows": matches or "none visible"}


def _ledger(ledger, track, group):
    return {"entry": _LEDGERS[ledger].get((track, group), "not checked")}


def _cases(rng, count):
    for source in rng.sample(tuple(_SOURCES), count):
        title, track, group, edition = _SOURCES[source]
        evidence = _evidence(edition, track, group)
        finding, ledger = evidence["finding"], evidence["ledger"]
        if evidence["scope"] != "same programme series":
            omission = "The later record is a different publication scope, so it cannot establish an omission."
        elif finding == "listed":
            omission = "The exact track and group are listed in both editions."
        elif finding == "absent":
            omission = (
                "The exact entry is omitted from the complete comparable edition."
            )
        else:
            omission = "The excerpt does not show it; omission is not established."
        entry = _LEDGERS[ledger][track, group]
        if entry == "not checked":
            verification = "The ledger cannot corroborate the scan."
        elif finding == "unknown":
            verification = (
                "The excerpt cannot independently corroborate that ledger entry."
            )
        elif finding == entry:
            verification = "The two records agree."
        else:
            verification = (
                "The two records disagree; don't treat either as verified by the other."
            )
        yield {
            "source": source,
            "edition": edition,
            "ledger": ledger,
            "track": track,
            "group": group,
            "title": title,
            "omission": omission,
            "verification": verification,
        }


_PARAMS = {
    "source": ("source", "earlier_ref"),
    "edition": ("edition", "edition_ref"),
    "ledger": ("ledger", "inventory_ref"),
    "track": ("track", "track_code"),
    "group": ("group", "ensemble"),
    "title": ("title", "printed_title"),
}


def _tool(key, alias, descriptions, *fields):
    return Tool(
        key,
        (key, alias),
        descriptions,
        tuple(Parameter(_PARAMS[field]) for field in fields),
    )


def _task(key, prompts, tool, answer, *fields):
    return Task(
        key,
        (
            (
                User(prompts),
                Call(tool, **{field: "{" + field + "}" for field in fields}),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


SCHEMA = Schema(
    "folk_dance_programme_edition_omission_evidence",
    (
        _tool(
            "read_baseline",
            "earlier_exact_entry",
            (
                "Look up an earlier track and group; get its successor reference.",
                "Find the baseline listing and linked later edition.",
            ),
            "source",
            "track",
            "group",
        ),
        _tool(
            "check_exact_listing",
            "edition_pair_evidence",
            (
                "Check exact track/group presence and scan completeness.",
                "Look up exact listing evidence in one edition.",
            ),
            "edition",
            "track",
            "group",
        ),
        _tool(
            "read_scan_coverage",
            "edition_capture_scope",
            (
                "Read scan completeness and edition scope.",
                "Show whether the edition capture is full or excerpted.",
            ),
            "edition",
        ),
        _tool(
            "search_printed_title",
            "edition_title_matches",
            (
                "Find visible rows sharing a printed title.",
                "List track/group candidates by title.",
            ),
            "edition",
            "title",
        ),
        _tool(
            "read_edition_ledger",
            "editorial_inventory_entry",
            (
                "Read the independent editorial inventory.",
                "Get a ledger entry for one track and group.",
            ),
            "ledger",
            "track",
            "group",
        ),
    ),
    (
        _task(
            "baseline",
            (
                "In baseline {source}, is {track} listed for {group}, and which edition follows it?",
                "Check the earlier listing {source} for the exact pair {track} / {group}; give me the later edition reference too.",
                "Read {track} for {group} in baseline {source} and identify its linked successor.",
            ),
            "read_baseline",
            "{result.title} ({track} / {group}) is {result.earlier}; linked edition: {result.later}.",
            "source",
            "track",
            "group",
        ),
        _task(
            "listing",
            (
                "For edition {edition}, what does the scan establish about the exact entry {track} / {group}?",
                "Check whether {track} under {group} is present in {edition}; don't infer absence from an excerpt.",
                "Look up {track} and {group} together in {edition}, including whether a missing row is decisive.",
            ),
            "check_exact_listing",
            "Exact entry: {result.finding} ({result.capture} scan).",
            "edition",
            "track",
            "group",
        ),
        _task(
            "coverage",
            (
                "Is {edition} complete or excerpted, and what's its publication scope?",
                "Check what the capture of {edition} covers before I draw conclusions about missing rows.",
                "Read the coverage for {edition}; I only need completeness and edition scope.",
            ),
            "read_scan_coverage",
            "Capture: {result.capture}; publication scope: {result.scope}.",
            "edition",
        ),
        _task(
            "title",
            (
                "I only have the title {title}. Show the possible rows in {edition}; don't mark anything omitted.",
                "List visible candidates for {title} in {edition}; I can't confirm the track or group yet.",
                "Search {edition} for the printed title {title} without treating a title match as exact.",
            ),
            "search_printed_title",
            "Visible track/group candidates: {result.rows}. Title alone doesn't establish exact identity or omission.",
            "edition",
            "title",
        ),
        _task(
            "ledger",
            (
                "What did editorial ledger {ledger} record for {track} / {group}?",
                "Read the independent inventory {ledger} for track {track} under {group}.",
                "Check ledger {ledger} for the exact listing status of {track} and {group}.",
            ),
            "read_edition_ledger",
            "Editorial ledger: {result.entry}.",
            "ledger",
            "track",
            "group",
        ),
        Task(
            "omission",
            (
                (
                    User(
                        (
                            "Did the edition linked from {source} omit {track} / {group}? Check the earlier listing and the later evidence.",
                            "Starting at {source}, check whether {group}'s {track} was left out of its linked edition. Allow for gaps and differing scopes.",
                            "Compare {track} under {group} in baseline {source} and its successor; report only omissions you can establish.",
                        )
                    ),
                    Call(
                        "read_baseline",
                        source="{source}",
                        track="{track}",
                        group="{group}",
                    ),
                    Call(
                        "check_exact_listing",
                        save_as="later",
                        edition="{result.later}",
                        track="{track}",
                        group="{group}",
                    ),
                    Assistant(("{track} / {group}: {omission}",)),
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
                            "Verify the scan finding for {track} / {group} in {edition} against its linked editorial ledger.",
                            "For {edition}, compare the scan and linked inventory independently for {track} under {group}.",
                            "Cross-check whether the linked ledger agrees with {edition} about {group}'s {track}; state any limits.",
                        )
                    ),
                    Call(
                        "check_exact_listing",
                        edition="{edition}",
                        track="{track}",
                        group="{group}",
                    ),
                    Call(
                        "read_edition_ledger",
                        save_as="inventory",
                        ledger="{result.ledger}",
                        track="{track}",
                        group="{group}",
                    ),
                    Assistant(
                        (
                            "Scan: {result.finding}. Ledger: {inventory.entry}. {verification}",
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
    "read_baseline": (direct_case, _source),
    "check_exact_listing": (direct_case, _evidence),
    "read_scan_coverage": (direct_case, _coverage),
    "search_printed_title": (direct_case, _title_rows),
    "read_edition_ledger": (direct_case, _ledger),
}
