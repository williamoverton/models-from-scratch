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


# All people, places and holdings in this index are fictional.
# Person, parish, event year, collection, folio, access, public index summary.
_RECORDS = {
    "GN-14": (
        "Ada Fenwick",
        "Larkmere",
        1871,
        "hearth rolls",
        "f. 8r",
        "public image",
        "entry lists a household of four",
    ),
    "GN-29": (
        "Ada Fenwick",
        "Larkmere",
        1878,
        "hearth rolls",
        "f. 20v",
        "reading room only",
        "",
    ),
    "GN-36": (
        "Tomas Vale",
        "Dovewick",
        1852,
        "mariner lists",
        "p. 17",
        "public image",
        "entry lists a deckhand on the Corbel",
    ),
    "GN-51": (
        "Tomas Vale",
        "Dovewick",
        1859,
        "mariner lists",
        "p. 63",
        "image withheld",
        "",
    ),
    "GN-63": (
        "Mira Bellot",
        "Larkmere",
        1873,
        "hearth rolls",
        "f. 11v",
        "image withheld",
        "",
    ),
    "GN-72": (
        "Mira Bellot",
        "Larkmere",
        1876,
        "hearth rolls",
        "f. 16r",
        "public image",
        "entry lists a household of two",
    ),
    "GN-82": (
        "Ivo Tern",
        "West Henton",
        1892,
        "apprentice register",
        "p. 24",
        "reading room only",
        "",
    ),
    "GN-94": (
        "Ivo Tern",
        "West Henton",
        1898,
        "apprentice register",
        "p. 80",
        "public image",
        "entry records a cooper's apprentice",
    ),
}
_COLLECTIONS = {
    "hearth rolls": "Larkmere, 1868–1880; household entries",
    "mariner lists": "Dovewick, 1849–1862; crew entries",
    "apprentice register": "West Henton, 1885–1902; apprenticeship entries",
}


def _record_cases(rng, count):
    for _ in range(count):
        yield {"record": rng.choice(tuple(_RECORDS))}


def _collection_cases(rng, count):
    for _ in range(count):
        yield {"collection": rng.choice(tuple(_COLLECTIONS))}


def _index_cases(rng, count):
    for _ in range(count):
        person, parish, year, *_ = rng.choice(tuple(_RECORDS.values()))
        start, end = rng.choice(
            ((year - 1, year + 1), (year - 8, year + 8), (year - 22, year - 13))
        )
        yield {"person": person, "parish": parish, "years": f"{start}–{end}"}


def _exact_year_cases(rng, count):
    for _ in range(count):
        person, parish, year, *_ = rng.choice(tuple(_RECORDS.values()))
        yield {"person": person, "parish": parish, "year": str(year)}


def _ambiguous_cases(rng, count):
    for _ in range(count):
        person, parish, year, *_ = rng.choice(tuple(_RECORDS.values()))
        margin = rng.choice((8, 9, 10))
        yield {
            "person": person,
            "parish": parish,
            "years": f"{year - margin}–{year + margin}",
        }


def _search(person, parish, years):
    start, _, end = years.partition("–")
    hits = [
        (record, row[2], row[3])
        for record, row in _RECORDS.items()
        if (row[0], row[1]) == (person, parish)
        and int(start) <= row[2] <= int(end or start)
    ]
    if not hits:
        return {
            "match": "",
            "summary": f"No indexed {person} entries in {parish} for {years}.",
        }
    entries = "; ".join(
        f"{record} ({year}, {collection})" for record, year, collection in hits
    )
    return {
        "match": hits[0][0] if len(hits) == 1 else "",
        "summary": f"Entries for {person}: {entries}.",
    }


def _citation(record):
    person, parish, year, collection, folio, _, _ = _RECORDS[record]
    return f"{parish}, {collection}, {year}, {folio}: {person} ({record})."


def _access(record):
    return f"{record}: {_RECORDS[record][5]}."


def _public_summary(record):
    _, _, _, _, _, access, summary = _RECORDS[record]
    if not summary:
        return f"No public index summary for {record} ({access})."
    return f"Public index summary for {record}: {summary}."


def _scope(collection):
    return f"{collection.capitalize()}: {_COLLECTIONS[collection]}."


SCHEMA = Schema(
    id="genealogy_record_index",
    tools=(
        Tool(
            "search",
            ("find_genealogy_entries", "genealogy_name_index"),
            (
                "Find indexed entries by name, parish and year or year range.",
                "Search the name index and return candidate record IDs.",
            ),
            (
                Parameter(("person", "full_name")),
                Parameter(("parish", "locality")),
                Parameter(("years", "year_window")),
            ),
        ),
        Tool(
            "citation",
            ("format_record_reference", "get_genealogy_citation"),
            (
                "Get a source citation for a confirmed record ID.",
                "Read the collection, folio and event details needed to cite one indexed entry.",
            ),
            (Parameter(("record", "entry_id")),),
        ),
        Tool(
            "access",
            ("check_record_access", "genealogy_image_policy"),
            (
                "Read image access restrictions for an indexed record.",
                "Tell whether a record image is public, withheld or reading-room only.",
            ),
            (Parameter(("record", "index_key")),),
        ),
        Tool(
            "summary",
            ("read_public_genealogy_summary", "indexed_record_summary"),
            (
                "Read the public index summary for one record ID when available.",
                "Get the index's published summary without opening the record image.",
            ),
            (Parameter(("record", "record_id")),),
        ),
        Tool(
            "scope",
            ("describe_genealogy_collection", "collection_date_coverage"),
            (
                "Read a named collection's parish, date coverage and entry type.",
                "Look up the scope of an indexed historical series.",
            ),
            (Parameter(("collection", "series_name")),),
        ),
    ),
    tasks=(
        Task(
            "search_period",
            (
                (
                    User(
                        (
                            "What entries are indexed for {person} in {parish} in {years}?",
                            "Look through the {parish} name index for {person}, years {years}.",
                            "Does the index return any IDs for {person} in {parish} over {years}?",
                        )
                    ),
                    Call("search"),
                    Assistant(("{result.summary}",)),
                ),
            ),
            _index_cases,
        ),
        Task(
            "cite_known_entry",
            (
                (
                    User(
                        (
                            "Give me a source citation for {record}.",
                            "I have entry {record}; how should I put it in my bibliography?",
                            "What's the archive reference, including the folio, for {record}?",
                        )
                    ),
                    Call("citation"),
                    Assistant(("{result}",)),
                ),
            ),
            _record_cases,
        ),
        Task(
            "check_access",
            (
                (
                    User(
                        (
                            "Can I see the image for {record} online, or does it have access restrictions?",
                            "Is entry {record} public, withheld, or only available in the reading room?",
                            "What's the viewing rule for {record}? I don't need a citation.",
                        )
                    ),
                    Call("access"),
                    Assistant(("{result}",)),
                ),
            ),
            _record_cases,
        ),
        Task(
            "read_public_summary",
            (
                (
                    User(
                        (
                            "What's the public index summary for {record}, if there is one?",
                            "What does the index say {record} contains? I don't need the original wording.",
                            "Can you give me the public summary of {record} rather than its reference?",
                        )
                    ),
                    Call("summary"),
                    Assistant(("{result}",)),
                ),
            ),
            _record_cases,
        ),
        Task(
            "collection_coverage",
            (
                (
                    User(
                        (
                            "What years and place are covered by {collection}?",
                            "Before I search names, tell me the geographic and date scope of {collection}.",
                            "What sort of entries does {collection} index, and for where and when?",
                        )
                    ),
                    Call("scope"),
                    Assistant(("{result}",)),
                ),
            ),
            _collection_cases,
        ),
        Task(
            "cite_exact_year_match",
            (
                (
                    User(
                        (
                            "Find the {year} entry for {person} in {parish} and give me its citation.",
                            "I need to cite {person}'s {year} record from {parish}; I don't have its ID.",
                            "Use {person}, {parish}, and the exact year {year} to find the entry, then format its source reference.",
                        )
                    ),
                    Call(
                        "search",
                        person="{person}",
                        parish="{parish}",
                        years="{year}",
                        save_as="hits",
                    ),
                    Call("citation", record="{hits.match}"),
                    Assistant(("{result}",)),
                ),
            ),
            _exact_year_cases,
        ),
        Task(
            "ambiguous_person_citation",
            (
                (
                    User(
                        (
                            "I need the citation for {person} in {parish}; I only know it was in {years}.",
                            "Which {person} entry should I cite? My notes just say {parish}, {years}.",
                            "Can you give the reference for {person}'s record from {parish}? Approximate years: {years}.",
                        )
                    ),
                    Call("search"),
                    Assistant(
                        (
                            "{result.summary} I can't choose between those from the name alone. Which year or record ID fits your source?",
                        )
                    ),
                ),
            ),
            _ambiguous_cases,
        ),
    ),
)

SIMULATIONS = {
    "search": (direct_case, _search),
    "citation": (direct_case, _citation),
    "access": (direct_case, _access),
    "summary": (direct_case, _public_summary),
    "scope": (direct_case, _scope),
}
