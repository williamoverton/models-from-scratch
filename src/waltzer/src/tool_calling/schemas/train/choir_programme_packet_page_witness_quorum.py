"""Count physical choir packet copies, not images, as page witnesses."""

from collections import Counter
from functools import partial
from random import Random

from ...schema_types import (
    Assistant,
    Call,
    InvalidCombination,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
    direct_case,
)


def _fixtures():
    rng = Random(315901)
    pages = rng.sample(range(1000, 9999), 1500)
    audits = rng.sample(range(1000, 9999), len(pages))
    for i, (page, audit) in enumerate(zip(pages, audits)):
        a, b, c = rng.sample(
            ("Kyrie", "Gloria", "Amen", "Alleluia", "Sanctus", "Credo"), 3
        )
        x, y, z, w = rng.sample(tuple("abcdefghijkmnpqrstuvwxyz"), 4)
        mode = i % 6
        # Two images of x share provenance. A partial image never votes.
        scans = [
            (x, a),
            (x, a),
            (y, a if mode in (0, 1, 5) else b),
            (z, b if mode < 3 else a),
            (w, b if mode == 4 else "?"),
        ]
        if mode == 2 or (mode != 4 and rng.randrange(2)):
            scans.append((z, c))
        if rng.randrange(2):
            scans.append((y, "?"))
        rng.shuffle(scans)
        # Collators inspect the physical copies rather than transcribing the scans.
        if mode == 0:
            z_read, w_read = rng.choice((("?", c), (c, "?"), (b, c), (c, b)))
            collated = {x: a, y: a, z: z_read, w: w_read}
        elif mode == 5:
            collated = {x: a, y: a, z: b, w: b}
        else:
            collated = {x: b if mode == 1 else a, y: b, z: b, w: rng.choice(("?", c))}
        yield f"G{page}", (scans, f"A{audit}", collated, rng.choice(("none", a, b, c)))


_PAGES = dict(_fixtures())
_AUDITS = {audit: copies for _, audit, copies, _ in _PAGES.values()}


def _winner(counts):
    ranked = counts.most_common(2)
    if (
        ranked
        and ranked[0][1] >= 2
        and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
    ):
        return ranked[0][0]
    return "none"


def _scan_log(page):
    scans = _PAGES[page][0]
    return {
        "images": ", ".join(
            f"{i}:{copy}={word}" for i, (copy, word) in enumerate(scans, 1)
        )
    }


def _tally(page):
    scans, audit, _, _ = _PAGES[page]
    origins = sorted({copy for copy, _ in scans})
    groups = {
        copy: sorted({word for origin, word in scans if origin == copy and word != "?"})
        for copy in origins
    }
    counts = Counter(words[0] for words in groups.values() if len(words) == 1)
    return {
        "copies": " ".join(
            f"{copy}:{'/'.join(words) or '?'}" for copy, words in groups.items()
        ),
        "votes": dict(sorted(counts.items())),
        "quorum": _winner(counts),
        "audit": audit,
    }


def _audit(audit):
    copies = _AUDITS[audit]
    return {
        "copies": " ".join(f"{copy}:{word}" for copy, word in sorted(copies.items())),
        "quorum": _winner(Counter(word for word in copies.values() if word != "?")),
    }


def _file(page, reading):
    tally = _tally(page)
    if (
        reading == "none"
        or reading != tally["quorum"]
        or reading != _audit(tally["audit"])["quorum"]
    ):
        raise InvalidCombination("the reading lacks matching independent quorums")
    return {"filed": reading}


def _filed(page):
    return {"reading": _PAGES[page][3]}


def _cases(rng, count, *, branch=None):
    pool = []
    for page, (_, audit, _, _) in _PAGES.items():
        winner = _tally(page)["quorum"]
        outcome = (
            "insufficient"
            if winner == "none"
            else "agrees"
            if winner == _audit(audit)["quorum"]
            else "differs"
        )
        if branch is None or branch == outcome:
            pool.append({"page": page, "audit": audit})
    return rng.sample(pool, count)


PAGE = Parameter(("page", "page_ref"))
AUDIT = Parameter(("audit", "collation_id"))
VOTES = Call("tally", page="{page}", save_as="votes")
CHECK = Call("audit", audit="{votes.audit}", save_as="check")
FILE = User(
    (
        "For page {page}, file a reading only if it leads with at least two independent copies and the physical-copy audit reaches the same quorum.",
        "Settle {page} only if one text leads on two or more distinct copy votes and also wins the independent collation.",
        "File the unique leader for {page} only with at least two copies behind it and the same quorum winner in the physical audit.",
    )
)

SIMULATIONS = {
    "scan": (direct_case, _scan_log),
    "tally": (direct_case, _tally),
    "audit": (direct_case, _audit),
    "file": (direct_case, _file),
    "filed": (direct_case, _filed),
}

SCHEMA = Schema(
    "choir_programme_packet_page_witness_quorum",
    (
        Tool(
            "scan",
            ("page_scan_log", "list_page_images"),
            (
                "List images with copy ID and reading.",
                "Read each scan, including duplicates and partials.",
            ),
            (PAGE,),
        ),
        Tool(
            "tally",
            ("page_copy_quorum", "count_page_witnesses"),
            (
                "Tally one clear vote per copy; require a sole leader with two votes.",
                "Find the unique leader with two distinct copies; skip partial or disputed votes.",
            ),
            (PAGE,),
        ),
        Tool(
            "audit",
            ("physical_page_audit", "read_copy_collation"),
            (
                "Read independently collated physical copy votes and quorum.",
                "Read the separate physical-copy reading and quorum.",
            ),
            (AUDIT,),
        ),
        Tool(
            "file",
            ("file_page_reading", "record_quorum_text"),
            (
                "File a reading confirmed by both quorums.",
                "Record the independently corroborated page text.",
            ),
            (PAGE, Parameter(("reading", "text"))),
        ),
        Tool(
            "filed",
            ("filed_page_text", "read_page_register"),
            (
                "Read the last filed page reading.",
                "Show existing register text, without recounting.",
            ),
            (PAGE,),
        ),
    ),
    (
        Task(
            "inspect_scans",
            (
                (
                    User(
                        (
                            "Show every image reading for {page} with its copy ID.",
                            "List the raw scans on {page}, including repeats and unreadable scans.",
                            "For {page}, I want scan-level evidence, not a vote.",
                        )
                    ),
                    Call("scan", page="{page}"),
                    Assistant(
                        ("Image:copy=reading (? means partial): {result.images}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_copies",
            (
                (
                    User(
                        (
                            "Tally {page} by physical copy; show any disputed or partial copies. No filing.",
                            "What is the copy quorum on {page} if repeats count once? Just read it.",
                            "Count independent witnesses for {page} and flag unclear copy readings.",
                        )
                    ),
                    VOTES,
                    Assistant(
                        (
                            "Copies: {votes.copies} (/ conflict, ? partial only). Totals: {votes.votes}; quorum: {votes.quorum}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_audit",
            (
                (
                    User(
                        (
                            "Show the separate physical copy collation for audit {audit}.",
                            "For {audit}, read the physical audit votes and quorum.",
                            "Which reading, if any, met quorum on audit {audit} itself? Include its copy readings.",
                        )
                    ),
                    Call("audit", audit="{audit}"),
                    Assistant(
                        (
                            "Physical readings: {result.copies}. Quorum: {result.quorum}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_register",
            (
                (
                    User(
                        (
                            "Which text is already filed for {page}? Don't recount.",
                            "Read the registered text for {page} as it now stands.",
                            "What's the last filed reading for page {page}?",
                        )
                    ),
                    Call("filed", page="{page}"),
                    Assistant(("Filed reading: {result.reading}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_quorum",
            (
                (
                    FILE,
                    VOTES,
                    CHECK,
                    Call("file", page="{page}", reading="{votes.quorum}"),
                    Assistant(
                        ("Both independent copy tallies agree. Filed {result.filed}.",)
                    ),
                ),
            ),
            partial(_cases, branch="agrees"),
        ),
        Task(
            "hold_quorum_disagreement",
            (
                (
                    FILE,
                    VOTES,
                    CHECK,
                    Assistant(
                        (
                            "Nothing filed: scan-derived quorum is {votes.quorum}; physical audit quorum is {check.quorum}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="differs"),
        ),
        Task(
            "hold_without_quorum",
            (
                (
                    FILE,
                    VOTES,
                    Assistant(
                        (
                            "Nothing filed: no unique leader has two clear copy votes. Totals: {votes.votes}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="insufficient"),
        ),
    ),
    offer_all_tools=True,
)
