"""Translate viewer positions and literal printed packet citations without renumbering."""

from functools import partial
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


def _fixtures():
    rng = Random(59246)
    layouts, citations, indexes = {}, {}, {}
    pools = {
        key: []
        for key in (
            "scoped",
            "unique",
            "ambiguous",
            "absent",
            "numbered",
            "insert",
            "match",
            "drift",
        )
    }
    for kind in ("scoped", "unique", "ambiguous", "absent"):
        for _ in range(224):
            packet, citation = (
                f"{prefix}-{rng.randrange(1 << 36):09x}" for prefix in ("P", "Q")
            )
            section, later = rng.sample(
                ("Notes", "Plan", "Tables", "Appendix", "Brief"), 2
            )
            page = rng.randint(1, 30)
            start = rng.randint(1, 16)
            label = str(page)
            layout = {
                str(start): (section, str(page - 1) if page > 1 else "ii"),
                str(start + 1): (section, label),
                str(start + 2): ("Insert", ""),
                str(start + 3): (later, label),
                str(start + 4): (later, str(page + 1)),
            }
            layouts[packet] = layout
            target = rng.choice((str(start + 1), str(start + 3)))
            scope, printed = {
                "scoped": (layout[target][0], label),
                "unique": ("any", str(page + 1)),
                "ambiguous": ("any", label),
                "absent": ("any", str(page + 3)),
            }[kind]
            citations[citation] = (packet, scope, printed)
            row = {
                "packet": packet,
                "citation": citation,
                "position": target,
                "label": label,
                "scope": layout[target][0],
            }
            pools[kind].append(row)
            pools["numbered"].append(
                row
                | {
                    "position": rng.choice(
                        tuple(p for p, (_, n) in layout.items() if n)
                    )
                }
            )
            pools["insert"].append(row | {"position": str(start + 2)})
            drifting = rng.choice((False, True))
            indexes[packet] = {
                (row["scope"], label): (
                    str(start + 3) if target == str(start + 1) else str(start + 1)
                )
                if drifting
                else target
            }
            pools["drift" if drifting else "match"].append(row)
    return layouts, citations, indexes, pools


LAYOUTS, CITATIONS, INDEXES, POOLS = _fixtures()


def _cases(rng, count, *, pool):
    yield from (rng.choice(POOLS[pool]) for _ in range(count))


def _viewer(packet, position):
    section, label = LAYOUTS[packet][position]
    return {"section": section, "printed": label or "unnumbered"}


def _printed(packet, scope, label):
    hits = [
        (position, section)
        for position, (section, printed) in LAYOUTS[packet].items()
        if printed and printed == label and scope in ("any", section)
    ]
    if len(hits) == 1:
        position, section = hits[0]
        return {"position": position, "section": section}
    return {
        "candidates": "; ".join(
            f"{section} (viewer {position})" for position, section in hits
        )
        or "none"
    }


def _citation(citation):
    packet, scope, label = CITATIONS[citation]
    return {"packet": packet, "scope": scope, "printed": label}


def _index(packet, scope, label):
    return {"position": INDEXES[packet].get((scope, label), "not indexed")}


def _link(citation, position):
    packet, scope, label = CITATIONS[citation]
    if _printed(packet, scope, label).get("position") != position:
        return {"status": "not linked"}
    return {"linked": position}


LINK = User(
    (
        "Resolve citation {citation} and save a local viewer link only if it identifies one page.",
        "Link {citation} to its exact viewer position if unambiguous; leave the printed citation unchanged.",
        "For {citation}, add a local jump target only if the printed reference has exactly one match.",
    )
)
VIEWER = User(
    (
        "What is printed at viewer position {position} in {packet}?",
        "Read the printed numbering and section for page {position} in {packet}'s viewer.",
        "At viewer slot {position} of {packet}, which section and printed label appear?",
    )
)
AUDIT = User(
    (
        "Does {packet}'s index correctly map {scope} printed page {label}? Verify only.",
        "Audit the index entry for {scope} p. {label} in {packet} against the actual page.",
        "Check whether the viewer link indexed for {scope} page {label} in {packet} points to that printed citation.",
    )
)


def _task(task_id, pool, *trace):
    return Task(task_id, (trace,), partial(_cases, pool=pool))


def _link_task(kind):
    read = (
        Call("citation", citation="{citation}", save_as="record"),
        Call(
            "printed",
            packet="{record.packet}",
            scope="{record.scope}",
            label="{record.printed}",
            save_as="hits",
        ),
    )
    if kind == "ambiguous":
        tail = (
            Assistant(
                (
                    "Printed page {record.printed} repeats: {hits.candidates}. No link saved; which section did you mean?",
                )
            ),
        )
    elif kind == "absent":
        tail = (
            Assistant(
                (
                    "No page is printed {record.printed} in this packet. I didn't invent or save a viewer link.",
                )
            ),
        )
    else:
        tail = (
            Call("link", citation="{citation}", position="{hits.position}"),
            Assistant(
                (
                    "Linked {hits.section} printed page {record.printed} to viewer {result.linked}; the printed number is unchanged.",
                )
            ),
        )
    return _task(f"link_{kind}", kind, LINK, *read, *tail)


def _audit_task(kind):
    reply = (
        "Yes. Viewer {indexed.position} shows {actual.section} printed page {actual.printed}."
        if kind == "match"
        else "No. Viewer {indexed.position} shows {actual.section} printed page {actual.printed}, not {scope} page {label}. I didn't change the index."
    )
    return _task(
        f"index_{kind}",
        kind,
        AUDIT,
        Call(
            "index",
            packet="{packet}",
            scope="{scope}",
            label="{label}",
            save_as="indexed",
        ),
        Call(
            "viewer", packet="{packet}", position="{indexed.position}", save_as="actual"
        ),
        Assistant((reply,)),
    )


PACKET = Parameter(("packet", "bundle"))
POSITION = Parameter(("position", "viewer_page"))
SCOPE = Parameter(("scope", "section"))
LABEL = Parameter(("label", "printed_page"))
CITATION = Parameter(("citation", "reference_ref"))
SCHEMA = Schema(
    id="workplace_packet_page_number_cross_reference",
    offer_all_tools=True,
    tools=(
        Tool(
            "viewer",
            ("read_page_label", "viewer_position_info"),
            (
                "Read the printed label and section at a viewer position.",
                "Inspect one viewer slot, including unnumbered inserts.",
            ),
            (PACKET, POSITION),
        ),
        Tool(
            "printed",
            ("find_printed_page", "search_printed_number"),
            (
                "Find exact printed labels in a section or scope 'any'.",
                "List viewer matches for a literal printed number by section; use 'any' for all.",
            ),
            (PACKET, SCOPE, LABEL),
        ),
        Tool(
            "citation",
            ("read_citation", "citation_record"),
            (
                "Read a stored citation's packet, printed label and section scope.",
                "Resolve a citation ID to its literal fields.",
            ),
            (CITATION,),
        ),
        Tool(
            "index",
            ("read_index_entry", "indexed_viewer_link"),
            (
                "Read the viewer link stored in the index, not the page.",
                "Look up the catalog projection of a section and printed label.",
            ),
            (PACKET, SCOPE, LABEL),
        ),
        Tool(
            "link",
            ("save_citation_link", "write_viewer_target"),
            (
                "Save a local viewer target without changing the printed citation.",
                "Attach a viewer position to a uniquely matched citation.",
            ),
            (CITATION, POSITION),
        ),
    ),
    tasks=(
        *(_link_task(kind) for kind in ("scoped", "unique", "ambiguous", "absent")),
        *(_audit_task(kind) for kind in ("match", "drift")),
        _task(
            "viewer_numbered",
            "numbered",
            VIEWER,
            Call("viewer", packet="{packet}", position="{position}"),
            Assistant(
                ("Viewer {position}: {result.section}, printed page {result.printed}.",)
            ),
        ),
        _task(
            "viewer_insert",
            "insert",
            VIEWER,
            Call("viewer", packet="{packet}", position="{position}"),
            Assistant(
                (
                    "Viewer {position} is an unnumbered insert; there is no printed page number.",
                )
            ),
        ),
        _task(
            "find_all",
            "ambiguous",
            User(
                (
                    "Where does printed page {label} appear in {packet}? Search every section.",
                    "List all viewer positions carrying printed label {label} across {packet}.",
                    "Find each occurrence of printed page {label} in {packet}, no links.",
                )
            ),
            Call("printed", packet="{packet}", scope="any", label="{label}"),
            Assistant(("{result.candidates}.",)),
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("viewer", _viewer),
        ("printed", _printed),
        ("citation", _citation),
        ("index", _index),
        ("link", _link),
    )
}
