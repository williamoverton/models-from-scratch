from functools import partial
from itertools import accumulate, pairwise
from random import Random
from string import ascii_uppercase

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


def _next(order):
    return ">".join(order)


def propose(layout):
    groups = dict(item.split("=") for item in layout.split())
    if groups["overlap"] != "none":
        return {"overlap": groups["overlap"], "next": "unresolved"}
    order = [
        block
        for key in ("left", "right", "side")
        for block in groups[key].split("/")
        if block != "-"
    ]
    return {"overlap": "none", "next": _next(order)}


def _catalog():
    rng = Random(951088)
    pages = {}
    for index, number in enumerate(rng.sample(range(100, 999), 720)):
        outcome = ("match", "conflict", "overlap")[index % 3]
        sizes = (
            rng.randrange(1, 6),
            rng.randrange(1, 6),
            rng.randrange(4),
            rng.randrange(4),
        )
        blocks = rng.sample(ascii_uppercase, sum(sizes))
        left, right, side, deco = (
            blocks[start:end] for start, end in pairwise((0, *accumulate(sizes)))
        )
        overlap = "none"
        reading = left + right + side
        if outcome == "overlap":
            first, second = rng.sample(
                [group for group in (left, right, side) if group], 2
            )
            overlap = f"{rng.choice(first)}/{rng.choice(second)}"
            proof = "unresolved"
        else:
            # An operator can read columns right first, move the sidebar, or transpose a pair.
            if outcome == "conflict":
                alternative = rng.choice(("right first", "sidebar first", "transpose"))
                if alternative == "right first":
                    reading = right + left + side
                elif alternative == "sidebar first" and side:
                    reading = side + left + right
                else:
                    i = rng.randrange(len(reading) - 1)
                    reading[i], reading[i + 1] = reading[i + 1], reading[i]
            proof = _next(reading)
        layout = " ".join(
            f"{group}={'/'.join(members) or '-'}"
            for group, members in zip(
                ("left", "right", "side", "deco"), (left, right, side, deco)
            )
        )
        current = _next(rng.sample(blocks, rng.randrange(2, len(blocks) + 1)))
        pages[f"P{number}"] = (f"{layout} overlap={overlap}", proof, current)
    return pages


PAGES = _catalog()


def page_layout(page):
    return {"layout": PAGES[page][0]}


def proof_order(page):
    return {"next": PAGES[page][1]}


def saved_links(page):
    return {"next": PAGES[page][2]}


def replace_links(page, links):
    return f"Replaced the next links on {page} with {links}."


def cases(rng, count, kind):
    pages = []
    for page, (layout, proof, _) in PAGES.items():
        candidate = propose(layout)
        outcome = (
            "overlap"
            if candidate["overlap"] != "none"
            else "match"
            if candidate["next"] == proof
            else "conflict"
        )
        if kind in ("any", outcome):
            pages.append((page, layout))
    for page, layout in rng.sample(pages, count):
        yield {"page": page, "layout": layout}


LAYOUT = Call("page_layout", save_as="geometry", page="{page}")
PROPOSE = Call("propose", save_as="candidate", layout="{geometry.layout}")
PROOF = Call("proof_order", save_as="proof", page="{page}")
CORRECT = User(
    (
        "Replace OCR next links on {page} only if the reading proof agrees. Read left, right, then sidebar; skip decoration and stop on overlap.",
        "For {page}, put the left column before the right, with sidebar last and decor omitted. Change links only if there's no overlap and the proof agrees.",
        "Update {page} if the proof confirms left column, right column, then sidebar. Exclude decoration; leave it alone if overlap is flagged.",
    )
)


def _task(task_id, kind, *trace):
    return Task(task_id, (trace,), partial(cases, kind=kind))


SCHEMA = Schema(
    "ocr_reading_order_correction",
    (
        Tool(
            "page_layout",
            ("scan_layout", "ocr_groups"),
            (
                "Read OCR groups and overlaps.",
                "Get top-down columns, sidebars and marked decoration.",
            ),
            (Parameter(("page", "scan")),),
        ),
        Tool(
            "propose",
            ("plan_links", "order_blocks"),
            (
                "Plan left, right, sidebar; omit decor.",
                "Derive next links from grouped layout unless overlaps remain.",
            ),
            (Parameter(("layout", "groups")),),
        ),
        Tool(
            "proof_order",
            ("read_order_proof", "operator_path"),
            ("Read operator proof order.", "Fetch independent reading-pass links."),
            (Parameter(("page", "scan")),),
        ),
        Tool(
            "saved_links",
            ("get_next_links", "stored_ocr_order"),
            (
                "Read saved OCR next links.",
                "Inspect current editor links without changes.",
            ),
            (Parameter(("page", "scan")),),
        ),
        Tool(
            "replace_links",
            ("set_next_links", "write_ocr_order"),
            (
                "Replace saved OCR next links.",
                "Persist a >-separated link chain on the page.",
            ),
            (Parameter(("page", "scan")), Parameter(("links", "chain"))),
        ),
    ),
    (
        _task(
            "inspect_layout",
            "any",
            User(
                (
                    "On {page}, which blocks are columns, sidebar or decoration? Flag overlaps; don't reorder.",
                    "Show {page}'s OCR grouping and overlap flags as-is.",
                    "I need the detected groups and unresolved overlaps for {page}, not a path.",
                )
            ),
            LAYOUT,
            Assistant(("Detected top-down groups: {geometry.layout}.",)),
        ),
        _task(
            "read_existing_links",
            "any",
            User(
                (
                    "What next links are already stored for {page}? No corrections.",
                    "Read {page}'s current OCR chain, not the operator proof.",
                    "Show me the links in the editor for {page} as they stand.",
                )
            ),
            Call("saved_links", page="{page}"),
            Assistant(("Stored next links: {result.next}.",)),
        ),
        _task(
            "read_independent_proof",
            "any",
            User(
                (
                    "What reading order did the proof operator record for {page}?",
                    "Find the independent reading-pass chain for {page}, not the saved editor order.",
                    "Look up {page}'s operator proof links. Don't change the page.",
                )
            ),
            PROOF,
            Assistant(("The operator proof is {proof.next}.",)),
        ),
        _task(
            "plan_from_supplied_layout",
            "any",
            User(
                (
                    "Draft next links from these top-down groups: {layout}. Left, right, sidebar; no decor. Stop on overlap.",
                    "In {layout}, list the proposed links, left then right then sidebar. Exclude decoration; don't resolve overlap by guessing.",
                    "Preview an order for {layout}: columns left first, then right, sidebar last. Ignore decoration; flag unresolved overlap.",
                )
            ),
            Call("propose", layout="{layout}"),
            Assistant(
                ("Next links: {result.next}; unresolved overlap: {result.overlap}.",)
            ),
        ),
        _task(
            "apply_matching_order",
            "match",
            CORRECT,
            LAYOUT,
            PROPOSE,
            PROOF,
            Call("replace_links", page="{page}", links="{candidate.next}"),
            Assistant(("The proof agrees. {result}",)),
        ),
        _task(
            "hold_conflicting_order",
            "conflict",
            CORRECT,
            LAYOUT,
            PROPOSE,
            PROOF,
            Assistant(
                (
                    "No changes: layout gives {candidate.next}, but the proof gives {proof.next}.",
                )
            ),
        ),
        _task(
            "hold_unresolved_overlap",
            "overlap",
            CORRECT,
            LAYOUT,
            PROPOSE,
            Assistant(
                (
                    "No changes: blocks {candidate.overlap} overlap, so the link order is unresolved.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    fn.__name__: (direct_case, fn)
    for fn in (page_layout, propose, proof_order, saved_links, replace_links)
}
