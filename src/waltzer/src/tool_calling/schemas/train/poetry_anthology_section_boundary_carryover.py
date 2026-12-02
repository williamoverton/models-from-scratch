"""Preview anthology moves without crossing epigraph ownership boundaries."""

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


POEMS = (
    "Driftwood",
    "Last Bell",
    "Night Ferry",
    "Loam",
    "Red Kite",
    "Rime",
    "Cold Hearth",
    "Shoal",
)
SECTIONS = (
    "Soundings",
    "Landward",
    "Blue Hour",
    "Floodmark",
    "Afterlight",
    "Silt and Salt",
)
OWNERSHIP = ("poem", "section", "pinned", "unclear")


def _fixtures():
    rng = Random(83629)
    ids = rng.sample(range(1000, 10000), 240 * len(OWNERSHIP))
    modes = list(OWNERSHIP) * 240
    rng.shuffle(modes)
    drafts, previews = {}, {}
    for number, mode in zip(ids, modes):
        draft = f"D{number}"
        poem = rng.choice(POEMS)
        source, destination = rng.sample(SECTIONS, 2)
        adjacent, opener, tail = rng.sample(
            ("reed", "flint", "web", "ink", "helm", "ash", "cord", "shell"), 3
        )
        preview = f"P{rng.randrange(10000, 99999)}"
        while preview in previews:
            preview = f"P{rng.randrange(10000, 99999)}"
        original = [opener, tail]
        observed = original.copy()
        if mode != "unclear":
            # The renderer independently inserts into its local lineup. A stale layout index can put
            # the incoming block after the following item instead of after the section opener.
            incoming = [adjacent, poem] if mode == "poem" else [poem]
            after = 2 if rng.randrange(4) == 0 else 1
            observed[after:after] = incoming
        source_left = adjacent if mode != "poem" else "none"
        observed_left = source_left
        if mode in ("pinned", "section") and rng.randrange(8) == 0:
            observed_left = "none"
        previews[preview] = {
            "order": " > ".join(observed),
            "source_kept": observed_left,
        }
        drafts[draft] = {
            "poem": poem,
            "source": source,
            "destination": destination,
            "adjacent": adjacent,
            "opener": opener,
            "tail": tail,
            "mode": mode,
            "preview": preview,
        }
    return drafts, previews


DRAFTS, PREVIEWS = _fixtures()


def _filing(draft, poem):
    data = DRAFTS[draft]
    if poem != data["poem"]:
        return {"status": "unfiled"}
    return {"source": data["source"], "neighbor": data["adjacent"]}


def _boundary(draft, section):
    data = DRAFTS[draft]
    if section != data["destination"]:
        return {"status": "no destination boundary"}
    return {"opener": data["opener"], "rule": "section epigraph; pinned first"}


def _ownership(draft, epigraph):
    data = DRAFTS[draft]
    if epigraph != data["adjacent"]:
        return {"status": "no link record"}
    mode = data["mode"]
    if mode == "poem":
        return {"link": data["poem"], "rule": "carry with poem", "carry": epigraph}
    if mode == "section":
        return {
            "link": data["source"],
            "rule": "section-owned; leave in place",
            "carry": "none",
        }
    if mode == "pinned":
        return {
            "link": data["poem"],
            "rule": "explicitly pinned here; leave in place",
            "carry": "none",
        }
    return {"rule": "adjacency only; no signed ownership or pin"}


def _proposal(opener, carry, poem, tail):
    return " > ".join(
        (opener, poem, tail) if carry == "none" else (opener, carry, poem, tail)
    )


def _stage(draft, poem, section, anchor, carry):
    data = DRAFTS[draft]
    boundary = _boundary(draft, section)
    ownership = _ownership(draft, data["adjacent"])
    if (
        poem != data["poem"]
        or anchor != boundary.get("opener")
        or carry != ownership.get("carry")
    ):
        return {"status": "move not staged"}
    return {
        "preview": data["preview"],
        "expected": _proposal(anchor, carry, poem, data["tail"]),
        "source_kept": data["adjacent"] if carry == "none" else "none",
    }


def _render(preview):
    return PREVIEWS[preview]


def _cases(rng, count, *, mode=None, staged=False):
    eligible = [
        ref
        for ref, data in DRAFTS.items()
        if (mode is None or mode == data["mode"])
        and (not staged or data["mode"] != "unclear")
    ]
    for draft in rng.sample(eligible, count):
        data = DRAFTS[draft]
        carry = data["adjacent"] if data["mode"] == "poem" else "none"
        observed = PREVIEWS[data["preview"]]
        expected = _proposal(data["opener"], carry, data["poem"], data["tail"])
        kept = data["adjacent"] if carry == "none" else "none"
        differences = []
        if observed["order"] != expected:
            differences.append("destination order")
        if observed["source_kept"] != kept:
            differences.append("source retention")
        verdict = (
            f"Mismatch in {' and '.join(differences)}; no publication."
            if differences
            else "The preview matches; nothing published."
        )
        yield {
            "draft": draft,
            "poem": data["poem"],
            "section": data["destination"],
            "epigraph": data["adjacent"],
            "preview": data["preview"],
            "verdict": verdict,
        }


MOVE = User(
    (
        "In preview only, move {poem} in {draft} into {section} right after its opener. Carry only unpinned poem-linked epigraphs; stop if ownership is unclear. Verify the render.",
        "For {draft}, preview {poem} immediately after the {section} opening epigraph. Leave section-owned or pinned epigraphs in place; don't move on an unclear link. Compare the render.",
        "Stage, don't publish: move {poem} in {draft} just after {section}'s opener. Take only an explicitly linked, unpinned poem epigraph; pause for an ambiguous tie. Check the rendered layout.",
    )
)
FILING = Call("filing", save_as="filing", draft="{draft}", poem="{poem}")
BOUNDARY = Call("boundary", save_as="boundary", draft="{draft}", section="{section}")


def _move(mode):
    calls = (
        FILING,
        Call("link", save_as="link", draft="{draft}", epigraph="{filing.neighbor}"),
    )
    if mode == "unclear":
        steps = (
            *calls,
            Assistant(
                (
                    "{filing.neighbor}: {link.rule}. I didn't stage a move; please confirm what owns the epigraph.",
                )
            ),
        )
    else:
        steps = (
            *calls,
            BOUNDARY,
            Call(
                "stage",
                save_as="receipt",
                draft="{draft}",
                poem="{poem}",
                section="{section}",
                anchor="{boundary.opener}",
                carry="{link.carry}",
            ),
            Call("render", preview="{receipt.preview}"),
            Assistant(
                (
                    "Expected {receipt.expected} (source keeps: {receipt.source_kept}); rendered {result.order} (keeps: {result.source_kept}). {verdict}",
                )
            ),
        )
    return Task(f"move_{mode}", ((MOVE, *steps),), partial(_cases, mode=mode))


DRAFT = Parameter(("draft", "working_issue"))
POEM = Parameter(("poem", "poem_title"))
SECTION = Parameter(("section", "section_title"))
EPIGRAPH = Parameter(("epigraph", "epigraph_key"))
PREVIEW = Parameter(("preview", "preview_id"))
SCHEMA = Schema(
    "poetry_anthology_section_boundary_carryover",
    (
        Tool(
            "filing",
            ("poem_filing", "source_poem_slot"),
            (
                "Find a poem's section and neighboring epigraph.",
                "Read the source filing for a poem.",
            ),
            (DRAFT, POEM),
        ),
        Tool(
            "boundary",
            ("section_opener", "destination_boundary"),
            (
                "Read the destination's opening anchor.",
                "Find the pinned first item of a section.",
            ),
            (DRAFT, SECTION),
        ),
        Tool(
            "link",
            ("epigraph_ownership", "epigraph_pin_record"),
            (
                "Read ownership and pins for an epigraph.",
                "Check signed carryover instructions.",
            ),
            (DRAFT, EPIGRAPH),
        ),
        Tool(
            "stage",
            ("stage_anthology_move", "preview_poem_move"),
            (
                "Stage after an anchor; carry a key or 'none'.",
                "Build a preview move with an explicit carry choice (key or 'none').",
            ),
            (
                DRAFT,
                POEM,
                SECTION,
                Parameter(("anchor", "insert_after")),
                Parameter(("carry", "carry_key")),
            ),
        ),
        Tool(
            "render",
            ("read_preview_layout", "inspect_preview_order"),
            (
                "Read rendered order and retained source epigraph.",
                "Inspect a preview's observed layout.",
            ),
            (PREVIEW,),
        ),
    ),
    (
        *(_move(mode) for mode in OWNERSHIP),
        Task(
            "filing",
            (
                (
                    User(
                        (
                            "Where is {poem} currently filed in {draft}, and what epigraph is next to it?",
                            "Locate {poem}'s source section and neighboring epigraph in {draft}.",
                            "Read {draft}'s filing for {poem}; give me the section and epigraph key.",
                        )
                    ),
                    FILING,
                    Assistant(
                        ("{filing.source}; adjacent epigraph: {filing.neighbor}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "boundary",
            (
                (
                    User(
                        (
                            "What's the opening anchor of {section} in {draft}?",
                            "Find the pinned first item in {draft}'s {section} section.",
                            "Look up the opener key and placement rule for {section} in {draft}.",
                        )
                    ),
                    BOUNDARY,
                    Assistant(("{boundary.opener}: {boundary.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ownership",
            (
                (
                    User(
                        (
                            "Read the carryover rule for {epigraph} in {draft} without changing anything.",
                            "Does {draft} say to carry or retain epigraph {epigraph}? Just check the signed record.",
                            "Look up attachment or pin instructions for {draft}'s {epigraph} epigraph only.",
                        )
                    ),
                    Call("link", draft="{draft}", epigraph="{epigraph}"),
                    Assistant(("{epigraph}: {result.rule}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Read rendered preview {preview}; list the new order and what's kept at source.",
                            "What did {preview} render at the destination, and which source epigraph remains?",
                            "Inspect {preview}'s actual layout, including source retention. Don't stage another move.",
                        )
                    ),
                    Call("render", preview="{preview}"),
                    Assistant(
                        (
                            "Rendered: {result.order}. Source keeps: {result.source_kept}.",
                        )
                    ),
                ),
            ),
            partial(_cases, staged=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("filing", _filing),
        ("boundary", _boundary),
        ("link", _ownership),
        ("stage", _stage),
        ("render", _render),
    )
}
