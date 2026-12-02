"""Resolve infographic cross-references by source and destination anchors, not badge numbers."""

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


MODES = (
    "plain",
    "duplicate",
    "badge_conflict",
    "target_conflict",
    "dangling",
    "no_link",
    "no_visual",
)


def _fixtures():
    rng = Random(57609)
    editions, artwork, transcripts = {}, {}, {}
    for sources, destinations in (
        (("intro", "totals"), ("materials", "cost", "notes")),
        (("overview", "timeline"), ("intake", "schedule", "credits")),
        (("lead", "sidebar"), ("visits", "returns", "sources")),
        (("caption", "takeaway"), ("wood", "metal", "methods")),
    ):
        for mode in MODES:
            for _ in range(12):
                page, art, linear = (f"{rng.getrandbits(48):012x}" for _ in range(3))
                start, other_start = rng.sample(sources, 2)
                target, other_target, spare = rng.sample(destinations, 3)
                badge, other_badge, spare_badge = rng.sample(range(1, 10), 3)
                editions[page] = (art, linear, start)
                visual = {
                    start: (badge, target),
                    other_start: (other_badge, other_target),
                }
                spoken = visual.copy()
                if mode == "duplicate":
                    visual[other_start] = spoken[other_start] = (badge, other_target)
                elif mode == "badge_conflict":
                    spoken[start] = (spare_badge, target)
                elif mode == "target_conflict":
                    spoken[start] = (badge, other_target)
                elif mode == "no_link":
                    del spoken[start]
                elif mode == "no_visual":
                    del visual[start]
                order = list(rng.sample((target, other_target, spare), 3))
                if mode == "dangling":
                    order.remove(target)
                artwork[art] = {
                    source: visual[source]
                    for source in rng.sample(tuple(visual), len(visual))
                }
                transcripts[linear] = (
                    tuple(order),
                    {
                        source: spoken[source]
                        for source in rng.sample(tuple(spoken), len(spoken))
                    },
                )
    return editions, artwork, transcripts


EDITIONS, ARTWORK, TRANSCRIPTS = _fixtures()


def _index(page):
    art, linear, _ = EDITIONS[page]
    return {"art": art, "linear": linear}


def _format_links(links):
    return "; ".join(
        f"#{source} [{badge}] → #{target}" for source, (badge, target) in links.items()
    )


def _visual(art):
    return {"callouts": _format_links(ARTWORK[art])}


def _linear(linear):
    order, links = TRANSCRIPTS[linear]
    return {
        "order": " → ".join(f"#{anchor}" for anchor in order),
        "links": _format_links(links),
    }


def _order(linear):
    return {"order": _linear(linear)["order"]}


def _number(art, badge):
    matches = {
        source: link for source, link in ARTWORK[art].items() if str(link[0]) == badge
    }
    return {"matches": _format_links(matches) or "none"}


def _compare(start, art, linear):
    visual = ARTWORK[art].get(start)
    order, links = TRANSCRIPTS[linear]
    spoken = links.get(start)
    if visual is None:
        return f"No visual callout is mapped at #{start}. The linear link names #{spoken[1]}, but it cannot verify a visual match."
    badge, target = visual
    if spoken is None:
        return f"The visual callout points to #{target}; no linear link is recorded at #{start}. Agreement is unverified."
    linear_badge, linear_target = spoken
    findings = []
    if target != linear_target:
        findings.append(f"Targets disagree: visual #{target}, linear #{linear_target}.")
    else:
        findings.append(f"Both links at #{start} name #{target}.")
    if badge != linear_badge:
        findings.append(
            f"Badge numbers disagree: visual [{badge}], linear [{linear_badge}]."
        )
    if linear_target in order:
        findings.append(
            f"#{linear_target} is item {order.index(linear_target) + 1} in reading order."
        )
    else:
        findings.append(
            f"#{linear_target} is missing from reading order, so the linear link is dangling."
        )
    return " ".join(findings)


def _cases(rng, count):
    for page in rng.sample(tuple(EDITIONS), count):
        art, linear, start = EDITIONS[page]
        callouts = ARTWORK[art]
        badge, _ = callouts.get(start, next(iter(callouts.values())))
        matches = sum(number == badge for number, _ in callouts.values())
        clarification = (
            "Which source anchor do you mean?"
            if matches > 1
            else "This identifies the visual callout only; no replacement target was specified."
        )
        yield {
            "page": page,
            "art": art,
            "linear": linear,
            "origin": start,
            "badge": str(badge),
            "finding": _compare(start, art, linear),
            "clarification": clarification,
        }


def _lookup(tool, field, prompts, reply):
    trace = (
        User(prompts),
        Call(tool, **{field: "{" + field + "}"}),
        Assistant((reply,)),
    )
    return Task(tool, (trace,), _cases)


AUDIT = User(
    (
        "On page {page}, does the visual callout at #{origin} resolve to the same heading in the linear version? Check the badge too.",
        "Trace #{origin} on {page} across the visual map and reading export; flag target or badge disagreements and dangling links.",
        "For {page} and source #{origin}, verify the visual callout against the linear cross-reference and its reading order. No edits.",
    )
)

PAGE = Parameter(("page", "edition_ref"))
ART = Parameter(("art", "layout_ref"))
LINEAR = Parameter(("linear", "reading_export"))
BADGE = Parameter(("badge", "printed_number"))

SCHEMA = Schema(
    "makers_infographic_reading_order_cross_reference",
    (
        Tool(
            "index",
            ("reference_exports", "layout_reading_refs"),
            (
                "Get the visual map and linear reading export refs for a page.",
                "Find the paired reference records for this edition.",
            ),
            (PAGE,),
        ),
        Tool(
            "visual",
            ("visual_callouts", "layout_anchors"),
            (
                "Read visual callouts with source anchors, badges, and intended targets.",
                "Get the layout's callout mapping.",
            ),
            (ART,),
        ),
        Tool(
            "linear",
            ("linear_links", "reading_crossrefs"),
            (
                "Read the linear heading order and links actually exported.",
                "Get ordered headings and rendered cross-references.",
            ),
            (LINEAR,),
        ),
        Tool(
            "order",
            ("heading_order", "linear_headings"),
            (
                "List heading anchors in linear order, excluding links.",
                "Read only the reading sequence of heading anchors.",
            ),
            (LINEAR,),
        ),
        Tool(
            "number",
            ("badge_occurrences", "lookup_visual_number"),
            (
                "Find all visual callouts with the given printed badge.",
                "Search the layout by displayed callout number.",
            ),
            (ART, BADGE),
        ),
    ),
    (
        Task(
            "audit",
            (
                (
                    AUDIT,
                    Call("index", page="{page}", save_as="index"),
                    Call("visual", art="{index.art}", save_as="visual_obs"),
                    Call("linear", linear="{index.linear}"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "visual",
            "art",
            (
                "List the visual callouts and target anchors in layout {art}.",
                "Read the saved visual callout map for {art}, not the linear links.",
                "What source-to-target links are drawn on artwork {art}?",
            ),
            "{result.callouts}.",
        ),
        _lookup(
            "linear",
            "linear",
            (
                "Show the exported heading sequence and linear links for {linear}.",
                "Pull the actual reading-order links and headings from {linear}.",
                "For {linear}, read back the linear callout links along with the order.",
            ),
            "Headings: {result.order}. Links: {result.links}.",
        ),
        _lookup(
            "order",
            "linear",
            (
                "Which heading anchors occur in {linear}, in reading order? No links.",
                "Read only the ordered headings for export {linear}.",
                "Give me the heading sequence from {linear}, not the cross-references.",
            ),
            "{result.order}.",
        ),
        Task(
            "number",
            (
                (
                    User(
                        (
                            "Badge [{badge}] on artwork {art} may need a retarget. First identify the callout; don't guess which one.",
                            "Find badge [{badge}] on layout {art} before we decide where it should link.",
                            "I only have printed number [{badge}] from {art}. What callout could I mean? Don't change anything.",
                        )
                    ),
                    Call("number", art="{art}", badge="{badge}"),
                    Assistant(("{result.matches}. {clarification}",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "visual": (direct_case, _visual),
    "linear": (direct_case, _linear),
    "order": (direct_case, _order),
    "number": (direct_case, _number),
}
