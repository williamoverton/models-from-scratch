"""Distinguish button objects, documentary sets, and overlapping display links."""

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


def _records():
    rng = Random(128680)
    records = {}
    for number in rng.sample(range(1400, 9900), 420):
        tags = rng.sample(list("ABCDEFGHJKLMNPQ"), rng.randint(4, 6))
        sets = rng.sample(
            ("Willow", "Coal", "Pearl", "Oak", "Slate"), rng.randint(1, 2)
        )
        membership = [*sets, *(rng.choice([*sets, "-"]) for _ in tags[len(sets) :])]
        rng.shuffle(membership)
        illegible = set(rng.sample(tags, rng.randint(1, 2)))
        accessions = rng.sample(range(110, 988), len(tags))
        objects = {
            tag: ("?" if tag in illegible else str(accession), group)
            for tag, accession, group in zip(tags, accessions, membership, strict=True)
        }
        first = rng.sample(tags, rng.randint(2, len(tags) - 1))
        second = [
            rng.choice(first),
            rng.choice([tag for tag in tags if tag not in first]),
        ]
        displays = {"Motifs": sorted(first), "Fastenings": sorted(second)}
        if rng.choice((True, False)):
            displays["Materials"] = rng.sample(tags, 2)
        panel_objects = list(tags)
        panel_sets = list(sets)
        panel_links = [
            (group, tag) for group, members in displays.items() for tag in members
        ]
        # The printed panel reflects a separate editorial snapshot, sometimes stale.
        change = rng.choice(("none", "none", "object", "set", "link"))
        if change == "object":
            panel_objects.remove(rng.choice(tags))
        elif change == "set":
            panel_sets.append("former set")
        elif change == "link":
            panel_links.pop(rng.randrange(len(panel_links)))
        records[f"CB-{number}"] = (
            objects,
            displays,
            (len(panel_objects), len(panel_sets), len(panel_links)),
        )
    return records


RECORDS = _records()


def _roster(case):
    return {
        "tag: accession/set": {
            tag: f"{accession}/{group}"
            for tag, (accession, group) in RECORDS[case][0].items()
        }
    }


def _displays(case):
    return {
        "groups": {group: "".join(tags) for group, tags in RECORDS[case][1].items()}
    }


def _panel(case):
    objects, sets, links = RECORDS[case][2]
    return {"objects": objects, "sets": sets, "links": links}


def _set_card(case, set_name):
    return {
        "tags": ", ".join(
            tag for tag, (_, group) in RECORDS[case][0].items() if group == set_name
        )
        or "none"
    }


def _object_card(case, tag):
    accession, group = RECORDS[case][0][tag]
    return {"exact_accession": accession, "documented_set": group}


def _counts(case):
    roster, displays, _ = RECORDS[case]
    return (
        len(roster),
        len({group for _, group in roster.values()} - {"-"}),
        sum(map(len, displays.values())),
    )


def _cases(rng, count, *, comparison=None, known=None):
    pool = [
        name
        for name, (_, _, panel) in RECORDS.items()
        if comparison is None or (_counts(name) == panel) == comparison
    ]
    for case in rng.choices(pool, k=count):
        roster, displays, _ = RECORDS[case]
        objects, sets, links = _counts(case)
        tags = [
            tag
            for tag, (accession, _) in roster.items()
            if known is None or (accession != "?") == known
        ]
        yield {
            "case": case,
            "objects": objects,
            "sets": sets,
            "links": links,
            "displays": len(displays),
            "set_name": rng.choice(
                sorted({group for _, group in roster.values()} - {"-"})
            ),
            "tag": rng.choice(tags),
            "missing": ", ".join(
                tag for tag, (accession, _) in roster.items() if accession == "?"
            ),
        }


AUDIT = User(
    (
        "Audit the panel for {case}: separately count button objects, documented accession sets and object-to-display memberships. Include objects whose exact accession is missing.",
        "For {case}, reconcile the printed tally with the roster and display plan. Count unique objects and sets, but count each display link; flag unknown accessions.",
        "Check all three published totals in {case}: objects, numbered sets and display memberships, even where a button lacks an exact accession.",
    )
)

DRAFT = User(
    (
        "For the draft label in {case}, give the exact accession for tag {tag} if documented; otherwise leave it blank.",
        "Look up the accession wording for {case}, tag {tag}. Don't substitute the set name or display tag if it isn't recorded.",
        "Can I put an exact accession on the draft for {tag} in {case}? Use the object record only; leave the field unset if unknown.",
    )
)


def _audit(matches):
    counts = "Roster and plan: {objects} objects, {sets} accession sets, {links} display memberships. Missing exact accession: {missing}."
    comparison = (
        " The printed panel agrees."
        if matches
        else " The printed panel disagrees: {panel.objects} objects, {panel.sets} sets, {panel.links} memberships."
    )
    trace = (
        AUDIT,
        Call("roster", case="{case}", save_as="roster"),
        Call("displays", case="{case}", save_as="plan"),
        Call("panel", case="{case}", save_as="panel"),
        Assistant((counts + comparison,)),
    )
    return Task(
        "panel_matches" if matches else "panel_differs",
        (trace,),
        partial(_cases, comparison=matches),
    )


def _draft(known):
    answer = (
        "Use exact accession {result.exact_accession} for object tag {tag}."
        if known
        else "Leave the accession blank for tag {tag}. An object tag or documented set is not an exact accession."
    )
    return Task(
        "exact_accession" if known else "unknown_accession",
        ((DRAFT, Call("object", case="{case}", tag="{tag}"), Assistant((answer,))),),
        partial(_cases, known=known),
    )


def _read(tool, prompts, answer, **arguments):
    return Task(
        f"read_{tool}",
        (
            (
                User(prompts),
                Call(tool, case="{case}", **arguments),
                Assistant((answer,)),
            ),
        ),
        _cases,
    )


CASE = Parameter(("case", "cabinet_file"))
SCHEMA = Schema(
    id="museum_button_numbered_set_vs_display_group",
    offer_all_tools=True,
    tools=(
        Tool(
            "roster",
            ("button_roster", "accession_rows"),
            (
                "Read object tags, exact accessions and set names (? unknown, - no set).",
                "List unique objects with accession and set; ? is unknown, - is no set.",
            ),
            (CASE,),
        ),
        Tool(
            "displays",
            ("display_memberships", "case_display_plan"),
            (
                "List one-letter object tags by display group.",
                "Read the planned display groups and their object links.",
            ),
            (CASE,),
        ),
        Tool(
            "panel",
            ("printed_totals", "caption_tallies"),
            (
                "Read the printed panel's three totals.",
                "Fetch published objects, sets and links counts.",
            ),
            (CASE,),
        ),
        Tool(
            "set",
            ("numbered_set_card", "lookup_accession_set"),
            (
                "Read the tagged members of one documentary accession set.",
                "Find objects on the selected set card, not the display plan.",
            ),
            (CASE, Parameter(("set_name", "set_record"))),
        ),
        Tool(
            "object",
            ("button_object_card", "lookup_tag_accession"),
            (
                "Read exact accession and set for one object tag (? unknown).",
                "Look up an individual object card; ? marks no exact accession.",
            ),
            (CASE, Parameter(("tag", "object_tag"))),
        ),
    ),
    tasks=(
        _audit(True),
        _audit(False),
        _draft(True),
        _draft(False),
        _read(
            "roster",
            (
                "How many buttons are on the roster for {case}, including unnumbered ones?",
                "Count the object records in {case}, not the display placements or accession sets.",
                "For {case}, I need a roster object count and the tags missing exact accessions.",
            ),
            "The roster lists {objects} objects. Exact accession missing: {missing}.",
        ),
        _read(
            "displays",
            (
                "How many display groups and memberships does {case} plan?",
                "Count the group headings and all memberships for {case}; don't deduplicate across displays.",
                "For {case}, how many display placements are planned across how many groups?",
            ),
            "The plan has {links} memberships across {displays} display groups.",
        ),
        _read(
            "panel",
            (
                "What three numbers are printed on {case}'s display panel? Don't recalculate.",
                "For {case}, transcribe the object, set and membership tallies the panel claims.",
                "Read the published counts for {case} as written, without auditing them.",
            ),
            "The panel states {result.objects} objects, {result.sets} sets, {result.links} display memberships.",
        ),
        _read(
            "set",
            (
                "Which object tags are documented in the {set_name} set in {case}?",
                "Read the accession set card for {case} / {set_name}, not nearby display labels.",
                "For {case}, list the buttons by tag that actually belong to accession set {set_name}.",
            ),
            "Tags on the {set_name} set card: {result.tags}.",
            set_name="{set_name}",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("roster", _roster),
        ("displays", _displays),
        ("panel", _panel),
        ("set", _set_card),
        ("object", _object_card),
    )
}
