"""Separate registration entries, display bases, and physical pieces."""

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


def _counts(groups):
    """Format counts of roster entries, their bases, and pieces on those bases."""
    return f"{len(groups)} entries, {sum(map(len, groups))} bases, {sum(map(sum, groups))} pieces"


def _build():
    """Pair the registration sheet with separate intake and walk records."""
    rng = Random(91831)
    records = {}
    pools = {key: [] for key in ("clear", "pending", "match", "mismatch")}
    for number in rng.sample(range(10000, 99999), 1100):
        exhibit = f"E{number}"
        names = rng.sample(
            ("fern court", "tram stop", "orchard", "pond", "reading nook"),
            rng.randint(1, 3),
        )
        groups = [[rng.randint(1, 4) for _ in range(rng.randint(1, 2))] for _ in names]
        companion = rng.choice(("bench", "planter", "birdbath", "signboard"))
        pending = rng.choice((False, True))
        counts = _counts(groups)
        # The walk is recorded separately and can omit a mount or count an extra piece.
        observed = [group.copy() for group in groups]
        difference = rng.randrange(5)
        if difference == 0:
            observed[0][0] += 1
        elif difference == 1:
            observed[0].pop()
            if not observed[0]:
                del observed[0]
        drawn = _counts(observed)
        layout = {
            "sheet": f"G{rng.randrange(100000, 999999)}",
            "rows": "; ".join(
                f"{name}: {' + '.join(map(str, group))}"
                for name, group in zip(names, groups)
            ),
        }
        intake = {
            "companion": companion if pending else "none",
            "status": "unassigned" if pending else "clear",
        }
        records[exhibit] = (layout, intake, {"counts": drawn}, counts)
        case = {"exhibit": exhibit, "counts": counts}
        pools["pending" if pending else "clear"].append(case)
        pools["match" if drawn == counts else "mismatch"].append(case)
    return records, pools, pools["clear"] + pools["pending"]


RECORDS, POOLS, ALL = _build()
RULE = {
    "method": "One entry per named row; each number is the piece count on one base. Exclude unassigned companions."
}


def _rule(exhibit):
    """Read the exhibition grouping rule."""
    return RULE


def _read(exhibit, *, index):
    """Read one local exhibition record."""
    return RECORDS[exhibit][index]


def _draft(exhibit, sheet, counts):
    """Save only a complete registration tally to the draft card."""
    layout, intake, _, expected = RECORDS[exhibit]
    if sheet != layout["sheet"] or intake["status"] != "clear" or counts != expected:
        return {"status": "not saved"}
    return {"status": "draft saved"}


def _cases(rng, count, *, outcome):
    """Sample overlapping exhibitions for each request."""
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, steps, reply, outcome=None):
    """Build one trace with an optional evidence-based outcome split."""
    return Task(
        key, ((request, *steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "entry_ref"))
GET_RULE = Call("rule", exhibit="{exhibit}", save_as="rule")
SHEET = Call("sheet", exhibit="{exhibit}", save_as="layout")
WALK = Call("walk", exhibit="{exhibit}", save_as="walk")
INTAKE = Call("intake", exhibit="{exhibit}", save_as="intake")
SAVE = Call("draft", exhibit="{exhibit}", sheet="{layout.sheet}", counts="{counts}")
RECONCILE = User(
    (
        "Does the independent floor tally for {exhibit} agree with the confirmed grouping sheet? Compare using the show rule.",
        "Reconcile the registered grouping for {exhibit} with the walk count, using the exhibition rule. Don't edit anything.",
        "Cross-check the confirmed entries, bases and pieces of {exhibit}: use the grouping rule and compare the sheet to the floor count.",
    )
)
DRAFT = User(
    (
        "Use the show rule to count {exhibit} and save a draft tally only if intake has no unassigned companion.",
        "Can you draft the entry, base and piece counts for {exhibit}? Follow the show rule and don't save if a companion is still unassigned.",
        "For {exhibit}, save the grouping-rule tally to the draft card if intake is clear. If a companion is unassigned, report but don't save.",
    )
)

SCHEMA = Schema(
    "miniature_exhibition_entry_base_grouping",
    (
        Tool(
            "rule",
            ("grouping_rule", "show_count_policy"),
            (
                "Read entry, base and piece counting rules.",
                "Get the show's grouping method.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "sheet",
            ("base_grouping_sheet", "read_mount_roster"),
            (
                "Read confirmed rows and piece counts per base.",
                "Fetch the registered base layout.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "walk",
            ("floor_walk_tally", "read_aisle_count"),
            (
                "Read independently counted confirmed displays.",
                "Fetch the floor observer's tally.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "intake",
            ("companion_intake", "read_loose_piece_log"),
            (
                "Check for an unassigned companion.",
                "Read the intake status of a loose accessory.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "draft",
            ("save_draft_tally", "write_count_card"),
            (
                "Save the complete grouping tally as a draft.",
                "Write eligible counts to the draft card.",
            ),
            (
                EXHIBIT,
                Parameter(("sheet", "layout_ref")),
                Parameter(("counts", "tally")),
            ),
        ),
    ),
    (
        _task(
            "policy",
            User(
                (
                    "What grouping rule applies to {exhibit}?",
                    "How does this show count {exhibit}? Just the policy.",
                    "Fetch the entry, base and piece counting rule for {exhibit}.",
                )
            ),
            (GET_RULE,),
            "{rule.method}",
        ),
        _task(
            "layout",
            User(
                (
                    "Show the confirmed rows and per-base piece figures for {exhibit}.",
                    "Give me the registered base layout for {exhibit}, not a total.",
                    "Which rows and per-base counts are on the grouping sheet for {exhibit}?",
                )
            ),
            (SHEET,),
            "Confirmed rows: {layout.rows}.",
        ),
        _task(
            "floor",
            User(
                (
                    "Read the independent floor tally for {exhibit} as recorded.",
                    "How many entries, bases and pieces did the floor observer count for {exhibit}?",
                    "Report the walk count for {exhibit}, not the grouping-sheet count.",
                )
            ),
            (WALK,),
            "The floor tally records {walk.counts}.",
        ),
        _task(
            "agree",
            RECONCILE,
            (GET_RULE, SHEET, WALK),
            "Yes. Both sources give {counts} for confirmed items.",
            "match",
        ),
        _task(
            "disagree",
            RECONCILE,
            (GET_RULE, SHEET, WALK),
            "No. The sheet gives {counts}; the floor gives {walk.counts}.",
            "mismatch",
        ),
        _task(
            "draft_clear",
            DRAFT,
            (INTAKE, GET_RULE, SHEET, SAVE),
            "{result.status}: {counts}.",
            "clear",
        ),
        _task(
            "draft_pending",
            DRAFT,
            (INTAKE, GET_RULE, SHEET),
            "Confirmed subtotal: {counts}. The {intake.companion} is unassigned, so nothing was saved.",
            "pending",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rule": (direct_case, _rule),
    "sheet": (direct_case, partial(_read, index=0)),
    "intake": (direct_case, partial(_read, index=1)),
    "walk": (direct_case, partial(_read, index=2)),
    "draft": (direct_case, _draft),
}
