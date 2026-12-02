"""Draft bounded fictional token-pool handoffs from independently counted pockets."""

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
    rng = Random(65921)
    numbers = iter(rng.sample(range(1000, 10000), 7 * 180))
    sheets, counts, limits, disputes, custody, refs = {}, {}, {}, {}, {}, []
    outcomes = [kind for kind in range(6) for _ in range(30)]
    rng.shuffle(outcomes)
    for kind in outcomes:
        sheet, count, limit, docket, handoff, pool, other = (
            f"{p}{next(numbers)}" for p in "SCIDHPP"
        )
        a, b = (rng.randint(3, 13) for _ in range(2))
        spent_a, spent_b = (rng.randint(1, 8) for _ in range(2))
        flagged = rng.randint(0, 5)
        sheets[sheet] = {
            "pool": pool,
            "count_ref": count,
            "intake_ref": limit,
            "opened_a": a + spent_a,
            "spent_a": spent_a,
            "opened_b": b + spent_b,
            "spent_b": spent_b,
            "flagged": flagged,
        }
        counts[count] = {
            "pool": other if kind == 5 else pool,
            "a": a - rng.randint(1, 2) if kind in (2, 4) else a,
            "b": b + rng.randint(1, 3) if kind == 4 else b,
            "flagged": flagged + 1 if kind == 3 else flagged,
        }
        limits[limit] = {
            "pool": pool,
            "max_units": rng.randint(1, 3) if kind in (1, 2) else a + b + 2,
        }
        disputes[docket] = {
            "pool": pool,
            "note": rng.choice(
                (
                    "number tag missing",
                    "two conflicting return slips",
                    "initials unmatched",
                    "pouch label illegible",
                )
            ),
        }
        custody[handoff] = {
            "pool": pool,
            "last_holder": rng.choice(
                ("floor steward", "pouch checker", "intake volunteer")
            ),
            "record": rng.choice(
                ("acknowledged", "receipt unsigned", "awaiting pickup")
            ),
        }
        refs.append((sheet, count, limit, docket, handoff))
    return sheets, counts, limits, disputes, custody, refs


SHEETS, COUNTS, LIMITS, DISPUTES, CUSTODY, REFS = _fixtures()


def _sheet(sheet):
    return SHEETS[sheet]


def _count(count):
    return COUNTS[count]


def _limit(intake):
    return LIMITS[intake]


def _dispute(docket):
    return DISPUTES[docket]


def _custody(handoff):
    return CUSTODY[handoff]


def _plan(sheet, count, intake):
    if not (sheet["pool"] == count["pool"] == intake["pool"]):
        return f"The count covers {count['pool']}, not {sheet['pool']}. No release quantity can be verified."
    clean, held, mismatches = 0, count["flagged"], []
    for pocket in ("a", "b"):
        logged = sheet[f"opened_{pocket}"] - sheet[f"spent_{pocket}"]
        seen = count[pocket]
        if logged == seen:
            clean += seen
        else:
            held += seen
            mismatches.append(f"{pocket} {logged} logged/{seen} counted")
    if sheet["flagged"] != count["flagged"]:
        mismatches.append(
            f"flagged {sheet['flagged']} logged/{count['flagged']} counted"
        )
    eligible = min(clean, intake["max_units"])
    result = (
        f"Draft only: up to {eligible} units to intake; {clean - eligible} confirmed units stay back. "
        f"Keep {held} physically counted units separate as disputed."
    )
    return result + (f" Differences: {'; '.join(mismatches)}." if mismatches else "")


def _cases(rng, count):
    for _ in range(count):
        sheet, count_ref, intake, docket, handoff = rng.choice(REFS)
        yield dict(
            sheet=sheet,
            count=count_ref,
            intake=intake,
            docket=docket,
            handoff=handoff,
            plan=_plan(_sheet(sheet), _count(count_ref), _limit(intake)),
        )


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SHEET = Parameter(("sheet", "closeout_ref"))
COUNT = Parameter(("count", "pocket_tally"))
INTAKE = Parameter(("intake", "intake_ref"))
DOCKET = Parameter(("docket", "dispute_ref"))
HANDOFF = Parameter(("handoff", "handoff_ref"))

SCHEMA = Schema(
    id="art_day_token_unspent_pool_release_handoff",
    tools=(
        Tool(
            "sheet",
            ("unspent_close_sheet", "read_pool_worksheet"),
            (
                "Read opened, spent and flagged units and linked refs.",
                "Get the book counts and cross-check refs by close sheet.",
            ),
            (SHEET,),
        ),
        Tool(
            "count",
            ("read_pocket_tally", "independent_pool_count"),
            (
                "Read physically counted units by pocket and pool.",
                "Get the independent unspent and flagged pocket tallies.",
            ),
            (COUNT,),
        ),
        Tool(
            "limit",
            ("intake_unit_limit", "read_handoff_ceiling"),
            (
                "Read the maximum units intake can take.",
                "Get the receiving limit for a specific pool.",
            ),
            (INTAKE,),
        ),
        Tool(
            "dispute",
            ("read_dispute_docket", "pool_exception_note"),
            (
                "Read the documented reason for holding flagged units.",
                "Get an open discrepancy note, not counts or permission.",
            ),
            (DOCKET,),
        ),
        Tool(
            "custody",
            ("check_handoff_receipt", "read_custody_status"),
            (
                "Read an existing handoff receipt; no transfer.",
                "Get the last recorded custody status for a handoff.",
            ),
            (HANDOFF,),
        ),
    ),
    tasks=(
        _task(
            "draft_closeout",
            (
                "Draft a pretend-token handoff from {sheet}. Check the same pool's count and intake cap. Clear only matching pockets, carry disputes separately, move nothing.",
                "What could go to intake from {sheet}? Cross-check pockets and cap; quarantine flagged or mismatched pockets. Draft only.",
                "Use {sheet} for a dry closeout. Reconcile the same pool's on-hand counts by pocket and bound the matching units by intake capacity; separate the rest if disputed.",
            ),
            Call("sheet", sheet="{sheet}", save_as="worksheet"),
            Call("count", count="{worksheet.count_ref}", save_as="physical"),
            Call("limit", intake="{worksheet.intake_ref}"),
            Assistant(("{plan}",)),
        ),
        _task(
            "book_only",
            (
                "Read the opened and spent quantities and flagged total on {sheet}, not the floor tally.",
                "What's written on {sheet} for each pocket and the flagged reserve? No handoff review.",
                "Pull the book values for {sheet}; I just want opened, spent and flagged units.",
            ),
            Call("sheet", sheet="{sheet}"),
            Assistant(
                (
                    "{result.pool} worksheet: A opened {result.opened_a}, spent {result.spent_a}; B opened {result.opened_b}, spent {result.spent_b}; {result.flagged} flagged.",
                )
            ),
        ),
        _task(
            "floor_only",
            (
                "How many physical unspent tokens are in each pocket on {count}? Include flagged units.",
                "Read the count for {count}; don't infer it from the worksheet.",
                "What's the actual pocket tally and its pool on {count}?",
            ),
            Call("count", count="{count}"),
            Assistant(
                (
                    "{result.pool} tally: A {result.a}, B {result.b}, flagged {result.flagged}.",
                )
            ),
        ),
        _task(
            "intake_limit",
            (
                "What's the receiving ceiling at intake ref {intake}? Don't calculate a proposed handoff.",
                "Read how many pretend token units intake {intake} can accept, and from which pool.",
                "Get the posted capacity on {intake}; I don't need a count or custody check.",
            ),
            Call("limit", intake="{intake}"),
            Assistant(
                (
                    "Intake can take at most {result.max_units} units from {result.pool}.",
                )
            ),
        ),
        _task(
            "dispute_only",
            (
                "Why are the tokens on docket {docket} being carried separately?",
                "Pull the discrepancy note on {docket}; no clearance decision needed.",
                "What's the unresolved issue on {docket}, and which pool does it concern?",
            ),
            Call("dispute", docket="{docket}"),
            Assistant(("For pool {result.pool}: {result.note}.",)),
        ),
        _task(
            "receipt_not_authority",
            (
                "I only have existing receipt {handoff}, no tally or signoff. Can this clear more units? Check custody first.",
                "Read receipt {handoff}. Someone suggested releasing the rest, but we don't have counts or approval.",
                "Could you check where {handoff} stands? I don't know the quantities or have a release instruction.",
            ),
            Call("custody", handoff="{handoff}"),
            Assistant(
                (
                    "Receipt: {result.last_holder}, {result.record}. It doesn't verify any further release. No units moved.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "sheet": (direct_case, _sheet),
    "count": (direct_case, _count),
    "limit": (direct_case, _limit),
    "dispute": (direct_case, _dispute),
    "custody": (direct_case, _custody),
}
