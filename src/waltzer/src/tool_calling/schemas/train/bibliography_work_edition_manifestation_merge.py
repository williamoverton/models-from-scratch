"""Compare authority, edition and copy evidence before a local catalog merge."""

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


TITLE_HEADS = (
    "Alder",
    "Bay",
    "Copper",
    "Delta",
    "Elm",
    "Ferry",
    "Granite",
    "Harbor",
    "Inlet",
    "Juniper",
)
TITLE_ENDS = (
    "Atlas",
    "Gazetteer",
    "Almanac",
    "Index",
    "Directory",
    "Handbook",
    "Register",
    "Guide",
)
OUTCOMES = ("merge", "work", "edition", "carrier", "unclear", "blocked")


def _fixtures():
    rng = Random(43298)
    ids = iter(rng.sample(range(10000, 99000), 256 * len(OUTCOMES) * 7))
    rows, tickets = {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    subjects = [
        (a, b, edition)
        for a in TITLE_HEADS
        for b in TITLE_ENDS
        for edition in range(1, 7)
    ]
    for outcome in OUTCOMES:
        for a, b, edition in rng.sample(subjects, 256):
            pair = f"{next(ids)}/{next(ids)}"
            keep = rng.choice(pair.split("/"))
            work, other_work = (f"w{next(ids)}" for _ in range(2))
            product, other_product = (f"p{next(ids)}" for _ in range(2))
            ticket = f"m{next(ids)}"
            carrier, another = rng.sample(
                ("paperback", "hardback", "EPUB", "PDF", "large print"), 2
            )
            work_links = [work, other_work if outcome == "work" else work]
            nearby = (edition - 1 + rng.choice((-1, 1))) % 6 + 1
            editions = [edition, nearby if outcome == "edition" else edition]
            change_carrier = outcome == "carrier" and rng.choice((True, False))
            carriers = [carrier, another if change_carrier else carrier]
            products = [
                product,
                "unreadable"
                if outcome == "unclear"
                else other_product
                if outcome == "carrier" and not change_carrier
                else product,
            ]
            if rng.choice((True, False)):
                for values in (work_links, editions, carriers, products):
                    values.reverse()
            holds = ("record locked", "holdings transfer pending", "merge queue frozen")
            preview = (
                {"blocked": rng.choice(holds)}
                if outcome == "blocked"
                else {"ticket": ticket}
            )
            rows[pair] = {
                "keep": keep,
                "work": {"links": work_links},
                "edition": {"statements": editions, "title": f"{a} {b}"},
                "copy": {"carrier": carriers, "product": products},
                "preview": preview,
            }
            if outcome == "merge":
                tickets[ticket] = keep
            pools[outcome].append(pair)
    return rows, tickets, pools


ROWS, TICKETS, POOLS = _fixtures()


def _work(pair):
    return ROWS[pair]["work"]


def _edition(pair):
    return ROWS[pair]["edition"]


def _copy(pair):
    return ROWS[pair]["copy"]


def _preview(pair, keep):
    row = ROWS[pair]
    if keep not in pair.split("/"):
        return {"blocked": "survivor is not one of these records"}
    links, editions = row["work"]["links"], row["edition"]["statements"]
    carriers, products = row["copy"]["carrier"], row["copy"]["product"]
    if (
        links[0] != links[1]
        or editions[0] != editions[1]
        or carriers[0] != carriers[1]
        or products[0] != products[1]
        or "unreadable" in products
    ):
        return {"blocked": "duplicate manifestation not established"}
    preview = row["preview"]
    if "ticket" in preview:
        if TICKETS[preview["ticket"]] != keep:
            return {"blocked": "survivor differs from the queued plan"}
    return preview


def _merge(ticket):
    return (
        {"kept": TICKETS[ticket]}
        if ticket in TICKETS
        else {"error": "unknown merge ticket"}
    )


def _cases(rng, count, *, outcome):
    for pair in rng.sample(POOLS[outcome], count):
        row = ROWS[pair]
        copy = row["copy"]
        yield {
            "pair": pair,
            "keep": row["keep"],
            "difference": "carriers"
            if len(set(copy["carrier"])) > 1
            else "product codes",
        }


MERGE = User(
    (
        "Check {pair}. Merge only duplicate manifestations, keeping {keep}.",
        "If {pair} are confirmed copies of one manifestation, merge them into {keep}.",
        "Deduplicate {pair} into {keep} only if it's the same work, edition and manifestation.",
    )
)
REVIEW = User(
    (
        "Preview a duplicate merge for {pair} with {keep} kept. Don't apply it.",
        "Can {pair} be merged into {keep}? Check eligibility, but make no changes.",
        "Review whether keeping {keep} is viable for {pair}; preview only.",
    )
)
EVIDENCE = (
    Call("work", save_as="work", pair="{pair}"),
    Call("edition", save_as="edition", pair="{pair}"),
    Call("copy", save_as="copy", pair="{pair}"),
)
PREVIEW = Call("preview", save_as="plan", pair="{pair}", keep="{keep}")
FINDINGS = {
    "work": "The authority links differ ({work.links}); I did not merge the records.",
    "edition": "Same work, different edition statements ({edition.statements}). I kept both editions.",
    "carrier": "Same edition, but the {difference} differ. I kept both manifestations.",
    "unclear": "The product code is unreadable on one record. A shared edition and carrier don't prove duplication. No merge.",
}


def _branch(outcome):
    intent = REVIEW if outcome == "review" else MERGE
    if outcome == "merge":
        tail = (
            PREVIEW,
            Call("merge", ticket="{plan.ticket}"),
            Assistant(("Merged the duplicate records; kept {result.kept}.",)),
        )
    elif outcome == "blocked":
        tail = (
            PREVIEW,
            Assistant(
                (
                    "The records match, but the preview is blocked: {plan.blocked}. No merge.",
                )
            ),
        )
    elif outcome == "review":
        tail = (
            PREVIEW,
            Assistant(
                (
                    "The duplicate is eligible to merge into {keep}. This was only a preview; I changed nothing.",
                )
            ),
        )
    else:
        tail = (Assistant((FINDINGS[outcome],)),)
    return Task(
        outcome,
        ((intent, *EVIDENCE, *tail),),
        partial(_cases, outcome="merge" if outcome == "review" else outcome),
    )


def _lookup(tool, prompts, reply):
    return Task(
        f"read_{tool}",
        ((User(prompts), Call(tool, pair="{pair}"), Assistant((reply,))),),
        partial(
            _cases,
            outcome={"work": "work", "edition": "edition", "copy": "carrier"}[tool],
        ),
    )


def _tool(id, names, descriptions, *parameters):
    return Tool(
        id, names, descriptions, tuple(Parameter(names) for names in parameters)
    )


PAIR = ("pair", "record_pair")
SCHEMA = Schema(
    "bibliography_work_edition_manifestation_merge",
    (
        _tool(
            "work",
            ("work_authority_links", "compare_work_keys"),
            ("Read the work authority links.", "Compare linked work identities."),
            PAIR,
        ),
        _tool(
            "edition",
            ("edition_statements", "read_edition_marks"),
            (
                "Read the transcribed edition statements.",
                "Show the numbered editions from title pages.",
            ),
            PAIR,
        ),
        _tool(
            "copy",
            ("manifestation_details", "inspect_product_records"),
            (
                "Read carrier and product codes.",
                "Check the two manifestations' physical or digital descriptions.",
            ),
            PAIR,
        ),
        _tool(
            "preview",
            ("preview_catalog_merge", "stage_merge_plan"),
            (
                "Preview a merge without applying it.",
                "Check merge holds and return a ticket if eligible.",
            ),
            PAIR,
            ("keep", "survivor"),
        ),
        _tool(
            "merge",
            ("apply_catalog_merge", "commit_merge_ticket"),
            (
                "Apply an authorized merge ticket.",
                "Merge the reviewed duplicate records.",
            ),
            ("ticket", "merge_ticket"),
        ),
    ),
    (
        *(_branch(outcome) for outcome in (*OUTCOMES, "review")),
        _lookup(
            "work",
            (
                "Which work authority records does {pair} link to?",
                "Show the work links for {pair}.",
                "Read the authority work keys on {pair}; don't merge anything.",
            ),
            "The authority links in pair order are {result.links}.",
        ),
        _lookup(
            "edition",
            (
                "Read the edition statements for {pair}.",
                "Which numbered editions are printed for {pair}?",
                "Show the transcribed edition marks on {pair}.",
            ),
            "{result.title}: edition statements in pair order are {result.statements}.",
        ),
        _lookup(
            "copy",
            (
                "Read the carriers and product codes for {pair}.",
                "Which formats and product IDs are recorded on {pair}?",
                "Inspect the manifestation details of {pair}, without editing.",
            ),
            "Carriers: {result.carrier}. Product codes: {result.product}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "work": (direct_case, _work),
    "edition": (direct_case, _edition),
    "copy": (direct_case, _copy),
    "preview": (direct_case, _preview),
    "merge": (direct_case, _merge),
}
