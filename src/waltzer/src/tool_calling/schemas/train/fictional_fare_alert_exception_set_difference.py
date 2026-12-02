"""Apply fictional product exclusions and exact effective-dated rename evidence."""

from datetime import date, timedelta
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


PRODUCTS = tuple(
    f"{color} {style}"
    for color in ("Amber", "Blue", "Coral", "Ivory", "Jade", "Lilac", "Pearl", "Teal")
    for style in ("Card", "Strip", "Ticket", "Wallet")
)


def _archive():
    rng = Random(370225)
    ids = [f"F{number}" for number in rng.sample(range(1000, 9999), 450)]
    families, ledgers = {}, {}
    for index, (family, number) in enumerate(
        zip(ids, rng.sample(range(1000, 9999), len(ids)))
    ):
        registry = f"L{number}"
        p1, p2, p3, p4, label, stray, unlisted = rng.sample(PRODUCTS, 7)
        start = date(2043, 1, 1) + timedelta(days=rng.randrange(280))
        as_of = start + timedelta(days=rng.randrange(5, 23))
        blocked = [rng.choice((p1, p2)), p4, stray]
        row = {
            "offers": [p1, p2, p3, p4],
            "blocked": blocked,
            "registry": registry,
            "label": label,
            "as_of": as_of.isoformat(),
            "from": start.isoformat(),
            "until": (start + timedelta(days=29)).isoformat(),
        }
        families[family] = row
        scope = rng.choice((family, family, family, ids[(index + 1) % len(ids)]))
        effective = as_of + timedelta(days=rng.choice((-4, -2, 0, 1, 4)))
        target = rng.choice((p1, p2, p3, p4, unlisted))
        spelling = rng.choice((label, label, label, label.lower()))
        ledgers[registry] = {
            spelling: {
                "listed_as": target,
                "family": scope,
                "effective": effective.isoformat(),
            }
        }
    return families, ledgers


FAMILIES, LEDGERS = _archive()


def _family(family):
    row = FAMILIES[family]
    return {
        "offers": ", ".join(row["offers"]),
        "remove": ", ".join(row["blocked"]),
        "registry": row["registry"],
    }


def _rename(registry, label, as_of):
    match = LEDGERS[registry].get(label)
    if match is None:
        return {"evidence": "no exact spelling in this ledger"}
    status = "effective" if match["effective"] <= as_of else "not yet effective"
    facts = f"{match['listed_as']} for {match['family']} from {match['effective']} ({status})"
    return {"evidence": facts}


def _exceptions(family):
    return {"remove": ", ".join(FAMILIES[family]["blocked"])}


def _baseline(family):
    return {"offers": ", ".join(FAMILIES[family]["offers"])}


def _coverage(family):
    row = FAMILIES[family]
    return {
        "from": row["from"],
        "through": row["until"],
        "scope": "fictional product list only",
    }


def _classification(family, row, kept, removed):
    evidence = LEDGERS[row["registry"]].get(row["label"])
    if evidence is None:
        return "unknown (no exact rename)"
    if evidence["family"] != family:
        return "unknown (rename is for another family)"
    if evidence["effective"] > row["as_of"]:
        return "unknown (rename wasn't effective yet)"
    target = evidence["listed_as"]
    if target in removed:
        return f"excluded (same product as {target})"
    if target in kept:
        return f"included (same product as {target})"
    return f"unknown ({target} is outside the base list)"


def _cases(rng, count):
    for family in rng.sample(tuple(FAMILIES), count):
        row = FAMILIES[family]
        kept = [product for product in row["offers"] if product not in row["blocked"]]
        removed = [product for product in row["offers"] if product in row["blocked"]]
        yield {
            "family": family,
            "label": row["label"],
            "ledger": row["registry"],
            "as_of": row["as_of"],
            "kept": ", ".join(kept),
            "removed": ", ".join(removed),
            "label_status": _classification(family, row, kept, removed),
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


FAMILY = Parameter(("family", "alert_group"))
SCHEMA = Schema(
    "fictional_fare_alert_exception_set_difference",
    (
        Tool(
            "family",
            ("read_family", "alert_product_set"),
            (
                "Read base products, exceptions and linked rename ledger.",
                "Get the inputs for a fictional family’s net list.",
            ),
            (FAMILY,),
        ),
        Tool(
            "rename",
            ("find_exact_rename", "dated_product_name"),
            (
                "Read exact rename evidence at a chosen date.",
                "Look up a label’s recorded spelling, scope and effective date.",
            ),
            (
                Parameter(("registry", "rename_ledger")),
                Parameter(("label", "product_name")),
                Parameter(("as_of", "date")),
            ),
        ),
        Tool(
            "exceptions",
            ("read_exception_list", "raw_removals"),
            (
                "Read listed exclusions before intersecting with offers.",
                "Retrieve raw product removals for a family.",
            ),
            (FAMILY,),
        ),
        Tool(
            "baseline",
            ("base_fare_products", "listed_offers"),
            (
                "Read products before exceptions or renames.",
                "Retrieve the unfiltered offer list.",
            ),
            (FAMILY,),
        ),
        Tool(
            "coverage",
            ("family_archive_scope", "notice_dates"),
            (
                "Read fictional family coverage dates and scope.",
                "Find the archival date range, not individual eligibility.",
            ),
            (FAMILY,),
        ),
    ),
    (
        Task(
            "net_and_classify",
            (
                (
                    User(
                        (
                            "For fictional family {family} on {as_of}, subtract the exceptions, then classify {label} using the linked rename ledger.",
                            "Which listed products survive and which are excluded in {family}? Check the linked exact rename for {label} as of {as_of}.",
                            "As of {as_of}, show the net inclusions and exclusions for {family}. Use its rename evidence to classify {label} too.",
                        )
                    ),
                    Call("family", save_as="family_row", family="{family}"),
                    Call(
                        "rename",
                        save_as="rename_row",
                        registry="{family_row.registry}",
                        label="{label}",
                        as_of="{as_of}",
                    ),
                    Assistant(
                        (
                            "Included: {kept}. Excluded from the base list: {removed}. "
                            "{label}: {label_status}. Ledger: {rename_row.evidence}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "rename",
            (
                "Read ledger {ledger} for the exact name {label} on {as_of}; don't apply an alert's exceptions.",
                "For {label} as of {as_of}, what evidence does {ledger} record about the rename?",
                "Transcribe the dated rename evidence in {ledger} for {label}, viewed on {as_of}.",
            ),
            "Ledger evidence: {result.evidence}.",
            registry="{ledger}",
            label="{label}",
            as_of="{as_of}",
        ),
        _lookup(
            "exceptions",
            (
                "Read the exclusions as written for {family}, even if some names aren't in the offer list.",
                "What is the raw removal list in fictional family {family}?",
                "Give me just the names flagged for exclusion in {family}; don't compute the net set.",
            ),
            "Raw exclusions: {result.remove}.",
            family="{family}",
        ),
        _lookup(
            "baseline",
            (
                "What products did {family} originally list, before applying exclusions?",
                "Read the unfiltered offer list from fictional family {family}.",
                "Give me the base product names in {family}; no exception filtering or rename matching.",
            ),
            "Base offers: {result.offers}.",
            family="{family}",
        ),
        _lookup(
            "coverage",
            (
                "What period does {family} cover? I only have the family code, not an individual fare record.",
                "Before inferring personal eligibility from {family}, check what dates and subject this archive actually covers.",
                "Confirm the scope and dates of {family}; this isn't a request to apply anything to someone's fare.",
            ),
            "{result.from} through {result.through}, inclusive; {result.scope}. It establishes no individual eligibility.",
            family="{family}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "family": (direct_case, _family),
    "rename": (direct_case, _rename),
    "exceptions": (direct_case, _exceptions),
    "baseline": (direct_case, _baseline),
    "coverage": (direct_case, _coverage),
}
