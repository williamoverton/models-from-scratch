"""Keep work, production and performance occurrence identities distinct."""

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


BRANCHES = (
    "revival",
    "same_production",
    "different_work",
    "unconfirmed",
    "wrong_pair",
    "stale",
)
TITLES = ("After Rain", "Low Tide", "Stone Gate", "Night Ferry", "Small Hours")
VENUES = ("Birch Hall", "Studio Four", "West Room", "Market Stage")


def _fixtures():
    rng = Random(83457)
    rows, searches, filings, index = {}, {}, {}, {}
    size = 24 * len(BRANCHES)
    serials = iter(rng.sample(range(0x1000, 0xFFFF), 8 * size))

    def ref(kind):
        return f"{kind}{next(serials):x}"

    branches = list(BRANCHES) * 24
    rng.shuffle(branches)
    for branch in branches:
        show, work, current, prior, other, receipt = (ref(kind) for kind in "OWPPPR")
        if branch == "same_production":
            prior = current
        title, venue = rng.choice(TITLES), rng.choice(VENUES)
        claim = {"work": work, "production": current, "revives": prior}
        playbill = {**claim, "title": title, "venue": venue}
        registry = {
            "work": work,
            "production": current,
            "revives": prior,
            "prior_work": work,
        }
        if branch == "same_production":
            registry["revives"] = "same run"
        elif branch == "different_work":
            registry["prior_work"] = ref("W")
        elif branch == "unconfirmed":
            registry["revives"] = "not attested"
        elif branch == "wrong_pair":
            registry["revives"] = other
        if (
            current != prior
            and all(registry[k] == v for k, v in claim.items())
            and registry["prior_work"] == work
        ):
            filings[current, prior] = receipt
            index[receipt] = {
                "production": current,
                "revives": other if branch == "stale" else prior,
            }
        rows[show] = (branch, playbill, registry, receipt)
        prior_show = ref("O")
        original = {
            "work": registry["prior_work"],
            "production": prior,
            "revives": "not claimed",
        }
        original_register = {
            **original,
            "revives": "not attested",
            "prior_work": "not attested",
        }
        rows[prior_show] = (
            "prior_occurrence",
            {**original, "title": title, "venue": venue},
            original_register,
            "",
        )
        searches.setdefault((title, venue), []).extend((prior_show, show))
    return rows, searches, filings, index


ROWS, SEARCHES, FILINGS, INDEX = _fixtures()


def _playbill(occurrence):
    return ROWS[occurrence][1]


def _register(occurrence):
    return ROWS[occurrence][2]


def _link(production, prior):
    receipt = FILINGS.get((production, prior))
    return {"receipt": receipt} if receipt else {"status": "not filed"}


def _index(receipt):
    return INDEX.get(receipt, {"status": "not indexed"})


def _search(title, venue):
    refs = SEARCHES.get((title, venue), ())
    return {"matches": str(len(refs)), "first_two": ", ".join(refs[:2])}


def _cases(rng, count, *, branch=None, indexed=False):
    pool = [
        ref
        for ref, row in ROWS.items()
        if (branch is None or row[0] == branch) and (not indexed or row[3] in INDEX)
    ]
    for occurrence in rng.choices(pool, k=count):
        _, bill, _, receipt = ROWS[occurrence]
        yield {
            "occurrence": occurrence,
            "title": bill["title"],
            "venue": bill["venue"],
            "receipt": receipt,
        }


REVIEW = User(
    (
        "Does occurrence {occurrence} document a revival? Link distinct productions only if the playbill and register agree on both IDs and the work matches. Check the index.",
        "For {occurrence}, file a revival only if the bill and register confirm the same pair of distinct productions of one work. Read back any link.",
        "Check the revival claim on {occurrence}. Only link the two productions with exact agreement from the playbill and independent register and the same work on both sides; verify it.",
    )
)
BILL = Call("playbill", occurrence="{occurrence}", save_as="bill")
REGISTER = Call("register", occurrence="{occurrence}", save_as="register")
REPLIES = {
    "revival": "Verified: production {index.production} revives {index.revives}, both for work {bill.work}. {occurrence} is the occurrence, not a production ID.",
    "same_production": "Nothing linked. Both credits point to the same run, not two distinct productions.",
    "different_work": "Nothing linked. The earlier production belongs to {register.prior_work}, not work {bill.work}.",
    "unconfirmed": "Nothing linked. The playbill makes a claim, but the register does not attest the earlier production.",
    "wrong_pair": "Nothing linked. The register names {register.revives} as predecessor instead of {bill.revives}.",
    "stale": "Verification failed. The index points to {index.revives}, not the corroborated predecessor {bill.revives}.",
}


def _review(branch):
    steps = (REVIEW, BILL, REGISTER)
    if branch in {"revival", "stale"}:
        steps += (
            Call(
                "link",
                production="{bill.production}",
                prior="{bill.revives}",
                save_as="filing",
            ),
            Call("index", receipt="{filing.receipt}", save_as="index"),
        )
    return Task(
        branch,
        ((*steps, Assistant((REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(name, prompts, call, reply, cases=_cases):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), cases)


OCCURRENCE = Parameter(("occurrence", "show_ref"))
SCHEMA = Schema(
    id="playbill_index_revived_production_identity",
    tools=(
        Tool(
            "playbill",
            ("read_occurrence_playbill", "lookup_show_bill"),
            (
                "Read a show's playbill and printed identity claims.",
                "Inspect the bill's work, production and predecessor.",
            ),
            (OCCURRENCE,),
        ),
        Tool(
            "register",
            ("read_production_register", "lookup_revival_register"),
            (
                "Read independent production and prior-work evidence.",
                "Find registered identities and predecessor for a show.",
            ),
            (OCCURRENCE,),
        ),
        Tool(
            "link",
            ("file_revival_link", "write_production_relation"),
            (
                "Record a directed revival link between productions.",
                "Link a later production to its established predecessor.",
            ),
            (
                Parameter(("production", "later_production")),
                Parameter(("prior", "earlier_production")),
            ),
        ),
        Tool(
            "index",
            ("read_revival_index", "lookup_revival_filing"),
            (
                "Read stored revival endpoints by receipt.",
                "Look up the independently readable indexed link.",
            ),
            (Parameter(("receipt", "filing_ref")),),
        ),
        Tool(
            "search",
            ("find_title_occurrences", "search_venue_playbills"),
            (
                "Count exact title and venue matches and show the first two.",
                "Find occurrence candidates by title and venue, not identity.",
            ),
            (Parameter(("title", "printed_title")), Parameter(("venue", "house"))),
        ),
    ),
    tasks=(
        *(_review(branch) for branch in BRANCHES),
        _lookup(
            "bill_identity",
            (
                "What work and production IDs are printed for {occurrence}?",
                "Read the identity fields on the playbill for {occurrence}.",
                "For show {occurrence}, give me the printed work and production, no linking.",
            ),
            BILL,
            "The bill lists work {bill.work} and production {bill.production}.",
        ),
        _lookup(
            "register_only",
            (
                "What predecessor does the production register list for {occurrence}?",
                "Read the register's revival entry for {occurrence}, without filing.",
                "Check the official predecessor statement for {occurrence}.",
            ),
            REGISTER,
            "The register's predecessor field reads: {register.revives}.",
        ),
        _lookup(
            "index_readback",
            (
                "Which production pair is indexed under {receipt}?",
                "Read the stored revival link for {receipt}.",
                "Open the index entry for revival receipt {receipt}; don't change it.",
            ),
            Call("index", receipt="{receipt}"),
            "The index links {result.production} back to {result.revives}.",
            partial(_cases, indexed=True),
        ),
        _lookup(
            "search_candidates",
            (
                "How many occurrences match {title} at {venue}, and what are the first two?",
                "Find playbills titled {title} at {venue}; give me the count and first two occurrence IDs, not revival links.",
                "Search occurrences for title {title} and venue {venue}. Return the count and first two refs.",
            ),
            Call("search", title="{title}", venue="{venue}"),
            "{result.matches} matches; first two: {result.first_two}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "playbill": (direct_case, _playbill),
    "register": (direct_case, _register),
    "link": (direct_case, _link),
    "index": (direct_case, _index),
    "search": (direct_case, _search),
}
