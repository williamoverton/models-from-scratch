"""Reconcile an archived notice with publication and venue records before labeling."""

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


JOURNALS = (
    "Transit Notes",
    "Civic Review",
    "The Map Quarterly",
    "Bridge Reports",
    "Rail Letters",
    "Street Metrics",
    "Urban Survey",
    "Public Works Journal",
    "Canal Ledger",
    "Planning Bulletin",
)
OUTCOMES = ("retraction", "correction", "wrong", "disputed")


def _differences(notice, article, bulletin):
    expected = {
        "kind": notice["kind"],
        "venue": article["venue"],
        "issue": article["issue"],
        "target": notice["target"],
    }
    return [
        f"{field}: expected {value}, bulletin says {bulletin[field]}"
        for field, value in expected.items()
        if bulletin[field] != value
    ]


def _fixtures():
    rng = Random(71084)
    ids = iter(rng.sample(range(10000, 99000), 256 * len(OUTCOMES) * 3))
    articles, notices, bulletins, ledger = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    metadata = [
        (venue, year, issue)
        for venue in JOURNALS
        for year in range(2012, 2026)
        for issue in range(1, 7)
    ]
    dates = [
        f"2026-{month:02d}-{day:02d}" for month in range(1, 12) for day in range(1, 29)
    ]
    for outcome in OUTCOMES:
        for (venue, year, issue), as_of in zip(
            rng.sample(metadata, 256), rng.sample(dates, 256), strict=True
        ):
            notice_id = f"n{next(ids)}"
            doi, other = (f"10.5555/{next(ids)}" for _ in range(2))
            article = {"venue": venue, "issue": f"{year}/{issue}"}
            kind = (
                outcome
                if outcome in ("retraction", "correction")
                else rng.choice(("retraction", "correction"))
            )
            notice = {"kind": kind, "target": other if outcome == "wrong" else doi}
            bulletin = {**article, **notice}
            if outcome == "disputed":
                field = rng.choice(("kind", "venue", "issue"))
                bulletin[field] = {
                    "kind": "correction" if kind == "retraction" else "retraction",
                    "venue": rng.choice([name for name in JOURNALS if name != venue]),
                    "issue": f"{year}/{(issue - 1 + rng.choice((-1, 1))) % 6 + 1}",
                }[field]
            articles[doi], notices[notice_id], bulletins[notice_id] = (
                article,
                notice,
                bulletin,
            )
            ledger[doi] = {
                "label": rng.choice(("unreviewed", "published", "notice flagged")),
                "as_of": as_of,
            }
            pools[outcome].append((doi, notice_id))
    return articles, notices, bulletins, ledger, pools


ARTICLES, NOTICES, BULLETINS, LEDGER, POOLS = _fixtures()


def _notice(notice):
    return NOTICES[notice]


def _article(doi):
    return ARTICLES[doi]


def _bulletin(notice):
    return BULLETINS[notice]


def _status(doi):
    return LEDGER[doi]


def _label(doi, notice):
    record, article, bulletin = NOTICES[notice], ARTICLES[doi], BULLETINS[notice]
    if record != {"kind": "retraction", "target": doi} or _differences(
        record, article, bulletin
    ):
        return {"error": "retraction relationship not verified"}
    return {"label": "retracted"}


def _cases(rng, count, *, outcome):
    for doi, notice in rng.sample(POOLS[outcome], count):
        yield {
            "doi": doi,
            "notice": notice,
            "conflict": "; ".join(
                _differences(NOTICES[notice], ARTICLES[doi], BULLETINS[notice])
            ),
        }


REVIEW = User(
    (
        "For article {doi}, assess notice {notice}. Does it establish a retraction? Don't edit the catalog.",
        "Check the status implied by {notice} for {doi}, but don't change any labels.",
        "Does notice {notice} retract {doi}? Verify the relationship; this is read-only.",
    )
)
APPLY = User(
    (
        "Label {doi} retracted only if notice {notice} is verified for that exact article.",
        "If {notice} is proven to retract {doi}, set its catalog label to retracted; otherwise leave it alone.",
        "Verify notice {notice} against {doi}. Apply a retracted label only on confirmed evidence.",
    )
)
NOTICE = Call("notice", save_as="notice_record", notice="{notice}")
ARTICLE = Call("article", save_as="publication", doi="{doi}")
BULLETIN = Call("bulletin", save_as="venue_record", notice="{notice}")
FINDINGS = {
    "retraction": "This is a verified retraction of {doi}; the venue bulletin agrees. I did not edit the catalog.",
    "correction": "The notice and bulletin identify a correction of {doi}, not a retraction. No label changed.",
    "wrong": "The notice targets {notice_record.target}, not {doi}. It doesn't establish status for this article.",
    "disputed": "The target DOI matches, but the linked records disagree ({conflict}). Retraction isn't established; no label changed.",
}


def _trace(outcome, *, apply):
    evidence = (NOTICE,) if outcome == "wrong" else (NOTICE, ARTICLE, BULLETIN)
    tail = (
        (
            Call("label", doi="{notice_record.target}", notice="{notice}"),
            Assistant(
                (
                    "The venue evidence confirms the retraction. I labeled {doi} {result.label}.",
                )
            ),
        )
        if apply and outcome == "retraction"
        else (Assistant((FINDINGS[outcome],)),)
    )
    intent = "label" if apply else "review"
    return Task(
        f"{intent}_{outcome}",
        (((APPLY if apply else REVIEW), *evidence, *tail),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply, outcome):
    return Task(
        f"read_{tool}",
        ((User(prompts), Call(tool, doi="{doi}"), Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _tool(id, names, descriptions, *parameters):
    return Tool(
        id, names, descriptions, tuple(Parameter(names) for names in parameters)
    )


DOI = ("doi", "article_doi")
NOTICE_ID = ("notice", "notice_id")
SCHEMA = Schema(
    "bibliography_retraction_notice_relationship",
    (
        _tool(
            "notice",
            ("archived_notice", "read_notice_target"),
            (
                "Read notice type and named DOI.",
                "Get the relationship claimed by a notice.",
            ),
            NOTICE_ID,
        ),
        _tool(
            "article",
            ("article_publication", "lookup_article_issue"),
            (
                "Read the article's published venue and issue.",
                "Get original publication metadata by DOI.",
            ),
            DOI,
        ),
        _tool(
            "bulletin",
            ("venue_notice_bulletin", "read_publisher_docket"),
            (
                "Read the venue's independent notice index.",
                "Get indexed type, DOI and affected issue.",
            ),
            NOTICE_ID,
        ),
        _tool(
            "status",
            ("catalog_status_label", "read_status_ledger"),
            (
                "Read the stored label, not a verified finding.",
                "Look up the catalog's current article status.",
            ),
            DOI,
        ),
        _tool(
            "label",
            ("mark_article_retracted", "apply_retraction_label"),
            (
                "Set a verified article retraction label.",
                "Record an authorized verified retraction.",
            ),
            DOI,
            NOTICE_ID,
        ),
    ),
    (
        *(
            _trace(outcome, apply=apply)
            for apply in (False, True)
            for outcome in OUTCOMES
        ),
        _lookup(
            "article",
            (
                "Which venue and issue published DOI {doi}?",
                "Get the original publication metadata for {doi}.",
                "Look up the issue and journal for article {doi}.",
            ),
            "{doi} appeared in {result.venue}, issue {result.issue}.",
            "retraction",
        ),
        _lookup(
            "status",
            (
                "What label is stored for DOI {doi} right now? Don't verify or change it.",
                "Read the catalog status entry for {doi}, not the notice.",
                "Just show the existing label on the {doi} article record.",
            ),
            "The stored label as of {result.as_of} is {result.label}.",
            "disputed",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "notice": (direct_case, _notice),
    "article": (direct_case, _article),
    "bulletin": (direct_case, _bulletin),
    "status": (direct_case, _status),
    "label": (direct_case, _label),
}
