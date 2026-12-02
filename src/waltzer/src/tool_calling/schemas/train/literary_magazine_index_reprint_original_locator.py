"""Match a reprint's source citation without merging page locators across issues."""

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


TITLES = (
    "Glass Field",
    "Gull Clock",
    "Salt Garden",
    "The Kite Room",
    "Moss Gate",
    "Murmur Bell",
)
CREDITS = ("Lena Reed", "Mara Moss", "Finch Dill", "Noel Haw", "Pia Glass", "Eli Lane")
OUTCOMES = ("unique", "ambiguous", "mismatch", "uncited")


def _fixtures():
    rng = Random(391121)
    outcomes = list(OUTCOMES) * 215
    rng.shuffle(outcomes)
    refs = iter(map(str, rng.sample(range(10000, 99999), 7 * len(outcomes))))
    reprints = {}
    originals = {}
    issues = {}
    for outcome in outcomes:
        card, current, cited, nearby, *entries = [next(refs) for _ in range(7)]
        title, other_title = rng.sample(TITLES, 2)
        credit, other_credit = rng.sample(CREDITS, 2)
        current_page, *pages = map(str, rng.sample(range(3, 40), 4))
        credits = [(title, other_credit), (other_title, credit)]
        if outcome != "mismatch":
            credits[rng.randrange(2)] = (title, credit)
        if outcome == "ambiguous":
            credits = [(title, credit)] * 2
        for entry, (work, contributor), page in zip(
            entries[:2], credits, pages[:2], strict=True
        ):
            originals[entry] = (cited, work, contributor, page)
        originals[entries[2]] = (nearby, title, credit, pages[2])
        issues[cited], issues[nearby] = tuple(entries[:2]), (entries[2],)
        reprints[card] = (
            outcome,
            current,
            current_page,
            cited if outcome != "uncited" else None,
            title,
            credit,
            rng.choice(entries + [None]),
            nearby,
        )
    return reprints, originals, issues


REPRINTS, ORIGINALS, ISSUES = _fixtures()


def _citation(reprint):
    _, issue, page, source, title, credit, _, _ = REPRINTS[reprint]
    return {
        "reprint_at": f"{issue} p.{page}",
        "cites_issue": source or "not cited",
        "work": title,
        "credit": credit,
    }


def _issue(issue):
    return {
        "entries": "; ".join(
            f"{ref}: {title} / {credit}, p.{page}"
            for ref in ISSUES[issue]
            for _, title, credit, page in (ORIGINALS[ref],)
        )
    }


def _original(original):
    issue, title, credit, page = ORIGINALS[original]
    return {"issue": issue, "work": title, "credit": credit, "page": page}


def _matches(issue, title, credit):
    return [
        ref
        for ref in ISSUES.get(issue, ())
        if ORIGINALS[ref][:3] == (issue, title, credit)
    ]


def _draft(reprint, original):
    _, issue, page, cited, title, credit, _, _ = REPRINTS[reprint]
    if _matches(cited, title, credit) != [original]:
        return {"status": "not eligible"}
    return {
        "proposal": f"{issue} p.{page} → {cited} p.{ORIGINALS[original][3]} ({original})"
    }


def _prior(reprint):
    return {"original": REPRINTS[reprint][6] or "none"}


def _cases(rng, count, *, outcome=None, agrees=None):
    pool = []
    for reprint, (actual, _, _, issue, title, credit, _, nearby) in REPRINTS.items():
        if outcome is not None and actual != outcome:
            continue
        if agrees is not None and issue is None:
            continue
        matches = _matches(issue, title, credit)
        candidates = ISSUES.get(issue, ()) + ISSUES[nearby]
        choices = [
            ref for ref in candidates if agrees is None or (ref in matches) == agrees
        ]
        if not choices:
            continue
        pool.append((reprint, matches, choices))
    for reprint, matches, choices in rng.sample(pool, count):
        yield {
            "reprint": reprint,
            "match": matches[0] if matches else "",
            "original": rng.choice(choices),
            "issue": REPRINTS[reprint][3] or ORIGINALS[choices[0]][0],
        }


REPRINT = Parameter(("reprint", "reprint_card"))
ISSUE = Parameter(("issue", "issue_ref"))
ORIGINAL = Parameter(("original", "source_entry"))
TOOLS = (
    Tool(
        "citation",
        ("read_reprint_source_note", "inspect_reprint_citation"),
        (
            "Read a reprint's cited source issue, work, credit and reprint page.",
            "Read the reprint-side evidence without searching for an original.",
        ),
        (REPRINT,),
    ),
    Tool(
        "issue",
        ("list_issue_works", "read_issue_contents"),
        (
            "List original entries with credits and pages in an exact issue.",
            "Read the indexed works and page locators for a source issue.",
        ),
        (ISSUE,),
    ),
    Tool(
        "original",
        ("read_original_entry", "lookup_source_locator"),
        (
            "Read the exact issue, work, contributor and page for a source entry.",
            "Look up an original catalog entry and its issue-specific page.",
        ),
        (ORIGINAL,),
    ),
    Tool(
        "prior",
        ("read_reprint_index_link", "lookup_recorded_source_link"),
        (
            "Read the current original pointer without validating it.",
            "Report the already filed source reference, if one exists.",
        ),
        (REPRINT,),
    ),
    Tool(
        "draft",
        ("draft_reprint_link", "preview_original_assignment"),
        (
            "Preview a local link to a unique exact source match; keep both locators.",
            "Draft a reprint-to-original link without writing to the index.",
        ),
        (REPRINT, ORIGINAL),
    ),
)

CITATION = Call("citation", save_as="note", reprint="{reprint}")
DRAFT = User(
    (
        "For reprint {reprint}, draft an original link only on an exact issue, work and credit match. Keep both page locators.",
        "Find the source of {reprint} and preview a link if there's one exact match. Don't change the index.",
        "Use the cited issue, title and contributor for {reprint}; draft a link only if it isn't ambiguous.",
    )
)
VERIFY = User(
    (
        "Audit original {original} against the citation on reprint {reprint}; no changes.",
        "Do the cited issue, work and contributor on {reprint} match source entry {original}?",
        "For {reprint}, compare the printed source note to entry {original}; report whether they agree, don't link.",
    )
)


def _draft_task(outcome):
    steps = [DRAFT, CITATION]
    if outcome != "uncited":
        steps.append(Call("issue", issue="{note.cites_issue}"))
    if outcome == "unique":
        steps.append(
            Call("draft", save_as="drafted", reprint="{reprint}", original="{match}")
        )
    reply = {
        "unique": "Unique match. Local link draft: {drafted.proposal}. Nothing was changed.",
        "ambiguous": "Several entries in issue {note.cites_issue} match the title and credit. Kept {note.reprint_at} unresolved.",
        "mismatch": "No entry in issue {note.cites_issue} matches both the work and credit. No draft; reprint at {note.reprint_at}.",
        "uncited": "The reprint is at {note.reprint_at}, but there's no cited issue. I didn't draft a link.",
    }[outcome]
    return Task(
        f"draft_{outcome}",
        ((*steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _verify(agrees):
    reply = (
        "The citation matches the entry: reprint at {note.reprint_at}; source at {source.issue} p.{source.page}. This is not a uniqueness check."
        if agrees
        else "The citation gives {note.cites_issue}, {note.work} / {note.credit}; entry {original} gives {source.issue}, {source.work} / {source.credit}. They disagree."
    )
    return Task(
        f"audit_{'agreement' if agrees else 'disagreement'}",
        (
            (
                VERIFY,
                CITATION,
                Call("original", save_as="source", original="{original}"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, agrees=agrees),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "literary_magazine_index_reprint_original_locator",
    TOOLS,
    (
        *(_draft_task(outcome) for outcome in OUTCOMES),
        _verify(True),
        _verify(False),
        _lookup(
            "citation",
            (
                "What source note is printed for reprint {reprint}?",
                "Read the citation on card {reprint}; don't look up a source.",
                "Give me the printed reprint locator and alleged source for {reprint}.",
            ),
            CITATION,
            "Reprint at {note.reprint_at}; cited issue: {note.cites_issue}. Work: {note.work} / {note.credit}.",
        ),
        _lookup(
            "issue",
            (
                "List the originals indexed in issue {issue} with their pages.",
                "What works and credits are cataloged for issue {issue}? Include locators.",
                "Read the contents of issue {issue}; don't match a reprint.",
            ),
            Call("issue", issue="{issue}"),
            "Issue {issue}: {result.entries}.",
        ),
        _lookup(
            "original",
            (
                "Give me the exact issue and page for original entry {original}.",
                "Look up the source locator for {original}.",
                "Where is entry {original} printed? Use that entry's own issue and page.",
            ),
            Call("original", original="{original}"),
            "Original locator: issue {result.issue}, page {result.page}.",
        ),
        _lookup(
            "prior",
            (
                "Which original is reprint {reprint} currently linked to?",
                "Read the existing source pointer on {reprint}; don't verify it.",
                "What's the already filed source entry for {reprint}? No new link.",
            ),
            Call("prior", reprint="{reprint}"),
            "Filed source pointer: {result.original}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "citation": (direct_case, _citation),
    "issue": (direct_case, _issue),
    "original": (direct_case, _original),
    "prior": (direct_case, _prior),
    "draft": (direct_case, _draft),
}
