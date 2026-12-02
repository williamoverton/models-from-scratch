"""Narrow an individual claim only to a matching, independently reviewed work set."""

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


_PROFILES = (
    "ready",
    "passage_only",
    "invalid_subset",
    "different_subset",
    "different_claim",
    "already_set",
)
_CLAIMS = (
    "The forms borrow the silhouette of the old lock gates.",
    "The polished edges catch light at street level.",
    "The shape repeats a mark from the dockworkers' tally sheets.",
    "The gaps follow lines drawn on the old town plat.",
    "The surface carries traces of lettering from the original signs.",
    "The arrangement echoes the stalls that once stood here.",
)
_PASSAGES = (
    "The route crosses ground reclaimed from the harbor.",
    "Here the route runs along the boundary of the former market.",
    "This stretch asks what remains visible after the mills close.",
    "The walk follows the path of a buried stream.",
    "This part of the tour looks at patterns borrowed from working buildings.",
)


def _shown(rng, works):
    return ", ".join(rng.sample(works, len(works)))


def _records():
    rng = Random(29841)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 10 * len(profiles)))
    for profile in profiles:
        claim, passage, mapping, review, other_claim, foreign, *works = (
            f"{next(refs):05X}" for _ in range(10)
        )
        if rng.choice((True, False)):
            works.pop()
        subset = rng.sample(works, rng.randrange(1, len(works)))
        if profile == "invalid_subset":
            subset = [*subset[:-1], foreign] if rng.choice((True, False)) else works
        corroborated = subset.copy()
        if profile == "different_subset":
            corroborated[-1] = rng.choice(
                [work for work in works if work not in subset]
            )
        draft = {
            "text": rng.choice(_CLAIMS),
            "passage_works": _shown(rng, works),
            "mapping": mapping,
            "scope": _shown(rng, subset) if profile == "already_set" else "passage",
        }
        mapped = {
            "works": "passage" if profile == "passage_only" else _shown(rng, subset),
            "review": review,
        }
        reviewed = {
            "claim": other_claim if profile == "different_claim" else claim,
            "works": _shown(rng, corroborated),
        }
        context = {"overview": rng.choice(_PASSAGES), "works": _shown(rng, works)}
        yield claim, (draft, mapped, reviewed, passage, context)


_CLAIM_DRAFTS = dict(_records())
_MAPS = {draft["mapping"]: mapping for draft, mapping, *_ in _CLAIM_DRAFTS.values()}
_REVIEWS = {
    mapping["review"]: reviewed for _, mapping, reviewed, _, _ in _CLAIM_DRAFTS.values()
}
_PASSAGE_NOTES = {
    passage: context for _, _, _, passage, context in _CLAIM_DRAFTS.values()
}


def _draft(claim):
    return _CLAIM_DRAFTS[claim][0]


def _mapping(mapping):
    return _MAPS[mapping]


def _reviewed(review):
    return _REVIEWS[review]


def _context(passage):
    return _PASSAGE_NOTES[passage]


def _works(field):
    return set(field.split(", "))


def _outcome(claim, draft, mapped, reviewed):
    if mapped["works"] == "passage":
        return "passage_only"
    subset = _works(mapped["works"])
    if not subset < _works(draft["passage_works"]):
        return "invalid_subset"
    if claim != reviewed["claim"]:
        return "different_claim"
    if subset != _works(reviewed["works"]):
        return "different_subset"
    if subset == _works(draft["scope"]):
        return "already_set"
    return "ready"


def _narrow(claim, review):
    draft = _draft(claim)
    mapped = _mapping(draft["mapping"])
    if (
        review != mapped["review"]
        or _outcome(claim, draft, mapped, _reviewed(review)) != "ready"
    ):
        return {"status": "refused"}
    return {"status": "claim scope narrowed"}


def _cases(rng, count, *, branch=None):
    eligible = [
        {
            "claim": claim,
            "mapping": draft["mapping"],
            "review": mapped["review"],
            "passage": passage,
        }
        for claim, (draft, mapped, reviewed, passage, _) in _CLAIM_DRAFTS.items()
        if branch is None or _outcome(claim, draft, mapped, reviewed) == branch
    ]
    return rng.sample(eligible, count)


CLAIM = Parameter(("claim", "claim_ref"))
MAP = Parameter(("mapping", "scope_entry"))
REVIEW_REF = Parameter(("review", "editorial_finding"))
PASSAGE = Parameter(("passage", "passage_ref"))
DRAFT_CALL = Call("draft", claim="{claim}", save_as="draft")
REVIEW = User(
    (
        "Narrow claim {claim} only if its linked map and independent review agree on the exact proper subset of passage works for that claim. Otherwise leave it alone. Don't edit the passage.",
        "For {claim}, assign work-level scope only when the linked map names some but not all passage works and the independent review names the same claim and exactly those works. Leave the shared passage alone.",
        "Keep {claim} as written unless the map and its independent review pin this claim to precisely the same subset, all in the passage but not the full roster. Only narrow the claim's scope, not the passage's.",
    )
)
_REPLIES = {
    "passage_only": "No change. The linked map keeps this claim at passage scope and names no subset.",
    "invalid_subset": "No change. The mapped set ({map.works}) isn't a proper subset of the passage roster ({draft.passage_works}).",
    "different_claim": "No change. The independent review covers claim {finding.claim}, not {claim}.",
    "different_subset": "No change: the map names {map.works}, but the review names {finding.works}.",
    "already_set": "No change needed. The claim already covers exactly the verified works: {draft.scope}.",
    "ready": "Narrowed claim {claim} to {map.works}. The surrounding passage was left alone.",
}


def _review(branch):
    steps = (
        REVIEW,
        DRAFT_CALL,
        Call("mapping", mapping="{draft.mapping}", save_as="map"),
    )
    if branch not in ("passage_only", "invalid_subset"):
        steps += (Call("reviewed", review="{map.review}", save_as="finding"),)
    if branch == "ready":
        steps += (Call("narrow", claim="{claim}", review="{map.review}"),)
    return (*steps, Assistant((_REPLIES[branch],)))


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("draft", _draft),
        ("mapping", _mapping),
        ("reviewed", _reviewed),
        ("context", _context),
        ("narrow", _narrow),
    )
}
SCHEMA = Schema(
    id="public_art_tour_multiwork_shared_interpretation",
    offer_all_tools=True,
    tools=(
        Tool(
            "draft",
            ("read_passage_claim", "read_draft_scope"),
            (
                "Read one claim, its current scope, passage roster and map link.",
                "Inspect a claim draft and the works in its passage.",
            ),
            (CLAIM,),
        ),
        Tool(
            "mapping",
            ("read_claim_work_map", "mapped_interpretation_scope"),
            (
                "Read the mapped scope and independent review link.",
                "Get the map's exact work subset or passage-level designation.",
            ),
            (MAP,),
        ),
        Tool(
            "reviewed",
            ("read_scope_review", "editorial_scope_finding"),
            (
                "Read the claim and work set identified by an independent editor.",
                "Retrieve the independently reviewed set for a claim.",
            ),
            (REVIEW_REF,),
        ),
        Tool(
            "context",
            ("read_shared_passage", "tour_passage_overview"),
            (
                "Read shared passage text and its roster, without assigning claims.",
                "Retrieve the unpartitioned tour passage and the works it discusses.",
            ),
            (PASSAGE,),
        ),
        Tool(
            "narrow",
            ("narrow_claim_scope", "apply_reviewed_work_subset"),
            (
                "Narrow only this claim using the cited review.",
                "Apply a corroborated work subset without rewriting the passage.",
            ),
            (CLAIM, REVIEW_REF),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review(branch),), partial(_cases, branch=branch))
            for branch in _PROFILES
        ),
        Task(
            "inspect_current_scope",
            (
                (
                    User(
                        (
                            "What does draft claim {claim} say and what is its current scope?",
                            "Read the statement and as-written scope for {claim}, not the editor's recommendation.",
                            "Is {claim} assigned to specific works yet? Give me the claim text and its current scope.",
                        )
                    ),
                    DRAFT_CALL,
                    Assistant(("“{draft.text}” Draft scope: {draft.scope}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_map_scope",
            (
                (
                    User(
                        (
                            "Look up scope map {mapping}. Does it name specific works or the whole passage?",
                            "What scope does the mapping entry {mapping} suggest, without applying it?",
                            "Read the mapped scope in {mapping}, not the independently reviewed finding.",
                        )
                    ),
                    Call("mapping", mapping="{mapping}"),
                    Assistant(("Scope in map {mapping}: {result.works}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_independent_finding",
            (
                (
                    User(
                        (
                            "Which claim and works does independent editorial review {review} name?",
                            "Give me the exact work set and claim reference on review {review}, not the map's set.",
                            "Read the finding in {review}. I need the reviewed claim and its works only.",
                        )
                    ),
                    Call("reviewed", review="{review}"),
                    Assistant(
                        (
                            "Review {review} covers claim {result.claim} and works {result.works}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_shared_context",
            (
                (
                    User(
                        (
                            "Pull the shared overview and the full artwork roster for passage {passage}.",
                            "Read the passage-level text for {passage}. Don't split it into claims about individual works.",
                            "Give me the tour's shared context for {passage} and the works it covers as a whole.",
                        )
                    ),
                    Call("context", passage="{passage}"),
                    Assistant(("{result.overview} Passage works: {result.works}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
