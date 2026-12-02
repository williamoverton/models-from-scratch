"""Keep original comment and respondent counts separate across split and merged units."""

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


UNKNOWN = "?"


def _records():
    rng = Random(832517)
    views = {}
    for token in rng.sample(range(10000, 100000), 1800):
        comments = [f"C{n}" for n in rng.sample(range(10, 100), rng.randint(3, 5))]
        responses = [
            f"R{n}" for n in rng.sample(range(10, 100), rng.randint(2, len(comments)))
        ]
        people = [
            f"P{n}" for n in rng.sample(range(10, 100), rng.randint(1, len(responses)))
        ]
        # The register uses respondent keys, since one visitor can submit twice.
        respondent_by_response = {ref: rng.choice(people) for ref in responses}
        response_by_comment = {
            comment: response for comment, response in zip(comments, responses)
        }
        for comment in comments[len(responses) :]:
            response_by_comment[comment] = rng.choice(responses)

        units = [(comment,) for comment in comments]
        if rng.randrange(4) != 0:
            units[0] += units.pop(1)
        if rng.randrange(4) != 0:
            units.append((rng.choice(comments),))
        rng.shuffle(units)

        # The notebook is a separate, frozen tally; it sometimes used display rows
        # or response IDs instead of the original comment and respondent units.
        notebook = (
            len(units) if rng.randrange(4) == 0 else len(comments),
            len(responses)
            if rng.randrange(4) == 0
            else len(set(respondent_by_response.values())),
        )
        mode = rng.choice(
            ("complete", "complete", "complete", "missing_response", "missing_person")
        )
        if mode == "missing_response":
            response_by_comment[rng.choice(comments)] = UNKNOWN
        if mode == "missing_person":
            respondent_by_response[rng.choice(responses)] = UNKNOWN
        views[f"V{token}"] = (
            units,
            response_by_comment,
            respondent_by_response,
            notebook,
        )
    return views


VIEWS = _records()
IDS = tuple(VIEWS)


def _originals(units):
    return sorted({comment for unit in units for comment in unit})


def _segments(view):
    units = VIEWS[view][0]
    return {
        "unit_to_comments": " ".join(
            f"{i}:{'+'.join(unit)}" for i, unit in enumerate(units, 1)
        )
    }


def _links(view, comments):
    _, by_comment, by_response, _ = VIEWS[view]
    rows = []
    for comment in comments.split(","):
        response = by_comment[comment]
        rows.append((comment, response, by_response.get(response, UNKNOWN)))
    return rows


def _origins(view, comments):
    return {
        "comment=response/person": " ".join(
            f"{c}={r}/{p}" for c, r, p in _links(view, comments)
        ),
        "unknown": "? = unavailable",
    }


def _counts(view):
    original_ids = ",".join(_originals(VIEWS[view][0]))
    rows = _links(view, original_ids)
    people = {person for _, _, person in rows}
    return len(rows), len(people - {UNKNOWN}), UNKNOWN not in people


def _annotation(view, comments, respondents):
    original_count, person_count, known = _counts(view)
    if not known or (comments, respondents) != (str(original_count), str(person_count)):
        return "No annotation: counts not established."
    return "Counts noted in local preview only; source unchanged."


def _notebook(view):
    comments, respondents = VIEWS[view][3]
    return {"comments": comments, "respondents": respondents}


def _response(view, response):
    _, _, by_response, _ = VIEWS[view]
    return {"person": by_response[response]}


def _cases(rng, count, *, ready=None):
    pool = (
        IDS
        if ready is None
        else tuple(view for view in IDS if _counts(view)[2] == ready)
    )
    for view in rng.sample(pool, count):
        units, _, by_response, notebook = VIEWS[view]
        original_count, person_count, known = _counts(view)
        person_finding = (
            f"{person_count} respondents"
            if known
            else f"respondent total unknown ({person_count} linked identities)"
        )
        comment_audit = "match" if notebook[0] == original_count else "mismatch"
        person_audit = (
            "unresolved"
            if not known
            else "match"
            if notebook[1] == person_count
            else "mismatch"
        )
        yield {
            "view": view,
            "original_ids": ",".join(_originals(units)),
            "response": rng.choice(tuple(by_response)),
            "comment_count": original_count,
            "person_count": person_count,
            "finding": f"{original_count} original comments; {person_finding}",
            "comment_audit": comment_audit,
            "person_audit": person_audit,
            "person_finding": person_finding,
        }


ANNOTATE = User(
    (
        "For view {view}, count original comments and unique respondents. Annotate the local preview only if both are established; never edit the sources.",
        "Use original mappings for {view}, one count for comments and one for people. If both are known, put them in the local review preview.",
        "For {view}, work through splits and merges to count original comments and people separately. Only annotate a preview if every respondent link resolves.",
    )
)
SEGMENTS = Call("segments", view="{view}", save_as="units")
ORIGINS = Call("origins", view="{view}", comments="{original_ids}", save_as="links")
VIEW = Parameter(("view", "review_view"))

SCHEMA = Schema(
    "museum_feedback_comment_split_unit_of_analysis",
    (
        Tool(
            "segments",
            ("read_display_unit_map", "list_segment_origins"),
            (
                "Map numbered display units to their original comment IDs.",
                "Show the original comments behind each split or merged unit.",
            ),
            (VIEW,),
        ),
        Tool(
            "origins",
            ("trace_comment_respondents", "lookup_original_comment_links"),
            (
                "Get response and person for comma-separated original comment IDs in ID order.",
                "Trace sorted original comment IDs (comma-separated) to response and respondent keys.",
            ),
            (VIEW, Parameter(("comments", "comment_ids"))),
        ),
        Tool(
            "annotation",
            ("annotate_local_count_preview", "stage_review_tally"),
            (
                "Add established comment and respondent counts to the local preview only.",
                "Stage both counts without editing source records.",
            ),
            (
                VIEW,
                Parameter(("comments", "original_count")),
                Parameter(("respondents", "person_count")),
            ),
        ),
        Tool(
            "notebook",
            ("read_review_notebook_tally", "fetch_frozen_view_counts"),
            (
                "Get the separately recorded notebook counts for a view.",
                "Read the filed comment and respondent totals.",
            ),
            (VIEW,),
        ),
        Tool(
            "response",
            ("lookup_response_person", "read_respondent_key"),
            (
                "Read the respondent key for a response ID within the view.",
                "Resolve one submission to its registered person.",
            ),
            (VIEW, Parameter(("response", "response_id"))),
        ),
    ),
    (
        Task(
            "annotate",
            (
                (
                    ANNOTATE,
                    SEGMENTS,
                    ORIGINS,
                    Call(
                        "annotation",
                        view="{view}",
                        comments="{comment_count}",
                        respondents="{person_count}",
                    ),
                    Assistant(("{finding}. {result}",)),
                ),
            ),
            partial(_cases, ready=True),
        ),
        Task(
            "hold",
            (
                (
                    ANNOTATE,
                    SEGMENTS,
                    ORIGINS,
                    Assistant(
                        (
                            "{finding}. No annotation; at least one identity link is unavailable.",
                        )
                    ),
                ),
            ),
            partial(_cases, ready=False),
        ),
        Task(
            "count",
            (
                (
                    User(
                        (
                            "Count original comments and respondents in {view}, without adding an annotation.",
                            "For {view}, how many underlying comments and unique people are there? Report what can be established.",
                            "Work through splits and merges in {view} and report comment versus respondent counts. Read only.",
                        )
                    ),
                    SEGMENTS,
                    ORIGINS,
                    Assistant(("{finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Read the notebook counts first for {view}, then verify both against original-comment and person links.",
                            "Does the filed tally for {view} agree with the underlying mappings? Start with the notebook and don't change it.",
                            "Start with the notebook for {view}; check its comment and respondent counts against the mappings and flag unresolved links.",
                        )
                    ),
                    Call("notebook", view="{view}", save_as="filed"),
                    SEGMENTS,
                    ORIGINS,
                    Assistant(
                        (
                            "Original comments: {comment_audit} ({filed.comments} filed, {comment_count} verified). "
                            "Respondent count: {person_audit} ({filed.respondents} filed); {person_finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "links",
            (
                (
                    User(
                        (
                            "In {view}, trace originals {original_ids} to their response and person IDs.",
                            "Show only the comment-to-response and respondent links for {original_ids} in {view}.",
                            "Find the submission and visitor keys for originals {original_ids} in view {view}.",
                        )
                    ),
                    ORIGINS,
                    Assistant(("{links.comment=response/person}. {links.unknown}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "response",
            (
                (
                    User(
                        (
                            "Which respondent owns response {response} in view {view}?",
                            "Read the person key for submission {response} in {view}.",
                            "Look up the registered respondent behind {response} in {view}, without tallying segments.",
                        )
                    ),
                    Call("response", view="{view}", response="{response}"),
                    Assistant(
                        ("{response} maps to {result.person} (? means unavailable).",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "segments": (direct_case, _segments),
    "origins": (direct_case, _origins),
    "annotation": (direct_case, _annotation),
    "notebook": (direct_case, _notebook),
    "response": (direct_case, _response),
}
