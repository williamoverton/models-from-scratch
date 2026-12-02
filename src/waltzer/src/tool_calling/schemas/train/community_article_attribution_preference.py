"""Keep byline permissions medium-specific and review snippets private."""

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


MEDIA = ("web", "print", "email")
CREDITS = ("N. Moss", "Sam Vale", "J. Orr", "Riley Kent", "Community desk")
SNIPPETS = (
    "The seed library now has a shelf for swaps.",
    "Repairs start at the north workbench.",
    "The group maps a different walking route each week.",
    "Volunteers repainted the signs by the pond.",
)


def _permission(story, medium):
    rng = Random(f"attribution/permission/{story}/{medium}")
    status = rng.choice(("approved", "approved", "declined", "not recorded"))
    credit = (
        Random(f"attribution/contributor/{story}").choice(CREDITS)
        if status == "approved"
        else "none"
    )
    return {"status": status, "credit": credit, "version": f"{rng.randrange(100, 999)}"}


def _apply(story, medium, credit, version):
    current = _permission(story, medium)
    if current != {"status": "approved", "credit": credit, "version": version}:
        return {"status": "not saved; the approval or version did not match"}
    return {"status": "saved in draft", "credit": credit}


def _review(story, medium, proposed):
    excerpt = Random(f"attribution/excerpt/{story}").choice(SNIPPETS)
    return {"preview": f"{proposed} | {excerpt}", "scope": f"{medium} review only"}


def _drafts(story):
    rng = Random(f"attribution/layout/{story}")
    return {medium: rng.choice((*CREDITS, "none", "none")) for medium in MEDIA}


def _check_render(story, medium, expected):
    rng = Random(f"attribution/render/{story}/{medium}")
    visible = rng.choice((*CREDITS, "none"))
    return {
        "rendered": visible,
        "check": "matches" if visible == expected else "differs",
    }


def _cases(rng, count, *, approved=None):
    while count:
        story = f"{rng.getrandbits(36):09x}"
        medium = rng.choice(MEDIA)
        if (
            approved is not None
            and (_permission(story, medium)["status"] == "approved") != approved
        ):
            continue
        yield {"story": story, "medium": medium, "credit": rng.choice(CREDITS)}
        count -= 1


STORY = Parameter(("story", "article_id"))
MEDIUM = Parameter(("medium", "edition_format"))

APPLY = User(
    (
        "For {story}, put the approved byline in the {medium} draft if permission covers that medium. Don't publish.",
        "Save the contributor's authorized credit on article {story}'s {medium} draft only if the permission record allows it there.",
        "Set the recorded byline on {story} for {medium} only if that specific medium is approved. Leave the live edition alone.",
    )
)
PERMISSION = User(
    (
        "What byline permission is on file for story {story} in {medium}? No edits yet.",
        "Check whether the contributor allows credit on the {medium} version of {story}. Don't save anything.",
        "For {story}, look up permission for the {medium} edition, not the current layout.",
    )
)
REVIEW = User(
    (
        "Render an internal {medium} snippet for story {story} with proposed credit {credit}. Don't save it to the article.",
        "I want a review-only example of {story} for {medium}, with {credit} as a trial byline. No draft update.",
        "Show me how {story} would look in a private {medium} snippet credited to {credit}. This is not publication approval.",
    )
)
UNSCOPED = User(
    (
        "I'm thinking of fixing the credit on {story}. First show the bylines currently in the drafts; I haven't picked an edition.",
        "Where does the credit stand on {story}? Read what's in each draft, but don't set a byline yet.",
        "I'm not sure which version of {story} needs a byline. Show the current draft credits by medium.",
    )
)
VERIFY = User(
    (
        "The desk expects the {medium} proof of {story} to show {credit}. Does the rendered byline match?",
        "Compare the actual {medium} proof for {story} to the desk's expected credit, {credit}.",
        "For article {story}, check whether the {medium} renderer shows our expected byline: {credit}.",
    )
)

SCHEMA = Schema(
    id="community_article_attribution_preference",
    tools=(
        Tool(
            "permission",
            ("read_medium_permission", "get_byline_consent"),
            (
                "Read the specified medium's approval, credit and version.",
                "Get recorded permission and exact permitted byline for one medium.",
            ),
            (STORY, MEDIUM),
        ),
        Tool(
            "apply",
            ("save_draft_byline", "set_article_credit"),
            (
                "Save an approved credit to one draft at the permission version.",
                "Apply an exact permitted byline to a medium without publishing.",
            ),
            (
                STORY,
                MEDIUM,
                Parameter(("credit", "byline")),
                Parameter(("version", "permission_version")),
            ),
        ),
        Tool(
            "review",
            ("render_review_snippet", "mock_up_credit_excerpt"),
            (
                "Render a private excerpt with a trial byline; don't save.",
                "Show a proposed credit in a review-only snippet, not in the draft.",
            ),
            (STORY, MEDIUM, Parameter(("proposed", "trial_byline"))),
        ),
        Tool(
            "drafts",
            ("read_draft_bylines", "list_layout_credits"),
            (
                "Read current draft credits by medium, not permissions.",
                "Inspect the bylines already present in the story drafts.",
            ),
            (STORY,),
        ),
        Tool(
            "verify",
            ("compare_rendered_byline", "verify_proof_credit"),
            (
                "Compare the rendered proof's byline with a desk expectation.",
                "Check expected credit against what's visible on one medium's proof.",
            ),
            (STORY, MEDIUM, Parameter(("expected", "expected_byline"))),
        ),
    ),
    tasks=(
        Task(
            "apply_approved_credit",
            (
                (
                    APPLY,
                    Call(
                        "permission",
                        save_as="rights",
                        story="{story}",
                        medium="{medium}",
                    ),
                    Call(
                        "apply",
                        story="{story}",
                        medium="{medium}",
                        credit="{rights.credit}",
                        version="{rights.version}",
                    ),
                    Assistant(
                        (
                            "{result.credit} was {result.status} for {medium}. Nothing was published.",
                        )
                    ),
                ),
            ),
            partial(_cases, approved=True),
        ),
        Task(
            "withhold_without_approval",
            (
                (
                    APPLY,
                    Call("permission", story="{story}", medium="{medium}"),
                    Assistant(
                        (
                            "Permission for {medium} is {result.status}, so I left that draft unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, approved=False),
        ),
        Task(
            "inspect_permission_only",
            (
                (
                    PERMISSION,
                    Call("permission", story="{story}", medium="{medium}"),
                    Assistant(
                        (
                            "For {medium}: permission {result.status}; approved credit: {result.credit}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "render_private_review",
            (
                (
                    REVIEW,
                    Call(
                        "review",
                        story="{story}",
                        medium="{medium}",
                        proposed="{credit}",
                    ),
                    Assistant(
                        (
                            "{result.scope}: {result.preview} No byline was saved or approved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_unscoped_drafts",
            (
                (
                    UNSCOPED,
                    Call("drafts", story="{story}"),
                    Assistant(
                        (
                            "Draft bylines: web — {result.web}; print — {result.print}; email — {result.email}. No edits made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_proof_to_desk",
            (
                (
                    VERIFY,
                    Call(
                        "verify",
                        story="{story}",
                        medium="{medium}",
                        expected="{credit}",
                    ),
                    Assistant(
                        (
                            "The {medium} proof renders '{result.rendered}'; that {result.check} against the expected credit.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "permission": (direct_case, _permission),
    "apply": (direct_case, _apply),
    "review": (direct_case, _review),
    "drafts": (direct_case, _drafts),
    "verify": (direct_case, _check_render),
}
