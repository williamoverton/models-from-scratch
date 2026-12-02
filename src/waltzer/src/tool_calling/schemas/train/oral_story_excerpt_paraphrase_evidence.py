"""Audit claims against publicly quotable fictional source lines."""

from dataclasses import dataclass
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


_SUBJECTS = (
    "the noticeboard",
    "the ticket box",
    "the garden gate",
    "the porch rail",
    "the handcart",
    "the shop sign",
)
_COLORS = ("teal", "yellow", "green", "red", "purple", "orange")
_FORMS = (
    "We used only {color} paint on {subject}.",
    "Only {color} paint went onto {subject}.",
)
_ORIGINS = ("donated", "left over from another job", "bought locally")
_STATES = (
    "literal",
    "paraphrase",
    "contradiction",
    "stronger_claim",
    "crosscheck_conflict",
)


@dataclass(frozen=True)
class _Draft:
    line: str
    object_name: str
    published_color: str
    public_words: str
    check_color: str
    claim: str
    attachment: str
    branch: str


def _records():
    rng = Random(70435)
    keys = iter(rng.sample(range(0x1000, 0x10000), 5000))
    for i in range(2500):
        draft, source = (f"{next(keys):04X}" for _ in range(2))
        object_name = rng.choice(_SUBJECTS)
        color, other = rng.sample(_COLORS, 2)
        origin = f" It was {rng.choice(_ORIGINS)}."
        primary = rng.randrange(2)
        claim = _FORMS[primary].format(color=color, subject=object_name) + origin
        branch = _STATES[i % len(_STATES)]
        source_form = 1 - primary if branch == "paraphrase" else primary
        published_color = other if branch == "contradiction" else color
        public_words = _FORMS[source_form].format(
            color=published_color, subject=object_name
        )
        if branch != "stronger_claim":
            public_words += origin
        check_color = other if branch == "crosscheck_conflict" else published_color
        attachment = rng.choice(("none", "public context note", "editorial summary"))
        yield (
            draft,
            _Draft(
                source,
                object_name,
                published_color,
                public_words,
                check_color,
                claim,
                attachment,
                branch,
            ),
        )


_DRAFTS = dict(_records())
_PUBLIC_LINES = {record.line: record for record in _DRAFTS.values()}


def _source(draft):
    return {"line": _DRAFTS[draft].line}


def _quote(line):
    return {"quote": _PUBLIC_LINES[line].public_words}


def _crosscheck(line):
    record = _PUBLIC_LINES[line]
    return {"object": record.object_name, "paint": record.check_color}


def _attachment(draft):
    return {"filed": _DRAFTS[draft].attachment}


def _attach(draft, line, wording):
    record = _DRAFTS[draft]
    if (
        line != record.line
        or wording != record.claim
        or wording != record.public_words
        or record.published_color != record.check_color
    ):
        return {"status": "refused"}
    return {"status": "filed verbatim evidence alongside existing notes"}


def _cases(rng, count, *, branch=None):
    eligible = tuple(
        key
        for key, record in _DRAFTS.items()
        if branch is None or record.branch == branch
    )
    for draft in rng.sample(eligible, count):
        record = _DRAFTS[draft]
        yield {"draft": draft, "line": record.line, "claim": record.claim}


DRAFT = Parameter(("draft", "caption_draft"))
LINE = Parameter(("line", "source_line"))
WORDING = Parameter(("wording", "proposed_quote"))
SOURCE = Call("source", draft="{draft}", save_as="ref")
QUOTE = Call("quote", line="{ref.line}", save_as="public")
CROSSCHECK = Call("crosscheck", line="{ref.line}", save_as="check")
AUDIT = User(
    (
        "Check draft {draft}: “{claim}” Is it verbatim, paraphrase, contradiction or unsupported detail? Cross-check the paint color; file evidence only if verbatim and the color agrees.",
        "For {draft}, compare “{claim}” to its public line and the second reader's color. Attach the quote only for exact wording and matching color.",
        "Is “{claim}” exactly what the source for {draft} says, just a rewording, or a changed claim? Verify against the color check; attach only an exact, corroborated quote.",
    )
)
_REPLIES = {
    "paraphrase": "Paraphrase, not a quote. {ref.line} says “{public.quote}” The color check agrees ({check.paint}). Nothing filed.",
    "contradiction": "Contradicted. {ref.line} says “{public.quote}” The separate check records {check.paint}. Nothing filed.",
    "stronger_claim": "{ref.line} says “{public.quote}” The check corroborates {check.paint}, but neither record says where the paint came from. Nothing filed.",
    "crosscheck_conflict": "Verbatim in {ref.line}: “{public.quote}” The second reader records {check.paint} for {check.object}, so I didn't file it.",
}


def _audit(branch):
    steps = (AUDIT, SOURCE, QUOTE, CROSSCHECK)
    if branch in _REPLIES:
        return (*steps, Assistant((_REPLIES[branch],)))
    return (
        *steps,
        Call("attach", draft="{draft}", line="{ref.line}", wording="{public.quote}"),
        Assistant(
            (
                "Verbatim at {ref.line}: “{public.quote}” The second reader confirms {check.paint}; {result.status}.",
            )
        ),
    )


SIMULATIONS = {
    "source": (direct_case, _source),
    "quote": (direct_case, _quote),
    "crosscheck": (direct_case, _crosscheck),
    "attachment": (direct_case, _attachment),
    "attach": (direct_case, _attach),
}

SCHEMA = Schema(
    id="oral_story_excerpt_paraphrase_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("find_draft_source", "locate_draft_line"),
            (
                "Find the exact public line linked to a draft.",
                "Resolve a caption draft to its source line ref.",
            ),
            (DRAFT,),
        ),
        Tool(
            "quote",
            ("read_public_line", "quote_published_transcript"),
            (
                "Read exact wording from a public transcript line.",
                "Get the quotable transcript text at a line ref.",
            ),
            (LINE,),
        ),
        Tool(
            "crosscheck",
            ("read_second_reader", "check_transcribed_color"),
            (
                "Read the independent reader's object and color notes.",
                "Get the second transcription's paint-color observation.",
            ),
            (LINE,),
        ),
        Tool(
            "attachment",
            ("read_draft_attachment", "inspect_filed_evidence"),
            (
                "See what's already filed on a draft.",
                "Read existing draft evidence status without editing.",
            ),
            (DRAFT,),
        ),
        Tool(
            "attach",
            ("file_verbatim_evidence", "attach_source_quote"),
            (
                "File one exact corroborated public line on the draft.",
                "Attach a matched verbatim quote as evidence.",
            ),
            (DRAFT, LINE, WORDING),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_audit(branch),), partial(_cases, branch=branch))
            for branch in _STATES
        ),
        Task(
            "source_only",
            (
                (
                    User(
                        (
                            "What's the public transcript line ID for draft {draft}? Just the reference.",
                            "Locate the evidence line for {draft}; no quotation or filing yet.",
                            "Find {draft}'s original line ref, without opening or attaching the transcript.",
                        )
                    ),
                    SOURCE,
                    Assistant(("Draft {draft} points to public line {ref.line}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quote_only",
            (
                (
                    User(
                        (
                            "Quote public line {line} exactly, without interpreting or saving it.",
                            "What's the published wording at line {line}? Don't add anything to a draft.",
                            "Read the exact public transcript text at {line} for me.",
                        )
                    ),
                    Call("quote", line="{line}", save_as="public"),
                    Assistant(("{line}: “{public.quote}”",)),
                ),
            ),
            _cases,
        ),
        Task(
            "second_reader_only",
            (
                (
                    User(
                        (
                            "What did the second reader note about the paint in line {line}? Just their record.",
                            "Look up the independent color check at {line}; don't quote the public line.",
                            "Which object and color are in the second reading of {line}? No filing.",
                        )
                    ),
                    Call("crosscheck", line="{line}", save_as="check"),
                    Assistant(
                        (
                            "At {line}, the second reader notes {check.object}: {check.paint}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "claim_missing",
            (
                (
                    User(
                        (
                            "What evidence is already filed on {draft}? I'm still deciding the claim, so don't add any.",
                            "I'm considering attaching another quote to {draft}, but haven't chosen what it should support. Read the current filing only.",
                            "Pull what's filed on {draft}. I haven't approved any wording for another attachment.",
                        )
                    ),
                    Call("attachment", draft="{draft}"),
                    Assistant(
                        (
                            "Existing filing: {result.filed}. Nothing added; I'd need the proposed claim first.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
