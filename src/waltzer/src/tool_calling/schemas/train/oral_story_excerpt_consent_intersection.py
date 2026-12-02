"""Preview fictional excerpts only at their exact jointly authorized scope."""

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


_LINES = (
    "We used the blue cup to measure rain.",
    "The path ended at a pear tree.",
    "The first kite snagged on the chimney.",
    "We kept the chalk in a biscuit tin.",
    "The shed door stuck every winter.",
    "The dog slept under the ticket booth.",
)
_CHANNELS = ("exhibit", "web", "newsletter")
_CREDIT = ("named", "anonymous")


@dataclass(frozen=True)
class _Excerpt:
    cue: str
    span: str
    speakers: str
    channel: str
    credit: str
    grant_speakers: str
    grant_span: str
    other_channel: str
    other_credit: str
    line: str


def _records():
    rng = Random(63109)
    keys = iter(rng.sample(range(0x1000, 0x10000), 5600))
    for i in range(2800):
        excerpt, cue = (f"{next(keys):04X}" for _ in range(2))
        a, b, c = rng.sample(("Ida", "Oren", "Mina", "Jo", "Cato", "Luz", "Tess"), 3)
        channel = rng.choice(_CHANNELS)
        credit = rng.choice(_CREDIT)
        cut, length = rng.randrange(10, 91), rng.randrange(3, 9)
        span = f"{cut}–{cut + length}s"
        scope, other_channel, other_credit = span, channel, credit
        listed = f"{a}, {b}"
        issue = i % 5
        if issue == 1:
            scope = f"{cut}–{cut + length - 1}s"
        elif issue == 2:
            other_channel = rng.choice(
                tuple(value for value in _CHANNELS if value != channel)
            )
        elif issue == 3:
            other_credit = rng.choice(
                tuple(value for value in _CREDIT if value != credit)
            )
        elif issue == 4:
            listed = f"{a}, {c}"
        yield (
            excerpt,
            _Excerpt(
                cue,
                span,
                f"{a}, {b}",
                channel,
                credit,
                listed,
                scope,
                other_channel,
                other_credit,
                rng.choice(_LINES) if not issue else "",
            ),
        )


_EXCERPTS = dict(_records())
_CUES = {record.cue: record for record in _EXCERPTS.values()}


def _index(excerpt):
    record = _EXCERPTS[excerpt]
    return {"span": record.span, "cue": record.cue}


def _speakers(cue):
    return {"speakers": _CUES[cue].speakers}


def _grants(excerpt):
    record = _EXCERPTS[excerpt]
    return {
        "signers": record.grant_speakers,
        "span": record.grant_span,
        "first": f"{record.channel}/{record.credit}",
        "second": f"{record.other_channel}/{record.other_credit}",
    }


def _publication_rules(channel):
    return {
        "channel": channel,
        "requirements": "Exact span; all cue speakers must allow the channel and credit style.",
    }


def _block(record, span, channel, credit):
    if record.span != span or record.grant_span != span:
        return "narrower_grant"
    if record.speakers != record.grant_speakers:
        return "missing_speaker"
    if channel != record.channel or channel != record.other_channel:
        return "channel_conflict"
    if credit != record.credit or credit != record.other_credit:
        return "credit_conflict"
    return None


def _preview(excerpt, span, channel, credit):
    record = _EXCERPTS[excerpt]
    if _block(record, span, channel, credit):
        return {"status": "withheld"}
    attribution = record.speakers if credit == "named" else "anonymous"
    return {"fragment": record.line, "credit": attribution}


def _cases(rng, count, *, branch=None):
    eligible = tuple(
        excerpt
        for excerpt, record in _EXCERPTS.items()
        if branch is None
        or (_block(record, record.span, record.channel, record.credit) or "clear")
        == branch
    )
    for excerpt in rng.sample(eligible, count):
        record = _EXCERPTS[excerpt]
        yield {
            "excerpt": excerpt,
            "cue": record.cue,
            "span": record.span,
            "channel": record.channel,
            "credit": record.credit,
        }


EXCERPT = Parameter(("excerpt", "clip_ref"))
CUE = Parameter(("cue", "cue_sheet_ref"))
CHANNEL = Parameter(("channel", "outlet"))
SPAN = Parameter(("span", "time_range"))
CREDIT = Parameter(("credit", "credit_style"))
INDEX = Call("index", excerpt="{excerpt}", save_as="cut")
SPEAKERS = Call("speakers", cue="{cut.cue}", save_as="roster")
GRANTS = Call("grants", excerpt="{excerpt}", save_as="rights")
REVIEW = User(
    (
        "Preview only the exact {span} of {excerpt} for {channel}, with {credit} credit, if every cue speaker permits it.",
        "For {channel} with {credit} credit, show {excerpt} at {span} only if everyone's release covers that exact cut.",
        "May I see {excerpt}, {span}, as a {channel} preview with {credit} credit? Check all cue speakers and withhold on any mismatch.",
    )
)
_REPLIES = {
    "narrower_grant": "No preview: the cue cut is {cut.span}, but the releases cover only {rights.span}.",
    "missing_speaker": "No preview: the cue lists {roster.speakers}; the releases are signed by {rights.signers}.",
    "channel_conflict": "No preview: the first signer allows {rights.first}, but the second allows {rights.second}, not {channel}.",
    "credit_conflict": "No preview: the signers allow {rights.first} and {rights.second}; the second signer doesn't allow {credit} credit.",
}


def _review(branch):
    steps = (REVIEW, INDEX, SPEAKERS, GRANTS)
    if branch in _REPLIES:
        return (*steps, Assistant((_REPLIES[branch],)))
    return (
        *steps,
        Call(
            "preview",
            excerpt="{excerpt}",
            span="{cut.span}",
            channel="{channel}",
            credit="{credit}",
        ),
        Assistant(
            (
                "Authorized {channel} preview, {cut.span} (credit: {result.credit}): “{result.fragment}”",
            )
        ),
    )


SIMULATIONS = {
    "index": (direct_case, _index),
    "speakers": (direct_case, _speakers),
    "grants": (direct_case, _grants),
    "rules": (direct_case, _publication_rules),
    "preview": (direct_case, _preview),
}

SCHEMA = Schema(
    id="oral_story_excerpt_consent_intersection",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("find_excerpt_cut", "read_cut_index"),
            (
                "Read a cut's exact range and cue reference.",
                "Find excerpt timing and its cue sheet, without text.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "speakers",
            ("read_cue_speakers", "list_cued_voices"),
            (
                "List speakers recorded on the cue sheet.",
                "Read who speaks on the indexed cut.",
            ),
            (CUE,),
        ),
        Tool(
            "grants",
            ("inspect_excerpt_releases", "read_signed_cut_grants"),
            (
                "Read signed scope and each signer's publication restrictions.",
                "Get release signers, exact time range, channel and credit.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "rules",
            ("read_publication_rules", "outlet_preview_policy"),
            (
                "Read preview requirements for a channel.",
                "Look up an outlet's rules for previews.",
            ),
            (CHANNEL,),
        ),
        Tool(
            "preview",
            ("render_consented_cut", "preview_authorized_fragment"),
            (
                "Show only a jointly authorized exact fragment.",
                "Render a verified cut for one outlet and credit style.",
            ),
            (EXCERPT, SPAN, CHANNEL, CREDIT),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review(branch),), partial(_cases, branch=branch))
            for branch in (*_REPLIES, "clear")
        ),
        Task(
            "missing_scope",
            (
                (
                    User(
                        (
                            "Can you prepare a public preview of {excerpt}? I haven't chosen where to use it or how to credit it; find the exact cut first.",
                            "Start with the timing record for {excerpt}. The outlet and credit are undecided; no text yet.",
                            "Look up the exact range of {excerpt} while I decide on an outlet and credits. Don't render it yet.",
                        )
                    ),
                    INDEX,
                    Assistant(
                        (
                            "{excerpt} is {cut.span}. No text shown; which channel and credit style should I check?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cue_only",
            (
                (
                    User(
                        (
                            "Who actually speaks on cue sheet {cue}? I don't need the release list.",
                            "For cue {cue}, list the voices in the audio, not who signed releases.",
                            "Read {cue}'s speaker roster without quoting anyone.",
                        )
                    ),
                    Call("speakers", cue="{cue}", save_as="roster"),
                    Assistant(("Cue {cue} lists {roster.speakers}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "grants_only",
            (
                (
                    User(
                        (
                            "Read the signed release terms for {excerpt}, in signer order; no clip text.",
                            "What range and publication terms are recorded by each signer for {excerpt}? Don't preview it.",
                            "Show only the signers and exact scope they're recorded as granting for {excerpt}.",
                        )
                    ),
                    GRANTS,
                    Assistant(
                        (
                            "Signers in order: {rights.signers}. Range {rights.span}; terms respectively {rights.first} and {rights.second}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What does {channel} require before I can preview an oral history cut?",
                            "Read the excerpt preview policy for {channel}, not any particular release.",
                            "For {channel}, look up the publication checks for a preview alone.",
                        )
                    ),
                    Call("rules", channel="{channel}"),
                    Assistant(("For {result.channel}: {result.requirements}",)),
                ),
            ),
            _cases,
        ),
    ),
)
