"""Distinguish fictional editorial wording from transcript and source evidence."""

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


def _note(episode):
    return {"proposal": _EPISODES[episode][0]}


def _spoken(episode):
    speaker, line = _EPISODES[episode][1]
    return {"speaker": speaker, "line": line}


def _source(episode):
    return {"line": _EPISODES[episode][2]}


def _witnesses(episode):
    return {"spoken": _spoken(episode)["line"], "source": _source(episode)["line"]}


def _assess(proposal, spoken, source):
    if spoken == proposal and source == proposal:
        status = "Spoken verbatim and independently asserted in the source memo."
    elif spoken == proposal:
        status = "Spoken verbatim; the source memo does not attest it."
    elif source == proposal:
        status = "Source-backed, but not spoken verbatim in this excerpt."
    else:
        status = "Proposed wording only; neither observation attests it."
    return {"status": status}


# Close alternatives keep overlapping subjects from substituting for an exact witness.
_WORDING = (
    (
        "The lantern had green glass.",
        "The lantern had clear glass.",
        "The lantern was hung indoors.",
    ),
    (
        "The cue cards were painted blue.",
        "The cue cards were painted gold.",
        "The cue cards were made from scrap.",
    ),
    (
        "The model bridge had four arches.",
        "The model bridge had three arches.",
        "The model bridge was made of cork.",
    ),
    (
        "The felt clock had one hand.",
        "The felt clock had two hands.",
        "The felt clock was sewn by hand.",
    ),
    (
        "The paper market opened at dawn.",
        "The paper market opened at dusk.",
        "The paper market had seven stalls.",
    ),
    (
        "The stage curtain was striped.",
        "The stage curtain was plain.",
        "The stage curtain hung from rings.",
    ),
    (
        "The parade hat had a silk bow.",
        "The parade hat had a velvet bow.",
        "The parade hat was packed flat.",
    ),
)
_rng = Random(47193)
_EPISODES = {}
for _ref in _rng.sample(range(0x1000, 0x10000), 800):
    _proposal, *_alternatives = _rng.sample(_rng.choice(_WORDING), 3)
    _spoken_line = (
        _proposal if _rng.choice((True, False)) else _rng.choice(_alternatives)
    )
    _source_line = (
        _proposal if _rng.choice((True, False)) else _rng.choice(_alternatives)
    )
    _speaker = _rng.choice(("Orli", "Merrin", "Venn", "Sova", "Pella"))
    _EPISODES[f"e{_ref:x}"] = (_proposal, (_speaker, _spoken_line), _source_line)


def _cases(rng, count):
    for episode in rng.sample(tuple(_EPISODES), count):
        yield {"episode": episode}


_EPISODE = Parameter(("episode", "episode_ref"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("note", _note),
        ("spoken", _spoken),
        ("source", _source),
        ("witnesses", _witnesses),
        ("assess", _assess),
    )
}

SCHEMA = Schema(
    "podcast_transcript_editorial_note_claim_status",
    (
        Tool(
            "note",
            ("read_proposal", "get_editor_note"),
            (
                "Read the exact proposed wording.",
                "Retrieve the editor's suggested sentence, not its evidence.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "spoken",
            ("read_spoken_line", "get_transcript_quote"),
            (
                "Read the transcript line with its speaker.",
                "Retrieve verbatim dialogue for the episode.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "source",
            ("read_source_memo", "get_source_statement"),
            (
                "Get the independent source memo's assertion.",
                "Read the source statement, not the dialogue.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "witnesses",
            ("read_claim_witnesses", "get_parallel_evidence"),
            (
                "Read transcript and source statements together.",
                "Fetch exact dialogue and memo evidence in one read.",
            ),
            (_EPISODE,),
        ),
        Tool(
            "assess",
            ("assess_note_claim", "check_wording_status"),
            (
                "Compare exact proposed, spoken and source sentences.",
                "Classify proposed wording against both verbatim witnesses.",
            ),
            (
                Parameter(("proposal", "candidate")),
                Parameter(("spoken", "dialogue")),
                Parameter(("source", "memo_line")),
            ),
        ),
    ),
    (
        Task(
            "proposal",
            (
                (
                    User(
                        (
                            "What exact wording did the editor suggest for {episode}?",
                            "Copy the proposed sentence for {episode}, without endorsing it.",
                            "Show the editorial wording for {episode}, not what was spoken.",
                        )
                    ),
                    Call("note", episode="{episode}"),
                    Assistant(("Proposed: {result.proposal}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "spoken",
            (
                (
                    User(
                        (
                            "Who said what in the transcript excerpt for {episode}?",
                            "For {episode}, give the exact dialogue and speaker only.",
                            "Pull the spoken line for {episode}, not the memo or editor's version.",
                        )
                    ),
                    Call("spoken", episode="{episode}"),
                    Assistant(("{result.speaker}: {result.line}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "memo",
            (
                (
                    User(
                        (
                            "For {episode}, give the exact assertion from the source memo.",
                            "Read the independent memo for {episode}; skip the dialogue.",
                            "What wording does the source itself use for {episode}?",
                        )
                    ),
                    Call("source", episode="{episode}"),
                    Assistant(("Source memo: {result.line}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "witness_pair",
            (
                (
                    User(
                        (
                            "Put the dialogue and source memo for {episode} side by side without assessing the draft.",
                            "Give me both evidentiary lines for {episode}, verbatim and labeled.",
                            "For {episode}, show exactly what was said and what the independent memo states.",
                        )
                    ),
                    Call("witnesses", episode="{episode}"),
                    Assistant(
                        ("Spoken: {result.spoken} Source memo: {result.source}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "claim_status",
            (
                (
                    User(
                        (
                            "For {episode}, is the editorial sentence spoken verbatim, backed by the source, both, or just proposed? Don't edit it.",
                            "Check the wording of {episode}'s note against both witnesses before we treat it as evidence. Leave it unchanged.",
                            "Classify the note in {episode} by exact dialogue and memo support; a similar subject isn't enough.",
                        )
                    ),
                    Call("note", save_as="note", episode="{episode}"),
                    Call("witnesses", save_as="evidence", episode="{episode}"),
                    Call(
                        "assess",
                        proposal="{note.proposal}",
                        spoken="{evidence.spoken}",
                        source="{evidence.source}",
                    ),
                    Assistant(("{result.status} No edit made.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
