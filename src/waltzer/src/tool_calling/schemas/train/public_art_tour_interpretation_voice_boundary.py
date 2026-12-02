"""Keep artist quotations, guide interpretations, and witness memories distinct."""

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


_PROFILES = ("ready", "other_speaker", "indirect", "occupied")
_ARTISTS = ("Ari Chen", "Inez Vale", "Cleo Moss", "Mara Tav", "León Paz", "Nia Hill")
_LINES = (
    "I wanted the rain to finish the drawing.",
    "The gaps mattered more to me than the figures.",
    "I started with the lines boats leave behind.",
    "I wanted runners to catch it out of the corner of an eye.",
    "I bent the tall pieces to follow the afternoon shadows.",
    "The steps gave me the rhythm for it.",
)
_SUMMARIES = (
    "The speaker discussed passing traffic.",
    "The speaker described light reflecting off the pavement.",
    "The interview turned to memories of the quay.",
    "The speaker compared the spacing to a musical score.",
)
_READINGS = (
    "The missing shapes can make the piece feel unfinished.",
    "From the west, the surface reads like a map.",
    "The dark edge pulls the eye back toward the canal.",
    "The gap makes a frame for people walking by.",
    "The spacing feels less regular from the steps.",
)
_MEMORIES = (
    "I remember the first panel arriving on a handcart.",
    "At the opening I heard a ferry horn over the speeches.",
    "I used to sit beside it on the way home from school.",
    "I remember the wall behind it being painted blue.",
    "We stood on the steps to see past the crowd.",
)


def _records():
    rng = Random(71284)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * len(profiles)))
    for profile in profiles:
        draft, excerpt, reading, memory, prior = (f"{next(refs):05X}" for _ in range(5))
        artist, other = rng.sample(_ARTISTS, 2)
        yield (
            draft,
            (
                {
                    "artist": artist,
                    "excerpt": excerpt,
                    "quotation": prior if profile == "occupied" else "empty",
                },
                {
                    "speaker": other if profile == "other_speaker" else artist,
                    "form": "interviewer summary"
                    if profile == "indirect"
                    else "verbatim",
                    "line": rng.choice(_SUMMARIES if profile == "indirect" else _LINES),
                },
                reading,
                {
                    "guide": rng.choice(("Jo Day", "Fin Lowe", "Pia Park")),
                    "reading": rng.choice(_READINGS),
                },
                memory,
                {
                    "witness": rng.choice(("Noa Bell", "Del West", "Sam Akil")),
                    "memory": rng.choice(_MEMORIES),
                },
            ),
        )


_CASES = dict(_records())
_EXCERPTS = {draft["excerpt"]: excerpt for draft, excerpt, *_ in _CASES.values()}
_READINGS_BY_REF = {ref: record for _, _, ref, record, _, _ in _CASES.values()}
_MEMORIES_BY_REF = {ref: record for _, _, _, _, ref, record in _CASES.values()}


def _draft(draft):
    return _CASES[draft][0]


def _archive(excerpt):
    return _EXCERPTS[excerpt]


def _reading(reading):
    return _READINGS_BY_REF[reading]


def _memory(memory):
    return _MEMORIES_BY_REF[memory]


def _outcome(draft, excerpt):
    if draft["quotation"] != "empty":
        return "occupied"
    if excerpt["speaker"] != draft["artist"]:
        return "other_speaker"
    if excerpt["form"] != "verbatim":
        return "indirect"
    return "ready"


def _place(draft, excerpt):
    slot = _draft(draft)
    if excerpt != slot["excerpt"] or _outcome(slot, _archive(excerpt)) != "ready":
        return {"status": "refused"}
    return {"status": "quotation filed"}


def _cases(rng, count, *, branch=None):
    eligible = [
        {
            "draft": key,
            "excerpt": draft["excerpt"],
            "reading": reading,
            "memory": memory,
        }
        for key, (draft, excerpt, reading, _, memory, _) in _CASES.items()
        if branch is None or _outcome(draft, excerpt) == branch
    ]
    return rng.sample(eligible, count)


DRAFT = Parameter(("draft", "tour_copy"))
EXCERPT = Parameter(("excerpt", "archive_clip"))
READING = Parameter(("reading", "guide_note"))
MEMORY = Parameter(("memory", "witness_note"))
REVIEW = User(
    (
        "File the linked excerpt in the quote slot on {draft} only if it's empty and the archive confirms it's the named artist speaking verbatim. Leave guide and witness material alone.",
        "On draft {draft}, fill the blank artist quote slot only with its linked verbatim excerpt from that artist. Don't change the guide's reading or anyone's memories.",
        "Can you add the linked line to {draft}? Only use an empty quotation slot and a verbatim line credited in the archive to the artist named on the draft. Nothing else should move.",
    )
)
DRAFT_CALL = Call("draft", draft="{draft}", save_as="slot")
_REPLIES = {
    "occupied": "Left the quotation slot alone: it already cites {slot.quotation}.",
    "other_speaker": "No change. The excerpt credits {source.speaker}; the draft names {slot.artist}.",
    "indirect": "No change. The archive entry is an {source.form}, not the artist's exact words.",
    "ready": "Filed {source.speaker}'s quotation: “{source.line}” Guide and witness material were left alone.",
}


def _review(branch):
    steps = (REVIEW, DRAFT_CALL)
    if branch != "occupied":
        steps += (Call("archive", excerpt="{slot.excerpt}", save_as="source"),)
    if branch == "ready":
        steps += (Call("place", draft="{draft}", excerpt="{slot.excerpt}"),)
    return (*steps, Assistant((_REPLIES[branch],)))


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("draft", _draft),
        ("archive", _archive),
        ("reading", _reading),
        ("memory", _memory),
        ("place", _place),
    )
}
SCHEMA = Schema(
    id="public_art_tour_interpretation_voice_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "draft",
            ("tour_quote_slot", "read_artist_slot"),
            (
                "Read the draft's artist, quotation slot and linked excerpt.",
                "Inspect attribution and occupancy on a tour draft.",
            ),
            (DRAFT,),
        ),
        Tool(
            "archive",
            ("read_interview_excerpt", "archive_line"),
            (
                "Read speaker, wording and transcription form.",
                "Show an archive clip's line, credit and whether it is verbatim.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "reading",
            ("read_guide_interpretation", "guide_reading"),
            (
                "Read a guide's credited interpretation.",
                "Retrieve commentary authored by the tour guide.",
            ),
            (READING,),
        ),
        Tool(
            "memory",
            ("read_witness_memory", "witness_recollection"),
            (
                "Find a witness's credited recollection.",
                "Read a participant's memory in their own words.",
            ),
            (MEMORY,),
        ),
        Tool(
            "place",
            ("file_artist_quotation", "fill_quote_slot"),
            (
                "File an eligible excerpt in a blank artist quotation slot.",
                "Attach a verified artist quote to the draft; leave other voices alone.",
            ),
            (DRAFT, EXCERPT),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review(branch),), partial(_cases, branch=branch))
            for branch in _PROFILES
        ),
        Task(
            "inspect_slot",
            (
                (
                    User(
                        (
                            "What's in the artist quote slot on {draft}? Don't open the archive.",
                            "Read the quotation field on {draft} and tell me which artist it names.",
                            "Is there already a quote on draft {draft}? I only need the slot and artist as shown there.",
                        )
                    ),
                    DRAFT_CALL,
                    Assistant(
                        ("Artist: {slot.artist}. Quotation slot: {slot.quotation}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "check_quote_source",
            (
                (
                    User(
                        (
                            "Is archive excerpt {excerpt} verbatim, and who is speaking?",
                            "Read {excerpt} from the interview archive. I need its wording, credit, and transcription form.",
                            "What line is recorded for {excerpt}? Include its speaker and whether it's a direct quote.",
                        )
                    ),
                    Call("archive", excerpt="{excerpt}"),
                    Assistant(("{result.speaker} ({result.form}): {result.line}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "get_guide_reading",
            (
                (
                    User(
                        (
                            "Pull the guide's interpretation from {reading}, with the guide's name.",
                            "How does the guide read the piece in {reading}? Credit them, not the artist.",
                            "Give me the signed guide commentary in {reading}, not an interview or a memory.",
                        )
                    ),
                    Call("reading", reading="{reading}"),
                    Assistant(
                        ("Guide interpretation by {result.guide}: {result.reading}",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "get_witness_memory",
            (
                (
                    User(
                        (
                            "Read the witness's account in {memory}. Who told it?",
                            "What does the witness in {memory} remember? Keep it credited as recollection.",
                            "Pull the first-person memory in {memory} and name its witness.",
                        )
                    ),
                    Call("memory", memory="{memory}"),
                    Assistant(("{result.witness} recalls: {result.memory}",)),
                ),
            ),
            _cases,
        ),
    ),
)
