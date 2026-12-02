"""Draft attributed recollections without turning hearsay into corroboration."""

from functools import partial
from itertools import product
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


_EVENTS = (
    (
        "the first library opening",
        "The {subject} opened at {detail}",
        ("reading room", "reference desk", "children's room", "side entrance"),
        (
            "nine in the morning",
            "half past nine",
            "ten in the morning",
            "eleven",
            "noon",
            "one in the afternoon",
        ),
    ),
    (
        "the winter fair",
        "They set up the {subject} {detail}",
        ("raffle table", "cake stall", "coat rack", "music stand"),
        (
            "by the entrance",
            "under the stairs",
            "on the stage",
            "by the stove",
            "in the far corner",
            "next to the piano",
        ),
    ),
    (
        "the station send-off",
        "The {subject} played {detail}",
        ("brass band", "fiddler", "pianist", "school orchestra"),
        (
            "Auld Lang Syne",
            "Home Sweet Home",
            "The Last Rose of Summer",
            "Greensleeves",
            "a march",
            "a waltz",
        ),
    ),
    (
        "the opening of the footbridge",
        "The {subject} crossed first carrying {detail}",
        ("mayor", "bridge keeper", "school captain", "foreman"),
        (
            "a lantern",
            "a town flag",
            "a basket",
            "a walking stick",
            "an umbrella",
            "a bunch of flowers",
        ),
    ),
    (
        "the river flood",
        "The water reached {detail} on the {subject}",
        ("boathouse steps", "mill steps", "wharf steps", "ferry stairs"),
        (
            "the second step",
            "the third step",
            "the fourth step",
            "the fifth step",
            "the sixth step",
            "the top step",
        ),
    ),
    (
        "the first community garden workday",
        "We planted {detail} beside the {subject}",
        ("tool shed", "back fence", "main path", "water barrel"),
        ("potatoes", "runner beans", "leeks", "onions", "peas", "cabbages"),
    ),
    (
        "the lantern procession",
        "The procession passed the {subject} just {detail}",
        ("mill", "town hall", "chapel", "market cross"),
        (
            "before six",
            "after six",
            "before seven",
            "after seven",
            "before eight",
            "after eight",
        ),
    ),
    (
        "the school centenary fair",
        "The {subject} booth raised {detail}",
        ("book swap", "guessing game", "bake sale", "ring toss"),
        (
            "five shillings",
            "ten shillings",
            "twelve shillings",
            "fifteen shillings",
            "one pound",
            "two pounds",
        ),
    ),
)
_OUTCOMES = ("agreement", "disagreement", "hearsay")


def _catalog():
    rng = Random(42179)
    count = len(_OUTCOMES) * sum(
        len(subjects) * len(details) for _, _, subjects, details in _EVENTS
    )
    refs = iter(rng.sample(range(1000, 99999), 4 * count))
    stories, clips, notebooks, chronologies = {}, {}, {}, {}
    # Each outcome gets all 192 primary claims; the second account determines the outcome.
    for outcome, (event, template, subjects, details) in product(_OUTCOMES, _EVENTS):
        for subject, detail in product(subjects, details):
            story, clip, notebook, item = (f"{p}-{next(refs)}" for p in "SCND")
            speaker, witness = rng.sample(
                (
                    "Ada Lowe",
                    "Ellis Dunn",
                    "Nora Bell",
                    "Tom Wu",
                    "Iris Grey",
                    "Sam Holt",
                ),
                2,
            )
            said = template.format(subject=subject, detail=detail)
            if outcome == "disagreement":
                other_detail = rng.choice(
                    tuple(option for option in details if option != detail)
                )
                second = template.format(subject=subject, detail=other_detail)
            else:
                second = said
            stories[story] = {
                "event": event,
                "clip": clip,
                "notebook": notebook,
                "item": item,
            }
            clips[clip] = {"speaker": speaker, "claim": said}
            notebooks[notebook] = {
                "speaker": witness,
                "basis": f"heard from {speaker}"
                if outcome == "hearsay"
                else "firsthand",
                "claim": second,
            }
            chronologies[item] = {
                "source": rng.choice(("diary", "daybook", "council minutes")),
                "entry": f"{subject[0].upper()}{subject[1:]}: {rng.choice(details)}",
            }
    return stories, clips, notebooks, chronologies


STORIES, CLIPS, NOTEBOOKS, CHRONOLOGIES = _catalog()


def _story(story):
    return STORIES[story]


def _clip(clip):
    return CLIPS[clip]


def _notebook(notebook):
    return NOTEBOOKS[notebook]


def _chronology(item):
    return CHRONOLOGIES[item]


def _outcome(story):
    record = STORIES[story]
    first = CLIPS[record["clip"]]
    second = NOTEBOOKS[record["notebook"]]
    if second["basis"] != "firsthand":
        return "hearsay"
    return "agreement" if first["claim"] == second["claim"] else "disagreement"


def _draft(story, clip, notebook):
    record = STORIES[story]
    if (clip, notebook) != (record["clip"], record["notebook"]) or _outcome(
        story
    ) == "hearsay":
        return {"status": "not drafted"}
    first, second = CLIPS[clip], NOTEBOOKS[notebook]
    return {
        "status": "private draft saved",
        "summary": f"{first['speaker']} recalls: {first['claim']}. {second['speaker']} recalls: {second['claim']}.",
    }


def _cases(rng, count, *, outcome=None):
    pool = tuple(
        story for story in STORIES if outcome is None or _outcome(story) == outcome
    )
    for story in rng.sample(pool, k=count):
        yield {"story": story, **STORIES[story]}


STORY = Parameter(("story", "oral_file"))
CLIP = Parameter(("clip", "recording_ref"))
NOTEBOOK = Parameter(("notebook", "interview_note_ref"))
ITEM = Parameter(("item", "day_record"))
FIND = Call("story", story="{story}", save_as="sources")
DRAFT = User(
    (
        "For {story}, save a private summary only if both accounts are firsthand. Attribute each recollection, even if they disagree; don't choose a winner.",
        "I'd like a private draft on {story} if both accounts are from witnesses. Say who remembers what, keeping any disagreement intact.",
        "Use the recording and interview notes for {story}. Draft only with two firsthand recollections, each credited to its speaker. Don't settle disputes.",
    )
)


def _draft_task(outcome):
    trace = (
        DRAFT,
        FIND,
        Call("clip", clip="{sources.clip}", save_as="first"),
        Call("notebook", notebook="{sources.notebook}", save_as="second"),
    )
    if outcome == "hearsay":
        trace += (
            Assistant(
                (
                    "{first.speaker} recalls ‘{first.claim}’; {second.speaker} {second.basis}, so that isn't a second firsthand account. No draft saved.",
                )
            ),
        )
    else:
        qualification = (
            "They agree on this detail; the draft treats it as recollection, not established fact."
            if outcome == "agreement"
            else "The draft keeps both versions without choosing between them."
        )
        trace += (
            Call(
                "draft",
                story="{story}",
                clip="{sources.clip}",
                notebook="{sources.notebook}",
            ),
            Assistant(
                ("Archive status: {result.status}. {result.summary} " + qualification,)
            ),
        )
    return Task(f"draft_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="local_history_oral_account_disagreement",
    offer_all_tools=True,
    tools=(
        Tool(
            "story",
            ("read_oral_finding_aid", "get_history_source_refs"),
            (
                "Find the event and references for its records.",
                "Read the oral case index without adjudicating it.",
            ),
            (STORY,),
        ),
        Tool(
            "clip",
            ("read_recording_excerpt", "get_spoken_recollection"),
            (
                "Read the firsthand excerpt and who spoke.",
                "Get the recording's witness and quoted claim.",
            ),
            (CLIP,),
        ),
        Tool(
            "notebook",
            ("read_interview_notebook", "get_second_account"),
            (
                "Read the second account, speaker and basis.",
                "Get the note-taker's record of firsthand or reported speech.",
            ),
            (NOTEBOOK,),
        ),
        Tool(
            "chronology",
            ("read_contemporary_entry", "get_written_day_record"),
            (
                "Read a contemporary written entry, not testimony.",
                "Fetch the period document's source and wording.",
            ),
            (ITEM,),
        ),
        Tool(
            "draft",
            ("save_attributed_summary", "file_private_oral_draft"),
            (
                "Draft separate attributions from two firsthand sources.",
                "Save a private summary from the recording and witness notes; never adjudicate.",
            ),
            (STORY, CLIP, NOTEBOOK),
        ),
    ),
    tasks=(
        *(_draft_task(outcome) for outcome in _OUTCOMES),
        Task(
            "find_sources",
            (
                (
                    User(
                        (
                            "I'm still deciding what to write about {story}. Find its source refs, but don't draft anything.",
                            "Open the finding aid for {story}; I only need the event and pointers.",
                            "Where should I look for the oral accounts on {story}? No summary yet.",
                        )
                    ),
                    FIND,
                    Assistant(
                        (
                            "For {sources.event}, the finding aid points to recording {sources.clip} and interview notes {sources.notebook}. It also lists written entry {sources.item}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_excerpt",
            (
                (
                    User(
                        (
                            "Quote the witness on recording {clip}, naming the speaker.",
                            "What does the excerpt in {clip} say word for word?",
                            "Read me the speaker and claim from {clip} only.",
                        )
                    ),
                    Call("clip", clip="{clip}"),
                    Assistant(("{result.speaker} recalls: ‘{result.claim}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "basis_only",
            (
                (
                    User(
                        (
                            "Check {notebook}: did the speaker see this firsthand or hear it from someone else?",
                            "Read how the speaker in interview notes {notebook} knows their version.",
                            "What is the basis of the account in {notebook}? Keep it attributed to its speaker.",
                        )
                    ),
                    Call("notebook", notebook="{notebook}"),
                    Assistant(
                        (
                            "Interview notes attribute ‘{result.claim}’ to {result.speaker}. Basis recorded: {result.basis}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "written_only",
            (
                (
                    User(
                        (
                            "What does the contemporary document {item} say, separate from the interviews?",
                            "Quote the written entry at {item} and name its source type.",
                            "Read {item}. I'm checking period documents, not either witness.",
                        )
                    ),
                    Call("chronology", item="{item}"),
                    Assistant(
                        (
                            "The {result.source} records: ‘{result.entry}’. This is the written source alone.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "story": (direct_case, _story),
    "clip": (direct_case, _clip),
    "notebook": (direct_case, _notebook),
    "chronology": (direct_case, _chronology),
    "draft": (direct_case, _draft),
}
