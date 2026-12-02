"""Group fictional submissions by topic without merging their asks or sources."""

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


TOPICS = {
    "night market": (
        "When does setup begin?",
        "Where is the quiet stall row?",
        "Who runs cleanup?",
    ),
    "reading room": (
        "Which days are open late?",
        "Can groups book a table?",
        "Where is the step-free entrance?",
    ),
    "courtyard": (
        "When will the gates reopen?",
        "Where will the shade sails go?",
        "How many seats are planned?",
    ),
    "trail loop": (
        "Which section will get lighting?",
        "Will gravel be replaced?",
        "When will the count be published?",
    ),
}


@dataclass(frozen=True)
class Question:
    ref: str
    topic: str
    ask: str
    source: str
    owner: str
    status: str

    def line(self):
        return f"{self.ref} ({self.source}): {self.ask}"


def _fixtures():
    rng = Random(24704)
    refs = iter(rng.sample(range(10000, 99999), 720))
    pairs, questions, cards = {}, {}, {}
    for number in rng.sample(range(10000, 99999), 360):
        key = f"P{number}"
        left_topic = rng.choice(tuple(TOPICS))
        right_topic = (
            left_topic
            if rng.random() < 0.6
            else rng.choice([t for t in TOPICS if t != left_topic])
        )
        left_ask = rng.choice(TOPICS[left_topic])
        right_ask = rng.choice([ask for ask in TOPICS[right_topic] if ask != left_ask])
        left_source, right_source = rng.sample(
            ("table card", "voice note", "web form", "drop box"), 2
        )
        pair = tuple(
            Question(
                f"Q{next(refs)}",
                topic,
                ask,
                source,
                rng.choice(("site desk", "event desk", "access desk")),
                rng.choice(("awaiting reply", "drafted", "answered")),
            )
            for topic, ask, source in (
                (left_topic, left_ask, left_source),
                (right_topic, right_ask, right_source),
            )
        )
        left, right = pair
        pairs[key] = pair
        questions.update((q.ref, q) for q in pair)
        # Captured display rows can omit a question, swap sources, or duplicate an ask.
        cards[key] = (
            left.line(),
            rng.choice(
                (
                    right.line(),
                    right.line(),
                    "missing",
                    f"{right.ref} ({left.source}): {right.ask}",
                    f"{right.ref} ({right.source}): {left.ask}",
                )
            ),
        )
    return pairs, questions, cards


PAIRS, QUESTIONS, CARDS = _fixtures()


def plan(pair):
    left, right = PAIRS[pair]
    if left.topic == right.topic:
        return {
            "topic": left.topic,
            "finding": f"shared topic: {left.topic}; keep two answer entries",
        }
    return {"finding": f"hold: {left.topic} and {right.topic} are distinct topics"}


def read_sources(pair):
    left, right = PAIRS[pair]
    return {"one": left.line(), "two": right.line()}


def group(pair, topic):
    left, right = PAIRS[pair]
    if not (left.topic == right.topic == topic):
        return {"status": "not grouped; topic mismatch"}
    return {"heading": topic, **read_sources(pair)}


def queue(question):
    record = QUESTIONS[question]
    return {"owner": record.owner, "status": record.status}


def audit(pair):
    left, right = PAIRS[pair]
    expected = (left.line(), right.line())
    actual = CARDS[pair]
    if actual == expected:
        return {"finding": "both asks and sources match the intake rows"}
    return {"finding": f"expected {expected[1]} but the card shows {actual[1]}"}


def cases(rng, count, *, related=None):
    keys = [
        key
        for key, (left, right) in PAIRS.items()
        if related is None or (left.topic == right.topic) == related
    ]
    for pair in rng.choices(keys, k=count):
        yield {"pair": pair, "question": rng.choice(PAIRS[pair]).ref}


PAIR = Parameter(("pair", "intake_pair"))
PLAN = User(
    (
        "Review questions in {pair} for a shared heading without merging their answers. Don't group them yet.",
        "Would the two submissions in {pair} fit together while keeping separate answers? Inspect first; no changes.",
        "Check whether {pair} belongs under one topic. Keep both asks distinct and report the plan only.",
    )
)
PLAN_CALL = Call("plan", save_as="plan", pair="{pair}")
PLAN_REPLY = Assistant(("{plan.finding}. Nothing changed.",))
APPROVAL = User(
    (
        "Apply the shared heading if justified; preserve both asks and sources. Otherwise just show the intake rows.",
        "Go ahead only on a shared topic. Keep the two answer entries; if they don't belong together, read both originals.",
        "Group them only if related. Keep the answer requests and provenance separate. On hold, just show the sources.",
    )
)
READ_SOURCES = Call("sources", pair="{pair}")
SOURCE_REPLY = Assistant(("Separate intake entries: {result.one} {result.two}",))


SCHEMA = Schema(
    id="civic_public_question_grouping",
    offer_all_tools=True,
    tools=(
        Tool(
            "plan",
            ("review_question_group", "find_shared_question_topic"),
            (
                "Check whether both intake questions share a heading. Do not edit.",
                "Recommend a common topic or hold; never merge answer requests.",
            ),
            (PAIR,),
        ),
        Tool(
            "group",
            ("group_intake_questions", "apply_shared_topic_heading"),
            (
                "Apply an approved common heading, keeping both asks and source references.",
                "Group two questions under their verified shared topic without combining their answers.",
            ),
            (PAIR, Parameter(("topic", "shared_heading"))),
        ),
        Tool(
            "sources",
            ("read_original_questions", "lookup_question_intake"),
            (
                "Read the source channels, refs and verbatim asks for an intake pair.",
                "Retrieve both independent question records as submitted.",
            ),
            (PAIR,),
        ),
        Tool(
            "queue",
            ("read_answer_queue", "lookup_question_reply_status"),
            (
                "Get the assigned desk and answer status for one original question.",
                "Read response ownership and progress by source question reference.",
            ),
            (Parameter(("question", "question_ref")),),
        ),
        Tool(
            "audit",
            ("audit_question_card", "compare_card_to_intake"),
            (
                "Compare the saved display against original asks and source channels. No edits.",
                "Check whether both question texts and their provenance survived publication.",
            ),
            (PAIR,),
        ),
    ),
    tasks=(
        Task(
            "authorized_group",
            (
                (
                    PLAN,
                    PLAN_CALL,
                    PLAN_REPLY,
                    APPROVAL,
                    Call("group", pair="{pair}", topic="{plan.topic}"),
                    Assistant(
                        (
                            "Grouped under {result.heading}, with separate answers: {result.one} {result.two}",
                        )
                    ),
                ),
            ),
            partial(cases, related=True),
        ),
        Task(
            "keep_separate",
            (
                (
                    PLAN,
                    PLAN_CALL,
                    PLAN_REPLY,
                    APPROVAL,
                    READ_SOURCES,
                    Assistant(("Not grouped. {result.one} {result.two}",)),
                ),
            ),
            partial(cases, related=False),
        ),
        Task("plan_only", ((PLAN, PLAN_CALL, PLAN_REPLY),), cases),
        Task(
            "original_sources",
            (
                (
                    User(
                        (
                            "Read the original question texts and source channels for {pair}, not a proposed heading.",
                            "For {pair}, give me both original asks with their intake references and channels.",
                            "I need the separate source records behind {pair}. List what each asks and how it came in.",
                        )
                    ),
                    READ_SOURCES,
                    SOURCE_REPLY,
                ),
            ),
            cases,
        ),
        Task(
            "answer_progress",
            (
                (
                    User(
                        (
                            "Who's assigned to answer {question}, and is a reply ready?",
                            "Read the answer queue for {question}: owner and current status only.",
                            "For {question}, get the responsible desk and reply progress, not the group heading.",
                        )
                    ),
                    Call("queue", question="{question}"),
                    Assistant(("{question}: {result.owner}; {result.status}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "audit_display",
            (
                (
                    User(
                        (
                            "Did the posted card for {pair} preserve both asks and their own source channels? Check against intake; no edits.",
                            "Audit {pair}'s display copy against the two original rows. Flag missing or distorted provenance or wording.",
                            "Check for publication errors on {pair}: each question and source should still match its intake row.",
                        )
                    ),
                    Call("audit", pair="{pair}"),
                    Assistant(("Display audit: {result.finding}.",)),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "plan": (direct_case, plan),
    "sources": (direct_case, read_sources),
    "group": (direct_case, group),
    "queue": (direct_case, queue),
    "audit": (direct_case, audit),
}
