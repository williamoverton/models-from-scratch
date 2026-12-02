"""Keep fictional audience answer links distinct from transcript order."""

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


QUESTIONS = (
    "Who brought the map?",
    "Why was the bell quiet?",
    "Who drew the mural?",
    "Which story did Mira tell?",
    "What changed in the second recording?",
)
ANSWERS = (
    "Mira did",
    "They wrapped it in felt",
    "Rowan did",
    "The one about the kite",
    "The chorus came first",
)


def _fixtures():
    rng = Random(37225)
    turns, questions, tickets = {}, {}, {}
    pools = {kind: [] for kind in ("agreed", "conflict", "no_cue", "no_log")}
    answer_ids = rng.sample(range(1000, 9000), 560)
    question_ids = iter(rng.sample(range(1000, 9000), 2 * len(answer_ids)))
    for answer_id, ticket_id in zip(
        answer_ids, rng.sample(range(1000, 9000), len(answer_ids))
    ):
        answer = f"A{answer_id}"
        q1, q2 = (f"Q{next(question_ids)}" for _ in range(2))
        who, aside, reply, other = rng.sample(
            ("Ren", "Bea", "Sal", "Moe", "Lou", "Nia"), 4
        )
        first, second = rng.sample(range(len(QUESTIONS)), 2)
        cue = rng.choice((q1, q2))
        kind = rng.choice(tuple(pools))
        note = None if kind == "no_cue" else cue
        producer = {
            "agreed": cue,
            "conflict": q2 if cue == q1 else q1,
            "no_cue": cue,
            "no_log": None,
        }[kind]
        tick = rng.randint(6, 48)
        step = rng.randint(2, 5)
        questions[q1] = f"{who}, {tick} s: {QUESTIONS[first]}"
        questions[q2] = f"{other}, {tick + 2 * step} s: {QUESTIONS[second]}"
        gap = rng.choice(("mic check", "laughter", "hold that thought"))
        text = ANSWERS[first if cue == q1 else second]
        order = f"{q1} {who}: {QUESTIONS[first]} {aside}: [{gap}]; {q2} {other}: {QUESTIONS[second]} {answer} {reply}: {text}"
        ticket = f"E{ticket_id}"
        turns[answer] = (q1, q2, note, producer, order, ticket)
        if note is not None and note == producer:
            tickets[ticket] = (answer, note)
        pools[kind].append(answer)
    return turns, questions, tickets, pools


TURNS, CARDS, TICKETS, POOLS = _fixtures()


def _chronology(answer):
    return {"order": TURNS[answer][4]}


def _card(question):
    return {"question": CARDS[question]}


def _editor_cue(answer):
    _, _, anchor, _, _, _ = TURNS[answer]
    if anchor is None:
        return {"note": "No explicit answer-to-question anchor in the editor's cues"}
    return {"anchor": anchor, "note": f"Editor proposes {anchor}"}


def _compare(answer, question):
    _, _, note, producer, _, ticket = TURNS[answer]
    if not producer:
        return {"finding": "The independent producer sheet has no answer anchor"}
    if producer != question:
        return {
            "finding": f"The independent producer sheet points to {producer}, not {question}"
        }
    if note != question:
        return {"finding": "No matching editor cue for the producer's anchor"}
    return {
        "ticket": ticket,
        "finding": f"Both the producer sheet and the editor's cue identify {question}",
    }


def _attach(ticket):
    answer, question = TICKETS[ticket]
    return {"link": f"{answer} → {question}"}


def _cases(rng, count, *, kinds):
    pool = [answer for kind in kinds for answer in POOLS[kind]]
    for _ in range(count):
        answer = rng.choice(pool)
        yield {"answer": answer, "question": rng.choice(TURNS[answer][:2])}


def _task(id, prompt, calls, reply, *kinds):
    return Task(
        id,
        ((prompt, *calls, Assistant((reply,))),),
        partial(_cases, kinds=kinds or tuple(POOLS)),
    )


BIND = User(
    (
        "Attach answer {answer} to its question only if the editor cue and producer sheet give the same exact anchor.",
        "For {answer}, write the answer link if both records explicitly name the same question. Otherwise leave it unattached.",
        "Please link {answer}, but only to a question corroborated by both the editor and producer. Don't infer it from order.",
    )
)
CUE = Call("cue", answer="{answer}", save_as="cue")
COMPARE = Call("compare", answer="{answer}", question="{cue.anchor}", save_as="proof")
ANSWER = Parameter(("answer", "answer_turn"))
QUESTION = Parameter(("question", "question_anchor"))
SCHEMA = Schema(
    id="walking_story_transcript_audience_question_attachment",
    offer_all_tools=True,
    tools=(
        Tool(
            "chronology",
            ("nearby_turns", "read_turn_order"),
            (
                "Read the spoken sequence around an answer.",
                "List nearby questions, interruptions and speakers in order.",
            ),
            (ANSWER,),
        ),
        Tool(
            "card",
            ("question_card", "read_question"),
            (
                "Read the exact question, voice and time for an anchor.",
                "Look up the question utterance by anchor.",
            ),
            (QUESTION,),
        ),
        Tool(
            "cue",
            ("editor_answer_cue", "find_proposed_anchor"),
            (
                "Read the editor's explicit proposed answer link.",
                "Look for an answer's question anchor in editor cues.",
            ),
            (ANSWER,),
        ),
        Tool(
            "compare",
            ("compare_answer_records", "check_producer_sheet"),
            (
                "Compare the editor's anchor with the independent producer sheet; return a ticket only on agreement.",
                "Corroborate an answer and question pair before linking.",
            ),
            (ANSWER, QUESTION),
        ),
        Tool(
            "attach",
            ("attach_answer", "write_answer_link"),
            (
                "Write the fictional answer link using a corroborated ticket.",
                "Record the exact question–answer association from a match ticket.",
            ),
            (Parameter(("ticket", "match_ticket")),),
        ),
    ),
    tasks=(
        _task(
            "attach_agreed",
            BIND,
            (CUE, COMPARE, Call("attach", ticket="{proof.ticket}")),
            "Attached {result.link}.",
            "agreed",
        ),
        _task(
            "attach_disputed_or_unconfirmed",
            BIND,
            (CUE, COMPARE),
            "Left unattached. {proof.finding}.",
            "conflict",
            "no_log",
        ),
        _task(
            "attach_missing_anchor",
            BIND,
            (CUE,),
            "Left unattached. {cue.note}.",
            "no_cue",
        ),
        _task(
            "proposed_link_only",
            User(
                (
                    "What, if anything, did the editor propose linking {answer} to? Don't write it.",
                    "Read the editor's answer cue for {answer}; no changes.",
                    "Show the proposed anchor for answer {answer} without recording a link.",
                )
            ),
            (CUE,),
            "{cue.note}. No changes made.",
        ),
        _task(
            "chronology_only",
            User(
                (
                    "What was said in what order around {answer}? I just need chronology.",
                    "List the speakers, nearby questions and interruptions leading to {answer}.",
                    "Show the turn sequence for {answer}, without inferring a question link.",
                )
            ),
            (Call("chronology", answer="{answer}"),),
            "In order: {result.order}.",
        ),
        _task(
            "question_details",
            User(
                (
                    "Read the exact question at {question}, including who asked and when.",
                    "What words, speaker and time are recorded for anchor {question}?",
                    "Pull the question at {question}, not the answer link.",
                )
            ),
            (Call("card", question="{question}"),),
            "{result.question}",
        ),
    ),
)
SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("chronology", _chronology),
        ("card", _card),
        ("cue", _editor_cue),
        ("compare", _compare),
        ("attach", _attach),
    )
}
