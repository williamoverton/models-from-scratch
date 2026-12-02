"""Assemble a local review packet only from complete, current evidence."""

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


_ACTIONS = (
    ("draw a card", "move a fox"),
    ("roll a die", "turn a dial"),
    ("mark a square", "flip a tile"),
    ("trade a key", "pick up a seal"),
    ("take a gem", "open a chest"),
    ("raise a flag", "move a boat"),
    ("clear a space", "place a peg"),
    ("hide a clue", "draw a map"),
    ("spend a coin", "lift a cup"),
    ("move a scout", "take a token"),
    ("draw a rune", "light a torch"),
    ("move a pawn", "spin a wheel"),
)
_TIMES = ("twice", "three times", "four times")
_SECTIONS = ("Setup", "Draw", "Turn", "Endgame", "Score", "Bonus")
_SOURCE_STATES = ("open", "no quote", "no question", "resolved")
_LISTS = ("current", "single", "stale", "duplicate")


def _wordings(actions, times):
    first, second = actions
    return (
        f"{first.capitalize()} and {second} {times}.",
        f"{first.capitalize()} {times}, then {second} {times}.",
        f"{first.capitalize()} once, then {second} {times}.",
    )


def _registry():
    fixtures = tuple(
        product(
            _ACTIONS,
            _TIMES,
            _SECTIONS,
            _SOURCE_STATES,
            _LISTS,
            (False, True),
            (False, True),
        )
    )
    rng = Random(4395)
    keys = iter(rng.sample(range(0x10000, 0xFFFFF), 5 * len(fixtures)))
    rows = {}
    for (
        actions,
        times,
        section,
        dispute_state,
        batch_state,
        intake_open,
        stored_alternate,
    ) in fixtures:
        dispute, batch, envelope, leaf, recorded = (
            f"{next(keys):05x}" for _ in range(5)
        )
        source, both, second = _wordings(actions, times)
        quote = "" if dispute_state == "no quote" else source
        question = (
            ""
            if dispute_state == "no question"
            else f"Does '{times}' modify both actions or only the second?"
        )
        candidates = [both, second]
        if batch_state == "single":
            candidates = [rng.choice(candidates)]
        elif batch_state == "duplicate":
            candidates = [rng.choice(candidates)] * 2
        rng.shuffle(candidates)
        rows[dispute] = (
            batch,
            envelope,
            leaf,
            recorded,
            section,
            quote,
            question,
            dispute_state != "resolved",
            candidates,
            batch_state != "stale",
            intake_open,
            both if stored_alternate else source,
        )
    return rows


_DISPUTES = _registry()
_LEAVES = {row[2]: row for row in _DISPUTES.values()}
_BATCHES = {row[0]: row for row in _DISPUTES.values()}
_ENVELOPES = {row[1]: row for row in _DISPUTES.values()}
_RECORDED = {row[3]: row for row in _DISPUTES.values() if row[5]}


def _dispute(leaf):
    batch, _, _, _, section, quote, question, unresolved, _, _, _, _ = _LEAVES[leaf]
    return {
        "section": section,
        "passage": quote or "not transcribed",
        "question": question or "not recorded",
        "question_status": "open" if unresolved else "resolved",
        "candidates": batch,
    }


def _candidates(batch):
    row = _BATCHES[batch]
    return {
        "revision": "current source" if row[9] else "superseded source",
        "options": row[8],
    }


def _preview(dispute):
    row = _DISPUTES[dispute]
    return {
        "leaf": row[2],
        **({"envelope": row[1]} if row[10] else {"hold": "Packet intake closed."}),
    }


def _gap(row):
    quote, question, unresolved, candidates, current = row[5:10]
    if not quote:
        return "The exact source passage has not been transcribed."
    if not question:
        return "The unresolved question has not been recorded."
    if not unresolved:
        return "The question is already resolved."
    if not current:
        return "The candidates belong to a superseded source revision."
    if len(set(candidates)) < 2:
        return "Fewer than two distinct candidate translations are recorded."
    return ""


def _assemble(envelope, batch):
    row = _ENVELOPES[envelope]
    if row[0] != batch or not row[10] or _gap(row):
        return {"status": "not created"}
    return {
        "status": "created",
        "passage": row[5],
        "candidates": row[8],
        "unresolved_question": row[6],
    }


def _recorded(packet):
    row = _RECORDED[packet]
    return {"leaf": row[2], "stored_passage": row[11]}


def _cases(rng, count, *, evidence=None, intake=None, agrees=None):
    options = []
    for dispute, row in _DISPUTES.items():
        gap = _gap(row)
        if evidence is not None and (not gap) != evidence:
            continue
        if intake is not None and row[10] != intake:
            continue
        if agrees is not None and (not row[5] or (row[5] == row[11]) != agrees):
            continue
        options.append(
            dict(dispute=dispute, leaf=row[2], batch=row[0], packet=row[3], gap=gap)
        )
    return rng.sample(options, count)


_BUILD = User(
    (
        "Assemble a review packet for {dispute} only if intake is open and it has the exact disputed passage, two distinct current translations, and an open question.",
        "If the evidence for {dispute} is complete, make a packet: exact source, two different candidate translations for that revision, and the unresolved question. Respect the intake cutoff.",
        "Create a packet for {dispute} only with open intake, the exact source quote, two distinct current candidates, and a recorded question still open.",
    )
)
_VERIFY = User(
    (
        "Check whether packet {packet} quotes the source leaf exactly. Read both records.",
        "Verify the stored quote in {packet} against the exact source passage, without changing it.",
        "Does packet {packet} reproduce the original wording at the linked leaf? Report any difference.",
    )
)
_CANDIDATES = Call("candidates", batch="{source.candidates}", save_as="candidates")


def _build(*tail):
    return (
        _BUILD,
        Call("preview", dispute="{dispute}", save_as="preview"),
        Call("dispute", leaf="{preview.leaf}", save_as="source"),
        _CANDIDATES,
        *tail,
    )


_DISPUTE = Parameter(("dispute", "review_record"))
_LEAF = Parameter(("leaf", "passage_ref"))
_BATCH = Parameter(("batch", "candidate_set"))
_ENVELOPE = Parameter(("envelope", "intake_ref"))
_PACKET = Parameter(("packet", "filed_packet"))
SIMULATIONS = {
    "dispute": (direct_case, _dispute),
    "candidates": (direct_case, _candidates),
    "preview": (direct_case, _preview),
    "assemble": (direct_case, _assemble),
    "recorded": (direct_case, _recorded),
}
SCHEMA = Schema(
    id="puzzle_manual_translation_review_evidence_packet",
    tools=(
        Tool(
            "dispute",
            ("read_disputed_passage", "open_source_leaf"),
            (
                "Read the exact source passage, open question and candidate link.",
                "Fetch source quote and question status by leaf reference.",
            ),
            (_LEAF,),
        ),
        Tool(
            "candidates",
            ("read_candidate_batch", "list_translation_options"),
            (
                "Read candidate texts and the source revision they cover.",
                "Get translations from an indexed candidate set.",
            ),
            (_BATCH,),
        ),
        Tool(
            "preview",
            ("preview_packet_intake", "check_review_packet"),
            (
                "Find the source leaf and preview intake without making a packet.",
                "Get a source link and an envelope only if intake is open.",
            ),
            (_DISPUTE,),
        ),
        Tool(
            "assemble",
            ("assemble_review_packet", "create_evidence_packet"),
            (
                "Create a packet from an eligible envelope and its current candidate set.",
                "Save the exact quote, current options and unresolved question.",
            ),
            (_ENVELOPE, _BATCH),
        ),
        Tool(
            "recorded",
            ("read_filed_packet_quote", "get_packet_source_citation"),
            (
                "Read the stored quote and linked leaf from an existing packet.",
                "Fetch the archived packet citation, not current source text.",
            ),
            (_PACKET,),
        ),
    ),
    tasks=(
        Task(
            "source_question",
            (
                (
                    User(
                        (
                            "Which exact passage and question are recorded at leaf {leaf}?",
                            "Read the disputed quote and question at {leaf}; no packet needed.",
                            "Tell me what source leaf {leaf} says and whether its question remains open.",
                        )
                    ),
                    Call("dispute", leaf="{leaf}"),
                    Assistant(
                        (
                            "Passage: {result.passage} Question: {result.question} ({result.question_status}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_candidates",
            (
                (
                    User(
                        (
                            "Read the translation options and revision status in batch {batch}.",
                            "What candidate wording is in {batch}, and does it cover the current source?",
                            "List the alternatives in candidate set {batch}; don't create a packet.",
                        )
                    ),
                    Call("candidates", batch="{batch}"),
                    Assistant(
                        ("Options: {result.options}. Revision: {result.revision}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "assemble_complete",
            (
                _build(
                    Call(
                        "assemble",
                        envelope="{preview.envelope}",
                        batch="{source.candidates}",
                    ),
                    Assistant(
                        (
                            "I assembled the exact passage, both current translations, and the open question in the review packet.",
                        )
                    ),
                ),
            ),
            partial(_cases, evidence=True, intake=True),
        ),
        Task(
            "hold_incomplete",
            (_build(Assistant(("{gap} I did not create a packet.",))),),
            partial(_cases, evidence=False),
        ),
        Task(
            "hold_closed_intake",
            (
                _build(
                    Assistant(
                        (
                            "The evidence is complete, but intake is closed. I did not create a packet.",
                        )
                    )
                ),
            ),
            partial(_cases, evidence=True, intake=False),
        ),
        *(
            Task(
                f"verify_quote_{label}",
                (
                    (
                        _VERIFY,
                        Call("recorded", packet="{packet}", save_as="existing"),
                        Call("dispute", leaf="{existing.leaf}"),
                        Assistant((text,)),
                    ),
                ),
                partial(_cases, agrees=agrees),
            )
            for label, agrees, text in (
                ("match", True, "The packet quote matches the exact source passage."),
                (
                    "differs",
                    False,
                    "The quote is not exact. Packet: {existing.stored_passage} Source: {result.passage}",
                ),
            )
        ),
    ),
    offer_all_tools=True,
)
