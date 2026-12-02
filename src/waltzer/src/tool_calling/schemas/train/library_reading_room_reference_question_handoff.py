"""Keep a patron's words, scope clarification and staff leads distinct at handoff."""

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

_TOPICS = (
    ("ferry timetable", "weekday", "weekend", "harbor board notices"),
    ("theatre programme", "matinee", "evening", "touring company files"),
    ("market permit", "stall", "entire hall", "municipal licensing books"),
    ("school photograph", "class portrait", "whole school", "yearbook negatives"),
    ("boundary map", "proposed line", "adopted line", "survey committee papers"),
    ("militia roster", "muster", "discharge", "county returns"),
    ("festival poster", "opening day", "closing day", "printer's proofs"),
    ("conservatory recital list", "students", "faculty", "music department circulars"),
    ("street directory", "residents", "shops", "commercial supplements"),
    ("church register", "marriages", "burials", "parish transcripts"),
    ("tram fare card", "city routes", "suburban routes", "transport board minutes"),
    ("relief roll", "applications", "awards", "charity committee ledgers"),
)


def _fixtures():
    rng = Random(82679)
    grid = list(product(range(3), range(1880, 1960, 4), _TOPICS))
    rng.shuffle(grid)
    ids = iter(rng.sample(range(2**32), 7 * len(grid)))
    intakes, writes, receipts = {}, {}, {}
    for mode, year, (topic, first, second, lead) in grid:
        case, question, reply_id, note, candidate, receipt, other_case = (
            f"{next(ids):08x}" for _ in range(7)
        )
        choice = rng.choice((first, second))
        author, parent, reply = "patron", case, f"Scope: {choice}."
        picked = choice
        if mode == 0:
            fault = rng.choice(("staff", "other intake", "ambiguous", "no reply"))
            if fault == "staff":
                author = "staff"
            elif fault == "other intake":
                parent = other_case
            elif fault == "ambiguous":
                picked = None
                reply = rng.choice(("Not sure yet.", "Could be either; I'll check."))
            else:
                reply_id = author = parent = reply = picked = None
        desk = rng.choice(("Local History", "Rare Print", "Archives"))
        row = {
            "original": f"Can I see the {year} {topic}?",
            "scope": f"{first} or {second}?",
            "question": question,
            "reply_id": reply_id,
            "author": author,
            "parent": parent,
            "reply": reply,
            "picked": picked,
            "note": note,
            "lead": f"Try {lead} (unconfirmed).",
            "desk": desk,
        }
        intakes[case] = row
        if mode == 0:
            continue
        row["candidate"] = candidate
        writes[candidate] = receipt
        recorded = {
            "question": question,
            "clarification": reply_id,
            "hypothesis": note,
            "desk": desk,
        }
        if mode == 2:
            fault = rng.choice(("question", "clarification", "hypothesis", "desk"))
            recorded[fault] = {
                "question": note,
                "clarification": "none",
                "hypothesis": reply_id,
                "desk": "General Reference",
            }[fault]
        receipts[receipt] = recorded
    return intakes, writes, receipts


_INTAKES, _WRITES, _RECEIPTS = _fixtures()


def _correspondence(case):
    row = _INTAKES[case]
    reply = "none"
    if row["reply_id"] is not None:
        reply = f"{row['reply_id']} by {row['author']}, attached to {row['parent']}: {row['reply']}"
    return {
        "question": row["question"],
        "original": row["original"],
        "scope": row["scope"],
        "reply": reply,
    }


def _staff_notes(case):
    row = _INTAKES[case]
    return {"note": row["note"], "hypothesis": row["lead"]}


def _review(case):
    row = _INTAKES[case]
    review = _correspondence(case)
    review.update(hypothesis=row["note"], lead=row["lead"], desk=row["desk"])
    if row["reply_id"] is None:
        reason = "No clarification reply is filed."
    elif row["author"] != "patron":
        reason = "The reply is a staff inference, not a patron clarification."
    elif row["parent"] != case:
        reason = "The patron reply is attached to a different intake."
    elif row["picked"] is None:
        reason = "The patron did not settle the scope."
    else:
        reason = f"The patron clarified: {row['picked']}."
        review.update(candidate=row["candidate"], clarification=row["reply_id"])
    return {**review, "finding": reason}


def _file(candidate):
    return {"receipt": _WRITES[candidate]}


def _read_receipt(receipt):
    return _RECEIPTS[receipt]


def _cases(rng, count, intent):
    pool = []
    for case in _INTAKES:
        if intent in ("correspondence", "notes", "preview"):
            pool.append({"case": case})
            continue
        plan = _review(case)
        if "candidate" not in plan:
            if intent == "blocked":
                pool.append({"case": case})
            continue
        receipt = _WRITES[plan["candidate"]]
        if intent == "receipt":
            pool.append({"receipt": receipt})
        else:
            observed = _read_receipt(receipt)
            state = (
                "verified"
                if all(observed[key] == plan[key] for key in observed)
                else "mismatch"
            )
            if state == intent:
                pool.append({"case": case})
    yield from rng.sample(pool, count)


_CASE = Parameter(("case", "reference_intake"))
_RECEIPT = Parameter(("receipt", "handoff_ticket"))
_PREVIEW = Call("preview", case="{case}", save_as="plan")
_FILE = Call("file", candidate="{plan.candidate}", save_as="write")
_PROOF = Call("receipt", receipt="{write.receipt}", save_as="stored")
_REQUEST = User(
    (
        "File a handoff for {case} only if the patron clarified the scope on that intake. Keep the original and staff leads distinct; verify the handoff.",
        "If a patron reply actually resolves scope on {case}, hand it off and read back the record. Preserve what the patron asked and attribute the staff hypothesis separately.",
        "For {case}, queue the reference handoff only with a clear patron clarification tied to it. Keep the original wording separate from staff notes and verify provenance.",
    )
)

SCHEMA = Schema(
    "library_reading_room_reference_question_handoff",
    (
        Tool(
            "correspondence",
            ("read_patron_intake", "get_reference_correspondence"),
            (
                "Read original question, scope query and reply with attribution.",
                "Find the patron wording and the apparent clarification's author and intake.",
            ),
            (_CASE,),
        ),
        Tool(
            "notes",
            ("read_staff_search_leads", "get_reference_hypotheses"),
            (
                "Read unverified staff leads with their sources.",
                "Look up staff hypotheses, not patron wording.",
            ),
            (_CASE,),
        ),
        Tool(
            "preview",
            ("preview_reference_handoff", "assess_reference_intake"),
            (
                "Check whether the patron settled scope; preview separate source links.",
                "Assess handoff readiness and separate patron wording from staff hypotheses.",
            ),
            (_CASE,),
        ),
        Tool(
            "file",
            ("file_reference_handoff", "route_reference_question"),
            (
                "Queue a handoff from an eligible preview token.",
                "Record a reference handoff; do not answer the research question.",
            ),
            (Parameter(("candidate", "preview_token")),),
        ),
        Tool(
            "receipt",
            ("read_reference_handoff", "inspect_reference_receipt"),
            (
                "Read the desk and observed provenance links by receipt.",
                "Look up the stored question, clarification and hypothesis sources.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "original-correspondence",
            (
                (
                    User(
                        (
                            "What exactly did the patron ask on {case}, and what follow-up is on file? Include sources.",
                            "Read {case}'s original question verbatim and show the scope query and any reply attribution. Skip staff leads.",
                            "Show the original question and clarification correspondence for {case}, not the working hypotheses.",
                        )
                    ),
                    Call("correspondence", case="{case}"),
                    Assistant(
                        (
                            "Original ({result.question}): {result.original} Scope: {result.scope} Reply: {result.reply}",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="correspondence"),
        ),
        Task(
            "staff-search-leads",
            (
                (
                    User(
                        (
                            "What did staff suggest searching for {case}? Give the source without treating it as a finding.",
                            "Read only the working hypotheses and their attribution for {case}.",
                            "Show the staff lead on {case}, with its note reference. Don't use it as the patron's wording.",
                        )
                    ),
                    Call("notes", case="{case}"),
                    Assistant(("Staff note {result.note}: {result.hypothesis}",)),
                ),
            ),
            partial(_cases, intent="notes"),
        ),
        Task(
            "handoff-preview",
            (
                (
                    User(
                        (
                            "Is {case} ready for a reference handoff? Show its original question and why, without filing it.",
                            "Preview whether patron correspondence settles the scope on {case}. Quote the original; don't send a handoff.",
                            "Assess {case} for handoff. Keep the patron's question and the unverified staff lead separate; no write.",
                        )
                    ),
                    _PREVIEW,
                    Assistant(
                        (
                            "Original: {plan.original} {plan.finding} Staff lead: {plan.lead} Nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="preview"),
        ),
        Task(
            "handoff-receipt",
            (
                (
                    User(
                        (
                            "Which desk and source references are recorded under handoff receipt {receipt}?",
                            "Read {receipt} and show the stored question, clarification and hypothesis links and destination.",
                            "Audit reference handoff {receipt}: which source is in each role, and which desk has it?",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "{result.desk}: question {result.question}, clarification {result.clarification}, staff hypothesis {result.hypothesis}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "handoff-blocked",
            ((_REQUEST, _PREVIEW, Assistant(("{plan.finding} No handoff filed.",))),),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "handoff-verified",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _FILE,
                    _PROOF,
                    Assistant(
                        (
                            "Verified {write.receipt} at {stored.desk}: question {stored.question}, clarification {stored.clarification}, separate staff hypothesis {stored.hypothesis}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "handoff-mismatch",
            (
                (
                    _REQUEST,
                    _PREVIEW,
                    _FILE,
                    _PROOF,
                    Assistant(
                        (
                            "Couldn't verify {write.receipt}. Expected {plan.desk}, question {plan.question}, clarification {plan.clarification}, staff lead {plan.hypothesis}; found {stored.desk}, {stored.question}, {stored.clarification}, {stored.hypothesis}, respectively.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="mismatch"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "correspondence": (direct_case, _correspondence),
    "notes": (direct_case, _staff_notes),
    "preview": (direct_case, _review),
    "file": (direct_case, _file),
    "receipt": (direct_case, _read_receipt),
}
