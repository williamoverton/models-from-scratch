"""Resolve work identity before classifying a reading as new or a reread."""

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

RULE = "Discovery needs no earlier finish of this work and no unresolved earlier identity. Return needs a confirmed earlier finish at least 12 months ago. Count a work once per slot."
SLOTS = ("Discovery", "Return")
ALIASES = (
    ("Lantern Road", "The Lantern Track"),
    ("Houses of Rain", "Rain Houses"),
    ("Low Orchard", "Orchard Below"),
    ("River Thread", "Thread of the River"),
    ("Half a Map", "The Half Map"),
    ("Stone Garden", "Garden of Stone"),
)


def _files():
    rng = Random(31247)
    logs, shelves = {}, {}
    ids = iter(rng.sample(range(10000, 99999), 3200))
    for ref_id, shelf_id in zip(ids, ids):
        ref, shelf = f"R{ref_id}", f"H{shelf_id}"
        new_title, old_title = rng.choice(ALIASES)
        work, other = rng.sample(range(10, 99), 2)
        same = rng.random() < 0.5
        age = rng.choice((4, 10, 11, 12, 18, 30))
        earlier = [(old_title, f"W{work if same else other}", age)]
        older_match = same and rng.random() < 0.25
        if older_match:
            earlier.append((new_title, f"W{work}", age + rng.choice((12, 18, 24))))
        if rng.random() < 0.38:
            earlier.append(
                (
                    rng.choice(("Torn jacket", "Untitled translation", "Library copy")),
                    "?",
                    rng.choice((5, 12, 24)),
                )
            )
        used = tuple(
            slot
            for slot, possible in zip(SLOTS, (same, older_match))
            if possible and rng.random() < 0.45
        )
        receipt = tuple(slot for slot in SLOTS if rng.random() < 0.33)
        logs[ref] = (
            new_title,
            rng.choice(("large print", "paperback", "ebook")),
            f"W{work}",
            shelf,
            used,
            receipt,
        )
        shelves[shelf] = earlier
    return logs, shelves


LOGS, SHELVES = _files()


def _assess(ref):
    _, _, work, shelf, used, _ = LOGS[ref]
    history = SHELVES[shelf]
    matches = [age for _, identity, age in history if identity == work]
    if matches and max(matches) >= 12:
        slot = "Return"
        why = f"The title alias resolves to {work}, finished {max(matches)} months earlier."
    elif matches:
        return (
            "",
            f"{work} is a confirmed reread, but its earlier finish is only {max(matches)} months old.",
        )
    elif any(identity == "?" for _, identity, _ in history):
        return (
            "",
            f"An earlier edition has unresolved identity; neither a first finish nor a qualifying reread of {work} is established.",
        )
    else:
        slot = "Discovery"
        why = f"Every earlier finish has a different work ID from {work}."
    if slot in used:
        return "", f"{why} This work already has {slot} credit."
    return slot, why


def _cases(rng, count, writable=None):
    refs = [
        ref for ref in LOGS if writable is None or bool(_assess(ref)[0]) == writable
    ]
    for ref in rng.sample(refs, count):
        _, _, _, shelf, _, receipt = LOGS[ref]
        slot, why = _assess(ref)
        expected = (slot,) if slot else ()
        compare = (
            "The receipt agrees."
            if receipt == expected
            else f"Receipt differs: expected {slot or 'no new slot'}, found {', '.join(receipt) or 'none'}."
        )
        yield {
            "ref": ref,
            "shelf": shelf,
            "slot": slot or "none",
            "why": why,
            "compare": compare,
        }


def _writable(rng, count):
    return _cases(rng, count, True)


def _blocked(rng, count):
    return _cases(rng, count, False)


def _log(ref):
    title, edition, work, shelf, used, _ = LOGS[ref]
    return {
        "finish": f"{title} ({edition}): {work}",
        "shelf": shelf,
        "used_slots_for_work": ", ".join(used) or "none",
        "rule": RULE,
    }


def _history(shelf):
    return {
        "earlier_finishes": "; ".join(
            f"{title} / {work} / {age}mo ago" for title, work, age in SHELVES[shelf]
        ),
        "key": "edition title / canonical work (? unresolved) / age",
    }


def _policy(ref):
    return {"rule": RULE}


def _receipt(ref):
    return {"posted": ", ".join(LOGS[ref][-1]) or "none"}


def _post(ref, slot):
    supported, _ = _assess(ref)
    return {"posted": slot if supported and slot == supported else "none"}


REF = Parameter(("ref", "finish_id"))
SHELF = Parameter(("shelf", "history_key"))
TOOLS = (
    Tool(
        "log",
        ("current_finish", "reading_work_entry"),
        (
            "Read the current work ID, used slots, history key and rule.",
            "Open the current reading and its work-level evidence.",
        ),
        (REF,),
    ),
    Tool(
        "history",
        ("prior_reading_editions", "earlier_finishes"),
        (
            "Read older finishes and resolved work IDs by shelf key.",
            "Look up prior edition identities and finish ages.",
        ),
        (SHELF,),
    ),
    Tool(
        "policy",
        ("reread_credit_rules", "return_slot_policy"),
        (
            "Read the challenge's work and reread rules.",
            "Show slot prerequisites for this finish.",
        ),
        (REF,),
    ),
    Tool(
        "receipt",
        ("reread_batch_receipt", "posted_reading_slots"),
        (
            "Read separately filed slot names.",
            "Open the posted credit receipt without reassessment.",
        ),
        (REF,),
    ),
    Tool(
        "post",
        ("post_reread_slot", "record_reading_credit"),
        (
            "Record an authorized new slot: Discovery or Return.",
            "Post the one substantiated slot for this finish.",
        ),
        (REF, Parameter(("slot", "category"))),
    ),
)

LOG = Call("log", ref="{ref}", save_as="log")
HISTORY = Call("history", shelf="{log.shelf}", save_as="history")
POST = User(
    (
        "Post the eligible new credit for finish {ref}, if the evidence supports one.",
        "Please file {ref} under the slot it qualifies for; don't guess at old editions.",
        "Add a Discovery or Return credit for {ref} only if established and not already counted.",
    )
)

SCHEMA = Schema(
    "reading_challenge_reread_exception_credit",
    TOOLS,
    (
        Task(
            "history",
            (
                (
                    User(
                        (
                            "Read the old edition records on shelf {shelf}.",
                            "Which earlier finishes and work IDs does {shelf} list?",
                            "Show me {shelf}'s prior reading entries, including unresolved IDs.",
                        )
                    ),
                    Call("history", shelf="{shelf}"),
                    Assistant(("{result.earlier_finishes}. {result.key}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy",
            (
                (
                    User(
                        (
                            "What's the reread exception governing {ref}?",
                            "Read the Discovery and Return policy for {ref}.",
                            "When can a reread count under the rule on {ref}?",
                        )
                    ),
                    Call("policy", ref="{ref}"),
                    Assistant(("{result.rule}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "receipt",
            (
                (
                    User(
                        (
                            "What credit appears on {ref}'s receipt?",
                            "Read back the slot actually posted for {ref}.",
                            "Show the filed credit for {ref} without judging eligibility.",
                        )
                    ),
                    Call("receipt", ref="{ref}"),
                    Assistant(("Posted: {result.posted}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "assess",
            (
                (
                    User(
                        (
                            "Which new slot, if any, does {ref} qualify for? Don't post it.",
                            "Classify {ref} against the earlier finishes but leave its credits unchanged.",
                            "Check whether {ref} can count as Discovery or Return; report only.",
                        )
                    ),
                    LOG,
                    HISTORY,
                    Assistant(("New supported slot: {slot}. {why}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify",
            (
                (
                    User(
                        (
                            "Verify {ref}'s receipt against the actual reading history; don't edit it.",
                            "Does {ref}'s posted credit hold up when editions are resolved?",
                            "Compare the receipt for {ref} with what its work and earlier finishes support.",
                        )
                    ),
                    LOG,
                    HISTORY,
                    Call("receipt", ref="{ref}"),
                    Assistant(("{compare} {why}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "post_supported",
            (
                (
                    POST,
                    LOG,
                    HISTORY,
                    Call("post", ref="{ref}", slot="{slot}"),
                    Assistant(("Posted {result.posted}. {why}",)),
                ),
            ),
            _writable,
        ),
        Task(
            "post_none",
            ((POST, LOG, HISTORY, Assistant(("No credit posted. {why}",))),),
            _blocked,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "log": (direct_case, _log),
    "history": (direct_case, _history),
    "policy": (direct_case, _policy),
    "receipt": (direct_case, _receipt),
    "post": (direct_case, _post),
}
