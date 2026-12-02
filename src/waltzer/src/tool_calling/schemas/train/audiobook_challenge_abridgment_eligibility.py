"""Assess fictional listening credits from the edition actually heard."""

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

RULE = "Both slots require a finished listen. Listening accepts any edition; Full Text also needs exact-edition unabridged evidence with no edition conflict. Ignore title blurbs. One credit per slot for this title."
SLOTS = ("Listening", "Full Text")
TITLES = (
    "Sand Between Towns",
    "Arrow House",
    "Quiet Atlas",
    "Summer Ferry",
    "Red Windows",
    "Winter Post",
)
MARKS = ("unabridged", "abridged", "silent")


def _entries():
    rng = Random(5147)
    ids = rng.sample(range(10000, 99999), 2400)
    entries = {}
    for i in range(0, len(ids), 2):
        title = rng.choice(TITLES)
        edition = f"E{ids[i + 1]}"
        finished = rng.random() < 0.8
        jacket, audio = rng.choices(MARKS, weights=(4, 3, 3), k=2)
        blurb = rng.choice(MARKS[:2])
        prior = tuple(slot for slot in SLOTS if rng.random() < 0.18)
        receipt = tuple(
            slot for slot, rate in zip(SLOTS, (0.68, 0.32)) if rng.random() < rate
        )
        entries[f"L{ids[i]}"] = (
            title,
            edition,
            finished,
            jacket,
            audio,
            blurb,
            prior,
            receipt,
        )
    return entries


ENTRIES = _entries()


def _assessment(entry):
    _, _, finished, jacket, audio, _, prior, _ = entry
    if not finished:
        return (), "The logged edition isn't finished."
    marks = {jacket, audio} - {"silent"}
    if len(marks) == 2:
        reason = "The edition sources conflict; Full Text isn't established."
    elif not marks:
        reason = (
            "Neither edition source states abridgment; Full Text isn't established."
        )
    elif marks == {"abridged"}:
        reason = "The logged edition is abridged, so Full Text doesn't qualify."
    else:
        eligible = tuple(slot for slot in SLOTS if slot not in prior)
        return eligible, "The exact edition is documented as unabridged."
    return (() if "Listening" in prior else ("Listening",)), reason


def _cases(rng, count, writable=None):
    refs = [
        ref
        for ref, row in ENTRIES.items()
        if writable is None or bool(_assessment(row)[0]) == writable
    ]
    for ref in rng.sample(refs, count):
        entry = ENTRIES[ref]
        new, reason = _assessment(entry)
        posted = entry[-1]
        missing = [slot for slot in new if slot not in posted]
        extra = [slot for slot in posted if slot not in new]
        comparison = (
            "The receipt matches the supported new slots."
            if posted == new
            else f"Receipt differs: missing {', '.join(missing) or 'none'}; extra {', '.join(extra) or 'none'}."
        )
        yield {
            "ref": ref,
            "slots": ", ".join(new) or "none",
            "reason": reason,
            "prior": ", ".join(entry[-2]) or "none",
            "comparison": comparison,
        }


def _writable(rng, count):
    return _cases(rng, count, True)


def _blocked(rng, count):
    return _cases(rng, count, False)


def _edition(ref):
    title, edition, finished, jacket, audio, blurb, prior, _ = ENTRIES[ref]
    return {
        "log": f"{title}, {edition}: {'finished' if finished else 'unfinished'}",
        "edition_jacket": jacket,
        "edition_opening": audio,
        "title_blurb": blurb,
        "prior": ", ".join(prior) or "none",
        "rules": RULE,
    }


def _title(ref):
    title, _, _, _, _, blurb, _, _ = ENTRIES[ref]
    return {"title": title, "blurb": blurb}


def _rule(ref):
    return {"rule": RULE}


def _receipt(ref):
    return {"slots": ", ".join(ENTRIES[ref][-1]) or "none"}


def _post(ref, slots):
    eligible, _ = _assessment(ENTRIES[ref])
    return {"posted": slots if eligible and slots == ", ".join(eligible) else "none"}


REF = Parameter(("ref", "listen_log"))
TOOLS = (
    Tool(
        "edition",
        ("listened_edition_evidence", "edition_sources"),
        (
            "Read the logged edition, marks, prior credits and rules.",
            "Find abridgment evidence for the edition heard.",
        ),
        (REF,),
    ),
    Tool(
        "title",
        ("audiobook_title_blurb", "catalog_copy"),
        ("Read title-level catalog wording only.", "Open the title's marketing blurb."),
        (REF,),
    ),
    Tool(
        "rule",
        ("audio_category_rules", "abridgment_policy"),
        (
            "Read category completion and abridgment rules.",
            "Look up which audio categories require full text.",
        ),
        (REF,),
    ),
    Tool(
        "receipt",
        ("audio_credit_receipt", "posted_audio_slots"),
        (
            "Read the independently filed batch receipt.",
            "Show posted slots without evaluating the edition.",
        ),
        (REF,),
    ),
    Tool(
        "post",
        ("post_audio_credit", "record_listening_slots"),
        (
            "Post approved new slots, Listening first, comma plus space.",
            "File authorized slots as comma-separated names, Listening before Full Text.",
        ),
        (REF, Parameter(("slots", "categories"))),
    ),
)


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


EVIDENCE = Call("edition", ref="{ref}", save_as="evidence")
POST = User(
    (
        "Add every new listening slot supported for {ref}; leave unproven slots alone.",
        "Record whichever credits {ref} earns from the actual edition, without duplicates.",
        "Please file the eligible new audio credits for {ref}, if any.",
    )
)

SCHEMA = Schema(
    "audiobook_challenge_abridgment_eligibility",
    TOOLS,
    (
        _read(
            "title",
            (
                "What does the catalog blurb for {ref} say about abridgment?",
                "Give me the marketing label for {ref}, not an eligibility decision.",
                "Read the title-level abridgment claim on {ref}.",
            ),
            "The title blurb for {result.title} says {result.blurb}; that isn't an edition determination.",
        ),
        _read(
            "rule",
            (
                "What are the Listening and Full Text rules on {ref}?",
                "Show the audio challenge policy governing {ref}.",
                "When does abridgment matter under {ref}'s challenge rules?",
            ),
            "{result.rule}",
        ),
        _read(
            "receipt",
            (
                "Which slots appear on the filed receipt for {ref}?",
                "Read back {ref}'s posted categories only.",
                "What did the batch for {ref} actually post?",
            ),
            "Filed receipt: {result.slots}.",
        ),
        Task(
            "assess",
            (
                (
                    User(
                        (
                            "What new audio credits can {ref} count for? Don't file anything.",
                            "Decide which slots {ref} is eligible for from the edition heard, report only.",
                            "Use the edition marks on {ref} to tell me what can count without posting.",
                        )
                    ),
                    EVIDENCE,
                    Assistant(
                        (
                            "New supported slots: {slots}. {reason} Previously credited: {prior}.",
                        )
                    ),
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
                            "Audit the receipt for {ref} against the actual edition; don't add credits.",
                            "Do the posted slots for {ref} agree with the edition evidence?",
                            "Check {ref}'s recorded batch for missing or unsupported audio credits.",
                        )
                    ),
                    EVIDENCE,
                    Call("receipt", ref="{ref}"),
                    Assistant(("{comparison} {reason}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "post_supported",
            (
                (
                    POST,
                    EVIDENCE,
                    Call("post", ref="{ref}", slots="{slots}"),
                    Assistant(
                        (
                            "Posted {result.posted}. {reason} Previously credited: {prior}.",
                        )
                    ),
                ),
            ),
            _writable,
        ),
        Task(
            "post_none",
            (
                (
                    POST,
                    EVIDENCE,
                    Assistant(
                        ("No new slots posted. {reason} Previously credited: {prior}.",)
                    ),
                ),
            ),
            _blocked,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "edition": (direct_case, _edition),
    "title": (direct_case, _title),
    "rule": (direct_case, _rule),
    "receipt": (direct_case, _receipt),
    "post": (direct_case, _post),
}
