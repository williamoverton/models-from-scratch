"""Partition whole-book and separately eligible story credits in a local challenge."""

from collections import Counter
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

RULE = "Finished book earns Book. Separately finished, exact contents match earns Story even with Book; title-only is unresolved. Credit each work once per category."
BOOKS = (
    "Paper Harbors",
    "West Stair",
    "Little Signals",
    "Salt Maps",
    "Night Orchard",
    "The Open Gate",
)
STORIES = (
    "Kite",
    "Flood",
    "Second Bell",
    "Glass Bird",
    "North Road",
    "Small Fire",
    "Pond",
    "Blue Coat",
)


def _packets():
    rng = Random(31071)
    packets = {}
    for number in rng.sample(range(10000, 99999), 1200):
        book = rng.choice(BOOKS)
        first, second, third = rng.sample(STORIES, 3)
        # Same title can appear more than once in the contents, under different authors.
        contents = f"{first}/Lin, {second}/Sol, {second}/Reed, {third}/Vale"
        finished = rng.choice((True, False))
        author = rng.choice(("Sol", "Reed", None, "Mira"))
        lines = [
            "Book",
            f"{first}/Lin",
            f"{second}/Sol",
            f"{second}/Reed",
            f"{third}/Vale",
        ]
        prior = rng.sample(lines, rng.randrange(len(lines) + 1))
        # The clerk's independent receipt is not derived from the credit decision.
        receipt = [
            line
            for line, rate in zip(lines, (0.46, 0.58, 0.23, 0.23, 0.12))
            if rng.random() < rate
        ]
        if receipt and rng.random() < 0.15:
            receipt.append(rng.choice(receipt))
        packets[f"A{number}"] = (
            book,
            contents,
            first,
            second,
            third,
            finished,
            author,
            prior,
            receipt,
        )
    return packets


PACKETS = _packets()


def _partition(ref):
    _, _, first, second, _, finished, author, prior, _ = PACKETS[ref]
    eligible = (["Book"] if finished else []) + [f"{first}/Lin"]
    if author in ("Sol", "Reed"):
        eligible.append(f"{second}/{author}")
    return [credit for credit in eligible if credit not in prior], [
        credit for credit in eligible if credit in prior
    ]


def _cases(rng, count, writable=None):
    refs = [
        ref
        for ref in PACKETS
        if writable is None or bool(_partition(ref)[0]) == writable
    ]
    for ref in rng.sample(refs, count):
        book, _, _, second, third, finished, author, _, _ = PACKETS[ref]
        earned, repeated = _partition(ref)
        unpaid = []
        if not finished:
            unpaid.append(f"{book} unfinished")
        if author is None:
            unpaid.append(f"{second} has no author in the log")
        elif author not in ("Sol", "Reed"):
            unpaid.append(f"{second}/{author} doesn't match the contents")
        unpaid.append(f"{third} unfinished")
        yield {
            "ref": ref,
            "credits": ", ".join(earned) or "none",
            "basis": f"Already credited: {', '.join(repeated) or 'none'}. Not awarded: {'; '.join(unpaid)}.",
            "comparison": _compare(earned, PACKETS[ref][-1]),
        }


def _with_credit(rng, count):
    return _cases(rng, count, True)


def _no_credit(rng, count):
    return _cases(rng, count, False)


def _evidence(ref):
    book, contents, first, second, third, finished, author, prior, _ = PACKETS[ref]
    second_entry = f"{second}/{author}" if author else f"{second} (no author)"
    return {
        "rule": RULE,
        "book": f"{book}: {'finished' if finished else 'unfinished'}",
        "contents": contents,
        "log": f"Finished: {first}/Lin twice, {second_entry}. Started: {third}/Vale.",
        "prior": ", ".join(prior) or "none",
    }


def _contents(ref):
    book, contents, *_ = PACKETS[ref]
    return {"book": book, "contents": contents}


def _policy(ref):
    return {"rule": RULE}


def _posted(ref):
    return {"batch": ", ".join(PACKETS[ref][-1]) or "none"}


def _compare(expected, posted):
    warranted, filed = Counter(expected), Counter(posted)
    missing = ", ".join((warranted - filed).elements()) or "none"
    extra = ", ".join((filed - warranted).elements()) or "none"
    if warranted == filed:
        return "The posted batch matches the evidence."
    return f"Batch discrepancy: missing {missing}; unsupported or duplicate {extra}."


def _record(ref, credits):
    expected, _ = _partition(ref)
    if not expected or credits != ", ".join(expected):
        return {"status": "not recorded", "posted": "none"}
    return {"status": "recorded", "posted": credits}


REF = Parameter(("ref", "packet"))
TOOLS = (
    Tool(
        "evidence",
        ("anthology_log", "credit_evidence"),
        (
            "Read completion, contents, prior credits and rules.",
            "Show the evidence for new anthology credits.",
        ),
        (REF,),
    ),
    Tool(
        "contents",
        ("anthology_contents", "contents_index"),
        (
            "Read indexed story titles and authors.",
            "Open the anthology's contents entry.",
        ),
        (REF,),
    ),
    Tool(
        "policy",
        ("anthology_rule", "credit_policy"),
        (
            "Read the anthology credit rule.",
            "Look up the challenge's book and story exceptions.",
        ),
        (REF,),
    ),
    Tool(
        "posted",
        ("posted_anthology_batch", "anthology_receipt"),
        (
            "Read the separately filed batch.",
            "Show posted credit lines without reassessing them.",
        ),
        (REF,),
    ),
    Tool(
        "record",
        ("record_anthology_credits", "post_story_batch"),
        (
            "Post authorized new credits: Book first then title/author in log order, comma plus space.",
            "Record approved lines separated by comma and space: Book, then story title/author in log order.",
        ),
        (REF, Parameter(("credits", "new_lines"))),
    ),
)


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


POST = User(
    (
        "Post only the new anthology credits supported by packet {ref}.",
        "Please add whichever credits {ref} actually earns; skip guesses and duplicates.",
        "Record the defensible new book and story credits from {ref}, if any.",
    )
)
EVIDENCE = Call("evidence", ref="{ref}", save_as="evidence")

SCHEMA = Schema(
    "reading_challenge_anthology_credit_partition",
    TOOLS,
    (
        _read(
            "contents",
            (
                "Who wrote the stories indexed in {ref}?",
                "Read the title/author pairs for {ref}.",
                "Show the contents list for anthology packet {ref}.",
            ),
            "{result.book}: {result.contents}.",
        ),
        _read(
            "policy",
            (
                "Can the challenge count an anthology and its stories under {ref}'s rule?",
                "Show the book/story exception governing {ref}.",
                "What credit rule applies to anthology packet {ref}?",
            ),
            "{result.rule}",
        ),
        _read(
            "posted",
            (
                "What credits did the filed batch for {ref} list?",
                "Read the receipt for {ref}, no recalculation.",
                "Show what actually posted for {ref}.",
            ),
            "Posted batch: {result.batch}.",
        ),
        Task(
            "assess",
            (
                (
                    User(
                        (
                            "Which new credits does {ref} support? Just tell me, don't post.",
                            "Work out the book and story credits available for {ref} without recording them.",
                            "Assess anthology packet {ref} for new credit; leave the ledger alone.",
                        )
                    ),
                    EVIDENCE,
                    Assistant(("New supported credits: {credits}. {basis}",)),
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
                            "Check the posted batch for {ref} against what the log really supports.",
                            "Does {ref}'s batch agree with the evidence for new credits?",
                            "Audit the posted credits for {ref}; don't change them.",
                        )
                    ),
                    EVIDENCE,
                    Call("posted", ref="{ref}"),
                    Assistant(("{comparison}",)),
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
                    Call("record", ref="{ref}", credits="{credits}"),
                    Assistant(("Recorded: {result.posted}. {basis}",)),
                ),
            ),
            _with_credit,
        ),
        Task(
            "post_none",
            ((POST, EVIDENCE, Assistant(("No new credits to record. {basis}",))),),
            _no_credit,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "evidence": (direct_case, _evidence),
    "contents": (direct_case, _contents),
    "policy": (direct_case, _policy),
    "posted": (direct_case, _posted),
    "record": (direct_case, _record),
}
