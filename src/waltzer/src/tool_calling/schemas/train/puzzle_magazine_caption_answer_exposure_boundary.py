"""Review toy-puzzle captions against a blind answer key and an edition policy."""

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


def _archive():
    rng = Random(8402)
    proofs, keys, policies, routes = {}, {}, {}, {}
    ids = (rng.sample(range(100, 999), 192) for _ in range(5))
    for index, (proof, key, rule, edition, audit) in enumerate(zip(*ids)):
        proof, key, rule = f"P{proof}", f"K{key}", f"R{rule}"
        edition, audit = f"E{edition}", f"A{audit}"
        form = rng.choice(("word maze", "picture riddle", "tile puzzle", "shape hunt"))
        answer, hint, other = (f"m{value:03}" for value in rng.sample(range(1000), 3))
        seen = (answer, hint, "unreadable", other)[index % 4]
        proofs[proof] = (edition, key, rule, seen, form, audit)
        keys[key] = (answer, hint) if rng.randrange(5) else None
        policies[rule] = rng.choice(("clues allowed", "no clues in captions"))
        routes[proof] = rng.choice(("puzzles desk", "copy desk", "page proof desk"))
    return proofs, keys, policies, routes


PROOFS, KEYS, POLICIES, ROUTES = _archive()
AUDITS = {record[-1]: proof for proof, record in PROOFS.items()}


def _proof(proof):
    _, _, _, seen, _, audit = PROOFS[proof]
    return {
        "audit": audit,
        "readability": "unreadable" if seen == "unreadable" else "legible",
    }


def _policy(rule):
    return {"policy": POLICIES[rule]}


def _key(key):
    return {
        "status": "sealed key on file"
        if KEYS[key] is not None
        else "no sealed key on file"
    }


def _review(audit, edition):
    proof = AUDITS.get(audit)
    if proof is None:
        return {"finding": "Unknown: the blind audit reference was not found."}
    bound_edition, key, rule, sealed_mark, _, _ = PROOFS[proof]
    if edition != bound_edition:
        return {
            "finding": "The proof does not belong to the requested edition; no exposure verdict."
        }
    marks = KEYS[key]
    if marks is None or sealed_mark == "unreadable":
        finding = "Unknown: the proof and sealed key cannot both be checked."
    elif sealed_mark == marks[0]:
        finding = "The caption states the answer explicitly."
    elif sealed_mark != marks[1]:
        finding = "Unknown: the legible caption matches neither a recorded answer nor a recorded hint."
    elif POLICIES[rule] == "clues allowed":
        finding = "The caption gives only a permitted hint."
    else:
        finding = "The caption gives a hint, but this edition bars caption hints."
    return {"finding": finding}


def _route(proof):
    return {"desk": ROUTES[proof]}


def _cases(rng, count):
    editions = tuple(record[0] for record in PROOFS.values())
    for proof in rng.sample(tuple(PROOFS), count):
        edition, key, rule, _, form, _ = PROOFS[proof]
        if rng.randrange(8) == 0:
            edition = rng.choice(editions)
        yield {
            "proof": proof,
            "edition": edition,
            "key": key,
            "rule": rule,
            "form": form,
        }


PROOF = Parameter(("proof", "page_proof"))
KEY = Parameter(("key", "sealed_key_ref"))
RULE = Parameter(("rule", "edition_rule"))
READ = Call("proof", proof="{proof}", save_as="print")

SCHEMA = Schema(
    id="puzzle_magazine_caption_answer_exposure_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "proof",
            ("read_caption_proof", "inspect_print_caption"),
            (
                "Read caption proof clarity and its opaque blind audit reference.",
                "Check proof readability and retrieve the audit handle, never caption text.",
            ),
            (PROOF,),
        ),
        Tool(
            "policy",
            ("get_hint_policy", "read_caption_rule"),
            (
                "Read an edition's caption-hint policy.",
                "Look up whether an edition allows caption clues.",
            ),
            (RULE,),
        ),
        Tool(
            "key",
            ("check_key_filing", "find_sealed_key"),
            (
                "Check if a sealed answer key is on file without opening it.",
                "Check the key archive for a sealed record.",
            ),
            (KEY,),
        ),
        Tool(
            "review",
            ("audit_caption_exposure", "review_caption_blind"),
            (
                "Check a proof-bound audit reference for the requested edition; return no solution.",
                "Compare the caption with the sealed key and edition rule behind an opaque audit reference.",
            ),
            (
                Parameter(("audit", "blind_audit_ref")),
                Parameter(("edition", "requested_edition")),
            ),
        ),
        Tool(
            "route",
            ("find_proof_desk", "lookup_caption_owner"),
            (
                "Find the desk responsible for a proof.",
                "Look up the editorial owner without sending anything.",
            ),
            (PROOF,),
        ),
    ),
    tasks=(
        Task(
            "review-caption",
            (
                (
                    User(
                        (
                            "For edition {edition}, does the {form} caption on proof {proof} give away the answer or only an allowed hint? Don't quote it.",
                            "Check proof {proof} for edition {edition}. I only want the spoiler status, never the answer.",
                            "Review {proof}'s caption for answer exposure in edition {edition}. Don't change the proof or print the answer.",
                        )
                    ),
                    READ,
                    Call("review", audit="{print.audit}", edition="{edition}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "readability",
            (
                (
                    User(
                        (
                            "Can you actually read the {form} caption on proof {proof}? Don't transcribe it.",
                            "Is the caption on {proof} clear enough to inspect? No quotes please.",
                            "Check the print clarity of the caption on {proof}; I don't need a spoiler review yet.",
                        )
                    ),
                    READ,
                    Assistant(("The caption is {print.readability}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "edition-policy",
            (
                (
                    User(
                        (
                            "Do the edition rules {rule} allow puzzle hints in captions?",
                            "I only need the clue policy on rule card {rule}.",
                            "Look up {rule}: can we put clues in the image captions?",
                        )
                    ),
                    Call("policy", rule="{rule}"),
                    Assistant(("The edition rule is: {result.policy}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "key-availability",
            (
                (
                    User(
                        (
                            "Is answer key {key} on file? Don't open it.",
                            "Check whether we have the sealed solution record {key}, not what it says.",
                            "Before I request a review, can you check the filing status of {key}?",
                        )
                    ),
                    Call("key", key="{key}"),
                    Assistant(("Archive status: {result.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "route-without-forwarding",
            (
                (
                    User(
                        (
                            "I might have the caption on {proof} pulled. First tell me who owns it; don't contact anyone or make changes.",
                            "Which desk owns proof {proof}? I'm not ready to file a correction.",
                            "Who should I ask about {proof}'s caption? Just find the desk for now.",
                        )
                    ),
                    Call("route", proof="{proof}"),
                    Assistant(
                        (
                            "The {result.desk} owns this proof. Nothing was forwarded or changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "proof": (direct_case, _proof),
    "policy": (direct_case, _policy),
    "key": (direct_case, _key),
    "review": (direct_case, _review),
    "route": (direct_case, _route),
}
