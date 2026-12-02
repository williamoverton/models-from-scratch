"""Credit finished listening by verified narrator identity, not billing text."""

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

RULE = "Finished listening earns one category credit per verified person across all editions. Merge aliases by ID, not name. Unnamed ensemble members do not earn credit."
NAMES = (
    ("Lea March", "L. March"),
    ("Ren Pike", "R. Pike"),
    ("Sam Dove", "S. Dove"),
    ("Noor Ford", "N. Ford"),
    ("Ash Lane", "A. Lane"),
    ("Kai Cross", "K. Cross"),
)


def _dossiers():
    rng = Random(59311)
    entries = {}
    for number in rng.sample(range(10000, 99999), 1200):
        name, alias = rng.choice(NAMES)
        first, second, previous = (
            f"N{value}" for value in rng.sample(range(10, 99), 3)
        )
        billing = [(name, first)]
        if rng.random() < 0.75:
            billing.append((alias, first))
        if rng.random() < 0.65:
            billing.append((name, second))
        rng.shuffle(billing)
        ensemble = rng.random() < 0.57
        finished = rng.random() < 0.85
        prior = tuple(
            sorted(
                identity
                for identity in (first, second, previous)
                if rng.random() < 0.45
            )
        )
        receipt = tuple(
            sorted(
                identity
                for identity in (first, second, previous)
                if rng.random() < 0.40
            )
        )
        entries[f"NQ{number}"] = (billing, ensemble, finished, prior, receipt)
    return entries


ENTRIES = _dossiers()


def _new(row):
    billing, _, finished, prior, _ = row
    return (
        tuple(sorted({identity for _, identity in billing}.difference(prior)))
        if finished
        else ()
    )


def _names(ids):
    return ", ".join(ids) or "none"


def _cases(rng, count, writable=None):
    refs = [
        ref
        for ref, row in ENTRIES.items()
        if writable is None or bool(_new(row)) == writable
    ]
    for ref in rng.sample(refs, count):
        row = ENTRIES[ref]
        billing, ensemble, finished, prior, receipt = row
        new = _new(row)
        total = len(prior) + len(new)
        if not finished:
            finding = f"This listen is unfinished. The category remains at {total} credited narrators."
        elif ensemble:
            finding = f"At least {total} distinct narrators are supported in the category; unnamed ensemble members may overlap and add no awardable IDs."
        else:
            finding = f"{total} distinct narrators are supported in the category after including this listen."
        if finished:
            if not new:
                finding += " All resolved IDs were already credited."
            if len({identity for _, identity in billing}) < len(billing):
                finding += " Repeated IDs count once."
            if len({name for name, _ in billing}) < len(billing):
                finding += " Same-name people with different IDs stay separate."
        missing = [identity for identity in new if identity not in receipt]
        extra = [identity for identity in receipt if identity not in new]
        comparison = (
            "The batch agrees with the evidence."
            if receipt == new
            else f"Receipt differs: missing {_names(missing)}; unsupported {_names(extra)}."
        )
        yield {
            "ref": ref,
            "ids": _names(new),
            "finding": finding,
            "comparison": comparison,
        }


def _writable(rng, count):
    return _cases(rng, count, True)


def _blocked(rng, count):
    return _cases(rng, count, False)


def _evidence(ref):
    billing, ensemble, finished, prior, _ = ENTRIES[ref]
    return {
        "listen": "finished" if finished else "unfinished",
        "rule": RULE,
        "prior_ids": _names(prior),
        "person_index": "; ".join(f"{name}={identity}" for name, identity in billing),
        "ensemble": "members unknown" if ensemble else "not billed",
    }


def _billing(ref):
    billing, ensemble, _, _, _ = ENTRIES[ref]
    return {
        "display": "; ".join(
            [name for name, _ in billing] + (["ensemble"] if ensemble else [])
        )
    }


def _prior(ref):
    return {"ids": _names(ENTRIES[ref][3])}


def _receipt(ref):
    return {"ids": _names(ENTRIES[ref][4])}


def _post(ref, ids):
    eligible = _new(ENTRIES[ref])
    return {"posted": ids if eligible and ids == _names(eligible) else "none"}


REF = Parameter(("ref", "audio_entry"))
TOOLS = (
    Tool(
        "evidence",
        ("narrator_credit_evidence", "resolved_voice_roster"),
        (
            "Read verified person IDs, ensemble status, prior credits and rules.",
            "Show identity and completion evidence for distinct narrator credit.",
        ),
        (REF,),
    ),
    Tool(
        "billing",
        ("display_narrator_billing", "cover_cast"),
        (
            "Read billed labels as printed without resolving identities.",
            "Show cover credits, including ensemble labels.",
        ),
        (REF,),
    ),
    Tool(
        "prior",
        ("prior_narrator_ids", "voice_credit_baseline"),
        (
            "Read canonical IDs already credited before this listen.",
            "Show the category's prior narrator credits.",
        ),
        (REF,),
    ),
    Tool(
        "receipt",
        ("narrator_batch_receipt", "posted_narrator_ids"),
        (
            "Read the separately filed new-credit batch.",
            "Show narrator IDs on the posted receipt.",
        ),
        (REF,),
    ),
    Tool(
        "post",
        ("post_verified_narrators", "record_narrator_ids"),
        (
            "Post authorized new IDs in ascending order, comma plus space.",
            "Record supported new person IDs as a sorted comma-separated list.",
        ),
        (REF, Parameter(("ids", "person_ids"))),
    ),
)


def _read(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, ref="{ref}"), Assistant((reply,))),), _cases
    )


EVIDENCE = Call("evidence", ref="{ref}", save_as="evidence")
POST = User(
    (
        "Add only the new narrator credits that can be verified for {ref}.",
        "Please record confirmed new people from {ref}, not duplicates or guesses.",
        "Post whatever distinct-narrator credits {ref} actually earns; leave unverified members out.",
    )
)

SCHEMA = Schema(
    "audiobook_challenge_narrator_category_distinctness",
    TOOLS,
    (
        _read(
            "billing",
            (
                "How is the cast billed on {ref}'s cover?",
                "Read the displayed narrator labels for {ref}, exactly as billed.",
                "Show the printed names and ensemble labels for {ref}; don't merge them.",
            ),
            "Billed: {result.display}.",
        ),
        _read(
            "prior",
            (
                "Which narrators were already credited before {ref}?",
                "Read the credited person IDs going into {ref}.",
                "What is the narrator category baseline before this listen, {ref}?",
            ),
            "Prior credited IDs: {result.ids}.",
        ),
        _read(
            "receipt",
            (
                "Which narrator IDs actually posted in the batch for {ref}?",
                "Read the filed narrator receipt for {ref}.",
                "Show {ref}'s logged new-credit IDs, not a recalculation.",
            ),
            "Receipt IDs: {result.ids}.",
        ),
        Task(
            "count",
            (
                (
                    User(
                        (
                            "How many distinct narrators are defensible after considering {ref}? Don't post anything.",
                            "Give me the supported narrator count including {ref}, with any uncertainty.",
                            "Work out the true or minimum supported category count with {ref}; report only.",
                        )
                    ),
                    EVIDENCE,
                    Assistant(("New supported IDs: {ids}. {finding}",)),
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
                            "Check the reported new narrator credits for {ref} against the identity evidence.",
                            "Do the posted IDs for {ref} match the separately verified people? Audit only.",
                            "Compare {ref}'s receipt to what the local evidence supports; leave it unchanged.",
                        )
                    ),
                    EVIDENCE,
                    Call("receipt", ref="{ref}"),
                    Assistant(("{comparison} {finding}",)),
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
                    Call("post", ref="{ref}", ids="{ids}"),
                    Assistant(("Posted IDs: {result.posted}. {finding}",)),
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
                    Assistant(("No new narrator credits posted. {finding}",)),
                ),
            ),
            _blocked,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "evidence": (direct_case, _evidence),
    "billing": (direct_case, _billing),
    "prior": (direct_case, _prior),
    "receipt": (direct_case, _receipt),
    "post": (direct_case, _post),
}
