"""Reconcile repeated invented refrains by placement identity, not by wording."""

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


REFRAINS = (
    "Come back, small rain",
    "The reeds remember",
    "Keep the little light",
    "Hush, the hill is listening",
    "The tide takes its time",
    "Here the path turns",
)
PLACEMENTS = ("bank", "gate", "loft", "mile", "arch", "pier", "bend", "yard")
OUTCOMES = ("intact", "omitted", "unexplained", "missing", "reordered")


def _editions():
    rng = Random(61073)
    refs = rng.sample(range(1000, 10000), 240 * len(OUTCOMES))
    outcomes = list(OUTCOMES) * 240
    rng.shuffle(outcomes)
    editions = {}
    for number, outcome in zip(refs, outcomes):
        order = rng.sample(PLACEMENTS, rng.choice((3, 4)))
        focus = rng.choice(order)
        stanza = sorted(rng.sample(range(1, 10), len(order)))
        wording = rng.choice(REFRAINS)
        published_keys = [
            key
            for key in order
            if outcome not in ("omitted", "unexplained") or key != focus
        ]
        if outcome == "reordered":
            index = rng.randrange(len(published_keys) - 1)
            published_keys[index], published_keys[index + 1] = (
                published_keys[index + 1],
                published_keys[index],
            )
        edited = None if outcome == "missing" else published_keys
        if rng.randrange(8) == 0:
            proof = None
        else:
            proof = published_keys.copy()
            if rng.randrange(3) == 0:
                index = rng.randrange(len(proof) - 1)
                proof[index], proof[index + 1] = proof[index + 1], proof[index]
        editions[f"R{number}"] = {
            "outcome": outcome,
            "order": order,
            "focus": focus,
            "witnesses": dict(zip(order, stanza)),
            "words": wording,
            "copy": edited,
            "proof": proof,
            "approved": focus if outcome == "omitted" else None,
        }
    return editions


EDITIONS = _editions()


def _sequence(keys):
    return " > ".join(keys) if keys is not None else "artifact missing"


def _placements(edition):
    return {"source_order": _sequence(EDITIONS[edition]["order"])}


def _copy(edition):
    data = EDITIONS[edition]
    result = {"copy_order": _sequence(data["copy"])}
    if data["copy"] is not None:
        missing = next((key for key in data["order"] if key not in data["copy"]), None)
        if missing is not None:
            result["missing_key"] = missing
    return result


def _witness(edition, placement):
    data = EDITIONS[edition]
    return {"stanza": data["witnesses"][placement], "words": data["words"]}


def _omission(edition, placement):
    return {
        "decision": "approved omission"
        if EDITIONS[edition]["approved"] == placement
        else "no signed omission"
    }


def _proof(edition):
    return {"printed_order": _sequence(EDITIONS[edition]["proof"])}


def _cases(rng, count, *, outcome=None):
    eligible = [
        key
        for key, data in EDITIONS.items()
        if outcome is None or data["outcome"] == outcome
    ]
    for edition in rng.sample(eligible, count):
        data = EDITIONS[edition]
        yield {
            "edition": edition,
            "placement": data["focus"],
            "comparison": (
                "A missing artifact prevents comparison."
                if data["copy"] is None or data["proof"] is None
                else "The orders agree."
                if data["copy"] == data["proof"]
                else "The proof order differs."
            ),
        }


RECONCILE = User(
    (
        "Reconcile the edited refrain sequence in {edition}. Check any omission against the sign-off.",
        "In {edition}, does the reading copy preserve the placement order? Check approval for any missing occurrence.",
        "Audit {edition}'s refrain order against the source keys; verify any omission, not just the repeated words.",
    )
)
PLACEMENTS_CALL = Call("placements", save_as="plan", edition="{edition}")
COPY_CALL = Call("copy", save_as="copy", edition="{edition}")
PROOF_CALL = Call("proof", save_as="proof", edition="{edition}")


def _audit(outcome, answer, *, check_omission=False):
    extra = (
        (Call("omission", edition="{edition}", placement="{copy.missing_key}"),)
        if check_omission
        else ()
    )
    return Task(
        f"audit_{outcome}",
        ((RECONCILE, PLACEMENTS_CALL, COPY_CALL, *extra, Assistant((answer,))),),
        partial(_cases, outcome=outcome),
    )


EDITION = Parameter(("edition", "reading_issue"))
PLACEMENT = Parameter(("placement", "refrain_key"))
SCHEMA = Schema(
    "poetry_anthology_refrain_occurrence_sequence",
    (
        Tool(
            "placements",
            ("refrain_placements", "source_refrain_order"),
            (
                "List source refrain keys in order.",
                "Read the source placement sequence.",
            ),
            (EDITION,),
        ),
        Tool(
            "copy",
            ("reading_copy_order", "edited_refrains"),
            (
                "Read edited copy order and missing keys.",
                "Inspect the reading-copy refrain sequence.",
            ),
            (EDITION,),
        ),
        Tool(
            "witness",
            ("refrain_witness", "placement_text"),
            (
                "Read one source occurrence and stanza.",
                "Find source wording for a placement key.",
            ),
            (EDITION, PLACEMENT),
        ),
        Tool(
            "omission",
            ("omission_signoff", "refrain_cut_record"),
            (
                "Read signed omission for one key.",
                "Check the editorial cut register by occurrence.",
            ),
            (EDITION, PLACEMENT),
        ),
        Tool(
            "proof",
            ("proof_refrain_order", "scan_refrain_sequence"),
            (
                "Read the independently keyed print proof.",
                "List refrain keys observed in the proof.",
            ),
            (EDITION,),
        ),
    ),
    (
        _audit("intact", "The copy preserves {plan.source_order}."),
        _audit(
            "omitted",
            "{copy.missing_key}: {result.decision}. The remaining copy order is {copy.copy_order}.",
            check_omission=True,
        ),
        _audit(
            "unexplained",
            "{copy.missing_key} is absent and has {result.decision}; don't treat it as an approved cut.",
            check_omission=True,
        ),
        _audit(
            "missing",
            "The reading-copy artifact is missing. Its refrain order and omissions cannot be established.",
        ),
        _audit(
            "reordered",
            "The source order is {plan.source_order}, but the copy reads {copy.copy_order}. That is a reorder, not a cut.",
        ),
        Task(
            "source_order",
            (
                (
                    User(
                        (
                            "Give me the source placement sequence for {edition}.",
                            "List {edition}'s refrain keys in source order.",
                            "What order does the source assign the refrain placements in {edition}?",
                        )
                    ),
                    PLACEMENTS_CALL,
                    Assistant(("Source order: {plan.source_order}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_witness",
            (
                (
                    User(
                        (
                            "Quote the source at {placement} in {edition} with its stanza.",
                            "For {edition}, where is refrain key {placement} and what does it say?",
                            "Find the stanza and exact words of occurrence {placement} in {edition}.",
                        )
                    ),
                    Call("witness", edition="{edition}", placement="{placement}"),
                    Assistant(("Stanza {result.stanza}: ‘{result.words}’.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cut_record",
            (
                (
                    User(
                        (
                            "Is omitting {placement} from {edition} signed off? Don't edit the copy.",
                            "Look up cut approval for {edition}'s {placement} occurrence only.",
                            "Read the editorial omission decision for {placement} in {edition}; no changes.",
                        )
                    ),
                    Call("omission", edition="{edition}", placement="{placement}"),
                    Assistant(("{placement}: {result.decision}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_proof",
            (
                (
                    User(
                        (
                            "Read {edition}'s print proof first, then check its refrain order against the edited copy.",
                            "From the scanned proof of {edition}, verify the printed keys against the copy, in order.",
                            "Did {edition}'s proof reproduce the edited refrain sequence? Start with the printed evidence.",
                        )
                    ),
                    PROOF_CALL,
                    COPY_CALL,
                    Assistant(
                        (
                            "Proof: {proof.printed_order}; copy: {copy.copy_order}. {comparison}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("placements", _placements),
        ("copy", _copy),
        ("witness", _witness),
        ("omission", _omission),
        ("proof", _proof),
    )
}
