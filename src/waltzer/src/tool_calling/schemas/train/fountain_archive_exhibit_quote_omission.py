"""Check an exhibit quotation against its source and edition's exact omission mark."""

from datetime import date, timedelta
from functools import partial
from itertools import cycle, product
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


_STATES = ("fix_mark", "compliant", "word_drift", "source_disagreement")
_LEFT = (
    "the fountain sang",
    "water threaded the stones",
    "the crowd gathered",
    "the jet bent east",
    "the basin caught light",
    "we heard the spill",
    "the valve opened",
    "the channel filled",
)
_CUT = (
    "just before noon",
    "for nearly an hour",
    "between two showers",
    "under the new lamps",
    "when the gates opened",
    "at the keeper's signal",
    "during the first trial",
    "against a strong wind",
)
_RIGHT = (
    "beside the pear tree",
    "at the south steps",
    "near the mill door",
    "under the arch",
    "behind the ticket booth",
    "across the narrow yard",
    "by the slate wall",
    "below the terrace",
)
_RULES = {"wall": "[…]", "booklet": "…", "facsimile": "[omitted]"}


def _fixtures():
    rng = Random(710561)
    states = list(_STATES) * 256
    rng.shuffle(states)
    combinations = list(product(_LEFT, _RIGHT, _RULES))
    rng.shuffle(combinations)
    dates = rng.sample(range(365 * 35), len(states))
    for state, (left, right, edition), offset in zip(
        states, cycle(combinations), dates
    ):
        proof, source, receipt = (
            f"{value:011x}" for value in rng.sample(range(1 << 44), 3)
        )
        dated = (date(1880, 1, 1) + timedelta(days=offset)).isoformat()
        cut, other_cut = rng.sample(_CUT, 2)
        cut = f"on {dated}, {cut},"
        other_cut = f"on {dated}, {other_cut},"
        other_right = rng.choice([value for value in _RIGHT if value != right])
        correct = _RULES[edition]
        mark = (
            correct
            if state == "compliant" or (state != "fix_mark" and rng.randrange(2))
            else rng.choice(
                [value for value in (*_RULES.values(), "") if value != correct]
            )
        )
        yield (
            proof,
            (
                state,
                {
                    "left": left,
                    "mark": mark,
                    "right": right,
                    "source": source,
                    "edition": edition,
                },
                {
                    "left": left,
                    "middle": cut,
                    "right": other_right if state == "word_drift" else right,
                },
                {"middle": other_cut if state == "source_disagreement" else cut},
                receipt,
            ),
        )


_PROOFS = dict(_fixtures())
_SOURCES = {row[1]["source"]: (row[2], row[3]) for row in _PROOFS.values()}


def _proof(proof):
    return _PROOFS[proof][1]


def _source(source):
    return _SOURCES[source][0]


def _witness(source):
    return _SOURCES[source][1]


def _policy(edition):
    return {"interior_omission": _RULES[edition]}


def _correct(proof, marker):
    _, draft, original, witness, receipt = _PROOFS[proof]
    if (draft["left"], draft["right"]) != (
        original["left"],
        original["right"],
    ) or original["middle"] != witness["middle"]:
        return {"status": "not changed"}
    if marker != _RULES[draft["edition"]] or draft["mark"] == marker:
        return {"status": "not changed"}
    return {"receipt": receipt}


def _cases(rng, count, *, state=None, unique_proof=False):
    pool = {}
    for key, (outcome, draft, *_) in _PROOFS.items():
        if state is None or outcome == state:
            signature = (
                (draft["left"], draft["right"], draft["edition"], draft["mark"])
                if unique_proof
                else key
            )
            pool.setdefault(signature, key)
    for key in rng.sample(list(pool.values()), count):
        draft = _PROOFS[key][1]
        yield {
            "proof": key,
            "source": draft["source"],
            "quote": " ".join(
                filter(None, (draft["left"], draft["mark"], draft["right"]))
            ),
        }


_REVIEW = User(
    (
        "Check proof {proof}'s quotation against the source, the independent middle reading and edition policy. Fix only the omission mark, and only if all wording checks pass.",
        "For {proof}, check the kept words, collate the omitted words with the independent reading, and apply the edition rule. Correct a bad mark only, not any text discrepancy.",
        "Review the abridged quote on {proof}. After checking source wording and the witness's reading of the cut, use its edition's exact mark if needed. Leave this proof alone if the wording doesn't check out.",
    )
)
_PROOF = Call("proof", proof="{proof}", save_as="draft")


def _review(state):
    steps = (
        _PROOF,
        Call("source", source="{draft.source}", save_as="original"),
        Call("witness", source="{draft.source}", save_as="witness"),
        Call("policy", edition="{draft.edition}", save_as="rule"),
    )
    if state == "fix_mark":
        steps += (
            Call(
                "correct",
                proof="{proof}",
                marker="{rule.interior_omission}",
                save_as="edited",
            ),
        )
        reply = "The kept words match and both readings agree on the cut. Replaced the separator with {rule.interior_omission}; receipt {edited.receipt}."
    elif state == "compliant":
        reply = "The kept words match, both readings agree on the cut, and {draft.mark} is the required mark. No edit."
    elif state == "word_drift":
        reply = "The proof ends “{draft.right}”, but the source ends “{original.right}”. This is not just an omission-mark issue. No edit."
    else:
        reply = "The source reads “{original.middle}” in the cut; the independent reading has “{witness.middle}”. No edit while those disagree."
    return Task(
        state, ((_REVIEW, *steps, Assistant((reply,))),), partial(_cases, state=state)
    )


def _read(task_id, prompts, call, reply, cases=_cases):
    return Task(task_id, ((User(prompts), call, Assistant((reply,))),), cases)


_PROOF_REF = Parameter(("proof", "label_proof"))
_SOURCE_REF = Parameter(("source", "passage_ref"))
_EDITION = Parameter(("edition", "format"))
SCHEMA = Schema(
    "fountain_archive_exhibit_quote_omission",
    (
        Tool(
            "proof",
            ("read_quote_proof", "open_label_excerpt"),
            (
                "Read the excerpt's kept fragments, separator, edition and source key.",
                "Open a proof's editable quotation and cross-reference.",
            ),
            (_PROOF_REF,),
        ),
        Tool(
            "source",
            ("read_archival_passage", "open_quote_source"),
            (
                "Read the verbatim passage at the excerpt anchors, including the middle.",
                "Look up the source's two retained spans and intervening words.",
            ),
            (_SOURCE_REF,),
        ),
        Tool(
            "witness",
            ("read_middle_collation", "open_witness_reading"),
            (
                "Read the independent transcription of the middle span.",
                "Find the second reader's wording at the omission.",
            ),
            (_SOURCE_REF,),
        ),
        Tool(
            "policy",
            ("omission_mark_rule", "read_quote_style"),
            (
                "Read the exact mark required for an interior cut in an edition.",
                "Look up an edition's required omission separator.",
            ),
            (_EDITION,),
        ),
        Tool(
            "correct",
            ("replace_omission_mark", "save_quote_separator"),
            (
                "Save a verified separator correction without changing any words.",
                "Change only the proof's omission mark; return a local receipt.",
            ),
            (_PROOF_REF, Parameter(("marker", "separator"))),
        ),
    ),
    (
        *(_review(state) for state in _STATES),
        _read(
            "proof_text",
            (
                "What quote is actually on proof {proof}?",
                "Read the excerpt as printed in the draft {proof}.",
                "Show the current words and separator for exhibit proof {proof}.",
            ),
            _PROOF,
            "“{quote}” is on the {draft.edition} proof.",
            partial(_cases, unique_proof=True),
        ),
        _read(
            "original_text",
            (
                "Give the unabridged words at source {source}.",
                "What does archival passage {source} say in full?",
                "Read the kept and cut words together from source {source}.",
            ),
            Call("source", source="{source}"),
            "“{result.left} {result.middle} {result.right}”.",
        ),
        _read(
            "witness_text",
            (
                "What did the second reader see in the cut on {source}?",
                "Get the independent middle transcription for {source}.",
                "For {source}, give just the witness's reading of the omitted words.",
            ),
            Call("witness", source="{source}"),
            "The independent reading is “{result.middle}”.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("proof", _proof),
        ("source", _source),
        ("witness", _witness),
        ("policy", _policy),
        ("correct", _correct),
    )
}
