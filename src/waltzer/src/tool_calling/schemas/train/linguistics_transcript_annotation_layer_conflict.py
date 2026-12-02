"""Use a pinned layer contract to adjudicate overlap without inferring links."""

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

_OPEN = (
    "you see",
    "quite right",
    "I wonder",
    "she said",
    "we thought",
    "one more",
    "wait there",
    "pick one",
    "as usual",
    "he said",
    "not now",
    "again then",
    "it seems",
    "think back",
    "good point",
    "look here",
)
_CLOSE = (
    "call later",
    "stay still",
    "say when",
    "leave now",
    "go ahead",
    "stop here",
    "keep left",
    "read that",
    "hold on",
    "count them",
    "come back",
    "take two",
    "tell us",
    "listen in",
    "ask again",
    "try this",
)
_AXES = {
    "force": ("question", "statement"),
    "voice": ("quotation", "narration"),
    "repair": ("restart", "continuation"),
    "address": ("vocative", "reference"),
}


def _fixtures():
    rng = Random(78703)
    grid = list(product(range(4), _OPEN, _CLOSE))
    rng.shuffle(grid)
    records, candidates, flags = {}, {}, {}
    for mode, opening, closing in grid:
        record, candidate, receipt = (f"{rng.getrandbits(40):010x}" for _ in range(3))
        revision, other_revision = (
            f"A{number}" for number in rng.sample(range(2, 53), 2)
        )
        pin, other_pin = (f"C{number}" for number in rng.sample(range(2, 39), 2))
        left_axis = rng.choice(tuple(_AXES))
        labels = _AXES[left_axis]
        right_axis = left_axis
        fault = (
            rng.choice(
                (
                    "touching",
                    "independent",
                    "same-label",
                    "parallel",
                    "contract",
                    "revision",
                )
            )
            if mode == 0
            else None
        )
        if fault == "independent":
            right_axis = rng.choice([axis for axis in _AXES if axis != left_axis])
        if fault == "same-label":
            label = rng.choice(labels)
            labels = (label, label)
        elif right_axis != left_axis:
            labels = (labels[0], rng.choice(_AXES[right_axis]))
        elif rng.choice((False, True)):
            labels = labels[::-1]
        start = rng.randrange(150)
        boundary = start + len(opening)
        end = boundary + 1 + len(closing)
        left_stop = boundary if fault == "touching" else boundary + rng.randint(1, 4)
        right_start = boundary if fault == "touching" else boundary - rng.randint(1, 4)
        left_id, right_id, unrelated = (
            f"t{num}" for num in rng.sample(range(100, 950), 3)
        )
        annotations = (
            (left_id, revision, left_axis, labels[0], start, left_stop),
            (
                right_id,
                other_revision if fault == "revision" else revision,
                right_axis,
                labels[1],
                right_start,
                end,
            ),
        )
        if rng.choice((False, True)):
            annotations = annotations[::-1]
        stored_pair = tuple(row[0] for row in annotations)
        links = rng.sample(
            ("refines", "comments-on", "cites"), rng.choice((0, 0, 1, 2))
        )
        contract = {
            "pin": other_pin if fault == "contract" else pin,
            "exclusive_axes": () if fault == "parallel" else (left_axis, right_axis),
        }
        records[record] = {
            "revision": revision,
            "required": pin,
            "contract": contract,
            "rows": annotations,
            "relations": links,
            "candidate": candidate,
            "source": f"{opening} {closing}",
        }
        candidates[candidate] = record, receipt
        observed_pair = stored_pair
        observed_rev = revision
        if mode == 1:
            if rng.choice((False, True)):
                observed_rev = other_revision
            else:
                changed = rng.randrange(2)
                observed_pair = tuple(
                    unrelated if i == changed else value
                    for i, value in enumerate(observed_pair)
                )
        flags[receipt] = {"revision": observed_rev, "pair": ", ".join(observed_pair)}
    return records, candidates, flags


_RECORDS, _CANDIDATES, _FLAGS = _fixtures()


def _read_contract(record):
    row = _RECORDS[record]
    axes = tuple(dict.fromkeys(a[2] for a in row["rows"]))
    contract = row["contract"]
    if len(axes) == 2:
        policy = f"{axes[0]} and {axes[1]} are independent and may overlap"
    elif axes[0] in contract["exclusive_axes"]:
        policy = f"different {axes[0]} labels cannot share an offset"
    else:
        policy = f"alternative {axes[0]} labels may share offsets"
    return {
        "required": row["required"],
        "available": contract["pin"],
        "rule": policy,
        "excerpt": row["source"],
    }


def _read_links(record):
    return {"recorded": ", ".join(_RECORDS[record]["relations"]) or "None"}


def _compare(record, revision):
    row = _RECORDS[record]
    left, right = row["rows"]
    pair = ", ".join(a[0] for a in row["rows"])
    contract = _read_contract(record)
    evidence = "; ".join(
        f"{key} {rev} [{start},{end}) {axis}:{label}"
        for key, rev, axis, label, start, end in row["rows"]
    )
    result = {
        "rows": evidence,
        "policy": f"{contract['available']}: {contract['rule']}",
        "required_contract": contract["required"],
        "revision": revision,
        "pair": pair,
    }
    if revision != row["revision"] or any(a[1] != revision for a in row["rows"]):
        result["finding"] = (
            f"The two rows are at {left[1]} and {right[1]}, not both {revision}."
        )
    elif contract["available"] != contract["required"]:
        result["finding"] = (
            f"Required contract {contract['required']} is missing; {contract['available']} cannot substitute."
        )
    elif min(left[5], right[5]) <= max(left[4], right[4]):
        result["finding"] = "The half-open spans do not overlap."
    elif left[2] != right[2]:
        result["finding"] = (
            "The spans overlap, but their contract permits independent layers to share offsets."
        )
    elif left[3] == right[3]:
        result["finding"] = (
            "The overlapping labels agree, so there is no exclusivity conflict."
        )
    elif left[2] not in row["contract"]["exclusive_axes"]:
        result["finding"] = (
            "The overlapping readings differ, but the contract permits alternatives in this layer."
        )
    else:
        result["finding"] = (
            f"{left[3]} and {right[3]} conflict where their {left[2]} spans overlap."
        )
        result["candidate"] = row["candidate"]
    return result


def _flag(candidate):
    record, receipt = _CANDIDATES[candidate]
    if "candidate" not in _compare(record, _RECORDS[record]["revision"]):
        return {"status": "not flagged"}
    return {"receipt": receipt}


def _read_flag(receipt):
    return _FLAGS[receipt]


def _cases(rng, count, intent):
    pool = {}
    for record, row in _RECORDS.items():
        revision = row["revision"]
        fields = {"record": record, "revision": revision}
        if intent in ("contract", "links", "compare"):
            pool[row["source"]] = fields
            continue
        compared = _compare(record, revision)
        if "candidate" not in compared:
            if intent == "blocked":
                pool[row["source"]] = fields
            continue
        receipt = _CANDIDATES[row["candidate"]][1]
        flag = _read_flag(receipt)
        if intent == "receipt":
            pool[tuple(flag.values())] = {"receipt": receipt}
        else:
            state = (
                "confirmed"
                if all(flag[key] == compared[key] for key in flag)
                else "unconfirmed"
            )
            if state == intent:
                pool[(row["source"], revision)] = fields
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "Flag the pair in {record} at revision {revision} only if the exact layers violate the pinned overlap rule. Verify the flag; leave annotations alone.",
        "Review {record} at {revision}. Add a review flag only for a documented overlap conflict at that revision, then verify it. Don't change the labels.",
        "If {record} at {revision} really has a conflict under the pinned layer contract, file a flag and read it back. No annotation edits.",
    )
)
_COMPARE = Call(
    "compare", record="{record}", revision="{revision}", save_as="comparison"
)
_FLAG = Call("flag", candidate="{comparison.candidate}", save_as="write")
_PROOF = Call("read_flag", receipt="{write.receipt}", save_as="flag")

_RECORD = Parameter(("record", "annotation_pair"))
SCHEMA = Schema(
    "linguistics_transcript_annotation_layer_conflict",
    (
        Tool(
            "contract",
            ("read_layer_contract", "get_overlap_policy"),
            (
                "Read the pair's required layer contract and the version actually on file.",
                "Inspect pinned overlap policy and any version mismatch.",
            ),
            (_RECORD,),
        ),
        Tool(
            "links",
            ("read_explicit_annotation_links", "inspect_relation_register"),
            (
                "Read explicit links in stored order; do not infer links from offsets.",
                "Return only relations documented between the annotation rows.",
            ),
            (_RECORD,),
        ),
        Tool(
            "compare",
            ("compare_annotation_layers", "assess_layer_overlap"),
            (
                "Assess exact revision, codepoint overlap and pinned layer contract.",
                "Check a pair at the requested revision for a documented layer conflict.",
            ),
            (_RECORD, Parameter(("revision", "annotation_revision"))),
        ),
        Tool(
            "flag",
            ("file_layer_conflict_flag", "queue_annotation_review"),
            (
                "Flag an eligible conflict candidate without editing labels.",
                "Store a review flag; return its readback receipt.",
            ),
            (Parameter(("candidate", "conflict_token")),),
        ),
        Tool(
            "read_flag",
            ("read_conflict_flag", "inspect_review_receipt"),
            (
                "Read observed flagged pair and revision from the separate review register.",
                "Independently verify the stored review flag by receipt.",
            ),
            (Parameter(("receipt", "flag_ticket")),),
        ),
    ),
    (
        Task(
            "contract-only",
            (
                (
                    User(
                        (
                            "For {record}, tell me the overlap policy on file and whether its version is the one required.",
                            "Show the documented overlap contract for {record}; distinguish the required version from the available record.",
                            "What layer rule is actually on file for {record}, and which version does the pair require? No review flag.",
                        )
                    ),
                    Call("contract", record="{record}"),
                    Assistant(
                        (
                            "For {result.excerpt!r}, required: {result.required}. On file: {result.available}, where {result.rule}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="contract"),
        ),
        Task(
            "registered-relations",
            (
                (
                    User(
                        (
                            "List the explicit relation links for {record}; don't infer any from neighbouring spans.",
                            "Is any relationship actually recorded between the layers in {record}? Give only the stored links, in order.",
                            "Check the relation register for {record}. I want documented links, not guesses from annotation positions.",
                        )
                    ),
                    Call("links", record="{record}"),
                    Assistant(("{result.recorded}",)),
                ),
            ),
            partial(_cases, intent="links"),
        ),
        Task(
            "diagnose-overlap",
            (
                (
                    User(
                        (
                            "Does the annotation pair in {record} conflict at {revision}, or is the overlap allowed? Read only.",
                            "At {revision}, assess {record} against its actual layer contract. Explain the result without flagging it.",
                            "Check the exact spans and policy for {record} at {revision}. Report the conflict or blocker, but don't file a flag.",
                        )
                    ),
                    _COMPARE,
                    Assistant(("{comparison.finding} No review flag filed.",)),
                ),
            ),
            partial(_cases, intent="compare"),
        ),
        Task(
            "read-flag-receipt",
            (
                (
                    User(
                        (
                            "Which pair and revision were recorded under review receipt {receipt}?",
                            "Look up flag receipt {receipt}. Show the stored annotation IDs in order and the revision.",
                            "Read the review register for {receipt}; report its pair and revision without opening another flag.",
                        )
                    ),
                    Call("read_flag", receipt="{receipt}"),
                    Assistant(
                        (
                            "The register shows {result.pair} at revision {result.revision}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "flag-blocked",
            (
                (
                    _REQUEST,
                    _COMPARE,
                    Assistant(
                        (
                            "{comparison.finding} I didn't flag the pair or edit the annotations.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "flag-verified",
            (
                (
                    _REQUEST,
                    _COMPARE,
                    _FLAG,
                    _PROOF,
                    Assistant(
                        (
                            "{comparison.finding} The review register confirms {flag.pair} at {flag.revision}; I didn't edit the labels.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="confirmed"),
        ),
        Task(
            "flag-mismatch",
            (
                (
                    _REQUEST,
                    _COMPARE,
                    _FLAG,
                    _PROOF,
                    Assistant(
                        (
                            "{comparison.finding} I couldn't verify the flag: the register shows {flag.pair} at {flag.revision}, expected {comparison.pair} at {comparison.revision}.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="unconfirmed"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "contract": (direct_case, _read_contract),
    "links": (direct_case, _read_links),
    "compare": (direct_case, _compare),
    "flag": (direct_case, _flag),
    "read_flag": (direct_case, _read_flag),
}
