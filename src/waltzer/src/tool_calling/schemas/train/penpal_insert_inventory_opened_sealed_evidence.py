"""Separate witnessed envelope contents from the packing plan for a batch."""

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

TYPES = ("riddle card", "star map", "pond sketch", "folded puzzle", "garden slip")


def _inventory():
    rng = Random(301842)
    ids = iter(rng.sample(range(10000, 99999), 2500))
    for _ in range(100):
        batch = str(next(ids))
        kinds = rng.sample(TYPES, 2)
        plan = tuple(rng.randint(1, 3) for _ in kinds)
        for _ in range(8):
            envelope, tray, witness = (str(next(ids)) for _ in range(3))
            state = rng.choice(("opened", "opened", "opened", "sealed"))
            first = second = None
            if state == "opened":
                actual = (max(0, plan[0] + rng.choice((-1, 0, 0, 1))), plan[1])
                first = actual if rng.random() < 0.9 else None
                second = (
                    (actual[0], actual[1] + rng.choice((0, 0, 0, 1)))
                    if rng.random() < 0.85
                    else None
                )
            yield envelope, (state, batch, tray, witness, kinds, plan, first, second)


ENVELOPES = dict(_inventory())
BATCHES = {row[1]: (row[4], row[5]) for row in ENVELOPES.values()}
TRAYS = {row[2]: (row[4], row[6]) for row in ENVELOPES.values() if row[0] == "opened"}
WITNESSES = {
    row[3]: (row[4], row[7]) for row in ENVELOPES.values() if row[0] == "opened"
}


def _contents(kinds, counts):
    return ", ".join(f"{n} × {kind}" for kind, n in zip(kinds, counts) if n) or "none"


def _index(envelope):
    state, batch, tray, witness, *_ = ENVELOPES[envelope]
    result = {"state": state, "batch": batch}
    if state == "opened":
        result.update(tray=tray, witness=witness)
    return result


def _plan(batch):
    return {"expected": _contents(*BATCHES[batch])}


def _reading(source, ref):
    kinds, counts = source[ref]
    return {
        "contents": _contents(kinds, counts)
        if counts is not None
        else "no observation filed"
    }


def _tray(tray):
    return _reading(TRAYS, tray)


def _witness(witness):
    return _reading(WITNESSES, witness)


def _certify(envelope, contents):
    state, _, _, _, kinds, _, tray, witness = ENVELOPES[envelope]
    if (
        state != "opened"
        or tray is None
        or tray != witness
        or contents != _contents(kinds, tray)
    ):
        return {"entry": "Certification refused"}
    return {"entry": "Witnessed contents certified"}


def _cases(rng, count, condition=None):
    def outcome(row):
        state, _, _, _, _, _, tray, witness = row
        if state == "sealed":
            return "sealed"
        if tray is None or witness is None:
            return "missing"
        return "agree" if tray == witness else "differ"

    refs = [
        key
        for key, row in ENVELOPES.items()
        if condition in (None, outcome(row))
        or (condition == "opened" and row[0] == "opened")
        or (condition == "tray_read" and row[6] is not None)
        or (condition == "tray_missing" and row[0] == "opened" and row[6] is None)
    ]
    for envelope in rng.choices(refs, k=count):
        _, batch, tray, witness, *_ = ENVELOPES[envelope]
        yield {"envelope": envelope, "batch": batch, "tray": tray, "witness": witness}


CERTIFY = User(
    (
        "Certify the complete observed contents of envelope {envelope} only if both opening records agree. Don't open it.",
        "For {envelope}, file a contents certification if the tray and witness actually saw the same inserts; keep any seal intact.",
        "Leave {envelope} as it is physically. Certify its exact listing only from two matching observations.",
    )
)
OBSERVED = User(
    (
        "What was actually seen inside envelope {envelope}? Use the witness if the tray log is blank. For a sealed envelope, give the batch plan only.",
        "Check {envelope}: tray evidence first, witness if nothing was filed, or just the batch expectation if it's sealed.",
        "For {envelope}, report the opening tray reading or the witness's if the tray didn't file one. If sealed, label the batch plan as expected.",
    )
)
INDEX = Call("index", save_as="file", envelope="{envelope}")
TRAY = Call("tray", save_as="primary", tray="{file.tray}")
WITNESS = Call("witness", save_as="check", witness="{file.witness}")
ENVELOPE = Parameter(("envelope", "packet_ref"))

SCHEMA = Schema(
    id="penpal_insert_inventory_opened_sealed_evidence",
    offer_all_tools=True,
    tools=(
        Tool(
            "index",
            ("read_seal_index", "get_envelope_inventory_record"),
            (
                "Read seal status and related batch and opening records.",
                "Find an envelope's open status and linked evidence.",
            ),
            (ENVELOPE,),
        ),
        Tool(
            "plan",
            ("read_batch_packing_plan", "get_expected_inserts"),
            (
                "Read intended inserts for a batch, not contents of any one envelope.",
                "Get the batch-level packing expectation only.",
            ),
            (Parameter(("batch", "batch_ref")),),
        ),
        Tool(
            "tray",
            ("read_opening_tray", "get_tray_contents"),
            (
                "Read the primary contents observation from the opening tray.",
                "Find what the tray clerk actually saw at opening.",
            ),
            (Parameter(("tray", "tray_ref")),),
        ),
        Tool(
            "witness",
            ("read_opening_witness", "get_independent_opening_log"),
            (
                "Read the second observer's opening tally, if filed.",
                "Get the independent physical check from the witness log.",
            ),
            (Parameter(("witness", "witness_ref")),),
        ),
        Tool(
            "certify",
            ("certify_opened_contents", "file_observed_insert_listing"),
            (
                "File an opened envelope's exact listing when both opening observations match.",
                "Certify corroborated physical contents; no opening or packing.",
            ),
            (ENVELOPE, Parameter(("contents", "insert_listing"))),
        ),
    ),
    tasks=(
        Task(
            "certify_match",
            (
                (
                    CERTIFY,
                    INDEX,
                    TRAY,
                    WITNESS,
                    Call(
                        "certify", envelope="{envelope}", contents="{primary.contents}"
                    ),
                    Assistant(("{result.entry}: {primary.contents}.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "agree"),
        ),
        Task(
            "hold_conflicting_observations",
            (
                (
                    CERTIFY,
                    INDEX,
                    TRAY,
                    WITNESS,
                    Assistant(
                        (
                            "The tray lists {primary.contents}; the witness lists {check.contents}. I did not certify a contents list.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "differ"),
        ),
        Task(
            "hold_incomplete_observations",
            (
                (
                    CERTIFY,
                    INDEX,
                    TRAY,
                    WITNESS,
                    Assistant(
                        (
                            "Tray: {primary.contents}. Witness: {check.contents}. There aren't two observations, so I didn't certify.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "missing"),
        ),
        Task(
            "hold_sealed_certification",
            (
                (
                    CERTIFY,
                    INDEX,
                    Assistant(
                        (
                            "It's sealed. No opening observation is available; I left the seal and the certification record alone.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "sealed"),
        ),
        Task(
            "report_opened_evidence",
            (
                (
                    OBSERVED,
                    INDEX,
                    TRAY,
                    Assistant(
                        (
                            "The tray record for this opened envelope says: {primary.contents}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "tray_read"),
        ),
        Task(
            "report_opened_witness_fallback",
            (
                (
                    OBSERVED,
                    INDEX,
                    TRAY,
                    WITNESS,
                    Assistant(
                        (
                            "No tray observation was filed. The witness log says: {check.contents}.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "tray_missing"),
        ),
        Task(
            "report_sealed_expectation",
            (
                (
                    OBSERVED,
                    INDEX,
                    Call("plan", batch="{file.batch}"),
                    Assistant(
                        (
                            "Sealed; no observed contents. The batch plan calls for {result.expected}, but this envelope hasn't been checked.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "sealed"),
        ),
        Task(
            "read_batch_plan",
            (
                (
                    User(
                        (
                            "What's the intended insert mix for batch {batch}?",
                            "Read the packing expectation for batch {batch}, not a specific envelope.",
                            "What does the batch plan for {batch} call for in each envelope?",
                        )
                    ),
                    Call("plan", batch="{batch}"),
                    Assistant(("Expected per envelope: {result.expected}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_tray_log",
            (
                (
                    User(
                        (
                            "What did opening tray log {tray} report?",
                            "Read the insert notes from tray reference {tray}.",
                            "Use tray record {tray} alone to tell me what was seen.",
                        )
                    ),
                    Call("tray", tray="{tray}"),
                    Assistant(("Tray record: {result.contents}.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "tray_read"),
        ),
        Task(
            "read_second_observer",
            (
                (
                    User(
                        (
                            "What does second observer log {witness} say?",
                            "Read the witness's own notes at {witness}.",
                            "Give me the independent opening report named {witness}.",
                        )
                    ),
                    Call("witness", witness="{witness}"),
                    Assistant(("Witness record: {result.contents}.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "opened"),
        ),
    ),
)

SIMULATIONS = {
    "index": (direct_case, _index),
    "plan": (direct_case, _plan),
    "tray": (direct_case, _tray),
    "witness": (direct_case, _witness),
    "certify": (direct_case, _certify),
}
