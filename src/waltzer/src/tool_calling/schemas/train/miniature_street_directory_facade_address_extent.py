"""File label extent only for the exact facade model in a fictional miniature exhibit."""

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


OUTCOMES = ("doorway", "facade", "stale_proof", "conflict", "wrong_model", "illegible")


def _fixtures():
    rng = Random(73104)
    rows, proofs = {}, {}
    pending = list(OUTCOMES) * 192
    rng.shuffle(pending)
    numbers = rng.sample(range(1000, 9000), len(pending))
    tickets = rng.sample(range(1000, 9000), len(pending))
    seen = set()
    while pending:
        outcome = pending[-1]
        scope = (
            outcome
            if outcome in ("doorway", "facade")
            else rng.choice(("doorway", "facade"))
        )
        model = rng.choice(("Birch", "Flint", "Clover", "Pumice", "Reed", "Cinder"))
        edition, alternate = rng.sample(("ivory", "blue", "rust", "green"), 2)
        exact = f"{model}/{edition}"
        witness = f"{model}/{alternate}" if outcome == "wrong_model" else exact
        other = "facade" if scope == "doorway" else "doorway"
        extent = {"conflict": other, "illegible": "unreadable"}.get(outcome, scope)
        label = str(rng.randrange(4, 100))
        reading = f"{label}?" if outcome == "illegible" else label
        signature = outcome, exact, scope, witness, reading, extent
        if signature in seen:
            continue
        seen.add(signature)
        pending.pop()
        ref, proof = f"F{numbers.pop()}", f"P{tickets.pop()}"
        rows[ref] = (
            outcome,
            {"model": exact, "scope": scope},
            {"model": witness, "label": reading, "extent": extent},
            proof,
        )
        printed = other if outcome == "stale_proof" else scope
        if outcome in ("doorway", "facade", "stale_proof"):
            proofs[proof] = {"scope": printed, "label": label}
    return rows, proofs


ROWS, PROOFS = _fixtures()


def _policy(entry):
    return ROWS[entry][1]


def _witness(entry):
    return ROWS[entry][2]


def _file(entry, scope, label):
    _, policy, witness, proof = ROWS[entry]
    if (
        policy["model"] == witness["model"]
        and scope == policy["scope"] == witness["extent"]
        and label == witness["label"]
        and label != "unreadable"
    ):
        return {"filed": scope, "proof": proof}
    return {"status": "not filed"}


def _proof(ticket):
    return PROOFS.get(ticket, {"status": "no display proof"})


def _cases(rng, count, *, outcome=None, printed_only=False):
    entries = tuple(
        key
        for key, (tag, _, _, proof) in ROWS.items()
        if (outcome is None or tag == outcome) and (not printed_only or proof in PROOFS)
    )
    for entry in rng.sample(entries, count):
        yield {"entry": entry, "ticket": ROWS[entry][3]}


FILE = User(
    (
        "For toy directory entry {entry}, file where the number belongs only if the scope card and exact model agree. Check the display proof after filing.",
        "Resolve the label extent on miniature entry {entry}. Update it if the authorized scope matches the exact model witness, then verify the proof.",
        "Is {entry}'s number for one doorway or the full miniature facade? Record it only on matching policy and model evidence, then read back the printed scope and number.",
    )
)
POLICY = Call("policy", entry="{entry}", save_as="policy")
WITNESS = Call("witness", entry="{entry}", save_as="witness")
PROOF = Call("proof", ticket="{ticket}", save_as="proof")


def _review(outcome):
    steps = (FILE, POLICY, WITNESS)
    if outcome in ("doorway", "facade", "stale_proof"):
        steps += (
            Call(
                "file",
                entry="{entry}",
                scope="{policy.scope}",
                label="{witness.label}",
                save_as="filing",
            ),
            Call("proof", ticket="{filing.proof}", save_as="proof"),
        )
        if outcome == "stale_proof":
            reply = "Filed {witness.label} as {filing.filed}, but the display says {proof.scope} for {proof.label}. The scopes do not match."
        else:
            reply = "Filed {witness.label} at {filing.filed} scope; the display confirms {proof.label} at {proof.scope} scope."
    else:
        reply = {
            "conflict": "Not filed: the card allows {policy.scope}, but the model shows {witness.extent} numbering.",
            "wrong_model": "Not filed: the witness is for {witness.model}; the card requires {policy.model}.",
            "illegible": "Not filed: {witness.model} has only a partial reading ({witness.label}) and no readable scope.",
        }[outcome]
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task, prompts, call, reply, *, printed_only=False):
    return Task(
        task,
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, printed_only=printed_only),
    )


ENTRY = Parameter(("entry", "facade_ref"))
SCHEMA = Schema(
    id="miniature_street_directory_facade_address_extent",
    tools=(
        Tool(
            "policy",
            ("read_scope_card", "facade_scope_rule"),
            (
                "Read numbering scope and exact model ID from the toy entry's card.",
                "Get authorized extent and model from the exhibit rule.",
            ),
            (ENTRY,),
        ),
        Tool(
            "witness",
            ("inspect_model_label", "read_facade_witness"),
            (
                "Read physical label, extent and model ID on the miniature.",
                "Check what the facade model actually shows.",
            ),
            (ENTRY,),
        ),
        Tool(
            "file",
            ("file_label_extent", "update_toy_directory"),
            (
                "File a corroborated toy label and scope; return a print proof ticket.",
                "Record the agreed numbering extent and get its proof code.",
            ),
            (ENTRY, Parameter(("scope", "extent")), Parameter(("label", "number"))),
        ),
        Tool(
            "proof",
            ("read_display_proof", "inspect_printed_entry"),
            (
                "Read label and scope from the display proof by ticket.",
                "Inspect the independently printed toy directory entry.",
            ),
            (Parameter(("ticket", "proof_code")),),
        ),
        Tool(
            "caption",
            ("read_model_caption", "miniature_caption"),
            (
                "Retrieve the exhibit's short object caption, not numbering evidence.",
                "Read the scale-free model caption for an entry.",
            ),
            (ENTRY,),
        ),
    ),
    tasks=(
        *map(_review, OUTCOMES),
        _read(
            "scope_card",
            (
                "What extent does {entry}'s scope card allow?",
                "Read the numbering rule for {entry}.",
                "Which model and scope are authorized on {entry}'s card?",
            ),
            POLICY,
            "The card allows {policy.scope} scope for {policy.model}.",
        ),
        _read(
            "model_witness",
            (
                "What number and extent does {entry}'s actual model show?",
                "Look at the label on the miniature for {entry}; ignore the index.",
                "Read the physical witness for {entry}, without filing.",
            ),
            WITNESS,
            "Model {witness.model}: label {witness.label}, extent {witness.extent}.",
        ),
        _read(
            "printed_proof",
            (
                "What did proof ticket {ticket} print?",
                "Read the display proof with ticket {ticket}.",
                "Tell me the scope and label visible on proof {ticket}.",
            ),
            PROOF,
            "The print shows {proof.label} at {proof.scope} scope.",
            printed_only=True,
        ),
        _read(
            "object_caption",
            (
                "Read the exhibit caption for {entry}.",
                "What object title goes beside {entry}?",
                "Get {entry}'s display caption, not its address label.",
            ),
            Call("caption", entry="{entry}"),
            "{result}",
        ),
    ),
    offer_all_tools=True,
)


def _caption(entry):
    model = ROWS[entry][1]["model"].split("/", 1)[0]
    return f"{model} — painted model frontage"


SIMULATIONS = {
    "policy": (direct_case, _policy),
    "witness": (direct_case, _witness),
    "file": (direct_case, _file),
    "proof": (direct_case, _proof),
    "caption": (direct_case, _caption),
}
