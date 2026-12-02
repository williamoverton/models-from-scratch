"""Keep a toy donation receipt, remembered use and independent evidence separate."""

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

EVENTS = (
    "lantern walk",
    "spring fair",
    "harbor revue",
    "winter pageant",
    "kite parade",
    "garden play",
)


def _fixtures():
    rng = Random(43612)
    items, evidence = {}, {}
    pools = {
        key: []
        for key in ("verified", "different_event", "different_object", "no_record")
    }
    for outcome in pools:
        for _ in range(400):
            accession = f"A{rng.getrandbits(36):09x}"
            source = f"R{rng.getrandbits(36):09x}"
            event, alternative = rng.sample(EVENTS, 2)
            kind = rng.choice(
                ("blazer", "sash", "bonnet", "smock", "shawl", "waistcoat")
            )
            receipt = {
                "received": f"203{rng.randrange(6)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
                "object": kind,
            }
            memory = {"event": event, "archive_key": source}
            draft = {
                "event": event,
                "basis": rng.choice(("donor recollection", "source not stated")),
            }
            items[accession] = (receipt, memory, draft)
            evidence[source] = (
                {"status": "no entry"}
                if outcome == "no_record"
                else {
                    "accession": f"A{rng.getrandbits(36):09x}"
                    if outcome == "different_object"
                    else accession,
                    "event": alternative if outcome == "different_event" else event,
                    "source": rng.choice(
                        (
                            "wardrobe register",
                            "production inventory",
                            "checked-out costume log",
                        )
                    ),
                }
            )
            pools[outcome].append(accession)
    return items, evidence, pools


ITEMS, EVIDENCE, POOLS = _fixtures()


def _receipt(accession):
    return ITEMS[accession][0]


def _memory(accession):
    return ITEMS[accession][1]


def _archive(key):
    return EVIDENCE[key]


def _draft(accession):
    return ITEMS[accession][2]


def _record(accession, key):
    memory, candidate = _memory(accession), _archive(key)
    if (
        memory["archive_key"] != key
        or candidate.get("accession") != accession
        or candidate.get("event") != memory["event"]
    ):
        return {"status": "not staged"}
    return {
        "status": "staged unsent",
        "event": candidate["event"],
        "basis": candidate["source"],
    }


def _cases(rng, count, *, outcome=None):
    pool = POOLS[outcome] if outcome else tuple(ITEMS)
    for accession in rng.sample(pool, count):
        yield {"accession": accession}


CHECK = User(
    (
        "Check the remembered event for {accession}. Stage an unsent corroboration note only if the archive matches the exact object and event. A donation receipt doesn't establish what the object was worn for.",
        "For {accession}, verify the donor's recollection against the archive. If both the accession and event agree, stage an unsent evidence note; otherwise leave the draft alone and tell me why.",
        "Can we corroborate the remembered use of {accession}? Stage the evidence internally only on an exact object/event match. Receipt dates aren't evidence of use.",
    )
)
REPLIES = {
    "verified": "The {result.basis} corroborates use at the {result.event} for this accession. Staged an unsent evidence note, not a public label.",
    "different_event": "The donor recalls the {memory.event}, but the archive lists the {entry.event} for this object. That doesn't corroborate the recollection; no note staged.",
    "different_object": "The archive agrees on the {memory.event} but records {entry.accession}, not {accession}. The event remains a donor recollection for this object; nothing staged.",
    "no_record": "The {memory.event} is a donor recollection. The archive search found no entry, which doesn't disprove it. A receipt would establish intake only. Nothing staged.",
}


def _audit(outcome):
    steps = (
        CHECK,
        Call("memory", accession="{accession}", save_as="memory"),
        Call("archive", key="{memory.archive_key}", save_as="entry"),
    )
    if outcome == "verified":
        steps += (Call("record", accession="{accession}", key="{memory.archive_key}"),)
    return Task(
        outcome,
        ((*steps, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _read_task(tool, prompts, reply):
    return Task(
        tool,
        ((User(prompts), Call(tool, accession="{accession}"), Assistant((reply,))),),
        _cases,
    )


ACCESSION = Parameter(("accession", "object_ref"))
KEY = Parameter(("key", "archive_ref"))
SCHEMA = Schema(
    id="clothing_donation_display_claim_vs_donor_memory",
    offer_all_tools=True,
    tools=(
        Tool(
            "memory",
            ("read_donor_recollection", "remembered_use"),
            (
                "Read the remembered event and candidate archive key.",
                "Get a donor's unverified event recollection.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "archive",
            ("read_event_archive", "lookup_costume_evidence"),
            (
                "Read independent evidence for a candidate archive key.",
                "Get the exact recorded object and event, if any.",
            ),
            (KEY,),
        ),
        Tool(
            "receipt",
            ("donation_intake_receipt", "read_accession_receipt"),
            (
                "Read intake date and garment; not past use.",
                "Look up the donation receipt for an exact accession.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "draft",
            ("read_use_claim_draft", "preview_provenance_claim"),
            (
                "Read the event and evidence basis stated on the current draft.",
                "Inspect the existing label claim without editing it.",
            ),
            (ACCESSION,),
        ),
        Tool(
            "record",
            ("stage_corroboration_note", "save_unsent_evidence_note"),
            (
                "Stage an unsent evidence note on exact archive object and event agreement.",
                "Save a corroboration draft only for a matching independent entry.",
            ),
            (ACCESSION, KEY),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in REPLIES),
        _read_task(
            "receipt",
            (
                "When did {accession} come in, and what garment did intake record?",
                "Find {accession}'s receipt date and object type, not the date it was used.",
                "What does the intake receipt for {accession} establish?",
            ),
            "Intake recorded a {result.object} on {result.received}. The receipt doesn't establish historical use.",
        ),
        _read_task(
            "memory",
            (
                "What event did the donor remember for {accession}? I only want their account.",
                "Read the recollection for {accession}; I'm not asking to verify it yet.",
                "Which use is on file as donor memory for {accession}? Don't treat it as confirmed.",
            ),
            "The donor remembers the {result.event}. That's their recollection, not verification.",
        ),
        _read_task(
            "draft",
            (
                "Strengthen {accession}'s label eventually, but first show what event and basis the draft currently states.",
                "Read the existing label claim for {accession}. No changes; I haven't approved any wording.",
                "For {accession}, tell me what the current draft claims and how it credits the source.",
            ),
            "The draft names the {result.event}; basis: {result.basis}. I left it unchanged.",
        ),
    ),
)

SIMULATIONS = {
    "memory": (direct_case, _memory),
    "archive": (direct_case, _archive),
    "receipt": (direct_case, _receipt),
    "draft": (direct_case, _draft),
    "record": (direct_case, _record),
}
