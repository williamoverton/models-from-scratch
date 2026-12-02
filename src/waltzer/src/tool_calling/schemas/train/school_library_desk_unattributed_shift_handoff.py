"""Partition a desk log without pretending an overlap has a known cutover."""

import random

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


def _clock(minute):
    return f"{minute // 60:02}:{minute % 60:02}"


def _files():
    rng = random.Random(46337)
    for ref in rng.sample(range(0x1000, 0x10000), 120):
        prior, next_staff = rng.sample(("Ari", "Inez", "Jo", "Lou", "Remy", "Tess"), 2)
        start = rng.randrange(520, 830)
        end = start + rng.randrange(8, 18)
        before, signed, blank, after = rng.sample(range(10, 100), 4)
        signed_time = _clock(start + rng.randrange(1, end - start - 1))
        blank_time = rng.choice(("smudged within overlap", signed_time))
        owner = rng.choice((prior, next_staff))
        counter_signer = rng.choice(
            (owner, owner, next_staff if owner == prior else prior, "missing")
        )
        yield (
            f"{ref:04x}",
            (
                (prior, next_staff, _clock(start), _clock(end)),
                (
                    before,
                    signed,
                    blank,
                    after,
                    _clock(start - 3),
                    signed_time,
                    blank_time,
                    _clock(end + 4),
                ),
                (owner, counter_signer, f"{rng.getrandbits(24):06x}"),
            ),
        )


FILES = dict(_files())


def _limits(shift):
    prior, next_staff, start, end = FILES[shift][0]
    return {
        "prior": prior,
        "next": next_staff,
        "prior_only_until": start,
        "next_only_from": end,
    }


def _entries(shift):
    before, signed, blank, after, t_before, t_signed, t_blank, t_after = FILES[shift][1]
    return {
        "line1": f"{before} @ {t_before}",
        "line2": f"{signed} @ {t_signed}",
        "line3": f"{blank} @ {t_blank}",
        "line4": f"{after} @ {t_after}",
    }


def _note(shift):
    _, signed, blank, *_ = FILES[shift][1]
    owner, _, receipt = FILES[shift][2]
    return {
        "entry": signed,
        "claimed_owner": owner,
        "receipt": receipt,
        "no_claim_for": blank,
    }


def _receipt(shift, receipt):
    _, counter_signer, filed_receipt = FILES[shift][2]
    if receipt != filed_receipt:
        return {"error": "receipt is not linked to this shift"}
    return {"owner": counter_signer}


def _clock_note(shift):
    _, signed, blank, _, _, t_signed, t_blank, _ = FILES[shift][1]
    return {
        "detail": (
            f"{signed} and {blank} share the recorded minute {t_signed}"
            if t_blank == t_signed
            else f"{blank}'s time is only legible as within the overlap"
        )
    }


def _cases(rng, count):
    keys = tuple(FILES)
    for _ in range(count):
        shift = rng.choice(keys)
        note, receipt = _note(shift), _receipt(shift, FILES[shift][2][2])
        number, owner, signer = note["entry"], note["claimed_owner"], receipt["owner"]
        if owner == signer:
            finding = f"{number}: {owner} (both records agree)"
        elif signer == "missing":
            finding = (
                f"{number}: unresolved ({owner}'s desk claim has no receipt signature)"
            )
        else:
            finding = f"{number}: unresolved (desk {owner}, receipt {signer})"
        yield {"shift": shift, "finding": finding}


SHIFT = Parameter(("shift", "handoff_ref"))
LIMITS = Call("limits", shift="{shift}", save_as="limits")
ENTRIES = Call("entries", shift="{shift}", save_as="entries")
NOTE = Call("note", shift="{shift}", save_as="note")
RECEIPT = Call("receipt", shift="{shift}", receipt="{note.receipt}", save_as="receipt")
SCHEMA = Schema(
    "school_library_desk_unattributed_shift_handoff",
    (
        Tool(
            "limits",
            ("read_staff_boundaries", "known_shift_limits"),
            (
                "Read when each worker was alone on duty.",
                "Fetch exclusive coverage limits, not an exact cutover.",
            ),
            (SHIFT,),
        ),
        Tool(
            "entries",
            ("read_handoff_log", "shift_entries"),
            (
                "Read the four entry numbers and logged times.",
                "Fetch desk transactions in the handoff window.",
            ),
            (SHIFT,),
        ),
        Tool(
            "note",
            ("read_desk_handoff_note", "attribution_note"),
            (
                "Read the desk's entry-specific claim and receipt reference.",
                "Fetch claimed owner and linked handoff receipt ID.",
            ),
            (SHIFT,),
        ),
        Tool(
            "receipt",
            ("read_signed_receipt", "handoff_countercheck"),
            (
                "Read the separate runner's signature for the linked claim.",
                "Find the owner recorded on the independent receipt.",
            ),
            (SHIFT, Parameter(("receipt", "receipt_ref"))),
        ),
        Tool(
            "clock",
            ("read_clock_annotation", "check_time_precision"),
            (
                "Read the clock ambiguity annotation.",
                "Explain why overlap timestamps cannot resolve owners.",
            ),
            (SHIFT,),
        ),
    ),
    (
        Task(
            "partition",
            (
                (
                    User(
                        (
                            "Partition {shift}'s entries by owner. Inside the overlap require both the desk claim and receipt; leave other entries open.",
                            "Attribute the log for {shift}, but corroborate any overlap claim with the linked receipt. Don't guess a cutover time.",
                            "Sort {shift}'s entries by owner or unresolved. Use exclusive coverage outside the overlap and matching records inside it.",
                        )
                    ),
                    LIMITS,
                    ENTRIES,
                    NOTE,
                    RECEIPT,
                    Assistant(
                        (
                            "{entries.line1}: {limits.prior}; {entries.line4}: {limits.next}. {finding}. {entries.line3}: unresolved, no claim. Cutover time unknown.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_claim",
            (
                (
                    User(
                        (
                            "Does the separate receipt corroborate the desk note for {shift}? Check the linked entry only.",
                            "Check whether the owner claimed in {shift}'s desk note agrees with the runner's receipt.",
                            "Before trusting the attribution note for {shift}, look up its receipt and report whether the owner is confirmed.",
                        )
                    ),
                    NOTE,
                    RECEIPT,
                    Assistant(
                        (
                            "{finding}. This does not fix a cutover time or assign any other entry.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "known_limits",
            (
                (
                    User(
                        (
                            "What are the exclusive staffing limits for {shift}, not a guessed changeover?",
                            "Tell me when the named workers were definitely alone at {shift}'s desk.",
                            "For {shift}, read the known coverage bounds without attributing any transactions.",
                        )
                    ),
                    LIMITS,
                    Assistant(
                        (
                            "{limits.prior} alone until {limits.prior_only_until}; {limits.next} alone from {limits.next_only_from}. No exact cutover is recorded.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_log",
            (
                (
                    User(
                        (
                            "Give me the as-written desk entry times for {shift}. Don't assign owners.",
                            "For {shift}, list the entry numbers and times as logged, even if a time is unclear.",
                            "Transcribe the four desk entries near {shift}'s handoff without resolving them.",
                        )
                    ),
                    ENTRIES,
                    Assistant(
                        (
                            "{entries.line1}; {entries.line2}; {entries.line3}; {entries.line4}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "timestamp_only",
            (
                (
                    User(
                        (
                            "Can I assign the overlapping entries for {shift} just from their timestamps? Check the clock note only.",
                            "Is there enough clock precision to pin an owner inside {shift}'s overlap? Don't use the receipts yet.",
                            "Read {shift}'s time annotation before using timestamps to settle the overlap. Is time alone enough?",
                        )
                    ),
                    Call("clock", shift="{shift}"),
                    Assistant(
                        (
                            "No: {result.detail}. Time alone doesn't assign an owner in the overlap.",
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
    "limits": (direct_case, _limits),
    "entries": (direct_case, _entries),
    "note": (direct_case, _note),
    "receipt": (direct_case, _receipt),
    "clock": (direct_case, _clock_note),
}
