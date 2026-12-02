"""Fit an authorized substitute to one slot and check its exact credit independently."""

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


SLOTS = ("top left", "top right", "centre", "lower left", "lower right")
PIECES = (
    "Tidal Map",
    "Paper Moon",
    "Fog Line",
    "Blue Stair",
    "Woven Field",
    "Glass Road",
    "Apricot Sky",
    "Red Window",
)
SOURCES = (
    "S. Cho",
    "R. Vega",
    "M. Rai",
    "N. Adey",
    "L. Ruiz",
    "D. Yu",
    "A. Chen",
    "I. Cruz",
)


def _files():
    rng = Random(655301)
    for code in rng.sample(range(4096), 2048):
        slot = rng.choice(SLOTS)
        pieces = rng.sample(PIECES, 3)
        limits = dict(zip(pieces, rng.choices(SLOTS, k=3)))
        if rng.random() < 0.78:
            limits[rng.choice(pieces)] = slot
        credits = {
            piece: rng.choice(SOURCES) for piece in pieces if rng.random() < 0.88
        }
        ticket = {}
        for piece in pieces:
            signed_slot = limits[piece] if rng.random() < 0.8 else rng.choice(SLOTS)
            proof_credit = credits.get(piece, "not recorded")
            if rng.random() < 0.2:
                proof_credit = rng.choice(SOURCES)
            ticket[piece] = (signed_slot, proof_credit)
        yield f"{code:03x}", (slot, limits, credits, ticket)


FILES = dict(_files())


def _scope(file):
    _, limits, _, _ = FILES[file]
    return {
        "register": "; ".join(f"{name}: {slot} only" for name, slot in limits.items())
    }


def _sources(file):
    _, limits, credits, _ = FILES[file]
    return {
        "credits": "; ".join(
            f"{name}: {credits.get(name, 'not recorded')}" for name in limits
        )
    }


def _find(file, slot):
    _, limits, credits, _ = FILES[file]
    for piece, allowed in limits.items():
        if allowed == slot and piece in credits:
            return {"piece": piece, "credit": credits[piece]}
    return {
        "finding": "No registered substitute has both that exact position and a source credit"
    }


def _verify(file, slot, piece, credit):
    _, _, _, tickets = FILES[file]
    signed, printed = tickets[piece]
    if signed == slot and printed == credit:
        return {"match": "yes"}
    return {"match": "no", "signed_slot": signed, "proof_credit": printed}


def _stage(file, slot, piece, credit):
    chosen = _find(file, slot)
    if (
        chosen != {"piece": piece, "credit": credit}
        or _verify(file, slot, piece, credit)["match"] != "yes"
    ):
        return {"status": "blocked"}
    return {"status": "Staged in the local mock-up only"}


def _cases(rng, count):
    for file in rng.sample(list(FILES), count):
        yield {"file": file}


def _selected(*statuses):
    def cases(rng, count):
        candidates = []
        for file, (slot, *_) in FILES.items():
            picked = _find(file, slot)
            found = (
                _verify(file, slot, **picked)["match"] if "piece" in picked else "none"
            )
            if found in statuses:
                candidates.append(file)
        for file in rng.sample(candidates, count):
            yield {"file": file, "slot": FILES[file][0]}

    return cases


FILE = Parameter(("file", "substitution_file"))
SLOT = Parameter(("slot", "position"))
CANDIDATE = (
    FILE,
    SLOT,
    Parameter(("piece", "substitute")),
    Parameter(("credit", "source_line")),
)
FIND = Call("find", file="{file}", slot="{slot}", save_as="choice")
DETAILS = {
    "file": "{file}",
    "slot": "{slot}",
    "piece": "{choice.piece}",
    "credit": "{choice.credit}",
}
VERIFY = Call("verify", save_as="proof", **DETAILS)
SUBSTITUTE = User(
    (
        "For file {file}, take the first registered substitute allowed at {slot} with a source credit. Stage it only in the mock-up, and only if the signed slot and credit proof both agree.",
        "Use file {file} to pick the first credited substitute cleared for exactly {slot}. Only stage locally if its signed position and exact printed credit match the records.",
        "I need a mock-up substitution for {slot} in {file}: first registry match with a source line. Check both slot and credit against the signed sheet and proof before staging anything.",
    )
)

SCHEMA = Schema(
    id="collage_exhibition_consent_substitution_witness",
    tools=(
        Tool(
            "scope",
            ("read_substitute_register", "substitution_slot_terms"),
            (
                "List each substitute’s exact position in register order.",
                "Read registered position scopes, without credit or staging.",
            ),
            (FILE,),
        ),
        Tool(
            "sources",
            ("read_substitute_credits", "source_line_index"),
            (
                "Read registered source credits for all substitutes.",
                "Look up the source credit index, including missing credits.",
            ),
            (FILE,),
        ),
        Tool(
            "find",
            ("find_credited_substitute", "first_position_match"),
            (
                "Pick the first registered exact-slot substitute with a source credit.",
                "Find the first position match that also has a recorded credit.",
            ),
            (FILE, SLOT),
        ),
        Tool(
            "verify",
            ("check_substitute_proof", "witness_slot_and_credit"),
            (
                "Compare a candidate’s slot and credit to the signed sheet and print proof.",
                "Check proposed details against independently kept permission and credit records.",
            ),
            CANDIDATE,
        ),
        Tool(
            "stage",
            ("stage_mockup_substitute", "place_in_study_copy"),
            (
                "Place an independently verified substitute in the local mock-up only.",
                "Stage a confirmed exact-slot substitute with its exact credit; no publication.",
            ),
            CANDIDATE,
        ),
    ),
    tasks=(
        Task(
            "scope",
            (
                (
                    User(
                        (
                            "Which positions are on the substitute register for {file}? List them in register order.",
                            "For {file}, read the allowed slots for each substitute; I'm not asking you to choose one.",
                            "Give me the registered position limits in file {file}, no staging.",
                        )
                    ),
                    Call("scope", file="{file}"),
                    Assistant(("{result.register}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "credits",
            (
                (
                    User(
                        (
                            "Can you read the source credit index for {file}? Include missing entries.",
                            "Show the substitute credits on file {file}, without selecting anyone.",
                            "I need just the recorded source lines in {file}, including anything unrecorded.",
                        )
                    ),
                    Call("sources", file="{file}"),
                    Assistant(("{result.credits}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_only",
            (
                (
                    User(
                        (
                            "Who’s first in the register with a credit and exact permission for {slot} on {file}? Just the lookup.",
                            "For file {file}, give me the first register match for {slot} that has a source line. Don't stage.",
                            "Check the register and credit index for {file}: first credited substitute for exactly {slot}, please.",
                        )
                    ),
                    FIND,
                    Assistant(
                        (
                            "The first register match at {slot} is {choice.piece}; credit: {choice.credit}.",
                        )
                    ),
                ),
            ),
            _selected("yes", "no"),
        ),
        Task(
            "stage_confirmed",
            (
                (
                    SUBSTITUTE,
                    FIND,
                    VERIFY,
                    Call("stage", **DETAILS),
                    Assistant(
                        (
                            "{result.status}: {choice.piece} at {slot}, credited exactly as “{choice.credit}”.",
                        )
                    ),
                ),
            ),
            _selected("yes"),
        ),
        Task(
            "hold_disagreement",
            (
                (
                    SUBSTITUTE,
                    FIND,
                    VERIFY,
                    Assistant(
                        (
                            "Nothing staged. The proposed {choice.piece} is for {slot} with “{choice.credit}”; the signed sheet says {proof.signed_slot} and the proof reads “{proof.proof_credit}”.",
                        )
                    ),
                ),
            ),
            _selected("no"),
        ),
        Task(
            "hold_no_candidate",
            ((SUBSTITUTE, FIND, Assistant(("{choice.finding}. Nothing staged.",))),),
            _selected("none"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scope": (direct_case, _scope),
    "sources": (direct_case, _sources),
    "find": (direct_case, _find),
    "verify": (direct_case, _verify),
    "stage": (direct_case, _stage),
}
