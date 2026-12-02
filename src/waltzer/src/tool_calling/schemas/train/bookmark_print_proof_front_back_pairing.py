"""Match impression witnesses on sheet and oriented marks, not either alone."""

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


def _records():
    rng = random.Random(82012)
    for front_no, sleeve_no in zip(
        rng.sample(range(10000, 99999), 640), rng.sample(range(10000, 99999), 640)
    ):
        front, sleeve = f"F{front_no}", f"V{sleeve_no}"
        sheet, other = (f"S{n}" for n in rng.sample(range(100, 999), 2))
        marks = tuple(rng.sample(("dot", "star", "ring", "bar", "cross"), 2))
        same_sheet = [(sheet, marks[::-1])] * rng.choice((0, 1, 1))
        matches = [(sheet, marks)] * rng.choice((0, 1, 1, 2))
        rows = [(other, marks), *same_sheet, *matches]
        rng.shuffle(rows)
        backs = []
        for n, (owner, oriented) in zip(rng.sample(range(100, 999), len(rows)), rows):
            turn = rng.choice((0, 180))
            backs.append((f"R{n}", owner, oriented[::-1] if turn else oriented, turn))
        shelf = rng.choice(("flat file", "review tray", "scan desk", "archive drawer"))
        yield front, (sleeve, sheet, marks, backs, shelf)


_FRONTS = dict(_records())
_SLEEVES = {record[0]: front for front, record in _FRONTS.items()}


def _front(front):
    sleeve, sheet, marks, _, _ = _FRONTS[front]
    return {"sheet": sheet, "upright_left_right": "/".join(marks), "sleeve": sleeve}


def _back_rows(backs):
    return "; ".join(
        f"{ref} {sheet} {'/'.join(marks)} @{turn}" for ref, sheet, marks, turn in backs
    )


def _backs(sleeve):
    return {"scan_rows": _back_rows(_FRONTS[_SLEEVES[sleeve]][3])}


def _pair(front, sleeve):
    _, sheet, marks, _, _ = _FRONTS[front]
    backs = _FRONTS[_SLEEVES[sleeve]][3]
    exact, conflicting = [], []
    for ref, owner, raw, turn in backs:
        if owner != sheet:
            continue
        (exact if (raw[::-1] if turn else raw) == marks else conflicting).append(ref)
    if len(exact) == 1:
        finding = f"{exact[0]} uniquely matches the sheet and both upright marks."
    elif exact:
        finding = (
            f"Ambiguous: {', '.join(exact)} match the sheet and both upright marks."
        )
    elif conflicting:
        finding = f"Conflict: {', '.join(conflicting)} match the sheet but not the upright marks."
    else:
        finding = "No back witness for this sheet; matching marks on other sheets do not count."
    return {"finding": finding}


def _locator(sleeve):
    return {"location": _FRONTS[_SLEEVES[sleeve]][4]}


def _inventory(sleeve):
    backs = _FRONTS[_SLEEVES[sleeve]][3]
    return {"refs": ", ".join(row[0] for row in backs)}


def _cases(rng, count):
    for front in rng.sample(tuple(_FRONTS), count):
        yield {"front": front, "sleeve": _FRONTS[front][0]}


FRONT = Parameter(("front", "front_witness"))
SLEEVE = Parameter(("sleeve", "reverse_scan_sleeve"))
READ = Call("front", front="{front}", save_as="anchor")

SIMULATIONS = {
    "front": (direct_case, _front),
    "backs": (direct_case, _backs),
    "pair": (direct_case, _pair),
    "locator": (direct_case, _locator),
    "inventory": (direct_case, _inventory),
}

SCHEMA = Schema(
    id="bookmark_print_proof_front_back_pairing",
    offer_all_tools=True,
    tools=(
        Tool(
            "front",
            ("read_front_scan", "front_impression_record"),
            (
                "Find the front's sheet, upright marks and linked back sleeve.",
                "Read a front witness and its sleeve reference.",
            ),
            (FRONT,),
        ),
        Tool(
            "backs",
            ("read_reverse_scans", "back_witness_rows"),
            (
                "Read raw left/right marks and recorded rotation on back scans.",
                "List sheets, raw marks and degrees for back witnesses in a sleeve.",
            ),
            (SLEEVE,),
        ),
        Tool(
            "pair",
            ("pair_impressions", "compare_oriented_witnesses"),
            (
                "Compare a front witness with backs in the sleeve by sheet and upright marks.",
                "Report unique, ambiguous, conflicting or missing front/back evidence; no write.",
            ),
            (FRONT, SLEEVE),
        ),
        Tool(
            "locator",
            ("locate_scan_sleeve", "sleeve_custody_tracker"),
            (
                "Find the sleeve's latest recorded storage location.",
                "Look up where a scan sleeve was last filed.",
            ),
            (SLEEVE,),
        ),
        Tool(
            "inventory",
            ("list_reverse_witness_ids", "back_sleeve_index"),
            (
                "List back witness references in a sleeve without reading marks.",
                "Return the index of back scan IDs only.",
            ),
            (SLEEVE,),
        ),
    ),
    tasks=(
        Task(
            "resolve_pair",
            (
                (
                    User(
                        (
                            "Which back, if any, can I pair with front {front}? Use sheet ID and upright marks; don't file it.",
                            "Check the linked sleeve for a back witness to {front}. Report ties or conflicts; no updates.",
                            "Can front scan {front} be paired unambiguously? Compare the sheet and oriented marks, read only.",
                        )
                    ),
                    READ,
                    Call("pair", front="{front}", sleeve="{anchor.sleeve}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "front_only",
            (
                (
                    User(
                        (
                            "I only have front witness {front}. Look up its sheet and upright marks; don't infer a pairing.",
                            "From front scan {front} alone, what sheet and left/right marks are actually known?",
                            "Read the front record for {front}. Leave the back unspecified until its marks are compared.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "Sheet {anchor.sheet}; upright left/right {anchor.upright_left_right}. This alone does not identify a back.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_backs",
            (
                (
                    User(
                        (
                            "Show the raw back scan marks and rotation in sleeve {sleeve}.",
                            "For reverse sleeve {sleeve}, transcribe the back evidence without correcting orientation.",
                            "Which sheets, raw side marks and turns were logged on {sleeve}'s back scans?",
                        )
                    ),
                    Call("backs", sleeve="{sleeve}"),
                    Assistant(
                        (
                            "Backs (ID, sheet, raw left/right @ degrees): {result.scan_rows}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "where_filed",
            (
                (
                    User(
                        (
                            "Where was scan sleeve {sleeve} last filed?",
                            "Look up the latest custody location for {sleeve}.",
                            "Where should I go to find sleeve {sleeve}? I don't need the scan contents.",
                        )
                    ),
                    Call("locator", sleeve="{sleeve}"),
                    Assistant(("Last recorded location: {result.location}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "id_inventory",
            (
                (
                    User(
                        (
                            "List just the back witness IDs in {sleeve}.",
                            "Give me the reverse scan index for {sleeve}, no marks or pairings.",
                            "Which back scans are filed in sleeve {sleeve}? IDs only.",
                        )
                    ),
                    Call("inventory", sleeve="{sleeve}"),
                    Assistant(("{result.refs}",)),
                ),
            ),
            _cases,
        ),
    ),
)
