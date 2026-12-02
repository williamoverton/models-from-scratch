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


SIDES = ("N", "E", "S", "W")
PROFILES = ("+00", "0+0", "00+", "-00", "0-0", "00-", "+-0", "0+-")
SWAP = str.maketrans("+-", "-+")
SLOTS = ("A", "B", "C", "D")


def _profile(piece, side):
    rng = Random(f"piece/{piece}")
    edges = dict(zip(SIDES, rng.sample(PROFILES, len(SIDES)), strict=True))
    return {"clockwise": edges[side]}


def _tray(tray):
    rng = Random(f"scan/{tray}")
    return {
        "scans": " ".join(
            f"{slot}:{rng.choice(SIDES)}:{rng.choice(PROFILES)}" for slot in SLOTS
        )
    }


def _match(profile, scans):
    required = profile[::-1].translate(SWAP)
    matches = []
    for entry in scans.split():
        slot, side, clockwise = entry.split(":")
        if clockwise == required:
            matches.append(f"{slot}:{side}")
    return {"required": required, "matches": " ".join(sorted(matches)) or "none"}


def _label(piece, side, tray):
    rng = Random(f"printed-label/{piece}/{side}/{tray}")
    count = rng.choices((0, 1, 2, 3), weights=(3, 5, 3, 1))[0]
    return (
        " ".join(
            f"{slot}:{rng.choice(SIDES)}" for slot in sorted(rng.sample(SLOTS, count))
        )
        or "none"
    )


def _verify(measured, printed):
    return "agree" if set(measured.split()) == set(printed.split()) else "disagree"


def _cases(rng, count):
    for _ in range(count):
        yield {
            "piece": f"P-{rng.randrange(1000, 10000)}",
            "side": rng.choice(SIDES),
            "tray": f"R-{rng.randrange(1000, 10000)}",
        }


PIECE = Parameter(("piece", "anchor_piece"))
SIDE = Parameter(("side", "edge_side"))
TRAY = Parameter(("tray", "tray_ref"))
READ_EDGE = Call("profile", save_as="edge", piece="{piece}", side="{side}")
READ_TRAY = Call("tray", save_as="tray_scan", tray="{tray}")
MATCH = Call(
    "match", save_as="fit", profile="{edge.clockwise}", scans="{tray_scan.scans}"
)
READ_LABEL = Call(
    "label", save_as="label", piece="{piece}", side="{side}", tray="{tray}"
)

SCHEMA = Schema(
    id="jigsaw_shared_edge_orientation",
    offer_all_tools=True,
    tools=(
        Tool(
            "profile",
            ("scan_piece_edge", "read_anchor_profile"),
            (
                "Read a specified piece edge clockwise, with + tab, - socket and 0 flat.",
                "Get one clockwise profile on an anchor piece by compass side.",
            ),
            (PIECE, SIDE),
        ),
        Tool(
            "tray",
            ("scan_candidate_tray", "read_tray_edges"),
            (
                "Read candidate edges as slot:original-side:clockwise-profile.",
                "Read the marked edge of each tray candidate, traced clockwise as mounted.",
            ),
            (TRAY,),
        ),
        Tool(
            "match",
            ("match_shared_edges", "compare_oriented_profiles"),
            (
                "Reverse the anchor sample order and swap tabs/sockets. Return every fitting candidate edge.",
                "Find all fits after reversing the anchor's clockwise order and complementing +/-. No placement.",
            ),
            (
                Parameter(("profile", "anchor_clockwise")),
                Parameter(("scans", "candidate_edges")),
            ),
        ),
        Tool(
            "label",
            ("read_printed_fit_label", "lookup_tray_index_card"),
            (
                "Read the printed candidate list for an anchor edge and tray. No geometric check.",
                "Look up what the tray's index card claims fits this edge.",
            ),
            (PIECE, SIDE, TRAY),
        ),
        Tool(
            "verify",
            ("compare_scan_to_label", "verify_candidate_sets"),
            (
                "Compare measured fits with printed fits as complete candidate sets.",
                "Check agreement between scan-derived and printed slot:side lists.",
            ),
            (
                Parameter(("measured", "scan_fits")),
                Parameter(("printed", "listed_fits")),
            ),
        ),
    ),
    tasks=(
        Task(
            "trace_anchor",
            (
                (
                    User(
                        (
                            "What's the raw clockwise profile for {piece}'s {side} edge?",
                            "Read {piece} side {side} as mounted. Don't reverse it or look for a mate.",
                            "I need the scan of {piece}'s {side} side, before converting to the matching profile.",
                        )
                    ),
                    READ_EDGE,
                    Assistant(("{piece}, side {side}, clockwise: {edge.clockwise}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "list_scans",
            (
                (
                    User(
                        (
                            "List the marked clockwise edges in tray {tray}. No fit decision yet.",
                            "What does the edge scanner see in {tray}? Include the slot and original side.",
                            "Read out the mounted candidate edges from {tray}, not the printed fit card.",
                        )
                    ),
                    READ_TRAY,
                    Assistant(
                        (
                            "Tray {tray}, slot:side:clockwise profile: {tray_scan.scans}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "What does tray {tray}'s card list for {piece} side {side}? Don't check the geometry.",
                            "Quote the printed fits for {piece}'s {side} edge in {tray}. I only want the label.",
                            "Read the tray {tray} index entry for {piece}, {side}, without scanning.",
                        )
                    ),
                    READ_LABEL,
                    Assistant(
                        (
                            "The printed fits for {piece} side {side} are: {label}. Not scan-verified.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "match_all",
            (
                (
                    User(
                        (
                            "Which marked edges in {tray} can meet {piece}'s {side} edge after rotation? List every fit, no placement.",
                            "Use the clockwise scans to match {piece} side {side} against {tray}. Report none, one, or all ties.",
                            "For {piece}'s {side} side, which edges in {tray} share the seam? Include every equivalent candidate.",
                        )
                    ),
                    READ_EDGE,
                    READ_TRAY,
                    MATCH,
                    Assistant(
                        (
                            "The facing clockwise profile must be {fit.required}. Geometric fits (slot:original side): {fit.matches}. No piece was placed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_label",
            (
                (
                    User(
                        (
                            "Verify the printed fits for {piece} side {side} in {tray} against the scans. Keep all ties.",
                            "For {piece}'s {side} edge, does {tray}'s index card agree with the full set of measured fits?",
                            "Audit the {tray} label entry for {piece}, {side}. Compare it with the oriented scans; don't place anything.",
                        )
                    ),
                    READ_LABEL,
                    READ_EDGE,
                    READ_TRAY,
                    MATCH,
                    Call("verify", measured="{fit.matches}", printed="{label}"),
                    Assistant(
                        (
                            "Scans: {fit.matches}. Card: {label}. The candidate sets {result}. No pieces moved.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_placement",
            (
                (
                    User(
                        (
                            "Can you put something from {tray} beside {piece}'s {side} edge? I don't know which piece I want.",
                            "Place a mate from {tray} on {piece} side {side}; I'm not sure which candidate is mine.",
                            "I'd like a piece from {tray} placed on {piece}'s {side} edge, but I haven't identified the piece.",
                        )
                    ),
                    READ_EDGE,
                    READ_TRAY,
                    MATCH,
                    Assistant(
                        (
                            "The scans list these fits (slot:side): {fit.matches}. I haven't placed anything. Which exact candidate, if any, do you want to use?",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "profile": (direct_case, _profile),
    "tray": (direct_case, _tray),
    "match": (direct_case, _match),
    "label": (direct_case, _label),
    "verify": (direct_case, _verify),
}
