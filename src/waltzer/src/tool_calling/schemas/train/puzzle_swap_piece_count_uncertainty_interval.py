"""Bound the union of counted and partially counted loose pieces."""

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


def _fixtures():
    """Create exact counts, tray bounds, overlap evidence, and separate hand tallies."""
    rng = Random(41673)
    refs = iter(rng.sample(range(10000, 99000), 800))
    folders, worksheets, cases = {}, {}, []
    for _ in range(400):
        folder, sheet = (f"{next(refs):05}" for _ in range(2))
        counted = rng.randrange(19, 76)
        low = rng.randrange(5, 15)
        high = low + rng.randrange(2, 9)
        relation = rng.choice(
            ("disjoint", "listed overlap", "bounded overlap", "included", "unresolved")
        )
        overlap_low = overlap_high = 0
        if relation in ("listed overlap", "bounded overlap"):
            overlap_low = rng.randrange(1, low)
            overlap_high = (
                overlap_low
                if relation == "listed overlap"
                else rng.randrange(overlap_low + 1, low + 1)
            )
        tray = (low, high)
        overlap = (overlap_low, overlap_high)

        # A separate volunteer counts without the source sheet; logging errors can fall outside its bounds.
        physical_tray = rng.randint(
            low, min(counted, high) if relation == "included" else high
        )
        if relation == "included":
            physical_overlap = physical_tray
        elif relation == "unresolved":
            physical_overlap = rng.randint(0, min(counted, physical_tray))
        else:
            physical_overlap = rng.randint(*overlap)
        signed = (
            counted + physical_tray - physical_overlap + rng.choice((0, 0, 0, -12, 12))
        )
        folders[folder] = counted, tray, sheet
        worksheets[sheet] = counted, tray, relation, overlap, signed
        cases.append({"folder": folder, "sheet": sheet})
    return folders, worksheets, cases


FOLDERS, WORKSHEETS, CASES = _fixtures()


def _range(low, high):
    """Display exact counts without a degenerate range."""
    return str(low) if low == high else f"{low}–{high}"


def _bounds(counted, tray, relation, overlap):
    """Compute feasible unique totals, preserving dependence for full inclusion."""
    low, high = tray
    if relation == "included":
        return counted, counted
    if relation == "unresolved":
        return max(counted, low), counted + high
    return counted + low - overlap[1], counted + high - overlap[0]


def _note(relation, overlap):
    """Describe what the overlap notes actually establish."""
    if relation == "included":
        return "All tray pieces are already in the census."
    if relation == "unresolved":
        return "Inclusion is unrecorded; some, all or none could be shared, subject to the counts."
    if relation == "disjoint":
        return "The tray was excluded from the census; no pieces are shared."
    return f"The tray and census share {_range(*overlap)} pieces."


def _census(folder):
    """Read the exact census and its cross-reference to reconciliation notes."""
    counted, _, sheet = FOLDERS[folder]
    return {"census": counted, "sheet": sheet}


def _tray(folder):
    """Read the bounded tray estimate on its own."""
    _, tray, _ = FOLDERS[folder]
    return {"tray": _range(*tray)}


def _inclusion(sheet):
    """Read whether the census already includes the tray."""
    _, _, relation, overlap, _ = WORKSHEETS[sheet]
    return {"note": _note(relation, overlap)}


def _interval(sheet):
    """Calculate the range using census, tray, and overlap together."""
    counted, tray, relation, overlap, _ = WORKSHEETS[sheet]
    return {
        "total": _range(*_bounds(counted, tray, relation, overlap)),
        "tray": _range(*tray),
        "note": _note(relation, overlap),
    }


def _audit(sheet):
    """Compare an independent hand tally with what the source counts permit."""
    counted, tray, relation, overlap, signed = WORKSHEETS[sheet]
    low, high = _bounds(counted, tray, relation, overlap)
    verdict = (
        "outside the supported count"
        if not low <= signed <= high
        else "agrees with the supported exact count"
        if low == high
        else "within bounds, but not confirmed by them"
    )
    return {"signed": signed, "supported": _range(low, high), "verdict": verdict}


def _cases(rng, count):
    """Draw shared folders without using their reference numbers as evidence."""
    return rng.sample(CASES, count)


def _task(task_id, prompts, reply, *calls):
    """Build one count-related intent with the full catalog available."""
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


FOLDER = Parameter(("folder", "lot_file"))
SHEET = Parameter(("sheet", "count_ref"))
CENSUS = Call("census", folder="{folder}")
SCHEMA = Schema(
    id="puzzle_swap_piece_count_uncertainty_interval",
    tools=(
        Tool(
            "census",
            ("read_piece_census", "get_count_folder"),
            (
                "Read the exact census and find its reconciliation sheet.",
                "Find the original piece count and linked sheet.",
            ),
            (FOLDER,),
        ),
        Tool(
            "tray",
            ("read_tray_estimate", "get_tray_bounds"),
            (
                "Read the low and high estimates for the tray alone.",
                "Get the tray count bounds without combining sources.",
            ),
            (FOLDER,),
        ),
        Tool(
            "inclusion",
            ("read_overlap_notes", "get_inclusion_evidence"),
            (
                "Read what the count sheet establishes about shared pieces.",
                "Get the note on whether the census includes the tray.",
            ),
            (SHEET,),
        ),
        Tool(
            "interval",
            ("compute_unique_count", "bound_combined_pieces"),
            (
                "Use both counts and the overlap notes to bound unique pieces.",
                "Calculate the supported total without double-counting.",
            ),
            (SHEET,),
        ),
        Tool(
            "audit",
            ("check_signed_tally", "audit_volunteer_count"),
            (
                "Compare the independent hand tally with the supported count.",
                "Check the signed count against the sheet's feasible interval.",
            ),
            (SHEET,),
        ),
    ),
    tasks=(
        _task(
            "combined_total",
            (
                "How many distinct pieces could folder {folder} support once the tray is accounted for? Include uncertainty.",
                "Follow {folder} to its count worksheet and bound the combined total without double-counting.",
                "For folder {folder}, what's the defensible piece-count range across the census and tray? Explain inclusion.",
            ),
            "Supported unique total: {total.total}. Census {result.census}; tray {total.tray}. {total.note}",
            CENSUS,
            Call("interval", save_as="total", sheet="{result.sheet}"),
        ),
        _task(
            "original_census",
            (
                "Quote the original exact census for {folder}, before any reconciliation.",
                "What's the recorded census count in folder {folder}? I don't need a combined estimate.",
                "Read the base count on {folder}; don't add anything from the tray.",
            ),
            "The original census recorded {result.census} pieces.",
            CENSUS,
        ),
        _task(
            "tray_only",
            (
                "Give me the bounds for the tray alone in folder {folder}, not the whole lot.",
                "What's the smallest and largest tray count logged for {folder}? Ignore the census for this.",
                "Quote the tray estimate on {folder}. Don't revise the count or promote the estimate to an exact number.",
            ),
            "The tray estimate is {result.tray} pieces. No count changed.",
            Call("tray", folder="{folder}"),
        ),
        _task(
            "overlap_only",
            (
                "What does sheet {sheet} actually say about whether the tray is included in the census? Don't give a total.",
                "Look up just the overlap evidence in {sheet}; an unrecorded relation isn't proof of separate stock.",
                "In worksheet {sheet}, are any tray pieces already represented in the census? State what is known.",
            ),
            "{result.note}",
            Call("inclusion", sheet="{sheet}"),
        ),
        _task(
            "check_independent_tally",
            (
                "Does the signed volunteer tally on {sheet} agree with the count evidence? Don't overwrite either source.",
                "Independently check the signed number filed with {sheet} against the feasible total.",
                "For sheet {sheet}, compare the separate hand count to the supported interval. Is it outside, in range, or exact?",
            ),
            "The signed tally of {result.signed} is {result.verdict}. The source counts support {result.supported}.",
            Call("audit", sheet="{sheet}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "census": (direct_case, _census),
    "tray": (direct_case, _tray),
    "inclusion": (direct_case, _inclusion),
    "interval": (direct_case, _interval),
    "audit": (direct_case, _audit),
}
