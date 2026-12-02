"""Expand readable inclusive ranges without filling in illegible register lines."""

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


def _records():
    rng = Random(440987)
    folios = {}
    dockets = {}
    folio_numbers = rng.sample(range(1000, 9700), 420)
    docket_numbers = rng.sample(range(1000, 9700), 420)
    for number, amendment in zip(folio_numbers, docket_numbers, strict=True):
        low = rng.randint(2, 69)
        high = low + rng.randint(2, 4)
        other = high + rng.randint(2, 6)
        spans = ((low, high), (other, other + rng.randint(1, 3)))
        suffixes = [suffix for start, end in spans for suffix in range(start, end + 1)]
        transfer, *omits = rng.sample(suffixes, rng.randint(2, 3))
        docket = f"X{amendment}"
        dockets[docket] = (
            sorted(omits),
            transfer,
            f"B{rng.randint(200, 660)}-{rng.randint(1, 12)}",
        )
        smear = rng.choice(("none", "none", "none", "line 3", "bottom line"))
        occupied = rng.randint(3, 9)
        unreadable_tags = rng.randint(0, min(3, occupied))
        # A separately filed abstract may predate one or more exclusion slips.
        filed = len(suffixes) - 1 - rng.randint(0, len(omits))
        folios[f"F{number}"] = (spans, docket, smear, occupied, unreadable_tags, filed)
    return folios, dockets


FOLIOS, DOCKETS = _records()


def _folio(folio):
    spans, docket, smear, *_ = FOLIOS[folio]
    return {"inclusive": spans, "illegible_span": smear, "docket": docket}


def _exceptions(docket):
    omitted, moved, destination = DOCKETS[docket]
    return {"omit": omitted, "reassigned_suffix": moved, "destination": destination}


def _tray(folio):
    _, _, _, count, unreadable, _ = FOLIOS[folio]
    return {"buttons": count, "unreadable_tags": unreadable}


def _abstract(folio):
    return {"filed_roster_count": FOLIOS[folio][-1]}


def _entry(docket, suffix):
    omitted, moved, destination = DOCKETS[docket]
    if int(suffix) == moved:
        return {"notation": f"reassigned to {destination}"}
    return {
        "notation": "omit" if int(suffix) in omitted else "no exception in this docket"
    }


def _survivors(folio):
    spans, docket, *_ = FOLIOS[folio]
    omitted, moved, _ = DOCKETS[docket]
    return [
        suffix
        for low, high in spans
        for suffix in range(low, high + 1)
        if suffix != moved and suffix not in omitted
    ]


def _state(folio):
    if FOLIOS[folio][2] != "none":
        return "partial"
    return "agrees" if len(_survivors(folio)) == FOLIOS[folio][-1] else "disagrees"


def _cases(rng, count, *, branch=None):
    pool = [folio for folio in FOLIOS if branch is None or _state(folio) == branch]
    for folio in rng.choices(pool, k=count):
        _, docket, *_ = FOLIOS[folio]
        omitted, moved, _ = DOCKETS[docket]
        survivors = _survivors(folio)
        yield {
            "folio": folio,
            "docket": docket,
            "suffix": str(rng.choice([*omitted, moved, *survivors])),
            "retained": ", ".join(map(str, survivors)),
            "count": len(survivors),
        }


EXPAND = User(
    (
        "Expand {folio}'s readable suffix ranges after exceptions. Report omissions and transfers, keep the tray tally separate, and check the filed roster total only if the ranges are complete.",
        "For {folio}, list surviving local suffixes and exceptions, and give separate roster and tray counts. If every interval is legible, reconcile the roster count with the filed abstract.",
        "Reconstruct the readable roster for {folio}; don't infer any unreadable span from tray numbers. Include exceptions and tray tally, and verify the whole roster total only if legible.",
    )
)


def _expand(branch):
    steps = (
        EXPAND,
        Call("folio", folio="{folio}", save_as="register"),
        Call("exceptions", docket="{register.docket}", save_as="changes"),
        Call("tray", folio="{folio}", save_as="tray"),
    )
    answer = (
        "Readable local suffixes: {retained} ({count}). Omit {changes.omit}; {changes.reassigned_suffix} goes to {changes.destination}. "
        "Tray: {tray.buttons} buttons, including {tray.unreadable_tags} with unreadable tags."
    )
    if branch == "partial":
        answer += " {register.illegible_span} has unreadable bounds, so the roster total is unknown and cannot be verified."
    else:
        steps += (Call("abstract", folio="{folio}", save_as="abstract"),)
        answer += (
            " The filed abstract agrees with the roster count."
            if branch == "agrees"
            else " The filed abstract says {abstract.filed_roster_count}, which disagrees with the roster count."
        )
    return Task(
        branch, ((*steps, Assistant((answer,))),), partial(_cases, branch=branch)
    )


def _read(tool, prompts, answer, **arguments):
    return Task(
        f"read_{tool}",
        ((User(prompts), Call(tool, **arguments), Assistant((answer,))),),
        _cases,
    )


FOLIO = Parameter(("folio", "range_leaf"))
DOCKET = Parameter(("docket", "exception_sheet"))
SCHEMA = Schema(
    id="museum_button_accession_range_exception_expansion",
    offer_all_tools=True,
    tools=(
        Tool(
            "folio",
            ("read_accession_ranges", "open_range_folio"),
            (
                "Read inclusive bounds, illegible span notes and docket reference.",
                "Transcribe range endpoints and linked exception sheet.",
            ),
            (FOLIO,),
        ),
        Tool(
            "exceptions",
            ("list_range_exceptions", "read_amendment_docket"),
            (
                "List all omitted and reassigned suffixes from a docket.",
                "Find exclusions and transfer destinations on the exception sheet.",
            ),
            (DOCKET,),
        ),
        Tool(
            "tray",
            ("read_tray_tally", "tray_census_note"),
            (
                "Read tray button count and unreadable tag count.",
                "Get the separately observed tray totals, not roster counts.",
            ),
            (FOLIO,),
        ),
        Tool(
            "abstract",
            ("filed_roster_tally", "read_register_abstract"),
            (
                "Read the roster count printed in the filed abstract.",
                "Retrieve the previously filed roster count without expanding ranges.",
            ),
            (FOLIO,),
        ),
        Tool(
            "entry",
            ("lookup_suffix_exception", "check_docket_line"),
            (
                "Look up the exception, if any, for one suffix in a docket.",
                "Read one docket notation, not the suffix's roster status.",
            ),
            (DOCKET, Parameter(("suffix", "document_number"))),
        ),
    ),
    tasks=(
        _expand("agrees"),
        _expand("disagrees"),
        _expand("partial"),
        _read(
            "folio",
            (
                "Transcribe the inclusive bounds on {folio} without expanding them.",
                "For {folio}, give the range endpoints and any illegible line.",
                "Read {folio}'s range lines and docket reference as recorded.",
            ),
            "Inclusive bounds: {result.inclusive}. Illegible span: {result.illegible_span}. Docket: {result.docket}.",
            folio="{folio}",
        ),
        _read(
            "exceptions",
            (
                "List all omissions and transfers in docket {docket}.",
                "What exceptions are written in {docket}? I don't need the range itself.",
                "Read the exception sheet {docket}, including any new destination.",
            ),
            "Omit {result.omit}; suffix {result.reassigned_suffix} transfers to {result.destination}.",
            docket="{docket}",
        ),
        _read(
            "tray",
            (
                "How many buttons were observed in {folio}'s tray, and how many tags couldn't be read?",
                "Give me the tray totals for {folio}, not the documentary roster.",
                "For {folio}, report the tray census including unreadable tags.",
            ),
            "The tray census lists {result.buttons} buttons, {result.unreadable_tags} with unreadable tags.",
            folio="{folio}",
        ),
        _read(
            "abstract",
            (
                "What roster total was already filed for {folio}? No recalculation.",
                "Read the published abstract count for {folio}, not the tray tally.",
                "Transcribe the filed roster number for {folio} without checking it.",
            ),
            "Filed roster total: {result.filed_roster_count}.",
            folio="{folio}",
        ),
        _read(
            "entry",
            (
                "What's the exception notation for suffix {suffix} in {docket}?",
                "Read only the line for {suffix} in docket {docket}, if there is one.",
                "For {docket}, check whether its exceptions mention suffix {suffix}.",
            ),
            "Suffix {suffix}: {result.notation}.",
            docket="{docket}",
            suffix="{suffix}",
        ),
    ),
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("folio", _folio),
        ("exceptions", _exceptions),
        ("tray", _tray),
        ("abstract", _abstract),
        ("entry", _entry),
    )
}
