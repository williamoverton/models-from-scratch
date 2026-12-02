"""Separate printed sequence from billing rank for an exact playbill edition."""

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


NAMES = ("Ina Moss", "Bo Vale", "Tess Reed", "Milo Pike", "Ada Gray", "Cal Moon")
BRANCHES = ("ranked", "tied", "no_legend", "wrong_edition", "conflict", "stale")


def _fixtures():
    rng = Random(72480)
    rows, entries = {}, {}
    refs = rng.sample(range(0x100000, 0xFFFFFF), len(BRANCHES) * 24)
    receipts = rng.sample(range(0x10000, 0xF0000), len(refs))
    modes = list(BRANCHES) * 24
    rng.shuffle(modes)
    for ref, serial, mode in zip(refs, receipts, modes):
        edition, receipt = f"{ref:x}", f"B{serial:x}"
        left, right = rng.sample(NAMES, 2)
        tied = mode == "tied" or (
            mode not in {"ranked", "tied"} and rng.choice((True, False))
        )
        joint = rng.choice(("*", "+", "#"))
        ranked = rng.choice(("1,2", "2,1"))
        marks = f"{joint} {joint}" if tied else ranked.replace(",", " ")
        ranks = "1,1" if tied else ranked
        other = ranked if tied else "1,1"
        imprint = rng.choice(
            ("matinee impression", "opening impression", "revised impression")
        )
        sequence = f"{left}; {right}"
        page = {
            "print_order": sequence,
            "marks": marks,
            "legend": "not legible"
            if mode == "no_legend"
            else f"{joint} = joint first; digits = ranks",
        }
        desk = {
            "impression": "different impression"
            if mode == "wrong_edition"
            else edition,
            "ranks": other if mode == "conflict" else ranks,
        }
        filed = (sequence, ranks) if mode in {"ranked", "tied", "stale"} else None
        if filed:
            entries[receipt] = {
                "order": sequence,
                "ranks": other if mode == "stale" else ranks,
            }
        rows[edition] = (mode, page, desk, filed, receipt, imprint)
    return rows, entries


ROWS, ENTRIES = _fixtures()


def _page(edition):
    return ROWS[edition][1]


def _desk(edition):
    return ROWS[edition][2]


def _record(edition, sequence, ranks):
    _, _, _, filed, receipt, _ = ROWS[edition]
    if (sequence, ranks) == filed:
        return {"receipt": receipt}
    return {"status": "not filed"}


def _index(receipt):
    return ENTRIES.get(receipt, {"status": "not indexed"})


def _imprint(edition):
    return {"imprint": ROWS[edition][5]}


def _cases(rng, count, *, branch=None, indexed=False):
    pool = [
        key
        for key, row in ROWS.items()
        if (branch is None or row[0] == branch) and (not indexed or row[3])
    ]
    for edition in rng.choices(pool, k=count):
        _, _, _, filed, receipt, _ = ROWS[edition]
        yield {
            "edition": edition,
            "receipt": receipt,
            "ranks": filed[1] if filed else "",
        }


REVIEW = User(
    (
        "Resolve billing for {edition}. File print order and ranks only if the legend and edition-matched desk sheet agree, then check the filing.",
        "For {edition}, keep sequence distinct from rank. Record both if the page and same-edition billing sheet support them, and verify the index.",
        "Can you settle the ranks on {edition}? File them with the printed order only with matching page and desk evidence from that edition. Read back any filing.",
    )
)
PAGE = Call("page", edition="{edition}", save_as="page")
DESK = Call("desk", edition="{edition}", save_as="desk")
REPLIES = {
    "ranked": "Filed and verified: {page.print_order}, with distinct ranks {index.ranks}.",
    "tied": "Filed and verified: {page.print_order} share first billing; that sequence is only print order.",
    "no_legend": "Nothing filed. The order is {page.print_order}, but the unreadable legend leaves rank unsupported.",
    "wrong_edition": "Nothing filed. The desk sheet is for a different impression, so it cannot corroborate {edition}.",
    "conflict": "Nothing filed. The same-edition desk ranks {desk.ranks} disagree with the page marks {page.marks} under its legend.",
    "stale": "Filing returned {filing.receipt}, but the index shows {index.ranks} instead of {ranks}. Verification failed.",
}


def _review(branch):
    steps = (REVIEW, PAGE, DESK)
    if branch in {"ranked", "tied", "stale"}:
        steps += (
            Call(
                "record",
                edition="{edition}",
                sequence="{page.print_order}",
                ranks="{desk.ranks}",
                save_as="filing",
            ),
            Call("index", receipt="{filing.receipt}", save_as="index"),
        )
    return Task(
        branch,
        ((*steps, Assistant((REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(name, prompts, call, reply, cases=_cases):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), cases)


EDITION = Parameter(("edition", "impression_ref"))
RECEIPT = Parameter(("receipt", "filing_code"))
SCHEMA = Schema(
    id="playbill_index_billing_order_tied_credits",
    tools=(
        Tool(
            "page",
            ("read_billing_page", "transcribe_nameplate"),
            (
                "Read print order, rank marks and legend.",
                "Inspect the billing typography and its key.",
            ),
            (EDITION,),
        ),
        Tool(
            "desk",
            ("read_billing_sheet", "lookup_desk_ranks"),
            (
                "Read independently issued ranks and impression.",
                "Find the desk sheet's edition and ranks in print order.",
            ),
            (EDITION,),
        ),
        Tool(
            "record",
            ("file_billing", "save_billing_credit"),
            (
                "File the printed sequence and parallel rank list.",
                "Write order and comma-separated ranks for an edition.",
            ),
            (
                EDITION,
                Parameter(("sequence", "print_order")),
                Parameter(("ranks", "rank_list")),
            ),
        ),
        Tool(
            "index",
            ("read_billing_index", "lookup_billing_filing"),
            (
                "Read indexed order and ranks by receipt.",
                "Look up what the billing index actually exposes.",
            ),
            (RECEIPT,),
        ),
        Tool(
            "imprint",
            ("read_print_imprint", "lookup_print_note"),
            ("Read the impression statement.", "Find the edition's print-run note."),
            (EDITION,),
        ),
    ),
    tasks=(
        *(_review(branch) for branch in BRANCHES),
        _lookup(
            "print_sequence",
            (
                "Read the names in printed order on {edition}, not rank.",
                "Transcribe the billing sequence in {edition}, without ranking it.",
                "Which names appear first and second on {edition} as printed?",
            ),
            PAGE,
            "Print order: {page.print_order}.",
        ),
        _lookup(
            "desk_evidence",
            (
                "Show the desk ranks and edition for {edition}.",
                "What did the billing desk record for {edition}?",
                "Pull the billing sheet for {edition}, without filing anything.",
            ),
            DESK,
            "The desk lists {desk.ranks} and identifies {desk.impression}.",
        ),
        _lookup(
            "index_readback",
            (
                "Read the billing index at {receipt}.",
                "What order and ranks are indexed under {receipt}?",
                "Look up {receipt} in the billing index, without changing it.",
            ),
            Call("index", receipt="{receipt}"),
            "Indexed: {result.order}, ranks {result.ranks}.",
            partial(_cases, indexed=True),
        ),
        _lookup(
            "impression_note",
            (
                "Read the print imprint on {edition}.",
                "Which impression is named in {edition}?",
                "Give me the edition statement from {edition}, not the billing.",
            ),
            Call("imprint", edition="{edition}"),
            "Imprint: {result.imprint}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "page": (direct_case, _page),
    "desk": (direct_case, _desk),
    "record": (direct_case, _record),
    "index": (direct_case, _index),
    "imprint": (direct_case, _imprint),
}
