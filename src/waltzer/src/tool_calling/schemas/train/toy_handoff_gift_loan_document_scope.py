"""Resolve paper gift scope without treating a similar toy or a ledger label as proof."""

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


def _build():
    rng = Random(61582)
    deeds, slips, ledgers, cases = {}, {}, {}, []
    for docket, sheet, entry in zip(
        rng.sample(range(1000, 9999), 960),
        rng.sample(range(1000, 9999), 960),
        rng.sample(range(1000, 9999), 960),
    ):
        docket, sheet, entry = f"D{docket}", f"L{sheet}", f"R{entry}"
        style = rng.choice(("wooden engine", "felt fox", "tin bus", "sock puppet"))
        item, neighbor = (
            f"{style} {tag}" for tag in rng.sample(("red", "blue", "green", "gold"), 2)
        )
        covered = rng.choice((True, True, False))
        scope = (item, neighbor) if covered else (neighbor,)
        exceptions = tuple(toy for toy in (item, neighbor) if rng.choice((True, False)))
        status = (
            "outside scope"
            if item not in scope
            else "loan"
            if item in exceptions
            else "gift"
        )
        ledger = rng.choice(
            (status, status, "loan", "gift", "outside scope", "unrecorded")
        )
        deeds[docket] = (scope, sheet)
        slips[sheet] = exceptions
        ledgers[docket, item] = {"entry": entry, "label": ledger}
        eligible = status in ("gift", "loan") and status == ledger
        if ledger == "unrecorded":
            review = "The register has no label to corroborate the paperwork."
        elif ledger != status:
            review = f"The register says {ledger}, which differs from the paperwork."
        else:
            review = "The register agrees with the paperwork."
        cases.append(
            dict(
                docket=docket, item=item, sheet=sheet, eligible=eligible, review=review
            )
        )
        if rng.randrange(4) == 0:
            cases.append(
                dict(
                    docket=docket,
                    item=neighbor,
                    sheet=sheet,
                    eligible=False,
                    review="The register has no entry for this toy.",
                )
            )
    return deeds, slips, ledgers, cases


DEEDS, SLIPS, LEDGERS, CASES = _build()


def _deed(docket):
    scope, sheet = DEEDS[docket]
    return {"listed": "; ".join(scope), "loan_sheet": sheet}


def _loans(sheet):
    return {"excepted": "; ".join(SLIPS[sheet]) or "none"}


def _classify(docket, item, sheet):
    scope, linked = DEEDS[docket]
    if sheet != linked:
        return {"label": "wrong loan sheet"}
    return {
        "label": "outside scope"
        if item not in scope
        else "loan"
        if item in SLIPS[sheet]
        else "gift"
    }


def _ledger(docket, item):
    return LEDGERS.get((docket, item), {"entry": "none", "label": "unrecorded"})


def _file(docket, item, sheet, entry, label):
    registered = _ledger(docket, item)
    if registered["entry"] == "none":
        return {"filed": "nothing", "reason": "no register entry"}
    if (
        label not in ("gift", "loan")
        or _classify(docket, item, sheet)["label"] != label
        or registered != {"entry": entry, "label": label}
    ):
        return {"filed": "nothing"}
    return {"filed": label}


def _cases(rng, count, *, eligible=None):
    return rng.sample(
        [case for case in CASES if eligible is None or case["eligible"] == eligible],
        count,
    )


def _task(key, request, calls, reply, eligible=None):
    return Task(
        key,
        ((request, *calls, Assistant((reply,))),),
        partial(_cases, eligible=eligible),
    )


DOCKET = Parameter(("docket", "deed_ref"))
ITEM = Parameter(("item", "toy_label"))
SHEET = Parameter(("sheet", "exception_ref"))
DEED = Call("deed", docket="{docket}", save_as="deed_data")
CLASS = Call(
    "classify",
    docket="{docket}",
    item="{item}",
    sheet="{deed_data.loan_sheet}",
    save_as="status",
)
LEDGER = Call("ledger", docket="{docket}", item="{item}", save_as="register")
FILE = Call(
    "file",
    docket="{docket}",
    item="{item}",
    sheet="{deed_data.loan_sheet}",
    entry="{register.entry}",
    label="{status.label}",
)
FILE_REQUEST = User(
    (
        "File the label for {item} under {docket}, but only if the deed with its loan exceptions and the register agree it’s a gift or a loan.",
        "For {docket}, put {item} on file as gift or loan only with matching paperwork and register evidence.",
        "Verify {item} in {docket} against the gift scope, loan exceptions and separate register. File only a corroborated gift or loan.",
    )
)

SCHEMA = Schema(
    id="toy_handoff_gift_loan_document_scope",
    tools=(
        Tool(
            "deed",
            ("read_gift_deed", "show_deed_scope"),
            (
                "Read exact gift deed coverage and linked loan sheet.",
                "List deed items and the attached exception reference.",
            ),
            (DOCKET,),
        ),
        Tool(
            "loans",
            ("read_loan_slips", "list_loan_exceptions"),
            (
                "List exact items excepted as loans on one sheet.",
                "Read a loan exception sheet by reference.",
            ),
            (SHEET,),
        ),
        Tool(
            "classify",
            ("apply_handoff_terms", "classify_deed_item"),
            (
                "Apply exact deed coverage and its linked loan sheet to an item.",
                "Classify an item from a deed and its matching exception sheet.",
            ),
            (DOCKET, ITEM, SHEET),
        ),
        Tool(
            "ledger",
            ("read_transfer_register", "lookup_recorded_label"),
            (
                "Read the independently recorded label and entry ID.",
                "Find a toy’s separate register entry in the docket.",
            ),
            (DOCKET, ITEM),
        ),
        Tool(
            "file",
            ("file_verified_label", "record_confirmed_terms"),
            (
                "File a gift or loan label with matching paperwork and register evidence.",
                "Record verified terms using the deed, exception sheet and register entry.",
            ),
            (
                DOCKET,
                ITEM,
                SHEET,
                Parameter(("entry", "register_ref")),
                Parameter(("label", "classification")),
            ),
        ),
    ),
    tasks=(
        _task(
            "gift_coverage",
            User(
                (
                    "What exact toys does gift deed {docket} list?",
                    "Read the coverage list under {docket}, not the loans.",
                    "Which toys are named on deed {docket}?",
                )
            ),
            (DEED,),
            "The deed lists {deed_data.listed}.",
        ),
        _task(
            "exception_sheet",
            User(
                (
                    "Which exact toys are excepted on loan sheet {sheet}?",
                    "Read the loan list on {sheet}.",
                    "What does {sheet} explicitly reserve as loans?",
                )
            ),
            (Call("loans", sheet="{sheet}"),),
            "Loan exceptions: {result.excepted}.",
        ),
        _task(
            "register_label",
            User(
                (
                    "What label is already in the register for {item} under {docket}?",
                    "Check the separate register for {item}, docket {docket}.",
                    "Read back the logged terms for {item} in {docket}.",
                )
            ),
            (LEDGER,),
            "Register label: {register.label}; entry reference: {register.entry}.",
        ),
        _task(
            "paper_classification",
            User(
                (
                    "From the deed and exceptions alone, classify {item} in {docket}.",
                    "Is {item} a gift, a loan or outside the deed in {docket}? Use the paperwork.",
                    "Apply {docket}'s paper terms to {item}, including any linked exception.",
                )
            ),
            (DEED, CLASS),
            "Paperwork classification: {status.label}.",
        ),
        _task(
            "review_only",
            User(
                (
                    "Does the register corroborate the paperwork for {item} in {docket}? Don't file a label.",
                    "Check {item} under {docket} for agreement only; no filing.",
                    "Before I decide whether to file {item} in {docket}, compare the papers and register.",
                )
            ),
            (DEED, CLASS, LEDGER),
            "Paperwork: {status.label}. {review} Nothing filed.",
        ),
        _task(
            "file_confirmed",
            FILE_REQUEST,
            (DEED, CLASS, LEDGER, FILE),
            "Filed {item} as {result.filed}.",
            True,
        ),
        _task(
            "hold_unconfirmed",
            FILE_REQUEST,
            (DEED, CLASS, LEDGER),
            "Paperwork: {status.label}. {review} No corroborated gift or loan to file.",
            False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("deed", _deed),
        ("loans", _loans),
        ("classify", _classify),
        ("ledger", _ledger),
        ("file", _file),
    )
}
