"""Keep cast-list credits separate from dated appearance evidence."""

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


NAMES = ("Alba Lane", "Kit Ames", "Tess Mott", "Jo Hale", "Nia Park", "Lee Crane")
BRANCHES = ("principal", "understudy", "undated", "wrong_show", "conflict", "stale")


def _fixtures():
    rng = Random(68191)
    rows, index = {}, {}
    refs = rng.sample(range(0x10000, 0xFFFFF), 24 * len(BRANCHES))
    receipts = rng.sample(range(0x10000, 0xFFFFF), len(refs))
    branches = list(BRANCHES) * 24
    rng.shuffle(branches)
    for ref, serial, branch in zip(refs, receipts, branches):
        bill, receipt = f"{ref:x}", f"U{serial:x}"
        date = f"{rng.choice((2022, 2023, 2024))}-{rng.randint(1, 12):02}-{rng.randint(1, 26):02}"
        slot = rng.choice(("matinee", "evening"))
        show = f"{date} {slot}"
        role = rng.choice(("The Keeper", "Nell", "The Cook", "Mara", "Ivo"))
        principal, cover = rng.sample(NAMES, 2)
        cast = {"principal": principal, "understudy": cover}
        performer = (
            principal
            if branch == "principal"
            else cover
            if branch == "understudy"
            else rng.choice((principal, cover))
        )
        other = cover if performer == principal else principal
        insert = {
            "show": "undated" if branch == "undated" else show,
            "appeared": performer,
        }
        shift = "evening" if slot == "matinee" else "matinee"
        log = {
            "show": f"{date} {shift}" if branch == "wrong_show" else show,
            "appeared": other if branch == "conflict" else performer,
        }
        if branch in {"principal", "understudy", "stale"}:
            index[receipt] = {"appeared": other if branch == "stale" else performer}
        rows[bill] = (branch, show, role, cast, insert, log, receipt)
    return rows, index


ROWS, INDEX = _fixtures()


def _cast(bill, role):
    row = ROWS[bill]
    return row[3] if row[2] == role else {"status": "role absent"}


def _annotation(bill, role, show, source):
    row = ROWS[bill]
    return row[source] if row[1:3] == (show, role) else {"status": "no candidate"}


def _file(bill, role, show, performer):
    _, actual_show, actual_role, _, insert, log, receipt = ROWS[bill]
    evidence = {"show": show, "appeared": performer}
    if (show, role) == (actual_show, actual_role) and insert == log == evidence:
        return {"receipt": receipt}
    return {"status": "not filed"}


def _indexed(receipt):
    return INDEX.get(receipt, {"status": "not indexed"})


def _cases(rng, count, *, branch=None, indexed=False):
    pool = [
        bill
        for bill, row in ROWS.items()
        if (branch is None or row[0] == branch) and (not indexed or row[6] in INDEX)
    ]
    for bill in rng.choices(pool, k=count):
        _, show, role, _, _, _, receipt = ROWS[bill]
        yield {"bill": bill, "show": show, "role": role, "receipt": receipt}


REVIEW = User(
    (
        "Who actually played {role} at the {show} on {bill}? File only if the insert and show log agree for that exact show; check the index afterward.",
        "Reconcile the insert and stage log for {bill}, {role}, {show}. Record the appearance only if both identify the same performer at that show. Verify any filing.",
        "For {bill} at the {show}, index who appeared as {role} only with matching dated insert and log evidence, then read it back. Don't infer from cast billing.",
    )
)
ROLE_ARGS = {"bill": "{bill}", "role": "{role}"}
SHOW_ARGS = {**ROLE_ARGS, "show": "{show}"}
INSERT = Call("insert", **SHOW_ARGS, save_as="insert")
LOG = Call("log", **SHOW_ARGS, save_as="log")
REPLIES = {
    "principal": "{index.appeared} is verified as the actual performer on {show}, not merely credited.",
    "understudy": "{index.appeared} is verified as the actual performer on {show}; this is a dated appearance, not a change to cast billing.",
    "undated": "Nothing filed. The insert has no date, so it cannot establish who played {role} on {show}.",
    "wrong_show": "Nothing filed. The log is for {log.show}, not {show}.",
    "conflict": "Nothing filed: the insert names {insert.appeared}, while the log names {log.appeared} for the same show.",
    "stale": "Verification failed. The filing was for {insert.appeared}, but the index shows {index.appeared}.",
}


def _review(branch):
    steps = (REVIEW, INSERT, LOG)
    if branch in {"principal", "understudy", "stale"}:
        steps += (
            Call("file", **SHOW_ARGS, performer="{insert.appeared}", save_as="filing"),
            Call("indexed", receipt="{filing.receipt}", save_as="index"),
        )
    return Task(
        branch,
        ((*steps, Assistant((REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(name, prompts, call, reply, cases=_cases):
    return Task(name, ((User(prompts), call, Assistant((reply,))),), cases)


ROLE = (Parameter(("bill", "playbill_ref")), Parameter(("role", "part")))
SHOW = (*ROLE, Parameter(("show", "performance_slot")))
SCHEMA = Schema(
    id="playbill_index_understudy_performance_evidence",
    tools=(
        Tool(
            "cast",
            ("read_cast_list", "lookup_printed_cast"),
            (
                "Read printed principal and understudy credits.",
                "Look up billing, not actual appearances.",
            ),
            ROLE,
        ),
        Tool(
            "insert",
            ("find_cast_insert", "read_playbill_slip"),
            (
                "Read the candidate appearance insert and its show.",
                "Inspect the program slip's performer and date.",
            ),
            SHOW,
        ),
        Tool(
            "log",
            ("read_stage_log", "lookup_show_report"),
            (
                "Read the independent stage log's performer and show.",
                "Find the candidate performance report for a part.",
            ),
            SHOW,
        ),
        Tool(
            "file",
            ("file_appearance", "index_dated_cast"),
            (
                "File an actual appearance for an exact show.",
                "Record a verified performer for a specific performance.",
            ),
            (*SHOW, Parameter(("performer", "appeared_as"))),
        ),
        Tool(
            "indexed",
            ("read_appearance_index", "lookup_cast_filing"),
            (
                "Read the actual indexed performer by receipt.",
                "Look up stored appearance, independent of the write reply.",
            ),
            (Parameter(("receipt", "filing_ref")),),
        ),
    ),
    tasks=(
        *(_review(branch) for branch in BRANCHES),
        _lookup(
            "printed_credit",
            (
                "Who is billed as principal and cover for {role} in {bill}?",
                "Read the cast list for {role} on {bill}; I don't need appearances.",
                "For {bill}, give me the printed principal and understudy for {role}.",
            ),
            Call("cast", **ROLE_ARGS),
            "Printed principal: {result.principal}; understudy: {result.understudy}.",
        ),
        _lookup(
            "insert_only",
            (
                "Read the insert candidate for {role}, {bill}, {show}.",
                "For {bill} and {role}, what does the slip say for the requested {show}?",
                "Check the insert, not the log, for {role} at the {show} under {bill}.",
            ),
            INSERT,
            "The slip names {insert.appeared}; show label: {insert.show}.",
        ),
        _lookup(
            "stage_only",
            (
                "Read the stage log for {bill}, {show}, {role}, without filing.",
                "What performer and show does the log report for {role} at the requested {show} on {bill}?",
                "Find the archived stage report candidate for {show}, {bill}, {role}.",
            ),
            LOG,
            "The log names {log.appeared} at the {log.show}.",
        ),
        _lookup(
            "read_index",
            (
                "Who is indexed under appearance receipt {receipt}?",
                "Read the current appearance filing {receipt}.",
                "Check what the index exposes for cast receipt {receipt}.",
            ),
            Call("indexed", receipt="{receipt}"),
            "The indexed performer is {result.appeared}.",
            partial(_cases, indexed=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "cast": (direct_case, _cast),
    "insert": (direct_case, partial(_annotation, source=4)),
    "log": (direct_case, partial(_annotation, source=5)),
    "file": (direct_case, _file),
    "indexed": (direct_case, _indexed),
}
