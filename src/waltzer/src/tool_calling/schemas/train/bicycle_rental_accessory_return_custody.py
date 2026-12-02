"""Record custody for one named return line, not for an entire rental."""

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


LINES = ("pannier", "lock", "light set", "helmet", "rack bag", "pump")


def _build():
    rng = Random(19051)
    keys, records, receipts = [], {}, {}
    for i in range(2400):
        rental = f"{(i * 3571 + 813) % 10007:04d}"
        line, sibling = rng.sample(LINES, 2)
        tag, spare = rng.sample(range(100, 1000), 2)
        tag, spare = f"T{tag}", f"T{spare}"
        issued = rng.choice((tag, tag, spare))
        returned = rng.choice((tag, tag, spare, "none"))
        handoff = rng.choice(("intake", "intake", "counter check"))
        custody = rng.choice(("open", "open", "in custody"))
        scan = f"s{rng.getrandbits(32):08x}"
        ticket = f"c{rng.getrandbits(48):012x}"
        records[rental, line] = (tag, issued, returned, handoff, scan, custody, ticket)
        other_scan = f"s{rng.getrandbits(32):08x}"
        other_ticket = f"c{rng.getrandbits(48):012x}"
        records[rental, sibling] = (
            spare,
            spare,
            spare,
            "intake",
            other_scan,
            "open",
            other_ticket,
        )
        receipts[ticket] = (rental, line, scan)
        receipts[other_ticket] = (rental, sibling, other_scan)
        keys.append((rental, line))
    return keys, records, receipts


KEYS, RECORDS, RECEIPTS = _build()


def _manifest(rental, line):
    return {"manifest_tag": RECORDS[rental, line][0]}


def _scans(rental, line):
    _, issued, returned, handoff, scan, _, _ = RECORDS[rental, line]
    return {"issue": issued, "return": returned, "desk_event": handoff, "scan": scan}


def _ledger(rental, line):
    return {"status": RECORDS[rental, line][5]}


def _qualifies(tag, issued, returned, handoff):
    return issued == returned == tag and handoff == "intake"


def _preview(rental, line, tag, scan):
    expected, issued, returned, handoff, event, custody, ticket = RECORDS[rental, line]
    if tag != expected or scan != event:
        return {"reason": "references do not match this manifest line"}
    if issued != tag:
        return {"reason": "issue scan is for a different tag"}
    if returned == "none":
        return {"reason": "no return scan"}
    if returned != tag:
        return {"reason": "return scan is for a different tag"}
    if handoff != "intake":
        return {"reason": "counter check does not transfer custody"}
    if custody != "open":
        return {"reason": "line is already in custody"}
    return {"ticket": ticket, "reason": "cleared to record custody"}


def _record(ticket):
    rental, line, scan = RECEIPTS[ticket]
    if _preview(rental, line, RECORDS[rental, line][0], scan).get("ticket") != ticket:
        return {"status": "not recorded"}
    return {"status": "in custody", "line": line}


def _cases(rng, count, *, branch):
    pool = []
    for rental, line in KEYS:
        tag, issued, returned, handoff, _, custody, _ = RECORDS[rental, line]
        qualifies = _qualifies(tag, issued, returned, handoff)
        if branch is None or branch == (qualifies and custody == "open"):
            agrees = qualifies == (custody == "in custody")
            pool.append(
                {
                    "rental": rental,
                    "line": line,
                    "audit": "agree" if agrees else "disagree",
                    "evidence": "supports custody"
                    if qualifies
                    else "does not support custody",
                }
            )
    yield from rng.sample(pool, count)


def _task(id, prompts, calls, reply, *, branch=None):
    return Task(
        id, ((prompts, *calls, Assistant((reply,))),), partial(_cases, branch=branch)
    )


RENTAL = Parameter(("rental", "hire_ref"))
LINE = Parameter(("line", "accessory_line"))
SCOPE = {"rental": "{rental}", "line": "{line}"}
MANIFEST = Call("manifest", save_as="row", **SCOPE)
SCANS = Call("scans", save_as="events", **SCOPE)
LEDGER = Call("ledger", save_as="custody", **SCOPE)
PREVIEW = Call(
    "preview", save_as="gate", **SCOPE, tag="{row.manifest_tag}", scan="{events.scan}"
)
RECORD = User(
    (
        "For rental {rental}, record custody of the {line} only if its exact issued tag was taken into intake and the desk clears it.",
        "Mark the {line} in custody on {rental} if the issue and intake scans match its manifest and the preview permits it.",
        "Please close the custody handoff for the {line} on {rental} only if the manifest, scans and custody preview support it.",
    )
)

SCHEMA = Schema(
    "bicycle_rental_accessory_return_custody",
    (
        Tool(
            "manifest",
            ("return_manifest_line", "get_return_item"),
            (
                "Read the expected tag on a named return line.",
                "Look up an accessory's tag on the rental manifest.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "scans",
            ("line_scan_history", "read_desk_scans"),
            (
                "Read issue and return scans for one line.",
                "Show which tags the desk scanned at checkout and return.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "ledger",
            ("custody_ledger_line", "read_custody_status"),
            (
                "Read the stored custody status.",
                "Show the recorded handoff state for one accessory line.",
            ),
            (RENTAL, LINE),
        ),
        Tool(
            "preview",
            ("custody_preview", "preview_intake_record"),
            (
                "Check exact tag and scan eligibility for custody.",
                "Preview recording custody against manifest and desk evidence.",
            ),
            (
                RENTAL,
                LINE,
                Parameter(("tag", "manifest_tag")),
                Parameter(("scan", "scan_ref")),
            ),
        ),
        Tool(
            "record",
            ("record_accessory_custody", "post_intake_custody"),
            (
                "Record custody using a cleared ticket.",
                "Post one accessory handoff from its preview ticket.",
            ),
            (Parameter(("ticket", "custody_ticket")),),
        ),
    ),
    (
        _task(
            "expected_tag",
            User(
                (
                    "Which tag is listed for the {line} on {rental}?",
                    "Read the manifest tag for rental {rental}, line {line}.",
                    "What should be returned for the named line {line} on {rental}?",
                )
            ),
            (MANIFEST,),
            "The {line} manifest tag is {row.manifest_tag}.",
        ),
        _task(
            "desk_evidence",
            User(
                (
                    "What did the desk scan for the {line} on {rental}?",
                    "Give me checkout and return scan evidence for {rental}'s {line}.",
                    "Show the issue and return events for the {line} on {rental}.",
                )
            ),
            (SCANS,),
            "Issue: {events.issue}; return: {events.return}; desk event: {events.desk_event}.",
        ),
        _task(
            "stored_status",
            User(
                (
                    "Does the custody ledger show the {line} in hand for {rental}?",
                    "What's the recorded handoff state for {rental}'s {line}?",
                    "Look up custody, not scan history, for {rental}'s {line}.",
                )
            ),
            (LEDGER,),
            "The ledger shows {custody.status}.",
        ),
        _task(
            "audit",
            User(
                (
                    "Do the manifest and scans support the stored custody state of {rental}'s {line}?",
                    "Compare ledger and desk evidence for {line} on {rental}; don't change them.",
                    "Check whether recorded custody of the {line} on {rental} agrees with manifest and intake evidence.",
                )
            ),
            (LEDGER, MANIFEST, SCANS),
            "The evidence {evidence}; the ledger says {custody.status}. They {audit}.",
        ),
        _task(
            "preview_only",
            User(
                (
                    "Preview custody for the {line} on {rental}, without recording it.",
                    "Would the return desk clear the {line} on {rental} for custody? Don't post.",
                    "Check if {rental}'s {line} is eligible for custody recording; no ledger changes.",
                )
            ),
            (MANIFEST, SCANS, PREVIEW),
            "Preview: {gate.reason}. No custody change.",
        ),
        _task(
            "record_clear",
            RECORD,
            (MANIFEST, SCANS, PREVIEW, Call("record", ticket="{gate.ticket}")),
            "Recorded the {result.line} as {result.status}.",
            branch=True,
        ),
        _task(
            "record_blocked",
            RECORD,
            (MANIFEST, SCANS, PREVIEW),
            "I left custody unchanged: {gate.reason}.",
            branch=False,
        ),
        _task(
            "insufficient_instruction",
            User(
                (
                    "Take a look at the {line} return manifest for {rental}. We might mark custody later.",
                    "I only want to identify the {line} line on {rental} before deciding on custody.",
                    "Pull the expected tag for {rental}'s {line}; I'm not ready to record its handoff.",
                )
            ),
            (MANIFEST,),
            "The manifest lists {row.manifest_tag}. I didn't record custody.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("manifest", _manifest),
        ("scans", _scans),
        ("ledger", _ledger),
        ("preview", _preview),
        ("record", _record),
    )
}
