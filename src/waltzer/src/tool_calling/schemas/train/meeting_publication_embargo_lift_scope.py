"""Stage release of fictional public attachments in a local preview ledger only."""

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


STATES = ("both", "one", "neither", "unconfirmed")
MATERIALS = (
    "Garden map",
    "Art walk flyer",
    "Market hours",
    "Studio schedule",
    "Park path diagram",
    "Trail notice",
    "Library poster",
    "Festival timetable",
)


def _time(minute):
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _lift_reached(lift, as_of):
    status, minute = lift
    return status == "signed" and minute <= as_of


def _allowed(embargo, lift, as_of):
    return embargo <= as_of or _lift_reached(lift, as_of)


def _conditions(rng, now, eligible):
    # Eligibility can come from expiry, an effective signed lift, or both.
    while True:
        deadline = now + rng.randrange(-40, 41)
        status = rng.choice(("signed", "signed", "draft", "none"))
        minute = now + rng.randrange(-40, 41)
        lift = (status, minute)
        if _allowed(deadline, lift, now) == eligible:
            return deadline, lift


def _fixtures():
    rng = Random(78031)
    states = list(STATES) * 192
    rng.shuffle(states)
    ids = iter(rng.sample(range(0x10000, 0x100000), 7 * len(states)))
    records, receipts = {}, {}
    pools = {state: [] for state in STATES}
    for state in states:
        meeting, a, b, sibling = (f"{next(ids):x}" for _ in range(4))
        now = rng.randrange(540, 1030)
        permission = [state != "neither", state in ("both", "unconfirmed")]
        rng.shuffle(permission)
        embargoes, lifts = {}, {}
        for ref, eligible in zip(
            (a, b, sibling), (*permission, rng.choice((True, False)))
        ):
            embargoes[ref], lifts[ref] = _conditions(rng, now, eligible)
        scope = (a, b)
        requested = tuple(
            ref for ref in scope if _allowed(embargoes[ref], lifts[ref], now)
        )
        delayed = rng.choice(requested) if state == "unconfirmed" else ""
        # Only authorized subsets have receipts. The independent ledger can lag on one file.
        batches = {}
        for subset in ((a,), (b,), tuple(sorted(scope))):
            batch = f"{next(ids):x}"
            batches[subset] = batch
            receipts[batch] = (meeting, tuple(ref for ref in subset if ref != delayed))
        # Both registers list the sibling, but their row orders carry no scope information.
        embargoes = dict(rng.sample(tuple(embargoes.items()), len(embargoes)))
        lifts = dict(rng.sample(tuple(lifts.items()), len(lifts)))
        records[meeting] = dict(
            a=a,
            b=b,
            batches=batches,
            as_of=_time(now),
            embargoes=embargoes,
            lifts=lifts,
            requested=requested,
            delayed=delayed,
            materials=dict(zip((*scope, sibling), rng.sample(MATERIALS, 3))),
        )
        pools[state].append(meeting)
    return records, receipts, pools


RECORDS, RECEIPTS, POOLS = _fixtures()


def _cases(rng, count, *, state=None):
    for meeting in rng.sample(POOLS[state] if state else tuple(RECORDS), count):
        row = RECORDS[meeting]
        requested = row["requested"]
        held = next((ref for ref in (row["a"], row["b"]) if ref not in requested), "")
        yield {
            "meeting": meeting,
            "a": row["a"],
            "b": row["b"],
            "as_of": row["as_of"],
            "eligible_ids": ",".join(requested),
            "held": held,
            "delayed": row["delayed"],
        }


def _embargoes(meeting):
    return "; ".join(
        f"{ref}: {_time(minute)}"
        for ref, minute in RECORDS[meeting]["embargoes"].items()
    )


def _lifts(meeting):
    return "; ".join(
        f"{ref}: {status}" + (f" {_time(minute)}" if status != "none" else "")
        for ref, (status, minute) in RECORDS[meeting]["lifts"].items()
    )


def _stage(meeting, attachments, as_of):
    row = RECORDS[meeting]
    ids = tuple(sorted(attachments.split(",")))
    hour, minute = map(int, as_of.split(":"))
    now = hour * 60 + minute
    if ids not in row["batches"] or any(
        not _allowed(row["embargoes"][ref], row["lifts"][ref], now) for ref in ids
    ):
        return {"status": "rejected"}
    return {"ack": attachments, "batch": row["batches"][ids]}


def _ledger(meeting, batch):
    owner, refs = RECEIPTS[batch]
    return (
        {"visible": ",".join(refs) or "none"}
        if owner == meeting
        else "Batch is for another meeting."
    )


def _catalog(meeting):
    return "; ".join(
        f"{ref}: {title}" for ref, title in RECORDS[meeting]["materials"].items()
    )


RELEASE = User(
    (
        "For {meeting}, at {as_of} UTC on the embargo day, stage only {a} and {b} if individually clear. Verify the preview ledger; don't publish externally.",
        "At {as_of} UTC on the embargo day, I authorize a simulated release for {a} and {b} only ({meeting}). Leave any held file out and check the ledger.",
        "Check {a} and {b} in {meeting} as of {as_of} UTC on the embargo day. Put just the cleared ones in the local release preview and confirm what's visible.",
    )
)
FINDINGS = {
    "both": "The preview ledger confirms {ledger.visible}; it matches the acknowledgement. No other attachment was staged.",
    "one": "{held} is still under embargo. The ledger confirms only {ledger.visible}, matching the acknowledgement.",
    "neither": "Neither {a} nor {b} is clear at {as_of} UTC. I didn't stage a release.",
    "unconfirmed": "The writer acknowledged {write.ack}, but the preview ledger shows only {ledger.visible}. I can't confirm {delayed}; nothing was published externally.",
}


def _release(state):
    calls = (
        Call("embargoes", meeting="{meeting}", save_as="terms"),
        Call("lifts", meeting="{meeting}", save_as="lifts"),
    )
    if state != "neither":
        calls += (
            Call(
                "stage",
                meeting="{meeting}",
                attachments="{eligible_ids}",
                as_of="{as_of}",
                save_as="write",
            ),
            Call(
                "ledger", meeting="{meeting}", batch="{write.batch}", save_as="ledger"
            ),
        )
    return Task(
        f"scoped_release_{state}",
        ((RELEASE, *calls, Assistant((FINDINGS[state],))),),
        partial(_cases, state=state),
    )


def _read(tool, prompts, reply):
    return Task(
        f"inspect_{tool}",
        ((User(prompts), Call(tool, meeting="{meeting}"), Assistant((reply,))),),
        _cases,
    )


MEETING = Parameter(("meeting", "meeting_id"))
SCHEMA = Schema(
    "meeting_publication_embargo_lift_scope",
    (
        Tool(
            "embargoes",
            ("attachment_embargo_times", "read_publication_holds"),
            (
                "Read each attachment's UTC embargo expiry on the embargo day.",
                "Look up per-file hold deadlines, in UTC.",
            ),
            (MEETING,),
        ),
        Tool(
            "lifts",
            ("embargo_lift_register", "read_attachment_lifts"),
            (
                "Read each file's lift status and UTC effective time; only signed lifts count.",
                "Find signed or draft early lifts by exact attachment ID, on the embargo day (UTC).",
            ),
            (MEETING,),
        ),
        Tool(
            "stage",
            ("stage_preview_release", "simulate_attachment_release"),
            (
                "Stage comma-separated attachment IDs locally at a UTC cutoff.",
                "Submit exact file IDs to the local preview only, comma separated.",
            ),
            (
                MEETING,
                Parameter(("attachments", "attachment_ids")),
                Parameter(("as_of", "utc_cutoff")),
            ),
        ),
        Tool(
            "ledger",
            ("preview_release_ledger", "inspect_staged_batch"),
            (
                "Read independently observed attachment IDs for a preview batch.",
                "Inspect which files are visible in the local release batch.",
            ),
            (MEETING, Parameter(("batch", "batch_id"))),
        ),
        Tool(
            "catalog",
            ("public_attachment_catalog", "get_public_file_titles"),
            (
                "List titles of the meeting's fictional public-ready attachments.",
                "Read the meeting's public attachment names by ID.",
            ),
            (MEETING,),
        ),
    ),
    (
        *(_release(state) for state in STATES),
        _read(
            "embargoes",
            (
                "What are the baseline UTC embargo times for {meeting}? Ignore lifts.",
                "Read only the scheduled embargo expiries for {meeting}.",
                "List original hold deadlines for {meeting}; don't stage anything.",
            ),
            "Baseline UTC expiries by attachment: {result}.",
        ),
        _read(
            "lifts",
            (
                "What lift records are on file for {meeting}? Don't release anything.",
                "Read the early-lift register for {meeting}, including drafts.",
                "Show the per-file lift status and effective time for {meeting}.",
            ),
            "Lift register (UTC): {result}.",
        ),
        _read(
            "catalog",
            (
                "Which public-ready files are listed for {meeting}? Just titles and IDs.",
                "Read the public attachment names in {meeting}; no release check.",
                "What's in the public attachment catalog for {meeting}?",
            ),
            "Public attachments by ID: {result}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "embargoes": (direct_case, _embargoes),
    "lifts": (direct_case, _lifts),
    "stage": (direct_case, _stage),
    "ledger": (direct_case, _ledger),
    "catalog": (direct_case, _catalog),
}
