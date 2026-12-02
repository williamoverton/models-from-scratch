"""Reconcile exact shared-session attendance before proposing fictional service points."""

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
    rng = Random(46101)
    rules = {
        f"v{v}": (basis, cap)
        for v, (basis, cap) in enumerate(
            (
                ("elapsed", 55),
                ("participant", 70),
                ("pool", 60),
                ("pool", 80),
                ("elapsed", 65),
                ("participant", 75),
            ),
            2,
        )
    }
    sessions, logs, audits = {}, {}, {}
    keys = iter(rng.sample(range(100000, 999999), 5400))
    for index in range(1800):
        session, log, audit = (f"{prefix}{next(keys)}" for prefix in ("s", "l", "a"))
        activity = rng.choice(
            ("mending", "book sorting", "seed packing", "trail cleanup")
        )
        version = rng.choice(tuple(rules))
        length = rng.randrange(40, 81, 5)
        names = rng.sample(
            ("Uma", "Oren", "Tess", "Ida", "Cal", "Ivo"), rng.choice((2, 3))
        )
        facilitator = {
            name: (rng.randrange(0, 16, 5), length - rng.randrange(0, 16, 5))
            for name in names
        }
        signins = dict(facilitator)
        if index % 3 == 0:
            name = rng.choice(names)
            start, end = signins[name]
            signins[name] = (start + 5, end)
        sessions[session] = {
            "activity": activity,
            "duration": length,
            "log": log,
            "rule": version,
        }
        logs[log] = signins
        audits[audit] = (session, facilitator)
    return sessions, logs, rules, audits


_SESSIONS, _LOGS, _RULES, _AUDITS = _fixtures()
_AUDIT_BY_SESSION = {session: audit for audit, (session, _) in _AUDITS.items()}


def _session(session):
    return _SESSIONS[session]


def _attendance(log):
    return {"minutes_from_start": _LOGS[log]}


def _rule(version):
    basis, cap = _RULES[version]
    return {
        "basis": basis,
        "pool_cap": cap,
        "definition": "Elapsed counts the session once; participant sums attended minutes; pool caps that sum. One point per minute.",
    }


def _compare(session, log, version):
    header = _SESSIONS[session]
    if (log, version) != (header["log"], header["rule"]):
        return {"status": "wrong log or rule version"}
    audit = _AUDIT_BY_SESSION[session]
    _, facilitator = _AUDITS[audit]
    signins = _LOGS[log]
    if facilitator != signins:
        names = sorted(
            name for name in facilitator if facilitator[name] != signins[name]
        )
        return {
            "status": "disputed",
            "differences": "; ".join(
                f"{name}: facilitator {facilitator[name]}, sign-in {signins[name]}"
                for name in names
            ),
        }
    basis, cap = _RULES[version]
    elapsed = header["duration"]
    participant = sum(end - start for start, end in signins.values())
    pool = min(participant, cap)
    return {
        "status": "matched",
        "audit": audit,
        "version": version,
        "basis": basis,
        "elapsed": elapsed,
        "participant": participant,
        "pool": pool,
        "cap": cap,
    }


def _draft(audit):
    session, _ = _AUDITS[audit]
    header = _SESSIONS[session]
    report = _compare(session, header["log"], header["rule"])
    if report["status"] != "matched":
        return {"status": "blocked"}
    basis = report["basis"]
    return {
        "status": "draft only",
        "rule": report["version"],
        "basis": basis,
        "points": report[basis],
    }


def _cases(rng, count, matched=None):
    options = [
        (audit, session)
        for audit, (session, facilitator) in _AUDITS.items()
        if matched is None
        or (_LOGS[_SESSIONS[session]["log"]] == facilitator) == matched
    ]
    for _, session in rng.sample(options, count):
        header = _SESSIONS[session]
        yield {"session": session, "log": header["log"], "version": header["rule"]}


def _matched(rng, count):
    yield from _cases(rng, count, True)


def _disputed(rng, count):
    yield from _cases(rng, count, False)


_DRAFT_REQUEST = User(
    (
        "Draft the toy points receipt for {session} under its pinned rule, but only if the two attendance records agree.",
        "For {session}, verify attendance against both records and draft nonfinancial credit using the attached rule if they match.",
        "If the sign-ins and facilitator notes agree for {session}, prepare a points proposal using that session's rule. Don't post it.",
    )
)
_COMPARE_REQUEST = User(
    (
        "Compare the three credit bases for {session} using verified attendance. No draft, please.",
        "How many toy points would elapsed, participant and capped pool count for {session}? Check both attendance sources; report only.",
        "For {session}, check both records and contrast the three totals under the pinned rule version. Leave the receipt alone.",
    )
)
_HEADER = Call("session", save_as="header", session="{session}")
_CHECK = Call(
    "compare",
    save_as="check",
    session="{session}",
    log="{header.log}",
    version="{header.rule}",
)
_DISPUTE = Assistant(
    (
        "The attendance sources disagree: {check.differences} (minutes from start). I can't give verified totals or draft a receipt.",
    )
)
_P_SESSION = Parameter(("session", "session_key"))
_P_LOG = Parameter(("log", "sign_in_ref"))
_P_VERSION = Parameter(("version", "rule_revision"))

SCHEMA = Schema(
    "timebank_receipt_shared_session_credit_basis",
    (
        Tool(
            "session",
            ("read_shared_session", "session_header"),
            (
                "Read activity, duration, sign-in reference and pinned credit rule.",
                "Find the attendance file and policy version attached to a shared session.",
            ),
            (_P_SESSION,),
        ),
        Tool(
            "attendance",
            ("read_sign_ins", "attendee_windows"),
            (
                "Read participant sign-in intervals as minutes from session start.",
                "Show the raw sign-in windows without reconciling them.",
            ),
            (_P_LOG,),
        ),
        Tool(
            "rule",
            ("read_credit_rule", "points_policy_version"),
            (
                "Read the selected basis and pool cap for one exact rule version.",
                "Look up a versioned service-points policy, not a session total.",
            ),
            (_P_VERSION,),
        ),
        Tool(
            "compare",
            ("reconcile_shared_credit", "compare_attendance_and_points"),
            (
                "Compare sign-ins with facilitator notes and calculate all three bases only on agreement.",
                "Check independent attendance for a session, sign-in log and pinned rule; return an audit on agreement.",
            ),
            (_P_SESSION, _P_LOG, _P_VERSION),
        ),
        Tool(
            "draft",
            ("draft_session_credit", "prepare_points_receipt"),
            (
                "Use a matching attendance audit to draft credit under the pinned basis; do not post.",
                "Prepare a nonfinancial receipt from a verified attendance audit, without publishing it.",
            ),
            (Parameter(("audit", "verified_attendance_ref")),),
        ),
    ),
    (
        Task(
            "draft_verified",
            (
                (
                    _DRAFT_REQUEST,
                    _HEADER,
                    _CHECK,
                    Call("draft", audit="{check.audit}"),
                    Assistant(
                        (
                            "Draft only: {result.points} points on the {result.basis} basis under {result.rule}. Nothing posted.",
                        )
                    ),
                ),
            ),
            _matched,
        ),
        Task(
            "draft_disputed", ((_DRAFT_REQUEST, _HEADER, _CHECK, _DISPUTE),), _disputed
        ),
        Task(
            "compare_verified",
            (
                (
                    _COMPARE_REQUEST,
                    _HEADER,
                    _CHECK,
                    Assistant(
                        (
                            "{check.version}: elapsed {check.elapsed}, participant {check.participant}, capped pool {check.pool} (cap {check.cap}). The pinned basis is {check.basis}; no draft made.",
                        )
                    ),
                ),
            ),
            _matched,
        ),
        Task(
            "compare_disputed",
            ((_COMPARE_REQUEST, _HEADER, _CHECK, _DISPUTE),),
            _disputed,
        ),
        Task(
            "session_header",
            (
                (
                    User(
                        (
                            "Which sign-in sheet and rule are attached to {session}?",
                            "Find the pinned policy and log for shared session {session}.",
                            "Read the header for {session}; I need the log reference and exact policy version.",
                        )
                    ),
                    Call("session", session="{session}"),
                    Assistant(
                        (
                            "{result.activity}, {result.duration} minutes: sign-ins {result.log}, rule {result.rule}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_attendance",
            (
                (
                    User(
                        (
                            "Show the exact windows recorded on sign-in sheet {log}.",
                            "Read {log} as written, before reconciling with the facilitator.",
                            "Who signed in on {log}, and from what minute to what minute?",
                        )
                    ),
                    Call("attendance", log="{log}"),
                    Assistant(
                        (
                            "Minutes from start, by participant: {result.minutes_from_start}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_version",
            (
                (
                    User(
                        (
                            "What basis and pool cap does {version} specify?",
                            "Read the service-points rule {version}; don't calculate a receipt.",
                            "For exact revision {version}, which credit basis is selected and where is the pool capped?",
                        )
                    ),
                    Call("rule", version="{version}"),
                    Assistant(
                        (
                            "Selected basis: {result.basis}. Pool cap: {result.pool_cap}. {result.definition}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "session": (direct_case, _session),
    "attendance": (direct_case, _attendance),
    "rule": (direct_case, _rule),
    "compare": (direct_case, _compare),
    "draft": (direct_case, _draft),
}
