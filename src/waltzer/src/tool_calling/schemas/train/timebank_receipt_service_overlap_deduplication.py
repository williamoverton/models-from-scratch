"""Deduplicate overlapping toy service credit only within the applicable quota and identity."""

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
    rng = Random(46104)
    rules = {
        "v2": ("hall", 40),
        "v3": ("hall", 70),
        "v4": ("yard", 45),
        "v5": ("yard", 75),
    }
    packets, sheets, audits = {}, {}, {}
    keys = iter(rng.sample(range(100000, 999999), 5400))
    for index in range(1800):
        packet, sheet, audit = (f"{prefix}{next(keys)}" for prefix in ("p", "s", "a"))
        version = rng.choice(tuple(rules))
        quota, _ = rules[version]
        other = "yard" if quota == "hall" else "hall"
        mode = index % 4
        start = rng.randrange(10, 111, 5)
        offset = rng.randrange(5, 21, 5)
        ext = rng.randrange(25, 51, 5)
        rows = {
            "A": (start, start + ext, quota, True),
            "B": (
                start + offset,
                start + offset + rng.randrange(20, 46, 5),
                quota,
                True,
            ),
            "C": (
                start + 5,
                start + rng.randrange(15, 31, 5),
                rng.choice((quota, other)),
                rng.choice((True, False)),
            ),
        }
        observed = dict(rows)
        if mode == 3:
            a, b, q, valid = observed["B"]
            observed["B"] = (a + 5, b, q, valid)
        ids = rng.sample(("kite", "fern", "oak", "loom", "sun", "reed"), 3)
        if mode == 0:
            identity = {"A": ids[0], "B": ids[0], "C": ids[2]}
        elif mode == 1:
            identity = dict(zip(rows, ids, strict=True))
        else:
            identity = {"A": ids[0], "B": None, "C": ids[2]}
        packets[packet] = (sheet, audit, version, rows)
        sheets[sheet] = (observed, identity)
        audits[audit] = packet
    return packets, sheets, rules, audits


_PACKETS, _SHEETS, _RULES, _AUDITS = _fixtures()


def _row_text(row):
    start, end, quota, valid = row
    return f"{start}–{end} {quota} {'active' if valid else 'void'}"


def _packet(packet):
    sheet, _, version, rows = _PACKETS[packet]
    return {
        "sheet": sheet,
        "rule": version,
        "entries": {key: _row_text(row) for key, row in rows.items()},
    }


def _sheet(sheet):
    rows, identity = _SHEETS[sheet]
    entries = {
        key: f"{_row_text(row)}; {identity[key] or 'activity code missing'}"
        for key, row in rows.items()
    }
    return {"observations": entries}


def _rule(version):
    quota, cap = _RULES[version]
    return {"quota": quota, "cap": cap}


def _union(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def _bounds(rows, identity):
    groups, unresolved = {}, []
    for line, interval in rows.items():
        code = identity[line]
        if code is None:
            unresolved.append(interval)
        else:
            groups.setdefault(code, []).append(interval)
    known = sum(_union(intervals) for intervals in groups.values())
    if not unresolved:
        return known, known
    # Each sheet has at most one uncoded line. It could join any known group or be distinct.
    (interval,) = unresolved
    duration = interval[1] - interval[0]
    extra = min(
        (
            _union([*intervals, interval]) - _union(intervals)
            for intervals in groups.values()
        ),
        default=duration,
    )
    return known + extra, known + duration


def _range(low, high):
    return str(low) if low == high else f"{low}–{high}"


def _compare(packet, sheet, version):
    expected_sheet, audit, pinned, rows = _PACKETS[packet]
    if (sheet, version) != (expected_sheet, pinned):
        return {"status": "wrong sheet or rule"}
    observed, identity = _SHEETS[sheet]
    differences = [
        f"{line}: receipt {_row_text(row)}, crew sheet {_row_text(observed[line])}"
        for line, row in rows.items()
        if observed[line] != row
    ]
    if differences:
        return {"status": "conflict", "differences": "; ".join(differences)}
    quota, cap = _RULES[version]
    eligible = {
        line: (start, end)
        for line, (start, end, bucket, valid) in rows.items()
        if valid and bucket == quota
    }
    low, high = _bounds(eligible, identity)
    incomplete = any(identity[line] is None for line in eligible)
    relation = (
        "B has no exact activity code"
        if incomplete
        else "A and B share an activity"
        if identity["A"] == identity["B"]
        else "A and B are separate activities"
    )
    excluded = (
        ", ".join(
            f"{line} ({'void' if not row[3] else 'other quota'})"
            for line, row in rows.items()
            if line not in eligible
        )
        or "none"
    )
    return {
        "status": "partial identity" if incomplete else "verified",
        "relation": relation,
        "quota": quota,
        "cap": cap,
        "excluded": excluded,
        "minutes": _range(low, high),
        "points": _range(min(low, cap), min(high, cap)),
        **({} if incomplete else {"audit": audit}),
    }


def _draft(audit):
    packet = _AUDITS[audit]
    sheet, _, version, _ = _PACKETS[packet]
    result = _compare(packet, sheet, version)
    if result.get("audit") != audit:
        return {"status": "blocked"}
    return {
        "status": "draft only",
        "quota": result["quota"],
        "points": result["points"],
    }


def _cases(rng, count, status=None):
    options = [
        packet
        for packet, (sheet, _, version, _) in _PACKETS.items()
        if status is None or _compare(packet, sheet, version)["status"] == status
    ]
    for packet in rng.sample(options, count):
        sheet, _, version, _ = _PACKETS[packet]
        yield {"packet": packet, "sheet": sheet, "version": version}


def _verified(rng, count):
    yield from _cases(rng, count, "verified")


def _partial(rng, count):
    yield from _cases(rng, count, "partial identity")


def _conflict(rng, count):
    yield from _cases(rng, count, "conflict")


_DRAFT = User(
    (
        "Reconcile {packet} and draft points under its pinned quota rule only if the entries and exact activity identities are verified.",
        "For {packet}, compare the two records and deduplicate overlaps. Prepare a draft only if the activity codes are complete and the records agree; don't post.",
        "Draft a nonfinancial quota receipt for {packet} if both records agree and each eligible activity has an exact code. Otherwise tell me why not.",
    )
)
_ESTIMATE = User(
    (
        "What is the defensible quota total for {packet} after reconciling sources and deduplicating overlap? Report a range if needed; no draft.",
        "Use the pinned quota on {packet}. Verify the records and report exact or bounded minutes and toy points, without preparing a receipt.",
        "Check {packet} for double-counted time. Tell me how much qualifies under its own quota, even if you can only give bounds.",
    )
)
_READ = Call("packet", save_as="header", packet="{packet}")
_COMPARE = Call(
    "compare",
    save_as="check",
    packet="{packet}",
    sheet="{header.sheet}",
    version="{header.rule}",
)
_SUMMARY = "{check.relation}. Excluded: {check.excluded}. {check.quota} quota: {check.minutes} eligible minutes, {check.points} points after cap {check.cap}."
_DISPUTE = Assistant(
    ("The sources disagree ({check.differences}). No verified quota total or draft.",)
)
_P_PACKET = Parameter(("packet", "receipt_set"))
_P_SHEET = Parameter(("sheet", "crew_log_ref"))
_P_VERSION = Parameter(("version", "quota_rule_revision"))

SCHEMA = Schema(
    "timebank_receipt_service_overlap_deduplication",
    (
        Tool(
            "packet",
            ("read_service_entries", "receipt_overlap_packet"),
            (
                "Read receipt intervals, quota tags, crew sheet reference and pinned rule.",
                "Find the recorded entries and linked evidence for a service receipt set.",
            ),
            (_P_PACKET,),
        ),
        Tool(
            "sheet",
            ("read_crew_observations", "activity_code_sheet"),
            (
                "Show independently recorded intervals and any exact activity codes.",
                "Read raw crew observations, including where activity identity is missing.",
            ),
            (_P_SHEET,),
        ),
        Tool(
            "rule",
            ("read_quota_rule", "service_quota_version"),
            (
                "Read the applicable quota and points cap in an exact revision.",
                "Look up which bucket a quota rule counts and where it caps points.",
            ),
            (_P_VERSION,),
        ),
        Tool(
            "compare",
            ("reconcile_service_overlap", "compute_deduped_quota"),
            (
                "Cross-check receipt entries against the crew sheet; count pinned quota with exact or bounded overlap.",
                "Verify the linked evidence and rule, then union shared activity time and bound uncertain identities.",
            ),
            (_P_PACKET, _P_SHEET, _P_VERSION),
        ),
        Tool(
            "draft",
            ("draft_quota_receipt", "preview_service_points"),
            (
                "Create an unsaved points draft from an exact, verified overlap audit.",
                "Preview a quota receipt using a verified audit key; never post points.",
            ),
            (Parameter(("audit", "verified_overlap_ref")),),
        ),
    ),
    (
        Task(
            "draft_verified",
            (
                (
                    _DRAFT,
                    _READ,
                    _COMPARE,
                    Call("draft", audit="{check.audit}"),
                    Assistant(
                        (
                            _SUMMARY
                            + " Draft: {result.points} points for {result.quota}; nothing posted.",
                        )
                    ),
                ),
            ),
            _verified,
        ),
        Task(
            "draft_partial",
            (
                (
                    _DRAFT,
                    _READ,
                    _COMPARE,
                    Assistant(
                        (
                            _SUMMARY
                            + " I need B's exact code before drafting, even if the cap fixes the points.",
                        )
                    ),
                ),
            ),
            _partial,
        ),
        Task("draft_disputed", ((_DRAFT, _READ, _COMPARE, _DISPUTE),), _conflict),
        Task(
            "report_quota",
            ((_ESTIMATE, _READ, _COMPARE, Assistant((_SUMMARY + " No draft made.",))),),
            _verified,
        ),
        Task(
            "report_partial",
            ((_ESTIMATE, _READ, _COMPARE, Assistant((_SUMMARY + " No draft made.",))),),
            _partial,
        ),
        Task("report_disputed", ((_ESTIMATE, _READ, _COMPARE, _DISPUTE),), _conflict),
        Task(
            "packet_entries",
            (
                (
                    User(
                        (
                            "Which intervals and quota tags are on {packet}?",
                            "Read {packet} as recorded; don't reconcile overlaps yet.",
                            "Show the entries in {packet} and tell me which evidence and rule it links to.",
                        )
                    ),
                    _READ,
                    Assistant(
                        (
                            "{header.entries}. Crew sheet {header.sheet}; rule {header.rule}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "crew_observations",
            (
                (
                    User(
                        (
                            "Which exact activity codes and intervals does crew sheet {sheet} show?",
                            "Read {sheet} on its own; I want the crew's original observations.",
                            "Show the raw entries and codes on crew sheet {sheet}, not their quota total.",
                        )
                    ),
                    Call("sheet", sheet="{sheet}"),
                    Assistant(("Crew evidence: {result.observations}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "quota_rule",
            (
                (
                    User(
                        (
                            "What quota and points cap does {version} use?",
                            "Which bucket is counted under rule {version}, and what is its cap?",
                            "Read exact quota rule {version}. No receipt calculation needed.",
                        )
                    ),
                    Call("rule", version="{version}"),
                    Assistant(
                        (
                            "Rule {version} counts only active entries in {result.quota}, capped at {result.cap} points.",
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
    "packet": (direct_case, _packet),
    "sheet": (direct_case, _sheet),
    "rule": (direct_case, _rule),
    "compare": (direct_case, _compare),
    "draft": (direct_case, _draft),
}
