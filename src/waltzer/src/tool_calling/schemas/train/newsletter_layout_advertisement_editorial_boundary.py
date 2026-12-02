"""Account for ad area within one scope and its explicitly granted exception."""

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


def _layout(issue, scope):
    rng = Random(f"ad-area:{issue}:{scope}")
    total = rng.choice((500, 1000)) * (2 if scope == "spread" else 1)
    cap = rng.choice((20, 25, 30)) if scope == "spread" else rng.choice((15, 20, 25))
    notice = rng.randint(10, 40)
    waiver = rng.choice(("partner", "none"))
    fixed = notice if waiver == "none" else 0
    edge = total * cap // 100
    ink = edge - fixed + rng.choice((-16, -8, 0, 5, 13, 24))
    # Two independently recorded estimates of the boundary strip.
    proof_strip = rng.choice(((0, 0), (0, 5), (2, 8), (4, 12)))
    scan_strip = rng.choice(((0, 0), (0, 4), (3, 9), (6, 15)))
    return total, cap, notice, waiver, ink, proof_strip, scan_strip


def policy(issue, scope):
    _, cap, _, _, _, _, _ = _layout(issue, scope)
    return {"inclusive_cap_pct": cap}


def exception(issue, scope):
    _, _, _, waiver, _, _, _ = _layout(issue, scope)
    return {"exclude": waiver}


def _pct(lower, upper, total):
    return f"{100 * lower / total:g}–{100 * upper / total:g}%"


def ledger(issue, scope):
    total, _, notice, _, ink, (lo, hi), _ = _layout(issue, scope)
    # The notice stays non-editorial even where policy excludes it from the ad cap.
    remaining = total - ink - notice
    return {
        "scope_area": total,
        "ad_core": ink,
        "partner": notice,
        "possible_ad_strip": f"{lo}–{hi}",
        "editorial_pct": _pct(remaining - hi, remaining - lo, total),
    }


def _account(total, cap, counted, bounds):
    lower, upper = (counted + end for end in bounds)
    relation = (
        "within"
        if upper * 100 <= cap * total
        else "over"
        if lower * 100 > cap * total
        else "straddles"
    )
    return {
        "lo": lower,
        "hi": upper,
        "total": total,
        "pct": _pct(lower, upper, total),
        "finding": relation,
    }


def fraction(issue, scope, cap, exclude):
    total, _, notice, _, ink, strip, _ = _layout(issue, scope)
    return _account(
        total, int(cap), ink + (0 if exclude == "partner" else notice), strip
    )


def scan(issue, scope, cap, exclude):
    total, _, notice, _, ink, _, strip = _layout(issue, scope)
    return _account(
        total, int(cap), ink + (0 if exclude == "partner" else notice), strip
    )


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            issue = f"E{rng.randrange(10000, 100000)}"
            scope = rng.choice(("cover", "spread"))
            cap = str(policy(issue, scope)["inclusive_cap_pct"])
            exclude = exception(issue, scope)["exclude"]
            proof = fraction(issue, scope, cap, exclude)
            scanned = scan(issue, scope, cap, exclude)
            kind = proof["finding"]
            if proof["hi"] * 100 == int(cap) * proof["total"]:
                kind = "at_cap"
            comparison = (
                "same" if proof["finding"] == scanned["finding"] else "different"
            )
            if branch is None or branch in (kind, comparison):
                yield {"issue": issue, "scope": scope}
                break


ISSUE = Parameter(("issue", "edition"))
SCOPE = Parameter(("scope", "layout_unit"))
CAP = Parameter(("cap", "max_pct"))
EXCLUDE = Parameter(("exclude", "waived_group"))
KEY = (ISSUE, SCOPE)
POLICY = Call("policy", issue="{issue}", scope="{scope}", save_as="rule")
EXCEPTION = Call("exception", issue="{issue}", scope="{scope}", save_as="grant")
ARGS = dict(
    issue="{issue}",
    scope="{scope}",
    cap="{rule.inclusive_cap_pct}",
    exclude="{grant.exclude}",
)
FRACTION = Call("fraction", **ARGS, save_as="proof")
SCAN = Call("scan", **ARGS, save_as="scan_result")
AUDIT = User(
    (
        "For {issue}'s {scope}, calculate the ad fraction range under the current cap and any recorded exception. Is it within the cap?",
        "Does {issue}'s {scope} stay within its ad limit even at the upper bound? Apply only the granted area exemption.",
        "Audit {issue}'s {scope} against its current ad budget. Give the possible share after any explicit waiver.",
    )
)
COMPARE = User(
    (
        "For {issue}'s {scope}, use its ad cap and recorded exception; corroborate the proof finding with the scanned boundary reading.",
        "Check {issue}'s {scope} against the ad rule and waiver in both proof and scan. Say whether they agree.",
        "Compare the proof and scan ad bounds for {issue}'s {scope} under the applicable limit and exemption. Do they support the same compliance finding?",
    )
)
SUMMARY = "Exclude: {grant.exclude}. Proof ad area {proof.lo}–{proof.hi} out of {proof.total} ({proof.pct}); cap {rule.inclusive_cap_pct}% inclusive. "


def audit(name, branch, answer):
    return Task(
        name,
        ((AUDIT, POLICY, EXCEPTION, FRACTION, Assistant((SUMMARY + answer,))),),
        partial(cases, branch=branch),
    )


def compare(name, branch, answer):
    return Task(
        name,
        (
            (
                COMPARE,
                POLICY,
                EXCEPTION,
                FRACTION,
                SCAN,
                Assistant(
                    (
                        SUMMARY
                        + "Scan: {scan_result.pct}. Proof {proof.finding}; scan {scan_result.finding}. "
                        + answer,
                    )
                ),
            ),
        ),
        partial(cases, branch=branch),
    )


SCHEMA = Schema(
    "newsletter_layout_advertisement_editorial_boundary",
    (
        Tool(
            "policy",
            ("read_ad_cap", "scope_ad_limit"),
            (
                "Read the scope's inclusive advertising cap.",
                "Get the current maximum ad percentage for this layout unit.",
            ),
            KEY,
        ),
        Tool(
            "exception",
            ("sponsor_waiver", "read_ad_exception"),
            (
                "Read the granted exclusion: partner notice or none.",
                "Get the policy waiver for this exact issue scope.",
            ),
            KEY,
        ),
        Tool(
            "ledger",
            ("proof_area_ledger", "layout_area_breakdown"),
            (
                "Read raw proof areas and the editorial share range.",
                "List disjoint ad, partner and editorial areas before waivers.",
            ),
            KEY,
        ),
        Tool(
            "fraction",
            ("calculate_proof_share", "assess_proof_ad_bounds"),
            (
                "Apply cap and exclusion to the proof ad area bounds.",
                "Compute the proof ad share and compare both ends to the cap.",
            ),
            (*KEY, CAP, EXCLUDE),
        ),
        Tool(
            "scan",
            ("scan_ad_bounds", "assess_scan_share"),
            (
                "Check ad share against the independent scan boundary estimate.",
                "Compare scanned ad bounds to the supplied cap and exclusion.",
            ),
            (*KEY, CAP, EXCLUDE),
        ),
    ),
    (
        Task(
            "raw_areas",
            (
                (
                    User(
                        (
                            "Give me the raw ledger and editorial share for {issue}'s {scope}, before exceptions.",
                            "How much of {issue}'s {scope} is definite ad, partner notice, or an uncertain strip? Include its possible editorial share.",
                            "Read the unadjusted area breakdown and editorial range for {issue}, scope {scope}.",
                        )
                    ),
                    Call("ledger", issue="{issue}", scope="{scope}"),
                    Assistant(
                        (
                            "Total {result.scope_area}; ad core {result.ad_core}; partner notice {result.partner}; uncertain ad strip {result.possible_ad_strip}. Editorial share: {result.editorial_pct}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "What's the current ad percentage limit for {issue}'s {scope}?",
                            "Read the cap for {issue}, scope {scope}; don't estimate any areas.",
                            "What ad ceiling applies to the {scope} in {issue}?",
                        )
                    ),
                    POLICY,
                    Assistant(
                        ("The ceiling is {rule.inclusive_cap_pct}%, inclusive.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "waiver_only",
            (
                (
                    User(
                        (
                            "Read the granted ad exception for {issue}'s {scope}.",
                            "What exclusion, if any, was granted for {issue}'s {scope}?",
                            "Check the actual waiver for {issue}, scope {scope}, without calculating the share.",
                        )
                    ),
                    EXCEPTION,
                    Assistant(("Recorded exclusion: {grant.exclude}.",)),
                ),
            ),
            cases,
        ),
        audit("within_cap", "within", "Even the upper bound is below the cap."),
        audit(
            "exact_cap",
            "at_cap",
            "The upper bound reaches the cap exactly, which is allowed.",
        ),
        audit("above_cap", "over", "Even the lower bound exceeds the cap."),
        audit(
            "crosses_cap",
            "straddles",
            "The possible range crosses the cap; the proof cannot settle it.",
        ),
        compare("findings_agree", "same", "The findings agree."),
        compare(
            "findings_disagree",
            "different",
            "The scan does not corroborate the proof finding.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("policy", policy),
        ("exception", exception),
        ("ledger", ledger),
        ("fraction", fraction),
        ("scan", scan),
    )
}
