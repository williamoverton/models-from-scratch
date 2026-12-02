"""Compare a renewal request with the current household before changing it."""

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


def _ref(value):
    return f"{value:08x}"


def roster(plot):
    rng = Random(f"household:{plot}")
    lead, co, member = (_ref(n) for n in rng.sample(range(2**32), 3))
    return {
        "lead": lead,
        "lead_eligibility": rng.choice(("eligible", "eligible", "lapsed")),
        "co": co,
        "co_eligibility": rng.choice(("eligible", "eligible", "lapsed")),
        "member": member,
    }


def request(request_id):
    rng = Random(f"intake:{request_id}")
    plot = _ref(rng.getrandbits(32))
    current = roster(plot)
    newcomers = rng.sample(range(2**32), 5)
    new_steward, new_member = [
        ref for n in newcomers if (ref := _ref(n)) not in current.values()
    ][:2]
    return {
        "plot": plot,
        "steward": rng.choice((current["lead"], current["co"], new_steward)),
        "member": rng.choice((current["member"], new_member, new_member)),
        "clearance": rng.choice(("cleared", "cleared", "pending")),
    }


def policy(plot):
    rng = Random(f"renewal-policy:{plot}")
    return {
        "steward": "retain an eligible current steward",
        "new_member": rng.choice(
            ("clearance required", "clearance required", "staff review")
        ),
    }


def _assessment(plot, intake):
    if plot != intake["plot"]:
        return "wrong_plot"
    current = roster(plot)
    retained = any(
        intake["steward"] == current[role]
        and current[f"{role}_eligibility"] == "eligible"
        for role in ("lead", "co")
    )
    if not retained:
        return "no_survivor"
    if intake["member"] != current["member"]:
        if policy(plot)["new_member"] == "staff review":
            return "staff_review"
        if intake["clearance"] != "cleared":
            return "pending_clearance"
    return "ready"


def renew(plot, request_id):
    intake = request(request_id)
    if _assessment(plot, intake) != "ready":
        return {"status": "refused"}
    return {
        "status": "renewed",
        "steward": intake["steward"],
        "member": intake["member"],
    }


def filed(request_id):
    intake = request(request_id)
    current = roster(intake["plot"])
    rng = Random(f"filed-renewal:{request_id}")
    return {
        "plot": intake["plot"],
        "steward": rng.choice((intake["steward"], current["co"])),
        "member": rng.choice((intake["member"], current["member"])),
    }


_BLOCKED_PREVIEWS = ("no_survivor", "wrong_plot", "staff_review", "pending_clearance")


def _cases(branch):
    def cases(rng, count):
        seen = set()
        while len(seen) < count:
            ref = _ref(rng.getrandbits(32))
            intake = request(ref)
            plot = intake["plot"]
            other_plot = _ref(rng.getrandbits(32))
            if plot == other_plot:
                continue
            if rng.randrange(4) == 0:
                plot = other_plot
            outcome = _assessment(plot, intake)
            if branch.startswith("audit_"):
                recorded = filed(ref)
                same = all(
                    recorded[key] == intake[key]
                    for key in ("plot", "steward", "member")
                )
                if same != (branch == "audit_match"):
                    continue
            elif branch == "preview_blocked":
                if outcome != _BLOCKED_PREVIEWS[len(seen) % len(_BLOCKED_PREVIEWS)]:
                    continue
            elif branch != "incomplete" and outcome != branch.removeprefix("preview_"):
                continue
            visible_ref = plot if branch == "incomplete" else ref
            if visible_ref not in seen:
                seen.add(visible_ref)
                fields = {"plot": plot, "request_id": ref}
                if branch == "preview_blocked":
                    if outcome == "wrong_plot":
                        result = (
                            f"This request belongs to {intake['plot']}, not {plot}."
                        )
                    elif outcome == "no_survivor":
                        result = f"This needs review: {intake['steward']} is not an eligible continuing steward."
                    elif outcome == "staff_review":
                        result = f"New member {intake['member']} needs staff review under this plot's rules."
                    else:
                        result = f"New member {intake['member']}'s clearance is still pending."
                    fields["preview_result"] = result
                yield fields

    return cases


_APPLY = User(
    (
        "Renew plot {plot} with household request {request_id} if it matches the plot and meets policy. Otherwise leave it alone.",
        "Go ahead with renewal {request_id} for {plot}, but only if the household change qualifies without staff review.",
        "Please apply request {request_id} to renew {plot} after checking the current household, plot and renewal rules.",
    )
)
_PREVIEW = User(
    (
        "Would household request {request_id} qualify for renewal on {plot}? Preview only.",
        "Check {request_id} against the roster and renewal rules on {plot}, without renewing anything.",
        "Dry run renewal of {plot} with household request {request_id}. Don't apply it.",
    )
)
_AUDIT = User(
    (
        "Compare filed renewal {request_id} with its intake request. Did the household carry over correctly?",
        "Check the recorded household for renewal {request_id} against the requested steward and member.",
        "Audit renewal {request_id}: do the filed and requested households agree? No edits.",
    )
)
_REQUEST = Call("request", save_as="intake", request_id="{request_id}")
_ROSTER = Call("roster", save_as="current", plot="{plot}")
_RULES = Call("policy", save_as="rules", plot="{plot}")
_FILED = Call("filed", save_as="recorded", request_id="{request_id}")


def _task(branch, prompt, steps, answer):
    return Task(branch, ((prompt, *steps, Assistant((answer,))),), _cases(branch))


SCHEMA = Schema(
    "garden_plot_renewal_household_change",
    (
        Tool(
            "request",
            ("get_renewal_request", "read_household_intake"),
            (
                "Read a request's plot and proposed household.",
                "Read the requested steward, member and member clearance.",
            ),
            (Parameter(("request_id", "renewal_ref")),),
        ),
        Tool(
            "roster",
            ("current_plot_household", "get_renewal_roster"),
            (
                "Read current household members and steward eligibility.",
                "Get the current plot roster, including active and lapsed stewards.",
            ),
            (Parameter(("plot", "plot_code")),),
        ),
        Tool(
            "policy",
            ("read_renewal_policy", "household_change_rules"),
            (
                "Read plot renewal requirements for retained stewards and new members.",
                "Check how this plot handles household changes at renewal.",
            ),
            (Parameter(("plot", "plot_id")),),
        ),
        Tool(
            "renew",
            ("apply_household_renewal", "renew_plot_household"),
            (
                "Renew the given plot using a qualifying household request.",
                "Apply an eligible household request to renew the specified plot.",
            ),
            (Parameter(("plot", "plot_id")), Parameter(("request_id", "renewal_ref"))),
        ),
        Tool(
            "filed",
            ("read_filed_renewal", "get_renewal_register"),
            (
                "Read the household actually filed in the renewal register.",
                "Look up the posted renewal independently of intake.",
            ),
            (Parameter(("request_id", "renewal_ref")),),
        ),
    ),
    (
        _task(
            "ready",
            _APPLY,
            (
                _REQUEST,
                _ROSTER,
                _RULES,
                Call(
                    "renew",
                    save_as="receipt",
                    plot="{intake.plot}",
                    request_id="{request_id}",
                ),
            ),
            "Renewed {plot} with steward {receipt.steward} and member {receipt.member}.",
        ),
        _task(
            "wrong_plot",
            _APPLY,
            (_REQUEST,),
            "That request belongs to {intake.plot}, not {plot}. I didn't renew either plot.",
        ),
        _task(
            "no_survivor",
            _APPLY,
            (_REQUEST, _ROSTER, _RULES),
            "Requested steward {intake.steward} doesn't retain an eligible current steward. This needs review; nothing was renewed.",
        ),
        _task(
            "staff_review",
            _APPLY,
            (_REQUEST, _ROSTER, _RULES),
            "New member {intake.member} needs staff review under this plot's rules. I didn't renew it.",
        ),
        _task(
            "pending_clearance",
            _APPLY,
            (_REQUEST, _ROSTER, _RULES),
            "New member {intake.member}'s clearance is still pending. I didn't renew the plot.",
        ),
        _task(
            "preview_ready",
            _PREVIEW,
            (_REQUEST, _ROSTER, _RULES),
            "This qualifies: the request retains eligible steward {intake.steward} and meets the member rule. No renewal was applied.",
        ),
        _task(
            "preview_blocked",
            _PREVIEW,
            (_REQUEST, _ROSTER, _RULES),
            "{preview_result} No renewal was applied.",
        ),
        _task(
            "audit_match",
            _AUDIT,
            (_FILED, _REQUEST),
            "The filed renewal matches: plot {recorded.plot}, steward {recorded.steward}, member {recorded.member}.",
        ),
        _task(
            "audit_mismatch",
            _AUDIT,
            (_FILED, _REQUEST),
            "The household differs. Filed: steward {recorded.steward}, member {recorded.member}; requested: steward {intake.steward}, member {intake.member}.",
        ),
        _task(
            "incomplete",
            User(
                (
                    "Our household is changing on plot {plot}. Can you help with renewal?",
                    "I might need to update who's on {plot} at renewal. What's on file now?",
                    "We're planning a household change for {plot}, but haven't settled the new roster.",
                )
            ),
            (Call("roster", save_as="current", plot="{plot}"),),
            "Stewards on file: {current.lead} and {current.co}; member: {current.member}. I'll need the proposed household and approval before renewing.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "request": (direct_case, request),
    "roster": (direct_case, roster),
    "policy": (direct_case, policy),
    "renew": (direct_case, renew),
    "filed": (direct_case, filed),
}
