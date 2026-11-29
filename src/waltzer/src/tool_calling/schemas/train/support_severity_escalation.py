from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


TEAM_BY_SEVERITY = {
    "critical": "Incident Response",
    "high": "Tier 2",
    "medium": "Support",
    "low": "Service Desk",
}


def cases(rng, count):
    for ticket in rng.sample(range(100000, 1000000), count):
        yield {"severity": rng.choice(tuple(TEAM_BY_SEVERITY)), "ticket": f"T-{ticket}"}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments={"team": TEAM_BY_SEVERITY[case["severity"]]})


def resolve(team):
    return f"Escalated to team: {team}"


_SEVERITIES = ("critical", "high", "medium", "low")
_SEVERITY_DEFINITIONS = {
    "critical": "Core service unavailable for all users with no workaround",
    "high": "Major workflow blocked for a subset of users with no workaround",
    "medium": "Workflow impaired but a workaround is available",
    "low": "Minor inconvenience or cosmetic issue with no workflow blocked",
}
_ON_CALL = {
    ("Incident Response", "2026-08-03T09:00"): "Rin Vale",
    ("Incident Response", "2026-08-03T17:00"): "Tavi Reed",
    ("Tier 2", "2026-08-03T09:00"): "Mika Rowan",
    ("Support", "2026-08-03T17:00"): "Nori Clay",
    ("Service Desk", "2026-08-04T09:00"): "Sage Birch",
}


def severity_level_cases(rng, count):
    for index in range(count):
        if index % len(_SEVERITIES) == 0:
            levels = rng.sample(_SEVERITIES, len(_SEVERITIES))
        yield {"severity": levels[index % len(_SEVERITIES)]}


def escalation_reason_cases(rng, count):
    reasons = (
        "Checkout unavailable",
        "Reports missing recent entries",
        "Exports fail for new accounts",
        "Notifications delayed by an hour",
    )
    for _ in range(count):
        yield {
            "ticket": f"T-{rng.randrange(100000, 1000000)}",
            "reason": rng.choice(reasons),
        }


def on_call_cases(rng, count):
    for _ in range(count):
        team, shift_time = rng.choice(tuple(_ON_CALL))
        yield {"team": team, "shift_time": shift_time}


def resolve_severity_downgrade(severity):
    next_level = _SEVERITIES.index(severity) + 1
    return (
        _SEVERITIES[next_level] if next_level < len(_SEVERITIES) else "no lower level"
    )


def resolve_severity_definition(severity):
    return _SEVERITY_DEFINITIONS[severity]


def resolve_escalation_reason(ticket, reason):
    return f"{ticket} escalation reason recorded: {reason}"


def resolve_on_call(team, shift_time):
    return _ON_CALL[team, shift_time]


SCHEMA = Schema(
    id="support_escalate_by_severity",
    tools=(
        Tool(
            id="support_escalate_by_severity",
            names=(
                "escalate_to_team",
                "route_escalation",
                "record_escalation_team",
                "select_escalation_team",
                "report_escalation_team",
                "acknowledge_escalation_team",
                "submit_escalation_team",
                "confirm_escalation_team",
                "provide_escalation_team",
                "return_escalation_team",
            ),
            descriptions=(
                "Escalate to the supplied team.",
                "Route the escalation to a team.",
                "Record the selected escalation team.",
                "Report the supplied team for escalation.",
                "Acknowledge the chosen escalation team.",
                "Return the selected escalation team.",
                "Submit the team selected for escalation.",
                "Confirm the supplied escalation team.",
                "Provide the team for the escalation.",
                "Identify the team selected for escalation.",
            ),
            parameters=(Parameter(names=("team", "team_name")),),
        ),
        Tool(
            id="read_severity_definition",
            names=("read_severity_definition",),
            descriptions=(
                "Look up the impact criteria for a severity level without choosing an escalation team.",
            ),
            parameters=(Parameter(("severity",)),),
        ),
        Tool(
            id="log_escalation_reason",
            names=("log_escalation_reason",),
            descriptions=(
                "Store an escalation rationale without changing the ticket owner.",
            ),
            parameters=(Parameter(("ticket",)), Parameter(("reason",))),
        ),
        Tool(
            id="find_on_call_shift",
            names=("find_on_call_shift",),
            descriptions=(
                "Find the staff member on call for a specified team and time.",
            ),
            parameters=(Parameter(("team",)), Parameter(("shift_time",))),
        ),
        Tool(
            id="preview_severity_downgrade",
            names=("preview_severity_downgrade",),
            descriptions=(
                "Show which severity comes immediately below the supplied level.",
            ),
            parameters=(Parameter(("severity",)),),
        ),
    ),
    tasks=(
        Task(
            id="escalation",
            traces=(
                (
                    User(
                        (
                            "Escalate ticket {ticket}, a {severity} severity issue, according to this rule: critical -> Incident Response; high -> Tier 2; medium -> Support; low -> Service Desk. Select the team.",
                            "For ticket {ticket} with severity {severity}, route the escalation using critical=Incident Response, high=Tier 2, medium=Support, low=Service Desk.",
                            "Which team should receive ticket {ticket} at {severity} severity? Use critical -> Incident Response, high -> Tier 2, medium -> Support, low -> Service Desk.",
                            "Select the escalation team for {ticket}, severity {severity}: critical goes to Incident Response, high to Tier 2, medium to Support, low to Service Desk.",
                            "Route ticket {ticket} ({severity}) according to critical=Incident Response, high=Tier 2, medium=Support, low=Service Desk.",
                            "Ticket {ticket} has {severity} severity. Escalate it to the team defined by critical: Incident Response; high: Tier 2; medium: Support; low: Service Desk.",
                            "Determine the escalation team for {ticket} at severity {severity}, using critical -> Incident Response, high -> Tier 2, medium -> Support, low -> Service Desk.",
                            "Apply the severity routing rule to ticket {ticket} ({severity}): critical to Incident Response, high to Tier 2, medium to Support, low to Service Desk.",
                            "Where should ticket {ticket} be escalated for {severity} severity? The mapping is critical=Incident Response, high=Tier 2, medium=Support, low=Service Desk.",
                            "Choose a team for escalating {ticket}, severity {severity}. Critical maps to Incident Response, high to Tier 2, medium to Support, and low to Service Desk.",
                            "Escalate {ticket} at {severity} severity using this mapping: critical -> Incident Response; high -> Tier 2; medium -> Support; low -> Service Desk.",
                            "For issue {ticket} rated {severity}, select the escalation team: critical=Incident Response, high=Tier 2, medium=Support, low=Service Desk.",
                        )
                    ),
                    Call("support_escalate_by_severity"),
                    Assistant(("{result}.", "{result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="preview_severity_downgrade",
            traces=(
                (
                    User(
                        (
                            "The ticket is currently {severity}. What is one step lower on this scale: critical, high, medium, low? Do not change it.",
                            "Show the level immediately below {severity}, using critical > high > medium > low. Leave the ticket unchanged.",
                        )
                    ),
                    Call("preview_severity_downgrade"),
                    Assistant(("One step lower: {result}.", "Preview only: {result}.")),
                ),
            ),
            cases=severity_level_cases,
        ),
        Task(
            id="read_severity_definition",
            traces=(
                (
                    User(
                        (
                            "In the sample incident guide, what impact meets the {severity} severity definition?",
                            "Read the published criteria for {severity} severity. Do not choose a team or escalate.",
                        )
                    ),
                    Call("read_severity_definition"),
                    Assistant(
                        (
                            "Impact criteria: {result}.",
                            "The guide defines this level as: {result}.",
                        )
                    ),
                ),
            ),
            cases=severity_level_cases,
        ),
        Task(
            id="log_escalation_reason",
            traces=(
                (
                    User(
                        (
                            "Log “{reason}” as the escalation rationale for {ticket}. Leave ownership unchanged.",
                            "For {ticket}, save this reason for escalation: “{reason}”. Do not reroute the ticket.",
                        )
                    ),
                    Call("log_escalation_reason"),
                    Assistant(("{result}.", "Audit note: {result}.")),
                ),
            ),
            cases=escalation_reason_cases,
        ),
        Task(
            id="find_on_call_shift",
            traces=(
                (
                    User(
                        (
                            "Who is on call for {team} in the sample rota at the shift time {shift_time}?",
                            "Look up the staff member scheduled to cover {team} in the {shift_time} slot.",
                        )
                    ),
                    Call("find_on_call_shift"),
                    Assistant(
                        ("On call: {result}.", "The sample rota lists {result}.")
                    ),
                ),
            ),
            cases=on_call_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_escalate_by_severity": (prepare, resolve),
    "preview_severity_downgrade": (direct_case, resolve_severity_downgrade),
    "read_severity_definition": (direct_case, resolve_severity_definition),
    "log_escalation_reason": (direct_case, resolve_escalation_reason),
    "find_on_call_shift": (direct_case, resolve_on_call),
}
