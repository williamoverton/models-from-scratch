"""Attribute documented gutter visit work without inferring completion from a booking."""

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


SECTIONS = ("front", "rear", "porch", "garage", "courtyard", "annex")


def _records():
    rng = Random(78338)
    for number in rng.sample(range(10000, 99999), 900):
        booked = tuple(rng.sample(SECTIONS, rng.randint(2, 4)))
        done = tuple(section for section in booked if rng.random() < 0.62)
        named_closeout = rng.random() < 0.76 and bool(done)
        report = (
            "signed, sections named"
            if named_closeout
            else rng.choice(
                (
                    "signed, no sections named",
                    "attendance only",
                    "closeout not received",
                )
            )
        )
        prior = tuple(section for section in booked if rng.random() < 0.23)
        witness = tuple(
            section for section in booked if (section in done) != (rng.random() < 0.19)
        )
        yield (
            f"V{number}",
            (booked, done if named_closeout else (), report, prior, witness),
        )


VISITS = dict(_records())


def _list(sections):
    return ", ".join(sections) or "none"


def _booking(visit):
    return {"booked": _list(VISITS[visit][0])}


def _closeout(visit):
    _, sections, report, _, _ = VISITS[visit]
    return {"report": report, "confirmed": _list(sections)}


def _ledger(visit):
    return {"credited": _list(VISITS[visit][3])}


def _attribute(visit, sections):
    _, confirmed, _, prior, _ = VISITS[visit]
    supplied = tuple(sections.split(", "))
    if not confirmed or set(supplied) != set(confirmed):
        return {"status": "not recorded: unsupported scope"}
    credited = tuple(dict.fromkeys((*prior, *supplied)))
    return {"now_credited": _list(credited)}


def _compare(visit, caretaker_sections):
    _, confirmed, report, _, _ = VISITS[visit]
    if not confirmed:
        return {"finding": f"The closeout has no section-level evidence ({report})."}
    seen = (
        set() if caretaker_sections == "none" else set(caretaker_sections.split(", "))
    )
    missing = tuple(section for section in confirmed if section not in seen)
    extra = tuple(
        section for section in SECTIONS if section in seen and section not in confirmed
    )
    if not missing and not extra:
        return {"finding": "The two records agree on the completed sections."}
    return {
        "finding": f"The records differ. Closeout only: {_list(missing)}; caretaker only: {_list(extra)}."
    }


def _cases(rng, count, documented=None):
    refs = [
        visit
        for visit, record in VISITS.items()
        if documented is None or bool(record[1]) == documented
    ]
    for visit in rng.sample(refs, count):
        yield {"visit": visit, "caretaker_sections": _list(VISITS[visit][4])}


def _supported(rng, count):
    return _cases(rng, count, True)


def _unsupported(rng, count):
    return _cases(rng, count, False)


VISIT = Parameter(("visit", "visit_ref"))
CLOSEOUT = Call("closeout", save_as="report", visit="{visit}")
ATTRIBUTE = User(
    (
        "For {visit}, give completion credit only to the gutter sections named as done in the signed visit report. If none are named, leave the ledger alone.",
        "Record the signed closeout's confirmed sections for {visit}, without filling in the rest from the booking. No entry if the closeout doesn't support one.",
        "Update the records for {visit} only where the signed report identifies completed sections. If it doesn't name them, don't update anything.",
    )
)

SCHEMA = Schema(
    "home_roof_gutter_visit_record_scope",
    (
        Tool(
            "booking",
            ("read_booked_gutter_scope", "visit_appointment_scope"),
            (
                "Read the planned section list for a visit, not proof it was done.",
                "Get the gutter sections on the appointment.",
            ),
            (VISIT,),
        ),
        Tool(
            "closeout",
            ("read_visit_closeout", "contractor_section_report"),
            (
                "Read signed completion evidence and its named sections.",
                "Get the visit report status and sections confirmed as done.",
            ),
            (VISIT,),
        ),
        Tool(
            "ledger",
            ("read_visit_credit", "filed_completion_sections"),
            (
                "Read section credit already filed for a visit.",
                "Show the current completion ledger without changing it.",
            ),
            (VISIT,),
        ),
        Tool(
            "attribute",
            ("file_section_completion", "credit_visit_sections"),
            (
                "Add credit for sections confirmed by the signed report; preserve prior entries.",
                "Record the named completed sections for this visit only.",
            ),
            (VISIT, Parameter(("sections", "confirmed_areas"))),
        ),
        Tool(
            "compare",
            ("compare_caretaker_record", "check_visit_scope_evidence"),
            (
                "Compare an independent caretaker list against the contractor closeout.",
                "Check whether the two records support the same section scope.",
            ),
            (VISIT, Parameter(("caretaker_sections", "independent_scope"))),
        ),
    ),
    (
        Task(
            "booked_scope",
            (
                (
                    User(
                        (
                            "Which gutter sections were booked for {visit}? I'm asking about the appointment, not completion.",
                            "What work areas were on the booking for {visit}?",
                            "Read the planned section list for {visit}; don't infer what got done.",
                        )
                    ),
                    Call("booking", visit="{visit}"),
                    Assistant(
                        (
                            "Booked sections: {result.booked}. That's the planned scope only.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_report",
            (
                (
                    User(
                        (
                            "What does the contractor closeout for {visit} actually confirm? Don't file anything.",
                            "Read the signed report status and named completion for {visit}, not the ledger.",
                            "Check the closeout record for {visit}. Which sections, if any, did it name as done?",
                        )
                    ),
                    CLOSEOUT,
                    Assistant(
                        (
                            "Closeout: {report.report}. Confirmed sections: {report.confirmed}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_filed_credit",
            (
                (
                    User(
                        (
                            "Which sections already have completion credit filed under {visit}?",
                            "Show what's currently credited to {visit}, not what was booked.",
                            "Read the existing ledger for {visit} as-is.",
                        )
                    ),
                    Call("ledger", visit="{visit}"),
                    Assistant(("Already credited to {visit}: {result.credited}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "file_documented_sections",
            (
                (
                    ATTRIBUTE,
                    CLOSEOUT,
                    Call("attribute", visit="{visit}", sections="{report.confirmed}"),
                    Assistant(
                        (
                            "I recorded the signed report's sections: {report.confirmed}. Total credited now: {result.now_credited}.",
                        )
                    ),
                ),
            ),
            _supported,
        ),
        Task(
            "hold_unattributed_scope",
            (
                (
                    ATTRIBUTE,
                    CLOSEOUT,
                    Assistant(
                        (
                            "Closeout: {report.report}. No completed section is identified, so I left the ledger unchanged.",
                        )
                    ),
                ),
            ),
            _unsupported,
        ),
        Task(
            "verify_independent_scope",
            (
                (
                    User(
                        (
                            "For {visit}, the caretaker independently logged these as done: {caretaker_sections}. Compare with the closeout, no edits.",
                            "The separate caretaker list for {visit} reads '{caretaker_sections}'. Does the contractor's closeout support the same sections?",
                            "Check the caretaker's completion list for {visit} ({caretaker_sections}) against the contractor report. Keep both records.",
                        )
                    ),
                    Call(
                        "compare",
                        visit="{visit}",
                        caretaker_sections="{caretaker_sections}",
                    ),
                    Assistant(("{result.finding} I left both records unchanged.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "booking": (direct_case, _booking),
    "closeout": (direct_case, _closeout),
    "ledger": (direct_case, _ledger),
    "attribute": (direct_case, _attribute),
    "compare": (direct_case, _compare),
}
