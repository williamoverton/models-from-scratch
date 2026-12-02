"""Check approved and delivered formats without opening fictional learner profiles."""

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


_REPORTS = (
    "progress report",
    "project feedback",
    "reading summary",
    "study guide",
    "assignment brief",
    "course outline",
    "workshop recap",
    "practice notes",
)
_FORMATS = (
    "large print",
    "tagged PDF",
    "plain text",
    "audio",
    "Braille",
    "HTML",
)
_DELIVERY_FORMATS = (*_FORMATS, "standard print", "image PDF")


# Review labels and linked receipt labels are practice IDs, not learner identifiers.
def _approval_record(review):
    rng = Random(f"accommodation approval:{review}")
    report = rng.choice(_REPORTS)
    approved = rng.choice(_FORMATS)
    receipt = f"D-{rng.getrandbits(48):012x}"
    return report, approved, receipt


SHARE_RULES = {
    "review board": "Share aggregate format counts only; omit learner details and individual receipt labels.",
    "format desk": "Include receipt label and the two format names only; leave out learner details and report content.",
    "sample archive": "Store format names and match status only; omit all learner details and report content.",
}


def cases(rng, count):
    for label in rng.sample(range(10000, 100000), count):
        review = f"R-{label}"
        report, approved, receipt = _approval_record(review)
        yield {
            "review": review,
            "report": report,
            "approved": approved,
            "receipt": receipt,
        }


def disclosure_cases(rng, count):
    for _ in range(count):
        yield {"destination": rng.choice(tuple(SHARE_RULES))}


def read_approval(review):
    _, approved, receipt = _approval_record(review)
    return {"format": approved, "receipt": receipt}


def read_delivery(receipt):
    return Random(f"accommodation delivery:{receipt}").choice(_DELIVERY_FORMATS)


def compare_delivery(receipt, expected_format):
    actual = read_delivery(receipt)
    return {
        "delivered": actual,
        "status": "matches" if actual == expected_format else "does not match",
    }


def share_rule(destination):
    return SHARE_RULES[destination]


def log_mismatch(receipt, approved_format):
    actual = read_delivery(receipt)
    if actual == approved_format:
        return f"No note logged: delivery was {actual}, as approved."
    return f"Logged a format-only note for the format desk: {receipt}, approved {approved_format}, delivered {actual}."


SCHEMA = Schema(
    id="education_accommodation_delivery_check",
    offer_all_tools=True,
    tools=(
        Tool(
            "approval",
            ("read_approved_format", "get_review_format"),
            (
                "Read a fictional review’s approved format and linked receipt label without learner details.",
                "Look up the approved delivery format and receipt reference by sample review label.",
            ),
            (Parameter(("review", "review_label")),),
        ),
        Tool(
            "delivery",
            ("read_delivered_format", "get_receipt_format"),
            (
                "Return the actual format from a fictional delivery receipt; omit report and learner details.",
                "Read only the recorded delivery format for a given sample receipt label.",
            ),
            (Parameter(("receipt", "receipt_label")),),
        ),
        Tool(
            "compare",
            ("compare_receipt_format", "verify_report_format"),
            (
                "Compare a receipt’s actual format against the exact expected format; do not log anything.",
                "Check exact format equality from delivery evidence and return the actual format and match status.",
            ),
            (
                Parameter(("receipt", "receipt_label")),
                Parameter(("expected_format", "approved_format")),
            ),
        ),
        Tool(
            "sharing",
            ("get_format_sharing_rule", "read_summary_privacy_rule"),
            (
                "Read the format-only disclosure rule for a named sample destination.",
                "Look up what a fictional format review may share with the selected destination.",
            ),
            (Parameter(("destination", "recipient_group")),),
        ),
        Tool(
            "log",
            ("log_format_mismatch", "file_format_only_note"),
            (
                "Log a format-desk note only if the receipt differs from the supplied approved format, with no learner details.",
                "File an authorized sample mismatch note with the format desk using only receipt label and format names.",
            ),
            (
                Parameter(("receipt", "receipt_label")),
                Parameter(("approved_format", "expected_format")),
            ),
        ),
    ),
    tasks=(
        Task(
            "delivery_review",
            (
                (
                    User(
                        (
                            "For sample review {review}, verify that the delivered {report} used its approved format. Check the linked receipt; no learner details or notes.",
                            "Look up the approved format for {review} and compare it with the linked {report} delivery. Give formats and match status only.",
                            "Did sample review {review} get its {report} in the approved format? Use the approval and actual receipt; don’t file anything or open a learner profile.",
                        )
                    ),
                    Call("approval", save_as="approval", review="{review}"),
                    Call(
                        "compare",
                        receipt="{approval.receipt}",
                        expected_format="{approval.format}",
                    ),
                    Assistant(
                        (
                            "The approved format was {approval.format}; the receipt shows {result.delivered}. The delivery {result.status} the approval.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "receipt_inspection",
            (
                (
                    User(
                        (
                            "What format actually arrived on sample receipt {receipt}? No report content or personal details.",
                            "Read the delivery format on fictional receipt {receipt}, not what was approved.",
                            "For receipt {receipt}, I only need the format sent, not a comparison or a learner name.",
                        )
                    ),
                    Call("delivery", receipt="{receipt}"),
                    Assistant(("The receipt records {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "approval_inspection",
            (
                (
                    User(
                        (
                            "For sample review {review}, what was the approved {report} format? Don’t check delivery or disclose learner details.",
                            "Just tell me which format is approved for the fictional {report} under {review}. I’m not asking whether it arrived yet.",
                            "Check the approval for sample review {review}. Only tell me the format we were supposed to use.",
                        )
                    ),
                    Call("approval", review="{review}"),
                    Assistant(("The approved format is {result.format}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "note_disclosure",
            (
                (
                    User(
                        (
                            "Before I decide whether to send a note to the {destination}, tell me what it’s allowed to contain. Don’t file or share anything.",
                            "What can go in a sample report-format summary for the {destination}? Wait for me to authorize any filing.",
                            "Look up the sharing limits for the {destination} before I write anything about a fictional format review. No note yet.",
                        )
                    ),
                    Call("sharing", destination="{destination}"),
                    Assistant(("Nothing was filed or shared. {result}",)),
                ),
            ),
            disclosure_cases,
        ),
        Task(
            "known_expectation",
            (
                (
                    User(
                        (
                            "Check whether sample receipt {receipt} shows {approved}, the format I expected. Use exact format equality and don’t file a note.",
                            "Verify the actual format on receipt {receipt} against {approved}; report the match without updating records.",
                            "I already have the expected format, {approved}. Check that against receipt {receipt}; no approval lookup or personal details.",
                        )
                    ),
                    Call("compare", receipt="{receipt}", expected_format="{approved}"),
                    Assistant(
                        (
                            "The receipt shows {result.delivered}, which {result.status} the expected format of {approved}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "file_format_note",
            (
                (
                    User(
                        (
                            "The approved format for sample receipt {receipt} is {approved}. File a format-only note with the format desk if the actual format differs.",
                            "For fictional receipt {receipt}, log a note with the format desk only if delivery isn’t in the approved {approved} format. No learner details.",
                            "Save a mismatch note with the format desk for receipt {receipt} if and only if it differs from the approved format, {approved}. Keep the note format-only.",
                        )
                    ),
                    Call("log", receipt="{receipt}", approved_format="{approved}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
    ),
)


SIMULATIONS = {
    "approval": (direct_case, read_approval),
    "delivery": (direct_case, read_delivery),
    "compare": (direct_case, compare_delivery),
    "sharing": (direct_case, share_rule),
    "log": (direct_case, log_mismatch),
}
