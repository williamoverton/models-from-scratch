from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    Assistant,
    Call,
    User,
)


REQUIRED = ("application", "site plan", "fee receipt")


def cases(rng, count):
    for _ in range(count):
        submitted = [item for item in REQUIRED if rng.choice((True, False))]
        rng.shuffle(submitted)
        yield {"submitted": ", ".join(submitted) if submitted else "none"}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(submitted):
    present = set(submitted.split(", "))
    missing = [item for item in REQUIRED if item not in present]
    return "complete" if not missing else "incomplete; missing " + ", ".join(missing)


ACCEPTED_SCALES = {
    "shed": ("1:50", "1:100", "1:200"),
    "deck": ("1:20", "1:50", "1:100"),
    "fence": ("1:100", "1:200", "1:500"),
}


def site_plan_scale_cases(rng, count):
    for _ in range(count):
        yield {
            "drawing_scale": rng.choice(("1:20", "1:50", "1:100", "1:200", "1:500")),
            "permit_category": rng.choice(tuple(ACCEPTED_SCALES)),
        }


def resolve_site_plan_scale(drawing_scale, permit_category):
    return (
        "accepted"
        if drawing_scale in ACCEPTED_SCALES[permit_category]
        else "not accepted"
    )


BLANK_FORMS = {
    "shed": "accessory structure application and lot sketch",
    "deck": "deck application and framing worksheet",
    "fence": "boundary work application and fence elevation sheet",
}


def blank_forms_cases(rng, count):
    for _ in range(count):
        yield {"permit_category": rng.choice(tuple(BLANK_FORMS))}


def resolve_blank_forms(permit_category):
    return BLANK_FORMS[permit_category]


def receipt_format_cases(rng, count):
    for _ in range(count):
        digits = f"{rng.randrange(1_000_000):06d}"
        receipt = rng.choice(
            (
                f"R-{digits}",
                f"R-{digits}",
                f"r-{digits}",
                f"R-{digits[:-1]}",
                f"R-{digits[:-1]}O",
                f"R{digits}",
            )
        )
        yield {"receipt_number": receipt}


def resolve_receipt_format(receipt_number):
    from re import fullmatch

    return "valid" if fullmatch(r"R-[0-9]{6}", receipt_number) else "invalid"


REVIEW_QUEUE = ("PM-490", "PM-151", "PM-207", "PM-514", "PM-331", "PM-691")


def queue_position_cases(rng, count):
    for _ in range(count):
        yield {"application_id": rng.choice(REVIEW_QUEUE)}


def resolve_queue_position(application_id):
    return str(REVIEW_QUEUE.index(application_id) + 1)


SCHEMA = Schema(
    id="civic_permit_completeness",
    tools=(
        Tool(
            id="civic_permit_completeness",
            names=(
                "check_permit_completeness",
                "find_missing_permit_documents",
                "assess_permit_submission",
                "check_required_permit_items",
                "evaluate_permit_document_set",
                "identify_missing_permit_items",
                "compare_permit_documents",
                "determine_permit_completeness",
                "review_permit_submission",
                "list_missing_required_documents",
            ),
            descriptions=(
                "Check submitted documents against the required application, site plan, and fee receipt.",
                "Report permit completeness and missing required documents.",
                "Compare the submitted list to application, site plan, and fee receipt in that order.",
                "Return complete or incomplete and list missing required documents in required order.",
                "Assess a permit submission against the three fixed required items.",
                "Identify missing permit documents in application, site plan, fee receipt order.",
                "Check whether all three required permit documents were submitted.",
                "Report completeness and any omissions using the fixed required-document order.",
                "Evaluate the submitted permit items against the specified required set.",
                "Find missing application, site plan, and fee receipt documents in that order.",
            ),
            parameters=(Parameter(names=("submitted", "submitted_documents")),),
        ),
        Tool(
            id="list_permit_form_templates",
            names=("list_permit_form_templates",),
            descriptions=("List blank forms available for a sample permit category.",),
            parameters=(Parameter(("permit_category",)),),
        ),
        Tool(
            id="verify_permit_receipt_number",
            names=("verify_permit_receipt_number",),
            descriptions=("Validate the format of a receipt number already entered.",),
            parameters=(Parameter(("receipt_number",)),),
        ),
        Tool(
            id="read_permit_review_queue",
            names=("read_permit_review_queue",),
            descriptions=("Return a pending permit's queue position.",),
            parameters=(Parameter(("application_id",)),),
        ),
        Tool(
            id="check_site_plan_scale",
            names=("check_site_plan_scale",),
            descriptions=("Check whether a submitted drawing uses an accepted scale.",),
            parameters=(
                Parameter(("drawing_scale",)),
                Parameter(("permit_category",)),
            ),
        ),
    ),
    tasks=(
        Task(
            id="check",
            traces=(
                (
                    User(
                        (
                            "A permit requires application, site plan, and fee receipt. Submitted: {submitted}. Is it complete? List missing items in that order.",
                            "Required documents: application, site plan, fee receipt. Submitted: {submitted}. Report complete or incomplete and any missing documents in required-list order.",
                            "Review the submission {submitted} against the required application, site plan, and fee receipt. State whether it is complete and list omissions in that order.",
                            "Does {submitted} satisfy all permit requirements? The required items are application, site plan, fee receipt; report complete or incomplete and list missing items in that order.",
                            "For a permit with submitted documents {submitted}, compare against application, site plan, then fee receipt. Give completeness and any missing items in that sequence.",
                            "The permit checklist is application, site plan, fee receipt. Given {submitted}, identify whether the package is complete; list anything missing in checklist order.",
                            "Submitted: {submitted}. A complete package contains an application, a site plan, and a fee receipt. Report complete or incomplete and any missing items in that order.",
                            "Check {submitted} for completeness. Require application, site plan, and fee receipt, and order any missing documents as just listed.",
                            "Which required permit documents are absent from {submitted}? The required order is application, site plan, fee receipt; also state whether the submission is complete or incomplete.",
                            "Compare the received set ({submitted}) with the permit requirements: application, site plan, fee receipt. Return completeness and missing documents in requirement order.",
                            "An application, site plan, and fee receipt are mandatory, in that order for reporting. The submission is {submitted}; assess completeness and list omissions.",
                            "Assess the permit package containing {submitted}. It must have application, site plan, and fee receipt; state complete or incomplete and list missing items in that order.",
                            "From {submitted}, determine whether the permit file is complete. Required items, and the order for listing omissions, are application, site plan, fee receipt.",
                            "Use the ordered checklist application, site plan, fee receipt to review {submitted}. Return complete or incomplete and any missing items in checklist order.",
                        )
                    ),
                    Call("civic_permit_completeness"),
                    Assistant(("The permit is {result}.", "Result: {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="site_plan_scale",
            traces=(
                (
                    User(
                        (
                            "My drawing uses scale {drawing_scale}. Is that accepted for a {permit_category} permit in the sample rulebook?",
                            "For the fictional {permit_category} permit category, tell me whether a site drawing at {drawing_scale} uses an allowed scale.",
                        )
                    ),
                    Call("check_site_plan_scale"),
                    Assistant(("Scale check: {result}.",)),
                ),
            ),
            cases=site_plan_scale_cases,
        ),
        Task(
            id="blank_forms",
            traces=(
                (
                    User(
                        (
                            "Which blank templates can I download for a {permit_category} permit in the sample catalog?",
                            "I have not filled anything out yet. Name the fictional form templates available for the {permit_category} category.",
                        )
                    ),
                    Call("list_permit_form_templates"),
                    Assistant(("Available templates: {result}.",)),
                ),
            ),
            cases=blank_forms_cases,
        ),
        Task(
            id="receipt_format",
            traces=(
                (
                    User(
                        (
                            "Does sample permit receipt {receipt_number} have the required format, R followed by a hyphen and six ASCII digits? Check format only.",
                            "Validate the format of {receipt_number}: the sample receipt pattern is uppercase R, a hyphen, and exactly six digits.",
                        )
                    ),
                    Call("verify_permit_receipt_number"),
                    Assistant(("Receipt number format: {result}.",)),
                ),
            ),
            cases=receipt_format_cases,
        ),
        Task(
            id="queue_position",
            traces=(
                (
                    User(
                        (
                            "Where is application {application_id} in the fictional permit review queue?",
                            "Read the current position of pending application {application_id} in the sample reviewer’s queue, counting from one.",
                        )
                    ),
                    Call("read_permit_review_queue"),
                    Assistant(("Queue position: {result}.",)),
                ),
            ),
            cases=queue_position_cases,
        ),
    ),
)


SIMULATIONS = {
    "civic_permit_completeness": (prepare, resolve),
    "check_site_plan_scale": (prepare, resolve_site_plan_scale),
    "list_permit_form_templates": (prepare, resolve_blank_forms),
    "verify_permit_receipt_number": (prepare, resolve_receipt_format),
    "read_permit_review_queue": (prepare, resolve_queue_position),
}
