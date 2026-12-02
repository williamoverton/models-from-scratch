"""Keep fictional subject consent scoped to nested, center-locked crops."""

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


SUBJECTS = ("Iona", "Bela", "Kian", "Ari", "Miro", "Neve", "Sima", "Nell")
WIDTHS = (35, 40, 45, 50, 55, 60, 65)


def _build_photos():
    rng = Random(4891)
    photos = {}
    for number, receipt in zip(
        rng.sample(range(100, 999), 280), rng.sample(range(1000, 9999), 280)
    ):
        subject = rng.choice(SUBJECTS)
        cap = rng.choice((*WIDTHS, None, None))
        planned = rng.choice(WIDTHS)
        rendered = rng.choice(WIDTHS)
        photos[f"P{number}"] = (subject, cap, f"K{receipt}", planned, rendered)
    return photos


PHOTOS = _build_photos()


def _consent(photo, subject):
    recorded_subject, cap, receipt, _, _ = PHOTOS[photo]
    if subject != recorded_subject or cap is None:
        return {"consent": "not recorded", "max_width": "none"}
    return {"consent": "center-locked only", "max_width": str(cap), "receipt": receipt}


def _plan(photo):
    return {"width": str(PHOTOS[photo][3])}


def _rendered(photo):
    return {"width": str(PHOTOS[photo][4])}


def _apply(photo, subject, width, receipt):
    grant = _consent(photo, subject)
    if receipt != grant.get("receipt") or not 1 <= int(width) <= int(
        grant["max_width"]
    ):
        return {"status": "not updated"}
    return {"status": "local layout updated"}


def _compare(planned, rendered):
    planned, rendered = int(planned), int(rendered)
    if rendered == planned:
        return {"finding": "same width"}
    return {
        "finding": "render is wider" if rendered > planned else "render is narrower"
    }


def _cases(phase=None):
    eligible = []
    for photo, (subject, cap, _, _, _) in PHOTOS.items():
        for width in WIDTHS:
            status = (
                "unknown" if cap is None else "covered" if width <= cap else "wider"
            )
            if phase is None or phase == status:
                eligible.append((photo, subject, width))

    def generate(rng, count):
        for photo, subject, width in rng.sample(eligible, count):
            yield {"photo": photo, "subject": subject, "width": str(width)}

    return generate


PHOTO = Parameter(("photo", "image_id"))
SUBJECT = Parameter(("subject", "person"))
CONSENT = Call("consent", save_as="grant", photo="{photo}", subject="{subject}")
PLAN = Call("plan", save_as="plan", photo="{photo}")
RENDERED = Call("rendered", save_as="proof", photo="{photo}")
APPLY_IF_ALLOWED = User(
    (
        "Set the center-locked crop of {photo} to {width}% width only if {subject}'s consent covers it. If not, leave the layout alone.",
        "For {photo}, keep the center and height fixed. I approve a width of {width}% only with {subject}'s consent for that framing.",
        "Can we use {width}% width for {photo}'s center-locked layout? Apply it locally if {subject}'s crop permission covers it; otherwise don't edit.",
    )
)

SCHEMA = Schema(
    id="community_photo_crop_consent",
    offer_all_tools=True,
    tools=(
        Tool(
            "consent",
            ("read_crop_consent", "subject_crop_scope"),
            (
                "Read consent for a subject's fixed-center, fixed-height crop; width is a percent of the original.",
                "Get the permitted maximum width and receipt for this centered crop, if recorded.",
            ),
            (PHOTO, SUBJECT),
        ),
        Tool(
            "plan",
            ("read_crop_layout", "planned_frame_width"),
            (
                "Read the planned center-locked width as an image percentage.",
                "Look up the crop width in the layout spec.",
            ),
            (PHOTO,),
        ),
        Tool(
            "rendered",
            ("read_rendered_crop", "measure_proof_width"),
            (
                "Read the independent width measurement from the rendered proof.",
                "Check the percent width the proof actually used.",
            ),
            (PHOTO,),
        ),
        Tool(
            "apply",
            ("apply_local_crop", "set_centered_width"),
            (
                "Change the local center-locked width with a matching subject receipt and within its cap.",
                "Set crop width in percent, with unchanged center and height and verified consent.",
            ),
            (
                PHOTO,
                SUBJECT,
                Parameter(("width", "width_percent")),
                Parameter(("receipt", "consent_ref")),
            ),
        ),
        Tool(
            "compare",
            ("compare_crop_widths", "check_proof_framing"),
            (
                "Compare intended width to measured proof width.",
                "Report whether a rendered crop is wider or narrower than planned.",
            ),
            (
                Parameter(("planned", "spec_width")),
                Parameter(("rendered", "proof_width")),
            ),
        ),
    ),
    tasks=(
        Task(
            "authorized_crop",
            (
                (
                    APPLY_IF_ALLOWED,
                    CONSENT,
                    Call(
                        "apply",
                        photo="{photo}",
                        subject="{subject}",
                        width="{width}",
                        receipt="{grant.receipt}",
                    ),
                    Assistant(
                        (
                            "{subject}'s consent covers up to {grant.max_width}% width. At {width}%: {result.status}.",
                        )
                    ),
                ),
            ),
            _cases("covered"),
        ),
        Task(
            "wider_not_authorized",
            (
                (
                    APPLY_IF_ALLOWED,
                    CONSENT,
                    Assistant(
                        (
                            "{subject} consented to at most {grant.max_width}% width, not {width}%. I left the crop unchanged.",
                        )
                    ),
                ),
            ),
            _cases("wider"),
        ),
        Task(
            "unrecorded_no_edit",
            (
                (
                    APPLY_IF_ALLOWED,
                    CONSENT,
                    Assistant(
                        (
                            "There's no recorded crop consent for {subject} on {photo}. I left the layout unchanged.",
                        )
                    ),
                ),
            ),
            _cases("unknown"),
        ),
        Task(
            "consent_only",
            (
                (
                    User(
                        (
                            "How much of {photo} may we show under {subject}'s center-locked consent? Don't change the layout.",
                            "Check the width allowance for {subject} on {photo}, not the crop currently planned.",
                            "Read {subject}'s crop permission for {photo} before I choose a width.",
                        )
                    ),
                    CONSENT,
                    Assistant(
                        (
                            "Consent: {grant.consent}; maximum width (percent): {grant.max_width}. No edit made.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "planned_width",
            (
                (
                    User(
                        (
                            "What's the planned center-locked width for {photo}?",
                            "Read the crop width in the layout spec for {photo}, not in the proof.",
                            "What width did we specify for {photo}? Just read the layout.",
                        )
                    ),
                    PLAN,
                    Assistant(("The layout calls for {plan.width}% width.",)),
                ),
            ),
            _cases(),
        ),
        Task(
            "rendered_width",
            (
                (
                    User(
                        (
                            "What width did the proof actually use for {photo}?",
                            "Check the measured crop width in {photo}'s rendered proof, not the spec.",
                            "How wide is the finished proof of {photo}, as a percent of the original?",
                        )
                    ),
                    RENDERED,
                    Assistant(
                        ("The proof measures {proof.width}% of the original width.",)
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "audit_render",
            (
                (
                    User(
                        (
                            "Did the render for {photo} keep the planned crop width? Don't modify it.",
                            "Compare the planned and rendered widths for {photo}; report any drift.",
                            "Audit {photo}'s proof framing against the layout spec without editing either.",
                        )
                    ),
                    PLAN,
                    RENDERED,
                    Call("compare", planned="{plan.width}", rendered="{proof.width}"),
                    Assistant(
                        (
                            "Plan: {plan.width}%; proof: {proof.width}%. Result: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
    ),
)

SIMULATIONS = {
    "consent": (direct_case, _consent),
    "plan": (direct_case, _plan),
    "rendered": (direct_case, _rendered),
    "apply": (direct_case, _apply),
    "compare": (direct_case, _compare),
}
