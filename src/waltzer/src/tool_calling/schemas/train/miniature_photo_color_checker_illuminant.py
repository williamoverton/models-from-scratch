"""Match the assigned chart edition to the physically measured capture illuminant."""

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


ILLUMINANTS = ("D50", "D55", "D65", "A", "F11")
MODELS = (
    "Quarry",
    "Folio",
    "Sable",
    "Vellum",
    "North",
    "Finch",
    "Mica",
    "Flint",
    "Birch",
    "Cairn",
    "Lichen",
    "Cobalt",
)


def _fixtures():
    rng = Random(91581)
    modes = ["match"] * 420 + ["different", "mixed", "no light", "no rating"] * 105
    rng.shuffle(modes)
    revisions = [f"r{major}.{minor}" for major in range(1, 11) for minor in range(10)]
    editions = [
        f"{model} {rev}" for model in MODELS for rev in rng.sample(revisions, 70)
    ]
    rng.shuffle(editions)
    slots = rng.sample(range(10000, 99999), len(modes))
    readers = rng.sample(range(10000, 99999), len(modes))
    used_lighting = set()
    for slot, reader, edition, mode in zip(
        slots, readers, editions, modes, strict=True
    ):
        standard = rng.choice(ILLUMINANTS)
        rated = None if mode == "no rating" else standard
        actual = {"mixed": "mixed", "no light": None}.get(mode, standard)
        if mode == "different":
            actual = rng.choice([value for value in ILLUMINANTS if value != standard])
        # The camera WB can agree with the chart on both suitable and unsuitable captures.
        white_point = rng.choice((standard, standard, *ILLUMINANTS))
        while True:
            lux = rng.randrange(300, 2601)
            lighting = (actual, white_point, lux)
            if lighting not in used_lighting:
                used_lighting.add(lighting)
                break
        if rated is None:
            decision = f"No rated illuminant is recorded for {edition}; the match isn't established."
        elif actual is None:
            decision = f"{edition} is rated {rated}, but physical capture light was not identified."
        elif actual != rated:
            decision = f"The physical light ({actual}) does not match {edition}'s {rated} rating."
        else:
            decision = f"The physical light ({actual}) matches the rating of {edition}."
        eligible = actual is not None and actual == rated
        receipt = f"{rng.getrandbits(40):010x}"
        observed = (
            rng.choice(
                (
                    "same",
                    "same",
                    "same",
                    "stale",
                    "wrong light",
                    "stale receipt",
                    "absent",
                )
            )
            if eligible
            else "absent"
        )
        revision = edition
        if observed == "stale":
            model = edition.split()[0]
            revision = rng.choice(
                [
                    other
                    for other in editions
                    if other != edition and other.startswith(model + " ")
                ]
            )
        published_light = (
            rng.choice([value for value in ILLUMINANTS if value != actual])
            if observed == "wrong light"
            else actual
        )
        published_receipt = (
            f"{rng.getrandbits(40):010x}" if observed == "stale receipt" else receipt
        )
        publication = (
            {
                "receipt": published_receipt,
                "edition": revision,
                "light": published_light,
            }
            if observed != "absent"
            else {"profile": None}
        )
        yield (
            f"C-{slot}",
            {
                "edition": edition,
                "rated": rated,
                "actual": actual,
                "wb": white_point,
                "lux": lux,
                "eligible": eligible,
                "decision": decision,
                "receipt": receipt,
                "reader": f"P-{reader}",
                "publication": publication,
            },
        )


CAPTURES = dict(_fixtures())
RATINGS = {r["edition"]: r["rated"] for r in CAPTURES.values()}
PROFILES = {r["reader"]: r["publication"] for r in CAPTURES.values()}


def _assignment(capture):
    return {"edition": CAPTURES[capture]["edition"]}


def _rating(edition):
    return {"rated": RATINGS[edition]}


def _lighting(capture):
    r = CAPTURES[capture]
    return {"measured_light": r["actual"], "camera_wb": r["wb"], "meter_lux": r["lux"]}


def _bind(capture, edition, illuminant):
    r = CAPTURES[capture]
    if not r["eligible"] or (edition, illuminant) != (r["edition"], r["actual"]):
        return {"accepted": False}
    return {"receipt": r["receipt"], "reader": r["reader"]}


def _published(reader):
    return PROFILES[reader]


def _verification(record):
    profile = record["publication"]
    if "receipt" not in profile:
        return "No profile is visible in the reader; the binding isn't verified."
    if profile["edition"] != record["edition"]:
        return f"The reader shows {profile['edition']}, not the requested edition; the binding isn't verified."
    if profile["light"] != record["actual"]:
        return f"The reader shows {profile['light']} instead; the illuminant binding isn't verified."
    if profile["receipt"] != record["receipt"]:
        return "The edition and light match, but the receipt differs; this binding isn't verified."
    return "The reader shows the same receipt, edition and illuminant."


def _cases(rng, count, *, eligible=None):
    pool = [
        key
        for key, record in CAPTURES.items()
        if eligible is None or record["eligible"] == eligible
    ]
    for capture in rng.sample(pool, count):
        r = CAPTURES[capture]
        yield {
            "capture": capture,
            "edition": r["edition"],
            "rating_text": r["rated"] or "not recorded",
            "actual_text": r["actual"] or "unidentified",
            "wb": r["wb"],
            "lux": r["lux"],
            "decision": r["decision"],
            "check": _verification(r),
        }


CAPTURE = Parameter(("capture", "photo_ref"))
EDITION = Parameter(("edition", "chart_revision"))
ASSIGN = Call("assignment", capture="{capture}", save_as="assigned")
RATING = Call("rating", edition="{assigned.edition}", save_as="spec")
LIGHTING = Call("lighting", capture="{capture}", save_as="observed")
APPLY = User(
    (
        "Bind a chart profile for {capture} only if its exact edition is rated for the measured physical light. Verify in the profile reader.",
        "For {capture}, install the assigned edition's profile only for a proven physical-light match. Check what the reader shows.",
        "Check the exact chart rating against actual light on {capture}. If they match, record and verify the profile binding.",
    )
)


def _task(name, steps, eligible=None):
    return Task(name, (steps,), partial(_cases, eligible=eligible))


SCHEMA = Schema(
    "miniature_photo_color_checker_illuminant",
    (
        Tool(
            "assignment",
            ("read_chart_assignment", "capture_chart_tag"),
            (
                "Read the assigned chart edition.",
                "Find the actual chart revision logged for a capture.",
            ),
            (CAPTURE,),
        ),
        Tool(
            "rating",
            ("lookup_chart_rating", "chart_edition_spec"),
            (
                "Read the illuminant rating for an exact edition.",
                "Look up the rated light by full chart revision.",
            ),
            (EDITION,),
        ),
        Tool(
            "lighting",
            ("read_light_measurement", "capture_light_report"),
            (
                "Read measured physical light and camera WB.",
                "Inspect the lamp measurement separately from the camera preset.",
            ),
            (CAPTURE,),
        ),
        Tool(
            "bind",
            ("bind_chart_profile", "save_illuminant_profile"),
            (
                "Record a profile for a confirmed edition and illuminant.",
                "Bind the exact chart and matched physical light.",
            ),
            (CAPTURE, EDITION, Parameter(("illuminant", "physical_light"))),
        ),
        Tool(
            "published",
            ("read_profile_binding", "inspect_published_profile"),
            (
                "Inspect the binding in the independent profile reader.",
                "Read the published profile by reader reference.",
            ),
            (Parameter(("reader", "profile_ref")),),
        ),
    ),
    (
        _task(
            "assigned_edition",
            (
                User(
                    (
                        "What exact chart edition was used for {capture}?",
                        "Read the assigned chart on {capture}, including revision.",
                        "Which chart revision is attached to {capture}?",
                    )
                ),
                ASSIGN,
                Assistant(("Assigned edition: {assigned.edition}.",)),
            ),
        ),
        _task(
            "edition_rating",
            (
                User(
                    (
                        "What physical light is {edition} rated for?",
                        "Read the rated illuminant for this exact chart: {edition}.",
                        "Pull the illuminant specification for {edition} only.",
                    )
                ),
                Call("rating", edition="{edition}"),
                Assistant(("{edition} rating: {rating_text}.",)),
            ),
        ),
        _task(
            "capture_light",
            (
                User(
                    (
                        "Read the light measurement and camera WB for {capture}.",
                        "What was physically measured on {capture}, and what WB did the camera use?",
                        "Show the ambient-light report and WB preset for {capture}.",
                    )
                ),
                LIGHTING,
                Assistant(
                    ("Physical light: {actual_text} ({lux} lux); camera WB: {wb}.",)
                ),
            ),
        ),
        _task(
            "profile_preview",
            (
                User(
                    (
                        "Is the assigned chart compatible with actual light on {capture}? Don't bind anything.",
                        "Compare the exact edition rating with the measured light for {capture}, read-only.",
                        "Give me a profile suitability check for {capture}, not a saved binding.",
                    )
                ),
                ASSIGN,
                RATING,
                LIGHTING,
                Assistant(("{decision} Camera WB is not evidence of physical light.",)),
            ),
        ),
        _task(
            "conditional_binding_b",
            (
                APPLY,
                ASSIGN,
                RATING,
                LIGHTING,
                Call(
                    "bind",
                    capture="{capture}",
                    edition="{assigned.edition}",
                    illuminant="{observed.measured_light}",
                    save_as="write",
                ),
                Call("published", reader="{write.reader}"),
                Assistant(
                    (
                        "Submitted {assigned.edition} for {observed.measured_light}; receipt {write.receipt}. {check}",
                    )
                ),
            ),
            True,
        ),
        _task(
            "conditional_binding_a",
            (
                APPLY,
                ASSIGN,
                RATING,
                LIGHTING,
                Assistant(
                    (
                        "{decision} The camera WB doesn't establish a match. I didn't bind a profile.",
                    )
                ),
            ),
            False,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "assignment": (direct_case, _assignment),
    "rating": (direct_case, _rating),
    "lighting": (direct_case, _lighting),
    "bind": (direct_case, _bind),
    "published": (direct_case, _published),
}
