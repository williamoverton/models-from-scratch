"""Keep the original photo caption apart from qualified catalog inferences."""

from functools import partial
from itertools import product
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


_SCENES = (
    (
        ("Briar Hall", "Union Hall"),
        ("the rehearsal", "the prizegiving", "the supper", "the meeting"),
    ),
    (
        ("Mill Green", "Church Green"),
        ("the sack race", "the flower show", "the picnic", "the cricket match"),
    ),
    (
        ("Oak Gate", "Lime Gate"),
        (
            "the school outing",
            "the visiting club",
            "the walking party",
            "the garden tour",
        ),
    ),
    (
        ("West Market", "East Market"),
        (
            "the apple stall",
            "the fish auction",
            "the first delivery",
            "the Saturday crowd",
        ),
    ),
    (
        ("Low Station", "Hill Station"),
        ("the last train", "the platform crowd", "the Sunday excursion", "the porters"),
    ),
    (
        ("North Quay", "South Quay"),
        ("the ferry crew", "the unloading", "the fishing boats", "the boat race"),
    ),
    (
        ("Foundry Yard", "Engine Works"),
        ("the night shift", "the apprentices", "the repair gang", "the new crane"),
    ),
    (
        ("Cedar School", "Brook School"),
        ("the infants", "the assembly", "the school play", "the teachers"),
    ),
)
_CAPTIONS = (
    "Was this {subject}?",
    "{subject}, I think",
    "Do you remember {subject}?",
    "A picture of {subject}",
    "Another one of {subject}",
    "Maybe that was {subject}",
)
_SCOPES = ("year+place", "year", "place", "none")


def _field_pair(rng, match, value, alternative):
    if match:
        return value, value
    return rng.choice(
        (
            (value, alternative),
            (value, "unknown"),
            ("unknown", alternative),
            ("unknown", "unknown"),
        )
    )


def _catalog():
    rng = Random(83243)
    count = (
        len(_SCOPES) * sum(len(subjects) for _, subjects in _SCENES) * len(_CAPTIONS)
    )
    refs = iter(rng.sample(range(1000, 99999), 3 * count))
    photos, packets, surveys, accessions = {}, {}, {}, {}
    # Each scope crosses all 32 subjects with all six inscriptions.
    for scope, (places, subjects) in product(_SCOPES, _SCENES):
        for subject, inscription in product(subjects, _CAPTIONS):
            photo, packet, survey = (f"{p}-{next(refs)}" for p in "PCS")
            place, other_place = rng.sample(places, 2)
            year = rng.randint(1890, 1950)
            other_year = year + rng.choice((-2, -1, 1, 2))
            packet_year, survey_year = _field_pair(
                rng, "year" in scope, str(year), str(other_year)
            )
            packet_place, survey_place = _field_pair(
                rng, "place" in scope, place, other_place
            )
            photos[photo] = {
                "caption": inscription.format(subject=subject),
                "packet": packet,
                "survey": survey,
            }
            packets[packet] = {"year": packet_year, "place": packet_place}
            surveys[survey] = {"year": survey_year, "place": survey_place}
            accessions[photo] = {
                "collection": rng.choice(
                    (
                        "Family Albums",
                        "Town Survey",
                        "Market Traders",
                        "Railway Society",
                    )
                ),
                "received": rng.randint(1970, 2000),
            }
    return photos, packets, surveys, accessions


PHOTOS, PACKETS, SURVEYS, ACCESSIONS = _catalog()


def _verso(photo):
    return PHOTOS[photo]


def _packet(packet):
    return PACKETS[packet]


def _survey(survey):
    return SURVEYS[survey]


def _accession(photo):
    return ACCESSIONS[photo]


def _matching_fields(photo):
    refs = PHOTOS[photo]
    packet, survey = PACKETS[refs["packet"]], SURVEYS[refs["survey"]]
    return {
        field: value
        for field, value in packet.items()
        if value != "unknown" and value == survey[field]
    }


def _scope(fields):
    return "+".join(fields) or "none"


def _annotate(photo, packet, survey, scope):
    refs = PHOTOS[photo]
    confirmed = _matching_fields(photo)
    if (
        (packet, survey) != (refs["packet"], refs["survey"])
        or not confirmed
        or scope != _scope(confirmed)
    ):
        return {"status": "no estimate filed"}
    return {"status": "estimate filed; caption unchanged", **confirmed}


def _cases(rng, count, *, scope=None):
    pool = tuple(
        photo
        for photo in PHOTOS
        if scope is None or _scope(_matching_fields(photo)) == scope
    )
    for photo in rng.sample(pool, k=count):
        yield {"photo": photo, **PHOTOS[photo]}


PHOTO = Parameter(("photo", "print_ref"))
PACKET = Parameter(("packet", "negative_ref"))
SURVEY = Parameter(("survey", "survey_ref"))
VERSO = Call("verso", photo="{photo}", save_as="verso")
ANNOTATE = User(
    (
        "For {photo}, leave the caption alone. File year and place as estimates, but only the fields where the negative packet and site survey agree.",
        "Using the negative packet and site survey for {photo}, add a separate estimate for each matching year or place. Never change the written caption.",
        "For {photo}, record a year or place estimate only where the negative packet and site survey match. Keep the caption verbatim.",
    )
)


def _annotation_task(scope):
    trace = (
        ANNOTATE,
        VERSO,
        Call("packet", packet="{verso.packet}", save_as="negatives"),
        Call("survey", survey="{verso.survey}", save_as="physical"),
    )
    if scope == "none":
        trace += (
            Assistant(
                (
                    "Caption: ‘{verso.caption}’. Packet: {negatives.year}, {negatives.place}; survey: {physical.year}, {physical.place}. Neither field has a usable match. Nothing filed.",
                )
            ),
        )
    else:
        detail = {
            "year+place": "Estimated {result.year}, {result.place}.",
            "year": "Estimated year {result.year}; place remains unresolved ({negatives.place} in the packet, {physical.place} in the survey).",
            "place": "Estimated place {result.place}; year remains unresolved ({negatives.year} in the packet, {physical.year} in the survey).",
        }[scope]
        trace += (
            Call(
                "annotate",
                photo="{photo}",
                packet="{verso.packet}",
                survey="{verso.survey}",
                scope=scope,
            ),
            Assistant(
                (
                    "Caption: ‘{verso.caption}’. "
                    + detail
                    + " Archive: {result.status}.",
                )
            ),
        )
    return Task(
        f"estimate_{scope.replace('+', '_')}", (trace,), partial(_cases, scope=scope)
    )


SCHEMA = Schema(
    id="local_history_photo_caption_uncertainty",
    offer_all_tools=True,
    tools=(
        Tool(
            "verso",
            ("read_photo_verso", "get_print_inscription"),
            (
                "Read the exact caption and linked evidence refs.",
                "Get the transcription and source keys, without interpreting it.",
            ),
            (PHOTO,),
        ),
        Tool(
            "packet",
            ("read_negative_packet", "get_contact_sheet_notes"),
            (
                "Read the photographer's packet year and place.",
                "Get year and site from the associated negative packet.",
            ),
            (PACKET,),
        ),
        Tool(
            "survey",
            ("read_site_survey", "get_scene_identification"),
            (
                "Read independent year and place estimates from scene details.",
                "Get the survey's identification from visible features.",
            ),
            (SURVEY,),
        ),
        Tool(
            "accession",
            ("read_print_accession", "get_photo_collection"),
            (
                "Read the collection and intake year, not the image date.",
                "Get when the archive received the print and where it is filed.",
            ),
            (PHOTO,),
        ),
        Tool(
            "annotate",
            ("file_photo_estimate", "save_inference_note"),
            (
                "Record matching fields as estimates: scope year, place or year+place. Preserve caption.",
                "Add a separate estimate with both sources. Scope: year, place or year+place.",
            ),
            (PHOTO, PACKET, SURVEY, Parameter(("scope", "matching_fields"))),
        ),
    ),
    tasks=(
        *(_annotation_task(scope) for scope in _SCOPES),
        Task(
            "verbatim_caption",
            (
                (
                    User(
                        (
                            "What is actually written on the back of {photo}? Keep any question marks.",
                            "Transcribe the caption on {photo} verbatim, without fixing the date or location.",
                            "Read the inscription on {photo} as written. I'm not asking you to guess where or when.",
                        )
                    ),
                    VERSO,
                    Assistant(("‘{verso.caption}’",)),
                ),
            ),
            _cases,
        ),
        Task(
            "photographer_record",
            (
                (
                    User(
                        (
                            "What year and place does negative packet {packet} give on its own?",
                            "Read the negative envelope at {packet}; don't change the photo record.",
                            "For {packet}, report the photographer's year and site, not a survey guess.",
                        )
                    ),
                    Call("packet", packet="{packet}"),
                    Assistant(
                        ("Negative packet: year {result.year}; place {result.place}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "visual_estimate",
            (
                (
                    User(
                        (
                            "What does site survey {survey} infer from the scene details?",
                            "Give me just the survey's date and location estimates in {survey}.",
                            "Read the visual identification at {survey}. Don't use the caption to fill any gaps.",
                        )
                    ),
                    Call("survey", survey="{survey}"),
                    Assistant(
                        ("Survey estimate: year {result.year}; place {result.place}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "collection_intake",
            (
                (
                    User(
                        (
                            "Which collection holds {photo}, and when did the archive get the print?",
                            "Read the intake record for {photo}; I'm not asking when it was taken.",
                            "For {photo}, give me the catalog collection and accession year without changing the photo record.",
                        )
                    ),
                    Call("accession", photo="{photo}"),
                    Assistant(
                        (
                            "{result.collection} received the print in {result.received}. That's the intake year, not the image date.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "verso": (direct_case, _verso),
    "packet": (direct_case, _packet),
    "survey": (direct_case, _survey),
    "accession": (direct_case, _accession),
    "annotate": (direct_case, _annotate),
}
