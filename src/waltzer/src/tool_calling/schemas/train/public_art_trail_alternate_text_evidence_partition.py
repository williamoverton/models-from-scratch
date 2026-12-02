"""Separate what the current photo shows from what historical records claim."""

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

DETAILS = (
    "a row of rings",
    "three cutouts",
    "a chevron band",
    "a curved fin",
    "a round opening",
    "a staggered grid",
)
SETTINGS = (
    "beside a brick path",
    "against a pale wall",
    "on a low plinth",
    "behind a bench",
    "at the railing",
)


def _fixtures():
    rng = Random(78601)
    records, photos = {}, {}
    for work, photo in zip(
        rng.sample(range(10000, 99999), 280), rng.sample(range(10000, 99999), 280)
    ):
        work, photo = f"W{work}", f"P{photo}"
        current, different = rng.sample(DETAILS, 2)
        historical = rng.choice((current, different))
        year = rng.randrange(1978, 2021)
        register_year = year + rng.choice((0, 0, -2, 1, 3))
        visibility = rng.choice(("clear", "cropped", "blocked"))
        setting = rng.choice(SETTINGS)
        if visibility == "clear":
            alt = f"Artwork {setting} with {current}."
        elif visibility == "cropped":
            alt = (
                f"Close crop of artwork with {current}; the full work is out of frame."
            )
        else:
            alt = f"Artwork {setting}, largely hidden by a screen."
        sign = rng.choice(
            (
                "Public Art Collection",
                "Trail marker",
                "Please keep clear",
                "No legible text",
            )
        )
        records[work] = (photo, year, register_year, historical, sign)
        photos[photo] = alt
    return records, photos


RECORDS, PHOTOS = _fixtures()


def _current(work):
    return {"photo": RECORDS[work][0]}


def _visible(photo):
    return {"observed": PHOTOS[photo]}


def _archive(work):
    _, year, _, detail, _ = RECORDS[work]
    return {"installed": year, "recorded_detail": detail}


def _register(work):
    return {"installed": RECORDS[work][2]}


def _sign(work):
    return {"transcription": RECORDS[work][4]}


def _cases(rng, count):
    for work in rng.sample(tuple(RECORDS), count):
        photo, archive, register, _, _ = RECORDS[work]
        years = (
            f"Both records give {archive}."
            if archive == register
            else f"Installation year conflicts: archive {archive}, register {register}. No year confirmed."
        )
        yield {"work": work, "photo": photo, "years": years}


WORK = Parameter(("work", "artwork_id"))
PHOTO = Parameter(("photo", "image_ref"))
CURRENT = Call("current", work="{work}", save_as="current")
ARCHIVE = Call("archive", work="{work}", save_as="archive")
REGISTER = Call("register", work="{work}", save_as="register")


def _task(name, prompts, *steps):
    return Task(name, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    "public_art_trail_alternate_text_evidence_partition",
    (
        Tool(
            "current",
            ("find_current_trail_photo", "read_photo_index"),
            (
                "Find the currently selected photo ID for an artwork.",
                "Look up the image used on the current guide.",
            ),
            (WORK,),
        ),
        Tool(
            "visible",
            ("read_photo_observations", "inspect_visible_artwork"),
            (
                "Read observed visual evidence for an exact photo, including framing limits.",
                "Describe what is visible in one image only.",
            ),
            (PHOTO,),
        ),
        Tool(
            "archive",
            ("read_art_archive", "work_history_note"),
            (
                "Read the archive's installation year and historical design note.",
                "Look up historical artwork facts in the archive.",
            ),
            (WORK,),
        ),
        Tool(
            "register",
            ("read_installation_register", "project_installation_year"),
            (
                "Read the independently maintained installation year register.",
                "Look up the public works register's installation date.",
            ),
            (WORK,),
        ),
        Tool(
            "sign",
            ("read_sign_transcript", "trail_panel_text"),
            (
                "Get the sign text transcribed in the site survey.",
                "Read the field transcript of a work's panel.",
            ),
            (WORK,),
        ),
    ),
    (
        _task(
            "current_photo_and_history",
            (
                "For {work}, write alt text for its current guide photo and a separate history note. Compare installation records.",
                "Describe the current photo of {work} on its own. Below that, give its documented design and check both installation years.",
                "I need two draft lines for {work}: current image description, then archive history with any year conflict flagged.",
            ),
            CURRENT,
            Call("visible", photo="{current.photo}", save_as="image"),
            ARCHIVE,
            REGISTER,
            Assistant(
                (
                    "Alt text: {image.observed}\nHistory: The archive records {archive.recorded_detail}. {years}",
                )
            ),
        ),
        _task(
            "exact_photo_only",
            (
                "Describe exact photo {photo} for alt text. Don't fill in anything it doesn't show.",
                "Just the visible scene in {photo}, please; no artwork history.",
                "Draft alt text for image {photo} from visual observations alone.",
            ),
            Call("visible", photo="{photo}"),
            Assistant(("{result.observed}",)),
        ),
        _task(
            "installation_discrepancy",
            (
                "Do the archive and installation register agree on when {work} was installed?",
                "Fact-check the installation year of {work} against both historical records. Don't pick a side if they differ.",
                "Compare the archive year with the public works register for {work}; no photo description needed.",
            ),
            ARCHIVE,
            REGISTER,
            Assistant(("{years}",)),
        ),
        _task(
            "register_only",
            (
                "What year does the installation register give for {work}?",
                "For {work}, give the register's year only, not the archive date.",
                "Read the public works installation entry for {work}; I only need its recorded year.",
            ),
            Call("register", work="{work}"),
            Assistant(("The installation register gives {result.installed}.",)),
        ),
        _task(
            "sign_only",
            (
                "What did the site survey transcribe from the sign for {work}? Please don't edit any descriptions.",
                "Give me the panel transcript for {work}; I don't have enough context to revise the alt text yet.",
                "Can I see the existing survey transcription for {work}? Leave the artwork description untouched.",
            ),
            Call("sign", work="{work}"),
            Assistant(("Survey transcript: {result.transcription}.",)),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "current": (direct_case, _current),
    "visible": (direct_case, _visible),
    "archive": (direct_case, _archive),
    "register": (direct_case, _register),
    "sign": (direct_case, _sign),
}
