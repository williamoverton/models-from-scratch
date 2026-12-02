"""Separate marks on museum toy buttons from lighting and photo derivatives."""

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

FEATURES = ("short stroke", "outer arc", "small dot", "crossbar", "hook", "thin ring")
OBSERVATIONS = {
    "print": (
        "pigment follows the stroke",
        "ink sits on the face",
        "colored dots form the mark",
    ),
    "wear": (
        "groove cuts the coating",
        "bare plastic in a scrape",
        "polish broken along a scuff",
    ),
    "shadow": (
        "dark line moves with light",
        "line disappears in fill light",
        "edge shadow crosses the face",
    ),
}
OUTCOMES = ("print", "wear", "shadow", "derivative", "conflict")


def _fixtures():
    rng = Random(74209)
    keys = rng.sample(range(10000, 99000), 4800)
    outcomes = list(OUTCOMES) * 320
    rng.shuffle(outcomes)
    photos, benches, by_outcome = {}, {}, {outcome: [] for outcome in OUTCOMES}
    for i, outcome in enumerate(outcomes):
        photo, face, slip = (
            f"{prefix}{value}" for prefix, value in zip("PFS", keys[3 * i : 3 * i + 3])
        )
        feature = rng.choice(FEATURES)
        if outcome == "conflict":
            reading, review = rng.sample(tuple(OBSERVATIONS), 2)
        else:
            reading = (
                rng.choice(tuple(OBSERVATIONS)) if outcome == "derivative" else outcome
            )
            review = reading
        capture = (
            rng.choice(("crop", "contrast copy", "tracing"))
            if outcome == "derivative"
            else "direct photo"
        )
        source = (
            rng.choice(("source negative missing", "source file unavailable"))
            if outcome == "derivative"
            else rng.choice(("raking light", "diffuse lamp", "macro stand"))
        )
        photos[photo] = (
            face,
            feature,
            capture,
            source,
            reading,
            rng.choice(OBSERVATIONS[reading]),
            slip,
        )
        benches[slip] = (photo, face, feature, review, rng.choice(OBSERVATIONS[review]))
        by_outcome[outcome].append(photo)
    return photos, benches, by_outcome


PHOTOS, BENCHES, POOLS = _fixtures()


def _surface(photo):
    face, feature, capture, _, reading, detail, slip = PHOTOS[photo]
    if capture != "direct photo":
        return {"face": face, "feature": feature, "witness": capture, "detail": detail}
    return {
        "face": face,
        "feature": feature,
        "reading": reading,
        "detail": detail,
        "bench": slip,
    }


def _bench(slip):
    _, face, feature, reading, detail = BENCHES[slip]
    return {"face": face, "feature": feature, "reading": reading, "detail": detail}


def _origin(photo):
    _, _, capture, source, *_ = PHOTOS[photo]
    return {"capture": capture, "source": source}


def _card(face):
    return {"material": FACE_CARDS[face], "label": "unclassified"}


def _record(photo, slip, label):
    face, feature, capture, _, reading, _, expected = PHOTOS[photo]
    reviewed_photo, reviewed_face, reviewed_feature, review, _ = BENCHES[slip]
    if (
        capture != "direct photo"
        or slip != expected
        or (reviewed_photo, reviewed_face, reviewed_feature) != (photo, face, feature)
        or label not in ("print", "wear")
        or reading != label
        or review != label
    ):
        return {"status": "not recorded"}
    return {"saved": label}


FACE_CARDS = {
    entry[0]: ("cream plastic", "red plastic", "dark resin")[i % 3]
    for i, entry in enumerate(PHOTOS.values())
}


def _cases(rng, count, *, outcome=None):
    pool = POOLS[outcome] if outcome else tuple(PHOTOS)
    for photo in rng.sample(pool, count):
        face, *_, slip = PHOTOS[photo]
        yield {"photo": photo, "face": face, "slip": slip}


AUDIT = User(
    (
        "Check the apparent mark in toy-button photo {photo}. Record print or wear only if the close-up and bench agree.",
        "For {photo}, identify the mark's cause. Only label the museum face if direct photo and bench both support print or both support wear.",
        "Can we distinguish print from damage in {photo}? Verify against the bench; file a label only for confirmed print or wear.",
    )
)


def _audit(outcome):
    steps = [AUDIT, Call("surface", photo="{photo}", save_as="surface")]
    if outcome != "derivative":
        steps.append(Call("bench", slip="{surface.bench}", save_as="review"))
    if outcome in ("print", "wear"):
        steps.append(
            Call(
                "record",
                photo="{photo}",
                slip="{surface.bench}",
                label="{surface.reading}",
            )
        )
    reply = {
        "print": "Recorded the {surface.feature} as {result.saved}: {surface.detail}; bench: {review.detail}.",
        "wear": "Recorded the {surface.feature} as {result.saved}: {surface.detail}; bench: {review.detail}.",
        "shadow": "Both observations indicate shadow, not a printed or worn mark. No label recorded.",
        "derivative": "The {surface.witness} alone cannot establish the cause of the {surface.feature}. No label recorded.",
        "conflict": "The photo reads {surface.reading}, but the bench reads {review.reading}. No label recorded.",
    }[outcome]
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


PHOTO = Parameter(("photo", "image_ref"))
SLIP = Parameter(("slip", "bench_ref"))
SCHEMA = Schema(
    id="toy_register_button_mark_wear_vs_print",
    tools=(
        Tool(
            "surface",
            ("read_surface", "inspect_closeup"),
            (
                "Read a toy-face photo observation.",
                "Inspect mark evidence in a close-up.",
            ),
            (PHOTO,),
        ),
        Tool(
            "bench",
            ("read_bench", "fetch_surface_exam"),
            ("Read a separate in-person surface exam.", "Open the bench witness slip."),
            (SLIP,),
        ),
        Tool(
            "origin",
            ("photo_origin", "image_lineage"),
            ("Read image provenance.", "Check how the photo was made."),
            (PHOTO,),
        ),
        Tool(
            "card",
            ("object_card", "read_face_card"),
            ("Read the current face card.", "Look up the toy face's catalog entry."),
            (Parameter(("face", "face_ref")),),
        ),
        Tool(
            "record",
            ("file_surface_label", "record_mark_cause"),
            (
                "Save confirmed print or wear in the toy catalog.",
                "File a mark label with photo and bench references.",
            ),
            (PHOTO, SLIP, Parameter(("label", "cause"))),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in OUTCOMES),
        Task(
            "provenance",
            (
                (
                    User(
                        (
                            "Is {photo} a direct capture or a copy?",
                            "What is the provenance of {photo}?",
                            "Check how image {photo} was made; no classification.",
                        )
                    ),
                    Call("origin", photo="{photo}"),
                    Assistant(("{result.capture}; {result.source}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bench_only",
            (
                (
                    User(
                        (
                            "Read bench slip {slip} without labeling anything.",
                            "What did the physical examiner find in {slip}?",
                            "Show just the independent surface reading from {slip}.",
                        )
                    ),
                    Call("bench", slip="{slip}"),
                    Assistant(
                        (
                            "For the {result.feature}: {result.reading} ({result.detail}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "card_only",
            (
                (
                    User(
                        (
                            "What does the museum card for {face} currently say?",
                            "Read the existing entry for toy face {face}.",
                            "Show {face}'s catalog material and mark status, not a new diagnosis.",
                        )
                    ),
                    Call("card", face="{face}"),
                    Assistant(("{result.material}; mark {result.label}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "surface": (direct_case, _surface),
    "bench": (direct_case, _bench),
    "origin": (direct_case, _origin),
    "card": (direct_case, _card),
    "record": (direct_case, _record),
}
