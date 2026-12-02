"""Keep fictional catalog specimen illustrations separate from owned-copy evidence."""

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


ENTRIES = {}
ILLUSTRATIONS = {}
PHOTOS = {}
INSPECTIONS = {}
REGISTERS = {}
CANCELS = (
    "single ring",
    "double ring",
    "four bars",
    "six bars",
    "solid star",
    "open star",
    "crescent",
    "no visible cancel",
)
GUM_COLORS = ("clear", "straw", "pale amber", "deep amber", "cream", "cloudy white")
GUM_CONDITIONS = ("even sheen", "matte", "patchy", "fine crazing", "streaked")
GUM_UNREADABLE = (
    "back not photographed",
    "glare obscures gum",
    "hinge covers gum",
    "reverse out of focus",
    "reverse cropped to margins",
)


def _populate():
    rng = Random(7981)
    numbers = rng.sample(range(1000, 9999), 256)
    slots = rng.sample(range(512), len(numbers))
    refs = [rng.sample(range(10**8, 10**9), len(numbers)) for _ in "IPLR"]
    faces = (*CANCELS, "not readable")
    observed_gum = tuple(
        f"{color}, {condition}"
        for color, condition in product(GUM_COLORS, GUM_CONDITIONS)
    )
    observations = list(product(faces, GUM_UNREADABLE))
    observations.extend(
        rng.sample(list(product(faces, observed_gum)), len(numbers) - len(observations))
    )
    rng.shuffle(observations)
    for n, slot, (photo_cancel, gum), *keys in zip(
        numbers, slots, observations, *refs, strict=True
    ):
        figure, photo, loupe, register = (
            f"{prefix}{key}" for prefix, key in zip("IPLR", keys, strict=True)
        )
        subject = rng.choice(
            (
                "Kestrel",
                "Ferry",
                "Birch Gate",
                "Lantern",
                "Lighthouse",
                "Orchard",
                "Stone Bridge",
                "Heron",
            )
        )
        denomination = rng.choice((1, 2, 3, 4, 6, 8, 10, 12, 15, 20))
        ink = rng.choice(("copper", "green", "slate", "ochre", "violet"))
        illustrated_cancel = rng.choice(CANCELS)
        illustration = rng.choice(
            (
                "red SPECIMEN overprint",
                "violet SPECIMEN overprint",
                "no visible overprint",
            )
        )
        ILLUSTRATIONS[figure] = (
            f"{subject}, {denomination} crowns, {ink} ink; {illustration}; face cancel: {illustrated_cancel}"
        )
        copy_cancel = (
            rng.choice(CANCELS) if photo_cancel == "not readable" else photo_cancel
        )
        PHOTOS[photo] = {"face": photo_cancel, "gum": gum, "loupe": loupe}
        INSPECTIONS[loupe] = rng.choice(
            (copy_cancel, copy_cancel, "not readable", rng.choice(CANCELS))
        )
        route = rng.choice(("donation", "swap", "estate lot"))
        REGISTERS[register] = f"Leaf {1 + slot // 8}, pocket {1 + slot % 8}; {route}"
        ENTRIES[f"A{n}"] = {"figure": figure, "photo": photo, "register": register}


_populate()


def _entry(entry):
    return ENTRIES[entry]


def _figure(figure):
    return ILLUSTRATIONS[figure]


def _photo(photo):
    return PHOTOS[photo]


def _loupe(loupe):
    return INSPECTIONS[loupe]


def _register(register):
    return REGISTERS[register]


def _cases(rng, count):
    for entry in rng.sample(tuple(ENTRIES), count):
        links = ENTRIES[entry]
        photo = PHOTOS[links["photo"]]
        first, second = photo["face"], INSPECTIONS[photo["loupe"]]
        if "not readable" in (first, second):
            check = (
                "At least one source is unreadable; agreement cannot be established."
            )
        elif first == second:
            check = "The two owned-copy observations agree."
        else:
            check = "The observations conflict; leave the cancel type unresolved."
        yield {"entry": entry, **links, "check": check}


ENTRY = Parameter(("entry", "album_ref"))
FIGURE = Parameter(("figure", "image_ref"))
PHOTO = Parameter(("photo", "owned_image_ref"))
READ_LINKS = Call("entry", entry="{entry}", save_as="links")
PARTITION = User(
    (
        "For album entry {entry}, separate what the catalog specimen image depicts from what the owned-copy photo supports. Leave unclear copy features unknown.",
        "Compare {entry}'s book illustration with the actual copy photo, keeping the two sets of observations separate. Don't copy missing details across.",
        "For {entry}, report the reference image's markings and the independently photographed copy's cancel and gum; leave any missing copy details unassigned.",
    )
)
SCHEMA = Schema(
    id="stamp_album_illustration_specimen_vs_owned_copy",
    tools=(
        Tool(
            "entry",
            ("read_stamp_sources", "get_album_evidence_links"),
            (
                "Find the reference figure, copy photo, and inventory links for an album entry.",
                "Read evidence references filed against an album entry.",
            ),
            (ENTRY,),
        ),
        Tool(
            "figure",
            ("read_specimen_illustration", "inspect_catalog_figure"),
            (
                "Read the printed specimen depiction, not the owned stamp.",
                "Extract features visible in a catalog reference figure.",
            ),
            (FIGURE,),
        ),
        Tool(
            "photo",
            ("read_owned_copy_photo", "inspect_copy_images"),
            (
                "Read what the independently photographed album copy shows.",
                "Get owned-copy face cancel and gum observations, plus loupe reference.",
            ),
            (PHOTO,),
        ),
        Tool(
            "loupe",
            ("read_loupe_observation", "get_physical_cancel_check"),
            (
                "Read an independent in-person observation of the owned copy's cancel.",
                "Get the bench examiner's eye-level cancel reading.",
            ),
            (Parameter(("loupe", "examination_ref")),),
        ),
        Tool(
            "register",
            ("read_mount_register", "get_holding_record"),
            (
                "Get filed ownership location and acquisition route, not stamp features.",
                "Look up leaf, pocket and provenance in the inventory register.",
            ),
            (Parameter(("register", "register_ref")),),
        ),
    ),
    tasks=(
        Task(
            "partition_sources",
            (
                (
                    PARTITION,
                    READ_LINKS,
                    Call("figure", figure="{links.figure}", save_as="specimen"),
                    Call("photo", photo="{links.photo}"),
                    Assistant(
                        (
                            "Catalog illustration only: {specimen}. Owned copy: face cancel {result.face}; gum {result.gum}. Unobserved copy features cannot be inferred from the illustration.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "reference_only",
            (
                (
                    User(
                        (
                            "Describe the printed specimen in figure {figure}, not the album copy.",
                            "What's visible in catalog figure {figure}?",
                            "Read the markings in illustration {figure} only.",
                        )
                    ),
                    Call("figure", figure="{figure}"),
                    Assistant(("Catalog figure: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "owned_photo_only",
            (
                (
                    User(
                        (
                            "What can the owned-copy photo {photo} tell us about face cancel and gum?",
                            "Use only {photo}; report what the copy photo shows or leaves unreadable.",
                            "Read the face and gum observations filed under owned photo {photo}.",
                        )
                    ),
                    Call("photo", photo="{photo}"),
                    Assistant(
                        ("Copy photo: face cancel {result.face}; gum {result.gum}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_owned_cancel",
            (
                (
                    User(
                        (
                            "Does the linked physical inspection support the cancel shown in owned photo {photo}?",
                            "Cross-check {photo}'s cancel against the bench observer, not the catalog figure.",
                            "Compare the photo and independent in-person cancel readings for {photo}; don't resolve a conflict by guessing.",
                        )
                    ),
                    Call("photo", photo="{photo}", save_as="primary"),
                    Call("loupe", loupe="{primary.loupe}"),
                    Assistant(
                        (
                            "Photo: {primary.face}. Physical inspection: {result}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inventory_only",
            (
                (
                    User(
                        (
                            "Where is the stamp in register {register} mounted and how did it arrive?",
                            "Read the location and acquisition record from {register}.",
                            "Pull the pocket and provenance from inventory record {register}; no image review.",
                        )
                    ),
                    Call("register", register="{register}"),
                    Assistant(("Inventory: {result}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "entry": (direct_case, _entry),
    "figure": (direct_case, _figure),
    "photo": (direct_case, _photo),
    "loupe": (direct_case, _loupe),
    "register": (direct_case, _register),
}
