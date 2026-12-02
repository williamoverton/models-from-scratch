"""Match photographed ingredient-label evidence to exact product revisions."""

from datetime import date, timedelta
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


TEXTS = (
    "oats, sugar, cinnamon",
    "oats, dates, cinnamon",
    "rice, sugar, vanilla",
    "rice, honey, vanilla",
    "corn, sunflower oil, salt",
    "corn, olive oil, salt",
    "wheat, cocoa, sugar",
    "wheat, cocoa, molasses",
    "rye, sea salt",
    "rye, sesame, sea salt",
)


def _build():
    rng = Random(29131)
    refs = iter(rng.sample(range(0x100000, 0x1000000), 6250))
    for serial in rng.sample(range(10000, 99999), 1250):
        sku = f"PK{serial}"
        key, photo, previous, proof, prior_proof = (f"{next(refs):x}" for _ in range(5))
        start = date(2025, 1, 1) + timedelta(days=rng.randrange(400))
        change = start + timedelta(days=rng.randrange(28, 180))
        end = change + timedelta(days=rng.randrange(28, 180))
        old, new = (f"R{n}" for n in sorted(rng.sample(range(2, 20), 2)))
        group = rng.randrange(0, len(TEXTS), 2)
        windows = (
            (old, start, change, TEXTS[group]),
            (new, change, end, TEXTS[group + 1]),
        )
        revision, first, stop, text = rng.choice(windows)
        interior = first + timedelta(days=rng.randrange((stop - first).days))
        day = rng.choice((first, stop - timedelta(days=1), interior))
        seen_sku = sku
        defect = rng.choice(
            ("", "", "", "text", "text", "product", "revision", "date", "unreadable")
        )
        if defect == "text":
            text += rng.choice((", ginger", ", salt", ", vanilla extract"))
        elif defect == "product":
            seen_sku = f"PK{10000 + (serial - 9999) % 90000}"
        elif defect == "revision":
            revision = new if revision == old else old
        elif defect == "date":
            day = end + timedelta(days=rng.randrange(7))
        elif defect == "unreadable":
            day = None
        yield (
            sku,
            photo,
            (key, windows),
            (seen_sku, revision, day, text),
            previous,
            proof,
            prior_proof,
        )


REGISTER, PHOTOS, ARCHIVE, PHOTO_BY_PRODUCT, PROOFS = {}, {}, {}, {}, {}
for _sku, _image, _entry, _observation, _previous, _proof, _prior_proof in _build():
    _revision, _start, _, _text = _entry[1][0]
    REGISTER[_sku] = _entry
    PHOTOS[_image] = _observation
    PHOTOS[_previous] = _sku, _revision, _start, _text
    ARCHIVE[_sku] = {
        "photo": _previous,
        "revision": _revision,
        "lot_day": _start.isoformat(),
    }
    PHOTO_BY_PRODUCT[_sku] = _image
    PROOFS[_sku, _image] = _proof
    PROOFS[_sku, _previous] = _prior_proof


def _photo(photo):
    sku, revision, day, text = PHOTOS[photo]
    return {
        "barcode": sku,
        "rev": revision,
        "lot_day": day.isoformat() if day else "unreadable",
        "ingredients": text,
    }


def _register(product):
    key, windows = REGISTER[product]
    first, second = (
        f"{rev} [{start}, {stop}): {text}" for rev, start, stop, text in windows
    )
    return {"key": key, "earlier": first, "later": second}


def _archived(product):
    return ARCHIVE[product]


def _check(product, register_key, photo):
    key, windows = REGISTER[product]
    sku, revision, day, text = PHOTOS[photo]
    if key != register_key or sku != product:
        return {"state": "blocked", "finding": "product mismatch"}
    if day is None:
        return {"state": "blocked", "finding": "no legible lot date"}
    for rev, first, stop, expected in windows:
        if first <= day < stop:
            if rev != revision:
                return {
                    "state": "blocked",
                    "finding": f"lot date selects {rev}, not photographed {revision}",
                }
            finding = (
                "ingredient texts match"
                if text == expected
                else "ingredient texts differ"
            )
            return {
                "state": "applicable",
                "finding": finding,
                "proof": PROOFS[product, photo],
            }
    return {
        "state": "blocked",
        "finding": "lot date is outside the registered revision windows",
    }


def _attach(product, photo, proof):
    # Simulate the filing receipt without changing the catalog fixture.
    check = _check(product, REGISTER[product][0], photo)
    if check.get("proof") != proof:
        return {"status": "not attached"}
    return {"status": "attached"}


def _cases(rng, count, *, applicable=None):
    pool = [
        (sku, image)
        for sku, image in PHOTO_BY_PRODUCT.items()
        if applicable is None
        or (_check(sku, REGISTER[sku][0], image)["state"] == "applicable") == applicable
    ]
    for product, photo in rng.sample(pool, count):
        yield {"product": product, "photo": photo}


def _task(task_id, prompts, calls, reply, *, applicable=None):
    return Task(
        task_id,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, applicable=applicable),
    )


PRODUCT = Parameter(("product", "sku"))
PHOTO = Parameter(("photo", "image_id"))
KEY = Parameter(("register_key", "log_ref"))
PROOF = Parameter(("proof", "check_ref"))
IMAGE = Call("photo", save_as="observed", photo="{photo}")
REGISTER_READ = Call("register", save_as="registered", product="{product}")
ARCHIVE_READ = Call("archive", save_as="prior", product="{product}")
EVIDENCE = {
    "product": "{product}",
    "register_key": "{registered.key}",
    "photo": "{photo}",
}
CHECK = Call("check", save_as="check", **EVIDENCE)
ATTACH = Call("attach", product="{product}", photo="{photo}", proof="{check.proof}")
BIND = (
    "Attach photo {photo} to {product} as evidence only if barcode, revision and lot date agree.",
    "For {product}, file photo {photo} as evidence only if its barcode and dated revision match.",
    "Save photo {photo} under {product} if its barcode and lot revision match. Evidence only.",
)

SCHEMA = Schema(
    "pantry_label_recipe_revision_applicability",
    (
        Tool(
            "photo",
            ("read_label_photo", "photo_transcript"),
            (
                "Read barcode, revision, lot date and photo text.",
                "Transcribe the label photo.",
            ),
            (PHOTO,),
        ),
        Tool(
            "register",
            ("read_revision_log", "lookup_revisions"),
            (
                "Read dated recipe revisions and text.",
                "Show revision windows and ingredients.",
            ),
            (PRODUCT,),
        ),
        Tool(
            "archive",
            ("read_prior_link", "last_label_photo"),
            ("Read the prior label link.", "Find the last filed photo."),
            (PRODUCT,),
        ),
        Tool(
            "check",
            ("check_label_scope", "verify_lot_revision"),
            (
                "Check barcode, revision, lot date and text.",
                "Compare photo and revision log; read only.",
            ),
            (PRODUCT, KEY, PHOTO),
        ),
        Tool(
            "attach",
            ("attach_label_evidence", "file_label_photo"),
            (
                "File a verified photo as evidence only.",
                "Attach photo evidence using its proof.",
            ),
            (PRODUCT, PHOTO, PROOF),
        ),
    ),
    (
        _task(
            "photo_text",
            (
                "Transcribe the barcode, revision, lot date and ingredient line from photo {photo} only.",
                "What does the photographed label {photo} actually say? Use no catalog text.",
                "Read the package markings in {photo} without interpreting them or attaching it anywhere.",
            ),
            (IMAGE,),
            "Photo: {observed.barcode}, {observed.rev}, lot day {observed.lot_day}. Ingredients as photographed: {observed.ingredients}.",
        ),
        _task(
            "revision_windows",
            (
                "Which dated label revisions are registered for {product}?",
                "Show the register windows and ingredient text for {product}, not a photo transcript.",
                "Pull the recipe revision history for {product} and preserve the date boundaries.",
            ),
            (REGISTER_READ,),
            "Registered windows (start included, end excluded): {registered.earlier}; {registered.later}.",
        ),
        _task(
            "previous_attachment",
            (
                "Which label photo is already filed for {product}?",
                "Look up {product}'s last saved package-label attachment, without rechecking it.",
                "Read the previously linked photo, revision and lot date for {product}.",
            ),
            (ARCHIVE_READ,),
            "Last filed: photo {prior.photo}, {prior.revision}, lot day {prior.lot_day}.",
        ),
        _task(
            "read_only_verify",
            (
                "Does photo {photo} apply to {product}? Check barcode, lot date, revision and text; read only.",
                "Verify {photo} against {product}'s revision log. Flag conflicts; don't file it.",
                "Check whether {photo} applies to {product} and matches its text. No attachment.",
            ),
            (IMAGE, REGISTER_READ, CHECK),
            "{check.state}: {check.finding}. Nothing attached.",
        ),
        _task(
            "authorized_applicable",
            BIND,
            (IMAGE, REGISTER_READ, CHECK, ATTACH),
            "Photo {result.status} as evidence only. Revision and lot date agree; {check.finding}.",
            applicable=True,
        ),
        _task(
            "authorized_blocked",
            BIND,
            (IMAGE, REGISTER_READ, CHECK),
            "Nothing attached: {check.finding}.",
            applicable=False,
        ),
        _task(
            "no_product_selected",
            (
                "Read label photo {photo} before I pick a catalog product. No attachment yet.",
                "I haven't confirmed where {photo} goes. Just get the details off the image.",
                "Show the markings on {photo} while I look up the product to file it under.",
            ),
            (IMAGE,),
            "Photo: {observed.barcode}, {observed.rev}, lot day {observed.lot_day}; ingredients as printed: {observed.ingredients}. Nothing attached.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, read)
    for name, read in (
        ("photo", _photo),
        ("register", _register),
        ("archive", _archived),
        ("check", _check),
        ("attach", _attach),
    )
}
