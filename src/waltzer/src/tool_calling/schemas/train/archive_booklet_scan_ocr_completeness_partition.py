"""Keep page images, region text coverage, and reading order separate."""

import random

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


def _records():
    rng = random.Random(9136)
    pages = iter(rng.sample(range(1000, 9900), 1400))
    marks = ("oak", "reed", "fern", "larch", "iris", "rose")
    snippets = ("Monday", "Tuesday", "July", "May", "South", "West", "River", "Field")
    for number in rng.sample(range(1000, 9900), 700):
        booklet, folio = f"B{number}", str(rng.randint(2, 35))
        for section, mark in zip(("main", "appendix"), rng.sample(marks, 2)):
            page = f"P{next(pages)}"
            planned = tuple(rng.sample(("body", "caption", "note", "heading"), 2))
            claim = rng.choice(("complete", "incomplete"))
            if rng.randrange(5) == 0:
                image = None
            else:
                image = (
                    rng.choice((None, mark, mark, rng.choice(marks), "cropped")),
                    mark,
                )
            text = {}
            for region in planned:
                source = rng.choice(snippets)
                stored = rng.choice((None, source, source, rng.choice(snippets)))
                text[region] = stored, source if rng.randrange(4) else None
            observed_order = rng.choice(
                (None, planned, planned, planned[::-1], planned[:1])
            )
            checked_order = planned if rng.randrange(4) else None
            yield (
                (booklet, section, folio),
                (page, claim, image, text, observed_order, checked_order),
            )


_REGISTER = dict(_records())
_PAGES = {entry[0]: entry[2:] for entry in _REGISTER.values()}


def _locate(booklet, section, folio):
    page, claim, *_ = _REGISTER[booklet, section, folio]
    return {"page": page, "operator": claim}


def _status(recorded, reference):
    if recorded is None:
        return "absent"
    if reference is None:
        return "unverified"
    return "verified" if recorded == reference else "incorrect"


def _image(page):
    image, *_ = _PAGES[page]
    if image is None:
        return {"image": "absent", "evidence": "no page image in the package"}
    observed, expected = image
    if observed is None:
        return {"image": "unverified", "evidence": "file present; no image review"}
    evidence = (
        "required page area cropped"
        if observed == "cropped"
        else f"seen mark {observed}; expected {expected}"
    )
    return {"image": _status(observed, expected), "evidence": evidence}


def _regions(page):
    _, text, *_ = _PAGES[page]
    statuses = {region: _status(*evidence) for region, evidence in text.items()}
    return {"zones": statuses}


def _order(page):
    _, text, recorded, reference = _PAGES[page]
    missing = [
        region for region in text if recorded is not None and region not in recorded
    ]
    status = "incomplete" if missing else _status(recorded, reference)
    return {
        "order": status,
        "file": " > ".join(recorded) if recorded else "none",
        "review": " > ".join(reference) if reference else "not reviewed",
        "finding": f"incomplete (missing {', '.join(missing)})" if missing else status,
    }


def _partition(page, claim):
    image = _image(page)["image"]
    zones = _regions(page)["zones"]
    order = _order(page)["order"]
    states = (image, *zones.values(), order)
    if all(state == "verified" for state in states):
        finding = "complete; log " + ("agrees" if claim == "complete" else "disagrees")
    elif any(state in ("absent", "incorrect", "incomplete") for state in states):
        finding = "incomplete; log " + (
            "agrees" if claim == "incomplete" else "disagrees"
        )
    else:
        finding = "not verified; cannot confirm the log"
    return {
        "image": image,
        "ocr": ", ".join(f"{name} {state}" for name, state in zones.items()),
        "order": order,
        "finding": finding,
    }


def _cases(rng, count):
    for key in rng.sample(tuple(_REGISTER), count):
        booklet, section, folio = key
        yield {
            "booklet": booklet,
            "section": section,
            "folio": folio,
            "page": _REGISTER[key][0],
        }


PAGE = Parameter(("page", "page_key"))
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("locate", _locate),
        ("image", _image),
        ("regions", _regions),
        ("order", _order),
        ("partition", _partition),
    )
}

SCHEMA = Schema(
    "archive_booklet_scan_ocr_completeness_partition",
    (
        Tool(
            "locate",
            ("read_page_register", "resolve_physical_page"),
            (
                "Find a physical page key and its logged status.",
                "Get the page and claim for an exact folio and section.",
            ),
            (
                Parameter(("booklet", "volume")),
                Parameter(("section", "division")),
                Parameter(("folio", "printed_page")),
            ),
        ),
        Tool(
            "image",
            ("read_image_review", "inspect_page_image"),
            (
                "Read presence and visual identity of the page image.",
                "Check the image layer only.",
            ),
            (PAGE,),
        ),
        Tool(
            "regions",
            ("read_ocr_zone_statuses", "inspect_text_regions"),
            (
                "Read OCR text evidence by zone on one page.",
                "Check regional text, not image or sequence.",
            ),
            (PAGE,),
        ),
        Tool(
            "order",
            ("read_order_review", "inspect_zone_sequence"),
            (
                "Compare stored zone order with the independent review.",
                "Read the file and reviewed reading order for one page.",
            ),
            (PAGE,),
        ),
        Tool(
            "partition",
            ("verify_page_layers", "audit_scan_and_ocr"),
            (
                "Check image, OCR and order evidence against a logged claim.",
                "Verify a page's completeness across three separate layers.",
            ),
            (PAGE, Parameter(("claim", "logged_status"))),
        ),
    ),
    (
        Task(
            "verify_page_layers",
            (
                (
                    User(
                        (
                            "Verify the log for {booklet}, {section} folio {folio}. Break out image, OCR regions, and reading order.",
                            "Does {booklet}'s {section} folio {folio} match its completeness entry? Report the three layers separately.",
                            "Audit the exact page at {section} folio {folio} in {booklet}: image, OCR by region, and reading order versus the log.",
                        )
                    ),
                    Call(
                        "locate",
                        booklet="{booklet}",
                        section="{section}",
                        folio="{folio}",
                        save_as="entry",
                    ),
                    Call("partition", page="{entry.page}", claim="{entry.operator}"),
                    Assistant(
                        (
                            "{entry.page}: image {result.image}; OCR {result.ocr}; reading order {result.order}. Overall: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_image_only",
            (
                (
                    User(
                        (
                            "Was the image itself verified for {page}? Ignore text and reading order.",
                            "Give me the image evidence for exact page {page}; no OCR check.",
                            "Is the actual page image valid at {page}, whether or not there's OCR?",
                        )
                    ),
                    Call("image", page="{page}"),
                    Assistant(("Image {result.image}: {result.evidence}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_sequence",
            (
                (
                    User(
                        (
                            "For {page}, compare the order in the OCR file with the reviewed visual order.",
                            "Show stored versus reviewed reading order on {page}; don't judge its text.",
                            "Has the zone sequence on {page} been verified? Give both orders where known.",
                        )
                    ),
                    Call("order", page="{page}"),
                    Assistant(
                        (
                            "Reading order is {result.finding}. Stored: {result.file}; review: {result.review}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_unclear_text_fix",
            (
                (
                    User(
                        (
                            "There's a note to fix some OCR on {page}, but it doesn't name the region or correction. What does the region evidence show?",
                            "Someone asked for an unspecified text correction on {page}. Read the zone review before any editing.",
                            "What do we know about each OCR region on {page}? The correction request gives neither a zone nor replacement text.",
                        )
                    ),
                    Call("regions", page="{page}"),
                    Assistant(
                        (
                            "OCR region states: {result.zones}. No edit made; the correction has not been specified.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_logged_page",
            (
                (
                    User(
                        (
                            "Show the page key and operator status for {booklet}, {section} folio {folio}, as logged.",
                            "Read the register, not the scans, for {booklet}'s {section} folio {folio}.",
                            "What's currently on file for {section} folio {folio} in {booklet}? I want the exact page key and logged claim.",
                        )
                    ),
                    Call(
                        "locate",
                        booklet="{booklet}",
                        section="{section}",
                        folio="{folio}",
                    ),
                    Assistant(
                        (
                            "Page {result.page} is logged as {result.operator}; I haven't checked the evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
