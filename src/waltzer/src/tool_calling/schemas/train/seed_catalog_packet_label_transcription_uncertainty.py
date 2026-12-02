"""Keep packet handwriting, possible readings, and donor-index clues separate."""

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


LABELS = (
    ("Amber", "A?ber", "Amber / Alber", "Am?er"),
    ("Willow", "Wi?low", "Willow / Witlow", "W?llow"),
    ("Marble", "Mar?le", "Marble / Markle", "Ma?ble"),
    ("Cinder", "Cin?er", "Cinder / Cinter", "Ci?der"),
    ("Tallow", "Tal?ow", "Tallow / Taltow", "Ta?low"),
    ("Harbor", "Ha?bor", "Harbor / Halbor", "Harb?r"),
)


def _fixtures():
    """Assign independent legibility, blind review, and donor-index evidence."""
    rng = Random(270601)
    refs = iter(rng.sample(range(12000, 99000), 3600))
    scans, reviews, indices = {}, {}, {}
    for _ in range(1200):
        packet, slip, entry = (f"AR{next(refs)}" for _ in range(3))
        clear, partial, alternatives, shifted = rng.choice(LABELS)
        legibility = rng.choice(("clear", "partial", "unreadable"))
        literal, readings = {
            "clear": (clear, "none"),
            "partial": (partial, alternatives),
            "unreadable": ("[illegible]", "none"),
        }[legibility]
        blind = rng.choice((clear, partial, shifted, "[illegible]"))
        index = rng.choice((clear, alternatives.split(" / ")[1], "no matching entry"))
        scans[packet] = {
            "literal": literal,
            "alternates": readings,
            "review": slip,
            "index": entry,
        }
        reviews[slip] = blind
        indices[entry] = index
    return scans, reviews, indices


SCANS, REVIEWS, INDICES = _fixtures()


def _cases(rng, count):
    """Reuse records across intents; select prompt-visible references and sample text."""
    for packet in rng.sample(tuple(SCANS), count):
        scan = SCANS[packet]
        mark = rng.choice(("?", "[illegible]"))
        example = rng.choice(LABELS)[1] if mark == "?" else mark
        yield {
            "packet": packet,
            "review": scan["review"],
            "index": scan["index"],
            "mark": mark,
            "example": example,
        }


def _scan(packet):
    """Read one scan worksheet, including links to separate sources."""
    return SCANS[packet]


def _index(entry):
    """Read a donor-index clue without transcribing the scan."""
    return {"clue": INDICES[entry]}


def _review(slip):
    """Read the blind reviewer's transcription, not the first reader's."""
    return {"literal": REVIEWS[slip]}


def _compare(slip, literal):
    """Compare the supplied literal with the blind review, without adjudicating."""
    blind = REVIEWS[slip]
    if literal == blind:
        return {"review": blind, "finding": "The readers agree on the literal record."}
    return {
        "review": blind,
        "finding": "The readers disagree; leave the discrepancy open.",
    }


def _notation(mark):
    """Explain a catalog symbol independently of any packet record."""
    return {
        "meaning": {
            "?": "one uncertain character",
            "[illegible]": "no defensible reading",
        }[mark]
    }


def _task(task_id, prompts, *steps, reply):
    """Use one prompt pool for all evidence outcomes in this intent."""
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "seed_catalog_packet_label_transcription_uncertainty",
    (
        Tool(
            "scan",
            ("read_label_scan", "scan_worksheet"),
            (
                "Read literal label, alternatives and source links.",
                "Fetch a scan reader's worksheet.",
            ),
            (Parameter(("packet", "catalog_ref")),),
        ),
        Tool(
            "index",
            ("read_donor_index", "donor_clue"),
            (
                "Read donor index by entry reference.",
                "Find a donor-index clue, not label text.",
            ),
            (Parameter(("entry", "index_ref")),),
        ),
        Tool(
            "review",
            ("read_blind_review", "second_reading"),
            ("Read independent transcription by slip.", "Open a blind reader's slip."),
            (Parameter(("slip", "review_ref")),),
        ),
        Tool(
            "compare",
            ("compare_blind_review", "check_literal_reading"),
            (
                "Compare a literal with the blind slip.",
                "Check literal agreement against a second reader.",
            ),
            (Parameter(("slip", "review_ref")), Parameter(("literal", "scan_text"))),
        ),
        Tool(
            "notation",
            ("read_transcription_key", "label_notation"),
            ("Explain a transcription marker.", "Look up a label uncertainty symbol."),
            (Parameter(("mark", "symbol")),),
        ),
    ),
    (
        _task(
            "literal_only",
            (
                "What did the scan reader write for packet {packet}? Keep guesses separate.",
                "Transcribe {packet} as seen, including gaps, and list possible readings separately.",
                "Give me the literal and any alternate readings on the worksheet for {packet}.",
            ),
            Call("scan", packet="{packet}"),
            reply="Literal: {result.literal}. Alternate readings: {result.alternates}.",
        ),
        _task(
            "index_only",
            (
                "Donor index entry {index}: what's the recorded clue, not the handwriting?",
                "For packet {packet}, read index entry {index} without transcribing the label.",
                "Check donor entry {index}. Leave its text separate from the scan.",
            ),
            Call("index", entry="{index}"),
            reply="Donor-index clue: {result.clue}. This is not a label transcription.",
        ),
        _task(
            "blind_only",
            (
                "What text did the blind reader record on slip {review}?",
                "Read slip {review} by itself, not the packet scan or index.",
                "I need only the independent reviewer's literal for {review}.",
            ),
            Call("review", slip="{review}"),
            reply="Blind reader: {result.literal}.",
        ),
        _task(
            "double_read",
            (
                "For {packet}, check the scan literal against its linked blind review. Don't edit.",
                "Does the scan reader agree with the independent review for {packet}? Compare the literal records.",
                "Verify the literal on {packet} using the linked second reader, not the donor file.",
            ),
            Call("scan", save_as="scan", packet="{packet}"),
            Call("compare", slip="{scan.review}", literal="{scan.literal}"),
            reply="Scan: {scan.literal}; blind review: {result.review}. {result.finding}",
        ),
        _task(
            "separate_sources",
            (
                "Read {packet} and its linked donor clue, but do not fill gaps from the index.",
                "For {packet}, list the scan literal, possible readings and linked index clue as separate fields.",
                "Compare paperwork for {packet} without turning the donor entry into label text.",
            ),
            Call("scan", save_as="scan", packet="{packet}"),
            Call("index", entry="{scan.index}"),
            reply="Literal: {scan.literal}. Alternatives: {scan.alternates}. Index only: {result.clue}.",
        ),
        _task(
            "hold_unconfirmed",
            (
                "Someone wants packet {packet} renamed from donor entry {index}; I haven't seen the label. What's the index basis?",
                "There's a proposed label correction for {packet} based on {index} alone. Check the clue, but don't apply it.",
                "Look up {index} for {packet}. I have no label evidence to authorize replacing the text.",
            ),
            Call("index", entry="{index}"),
            reply="The index says: {result.clue}. That alone doesn't establish the label text; no change made.",
        ),
        _task(
            "symbol",
            (
                "What does '{mark}' mean in this catalog's label notes?",
                "Decode the marker '{mark}' in the example '{example}'.",
                "Explain the '{mark}' transcription marker, not the donor's reading.",
            ),
            Call("notation", mark="{mark}"),
            reply="In a literal transcription, '{mark}' means {result.meaning}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "index": (direct_case, _index),
    "review": (direct_case, _review),
    "compare": (direct_case, _compare),
    "notation": (direct_case, _notation),
}
