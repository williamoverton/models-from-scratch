"""Link anonymous accession details to exact overview frames only with corroboration."""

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


def _records():
    rng = Random(39712)
    packets = {}
    for number in rng.sample(range(1100, 9999), 128):
        frames = tuple(f"F{k}" for k in rng.sample(range(100, 990), 3))
        details = tuple(f"D{k}" for k in rng.sample(range(100, 990), 2))
        slips = tuple(f"S{k}" for k in rng.sample(range(100, 990), 2))
        log = {
            slip: tuple(
                rng.sample(frames, rng.choices((0, 1, 2), weights=(2, 5, 3))[0])
            )
            for slip in slips
        }
        # Visual review transcribes detail matches independently of the shoot log.
        reviews = {
            detail: tuple(
                rng.sample(frames, rng.choices((0, 1, 2), weights=(2, 5, 3))[0])
            )
            for detail in details
        }
        inventory = dict(
            zip(
                frames,
                rng.sample(("recto", "verso", "left oblique", "right oblique"), 3),
            )
        )
        packets[f"AC{number}"] = (dict(zip(details, slips)), log, reviews, inventory)
    return packets


PACKETS = _records()


def _card(accession, detail):
    return {"slip": PACKETS[accession][0][detail]}


def _log(accession, slip):
    frames = PACKETS[accession][1].get(slip, ())
    return {"frames": ", ".join(sorted(frames)) or "none"}


def _visual(accession, detail):
    frames = PACKETS[accession][2].get(detail, ())
    return {"matches": ", ".join(sorted(frames)) or "none"}


def _overview(accession, frame):
    return {"view": PACKETS[accession][3].get(frame, "not in accession inventory")}


def _outcome(accession, detail):
    cards, logs, reviews, _ = PACKETS[accession]
    logged, observed = set(logs[cards[detail]]), set(reviews[detail])
    if not logged:
        return "no_provenance"
    if not observed:
        return "no_visual_match"
    if not logged & observed:
        return "conflict"
    if len(logged) != 1 or len(observed) != 1:
        return "ambiguous"
    return "exact_match"


def _link(accession, detail, frame):
    if _outcome(accession, detail) != "exact_match" or PACKETS[accession][2][
        detail
    ] != (frame,):
        return {"status": "refused"}
    return {"linked": frame}


def _cases(rng, count, *, outcome=None):
    pool = [
        (accession, detail)
        for accession, (details, _, _, _) in PACKETS.items()
        for detail in details
        if outcome is None or _outcome(accession, detail) == outcome
    ]
    for accession, detail in rng.choices(pool, k=count):
        cards, _, _, inventory = PACKETS[accession]
        yield {
            "accession": accession,
            "detail": detail,
            "slip": cards[detail],
            "frame": rng.choice(tuple(inventory)),
        }


LINK = User(
    (
        "For {accession} anonymous detail {detail}, link an exact overview frame only if the shoot log and visual match notes each identify the same single frame.",
        "Trace {detail} in {accession} back to an overview. Save a link only on a unique match in both the log and independent detail review.",
        "Can you anchor {accession} detail {detail} to its overview? Create the link only if the log and visual check name exactly one identical frame.",
    )
)


def _review(outcome, answer):
    steps = (
        LINK,
        Call("card", accession="{accession}", detail="{detail}", save_as="card"),
        Call("log", accession="{accession}", slip="{card.slip}", save_as="provenance"),
        Call("visual", accession="{accession}", detail="{detail}", save_as="review"),
    )
    if outcome == "exact_match":
        steps += (
            Call(
                "link",
                accession="{accession}",
                detail="{detail}",
                frame="{provenance.frames}",
            ),
        )
    return Task(
        outcome, ((*steps, Assistant((answer,))),), partial(_cases, outcome=outcome)
    )


def _read(name, prompts, call, answer):
    return Task(name, ((User(prompts), call, Assistant((answer,))),), _cases)


ACCESSION = Parameter(("accession", "packet"))
DETAIL = Parameter(("detail", "detail_image"))
SLIP = Parameter(("slip", "shoot_ticket"))
FRAME = Parameter(("frame", "overview_id"))

SCHEMA = Schema(
    id="kaleidoscope_accession_photo_detail_overview_link",
    tools=(
        Tool(
            "card",
            ("detail_source_card", "read_detail_slip"),
            (
                "Find the shoot slip referenced by an anonymous detail.",
                "Read the detail's source slip pointer.",
            ),
            (ACCESSION, DETAIL),
        ),
        Tool(
            "log",
            ("shoot_log_overviews", "slip_frame_candidates"),
            (
                "Find overview frames recorded for a shoot slip.",
                "Read the shoot log's overview candidates.",
            ),
            (ACCESSION, SLIP),
        ),
        Tool(
            "visual",
            ("detail_match_notes", "compare_detail_views"),
            (
                "Read independent visual matches for a detail.",
                "List exact overview frames supported by appearance review.",
            ),
            (ACCESSION, DETAIL),
        ),
        Tool(
            "overview",
            ("read_overview_frame", "overview_inventory"),
            (
                "Read the recorded view of an exact overview frame.",
                "Look up one frame's overview label.",
            ),
            (ACCESSION, FRAME),
        ),
        Tool(
            "link",
            ("link_detail_to_overview", "save_exact_provenance"),
            (
                "Record a detail link to a corroborated exact overview frame.",
                "Save a verified detail-to-overview provenance link.",
            ),
            (ACCESSION, DETAIL, FRAME),
        ),
    ),
    tasks=(
        _read(
            "source_card",
            (
                "Where should I start tracing {accession} detail {detail}? Just get the slip; don't create a link.",
                "Look up the shoot slip on the source card for {detail} in {accession}. No edits.",
                "For anonymous detail {detail} under {accession}, pull its slip reference only.",
            ),
            Call("card", accession="{accession}", detail="{detail}"),
            "The source card references slip {result.slip}. No link created.",
        ),
        _read(
            "log_only",
            (
                "Which overview frames did the shoot log list for {accession} slip {slip}?",
                "Open the shoot log at {slip} in {accession}; report its overview candidates only.",
                "Read the recorded overview frame IDs for slip {slip} in {accession}, without linking.",
            ),
            Call("log", accession="{accession}", slip="{slip}"),
            "Shoot-log frames: {result.frames}.",
        ),
        _read(
            "visual_only",
            (
                "Which overview frames visually match {accession} detail {detail}? Use the review notes, not the shoot log.",
                "For {detail} in {accession}, report the independent appearance review. Don't link it.",
                "Read the visual comparison for {accession}'s detail {detail}, without a provenance decision.",
            ),
            Call("visual", accession="{accession}", detail="{detail}"),
            "Visual matches: {result.matches}. No provenance link made.",
        ),
        _read(
            "frame_label",
            (
                "What view is on file for {accession} overview {frame}?",
                "Look up {frame} in {accession}'s overview inventory and give the view label.",
                "Open the frame record for {accession} overview {frame}; which view is it?",
            ),
            Call("overview", accession="{accession}", frame="{frame}"),
            "Overview {frame}: {result.view}.",
        ),
        _review(
            "exact_match",
            "Both sources identify {result.linked}. Linked detail {detail} to that frame.",
        ),
        _review(
            "no_provenance",
            "No overview is recorded on the slip. Visual matches ({review.matches}) don't establish provenance; no link.",
        ),
        _review(
            "no_visual_match",
            "The log lists {provenance.frames}, but visual review has no match. No link.",
        ),
        _review(
            "conflict",
            "The log lists {provenance.frames}; visual review matches {review.matches}. They conflict, so I left the detail unlinked.",
        ),
        _review(
            "ambiguous",
            "The log lists {provenance.frames} and review matches {review.matches}. They don't both identify a single exact frame; no link.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("card", _card),
        ("log", _log),
        ("visual", _visual),
        ("overview", _overview),
        ("link", _link),
    )
}
