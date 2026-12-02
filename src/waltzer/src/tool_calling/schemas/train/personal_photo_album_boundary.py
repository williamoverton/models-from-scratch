"""Draft a split only when two clocks support the requested gap."""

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


def _albums():
    rng = Random(2580)
    ids = rng.sample(range(1000, 10000), 36)
    rows = {}
    for i, key in enumerate(ids):
        start = rng.randrange(450, 900)
        offset = rng.choice((-420, -360, 60, 120))
        delta = rng.choice((-60, 0, 60))
        gap = rng.randrange(22, 111)
        kind = i % 4
        reference = gap if kind < 2 else gap + rng.choice((-7, 7))
        rows[f"PA{key}"] = (
            f"IMG{rng.randrange(1000, 9500)}",
            start,
            start + gap + delta,
            offset,
            None if kind == 3 else offset + delta,
            reference,
            rng.choice(("none", "before IMG421", "before IMG108 and IMG316")),
        )
    return rows


ALBUMS = _albums()


def _clock(album):
    photo, left, right, left_zone, right_zone, _, _ = ALBUMS[album]
    result = {"next": photo}
    if right_zone is None:
        return result | {"gap": "unknown", "offsets": "next photo lacks a UTC offset"}
    return result | {
        "gap": right - right_zone - (left - left_zone),
        "offsets": "both recorded",
    }


def _journal(album):
    return {"gap": ALBUMS[album][5], "clock": "independent GPS log"}


def _compare(exif, gps, minimum):
    if exif == "unknown":
        return {
            "finding": "the next photo has no UTC offset; the clock gap is ambiguous"
        }
    if exif != gps:
        return {"finding": "the camera and GPS gaps disagree; check the camera offsets"}
    if int(exif) < int(minimum):
        return {
            "finding": f"the confirmed {exif}-minute gap is below {minimum} minutes"
        }
    return {"finding": f"both clocks show {exif} minutes", "gap": exif}


def _stage(album, before):
    return {"status": "draft", "split_before": before}


def _drafts(album):
    return {"drafts": ALBUMS[album][6]}


def _cases(rng, count, branch=None):
    intervals = [
        (album, _clock(album)["gap"], _journal(album)["gap"]) for album in ALBUMS
    ]
    agreed = [(album, gps) for album, exif, gps in intervals if exif == gps]
    uncertain = [album for album, exif, gps in intervals if exif != gps]
    gaps = [gap for _, gap in agreed]
    for _ in range(count):
        minimum = rng.randint(min(gaps) + 1, max(gaps))
        if branch in ("stage", "short"):
            pool = [
                album
                for album, gap in agreed
                if (gap >= minimum) == (branch == "stage")
            ]
        elif branch == "uncertain":
            pool = uncertain
        else:
            pool = tuple(ALBUMS)
        yield {"album": rng.choice(pool), "minimum": minimum}


ALBUM = Parameter(("album", "collection"))
CLOCK = Call("clock", album="{album}", save_as="camera")
JOURNAL = Call("journal", album="{album}", save_as="log")
COMPARE = Call("compare", exif="{camera.gap}", gps="{log.gap}", minimum="{minimum}")
REVIEW = User(
    (
        "In {album}, stage a split at the reviewed gap if it is at least {minimum} minutes and the camera and GPS clocks agree. Flag any clock issue.",
        "For {album}, make a boundary draft only for a camera/GPS-confirmed gap of {minimum} minutes or more. Tell me if the clocks are ambiguous.",
        "Split draft for {album}: minimum {minimum} min, only if both clocks confirm it. Call out uncertain offsets; leave the album untouched.",
    )
)
NO_DRAFT = Assistant(("No split staged: {result.finding}.",))

SCHEMA = Schema(
    id="personal_photo_album_boundary",
    offer_all_tools=True,
    tools=(
        Tool(
            "clock",
            ("camera_gap", "exif_interval"),
            (
                "Read the reviewed pair's EXIF gap in minutes and the next photo.",
                "Measure the gap at the album's review point using camera offsets.",
            ),
            (ALBUM,),
        ),
        Tool(
            "journal",
            ("gps_gap", "trip_clock_log"),
            (
                "Read the independent GPS gap in minutes at the review point.",
                "Look up the reviewed pair's elapsed minutes in the GPS log.",
            ),
            (ALBUM,),
        ),
        Tool(
            "compare",
            ("compare_clocks", "check_event_gap"),
            (
                "Compare EXIF and GPS gap minutes against an inclusive minimum.",
                "Check two observed gaps for agreement and threshold fit.",
            ),
            (
                Parameter(("exif", "camera_minutes")),
                Parameter(("gps", "log_minutes")),
                Parameter(("minimum", "min_minutes")),
            ),
        ),
        Tool(
            "stage",
            ("stage_split", "draft_boundary"),
            (
                "Save a draft split before a photo without changing album membership.",
                "Stage a boundary before the given image; do not apply it.",
            ),
            (ALBUM, Parameter(("before", "next_image"))),
        ),
        Tool(
            "drafts",
            ("album_drafts", "list_splits"),
            (
                "Read existing boundary drafts for an album.",
                "List saved split proposals.",
            ),
            (ALBUM,),
        ),
    ),
    tasks=(
        Task(
            "stage_confirmed_gap",
            (
                (
                    REVIEW,
                    CLOCK,
                    JOURNAL,
                    COMPARE,
                    Call(
                        "stage",
                        album="{album}",
                        before="{camera.next}",
                        save_as="draft",
                    ),
                    Assistant(
                        (
                            "Staged a split before {draft.split_before}; {result.finding}. The album is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="stage"),
        ),
        Task(
            "below_minimum",
            ((REVIEW, CLOCK, JOURNAL, COMPARE, NO_DRAFT),),
            partial(_cases, branch="short"),
        ),
        Task(
            "clock_uncertain",
            ((REVIEW, CLOCK, JOURNAL, COMPARE, NO_DRAFT),),
            partial(_cases, branch="uncertain"),
        ),
        Task(
            "camera_only",
            (
                (
                    User(
                        (
                            "Read the EXIF gap at the review point in {album}.",
                            "For {album}, what interval do the camera timestamps show? No draft.",
                            "Check only the camera clock for the reviewed pair in {album}.",
                        )
                    ),
                    CLOCK,
                    Assistant(
                        (
                            "EXIF gap in minutes: {camera.gap}. Offsets: {camera.offsets}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "gps_only",
            (
                (
                    User(
                        (
                            "How long is the gap in the GPS log for {album}?",
                            "Check the trip log's elapsed time at the review point in {album}.",
                            "For {album}, show the GPS interval only; I'm comparing clocks myself.",
                        )
                    ),
                    JOURNAL,
                    Assistant(("The GPS log shows {log.gap} minutes.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "existing_drafts",
            (
                (
                    User(
                        (
                            "What split drafts already exist in {album}?",
                            "Show the staged boundaries for {album}, without drafting another.",
                            "Is there anything in the boundary review queue for {album}?",
                        )
                    ),
                    Call("drafts", album="{album}"),
                    Assistant(("Saved boundaries: {result.drafts}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "clock": (direct_case, _clock),
    "journal": (direct_case, _journal),
    "compare": (direct_case, _compare),
    "stage": (direct_case, _stage),
    "drafts": (direct_case, _drafts),
}
