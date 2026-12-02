"""Reconcile album-level tags without flattening individual performance credits."""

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


PROFILES = {"Road": "Various Artists", "Desk": "V/A", "Loft": "Various"}


def _albums():
    rng = Random(2931)
    rows = {}
    for i, key in enumerate(rng.sample(range(1000, 10000), 1200)):
        profile = rng.choice(tuple(PROFILES))
        leader, artist_a, artist_b = rng.sample(
            ("Cedar Trio", "Mira June", "Tomas Dale", "Blue Keys", "Juno Reid"), 3
        )
        compilation = (i // 6) % 2 == 0
        expected = PROFILES[profile] if compilation else leader
        first_tag = rng.choice((artist_a, "Unknown")) if i % 2 else expected
        other_tag = (expected, rng.choice((artist_b, "Unknown")), "unreadable")[
            (i // 2) % 3
        ]
        files = rng.sample(("01.flac", "02.flac", "03.flac", "04.flac"), 2)
        rows[f"MC{key}"] = (
            profile,
            compilation,
            leader,
            expected,
            first_tag,
            other_tag,
            artist_a,
            artist_b,
            *files,
        )
    return rows


ALBUMS = _albums()


def _scan(album):
    profile, _, _, _, first_tag, other_tag, _, _, focus, other = ALBUMS[album]
    return {
        "shelf": profile,
        "focus": focus,
        "focus_tag": first_tag,
        "other": other,
        "other_tag": other_tag,
    }


def _booklet(album):
    _, compilation, leader, *_ = ALBUMS[album]
    if compilation:
        return {"kind": "compilation", "credit": "none"}
    return {"kind": "artist release", "credit": leader}


def _policy(shelf, kind, credit):
    return {"album_artist": PROFILES[shelf] if kind == "compilation" else credit}


def _track(album, file):
    _, _, _, _, _, other_tag, artist_a, artist_b, focus, other = ALBUMS[album]
    if file == other and other_tag == "unreadable":
        return {"credit": "unreadable"}
    return {"credit": artist_a if file == focus else artist_b}


def _draft(album, file, album_artist):
    return {"status": "draft", "file": file, "album_artist": album_artist}


def _cases(rng, count, branch=None):
    def outcome(row):
        _, _, _, expected, first_tag, other_tag, *_ = row
        focus_wrong = first_tag != expected
        if other_tag == "unreadable":
            return "partial" if focus_wrong else "aligned_partial"
        if other_tag == expected:
            return "focus_only" if focus_wrong else "aligned_complete"
        return "both" if focus_wrong else "other_only"

    pool = tuple(
        album
        for album, row in ALBUMS.items()
        if branch is None or outcome(row) == branch
    )
    for album in rng.sample(pool, count):
        shelf, *_, focus, other = ALBUMS[album]
        yield {"album": album, "file": rng.choice((focus, other)), "shelf": shelf}


ALBUM = Parameter(("album", "release"))
FILE = Parameter(("file", "track_file"))
SCAN = Call("scan", album="{album}", save_as="tags")
BOOKLET = Call("booklet", album="{album}", save_as="sleeve")
DRAFT_FOCUS = Call(
    "draft", album="{album}", file="{tags.focus}", album_artist="{rule.album_artist}"
)
DRAFT_OTHER = Call(
    "draft",
    album="{album}",
    file="{tags.other}",
    album_artist="{rule.album_artist}",
    save_as="other_result",
)
REVIEW = User(
    (
        "For {album}, use the booklet and shelf policy to draft fixes to album artist on readable files only. Preserve track artists; tell me what couldn't be read.",
        "Check the album artist tags in {album} against booklet credits and library rules. Stage any needed corrections for readable tracks, not fixes to performer credits.",
        "Review {album}: draft only album artist changes supported by the booklet and collection policy. Skip unreadable files and don't write any tags.",
    )
)
AUDIT = (
    REVIEW,
    SCAN,
    BOOKLET,
    Call(
        "policy",
        shelf="{tags.shelf}",
        kind="{sleeve.kind}",
        credit="{sleeve.credit}",
        save_as="rule",
    ),
)

SCHEMA = Schema(
    id="music_collection_metadata_conflict",
    offer_all_tools=True,
    tools=(
        Tool(
            "scan",
            ("scan_album_artist", "read_release_tags"),
            (
                "Read album artist tags on both files and identify the policy shelf.",
                "Audit album-level file tags and show unreadable tracks.",
            ),
            (ALBUM,),
        ),
        Tool(
            "booklet",
            ("booklet_release_credit", "read_sleeve_credit"),
            (
                "Read release type and album credit from the independent booklet.",
                "Look up the sleeve's release kind and artist credit.",
            ),
            (ALBUM,),
        ),
        Tool(
            "policy",
            ("album_artist_policy", "resolve_shelf_credit"),
            (
                "Resolve album artist from shelf, release kind and booklet credit.",
                "Apply shelf rules to a booklet credit; compilations use the shelf label.",
            ),
            (
                Parameter(("shelf", "profile")),
                Parameter(("kind", "release_type")),
                Parameter(("credit", "booklet_artist")),
            ),
        ),
        Tool(
            "track",
            ("read_track_artist", "performer_tag"),
            (
                "Read the track artist tag on one audio file.",
                "Look up the individual performer's tag, not the album artist.",
            ),
            (ALBUM, FILE),
        ),
        Tool(
            "draft",
            ("draft_album_artist", "stage_album_tag"),
            (
                "Stage an album artist change for one file; do not write audio tags.",
                "Draft an album-level tag correction without touching the file.",
            ),
            (ALBUM, FILE, Parameter(("album_artist", "new_release_artist"))),
        ),
    ),
    tasks=(
        Task(
            "draft_focus_only",
            (
                AUDIT
                + (
                    DRAFT_FOCUS,
                    Assistant(
                        (
                            "Drafted {result.album_artist} as album artist for {result.file}. {tags.other} already matches; no tags were written.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="focus_only"),
        ),
        Task(
            "draft_other_only",
            (
                AUDIT
                + (
                    DRAFT_OTHER,
                    Assistant(
                        (
                            "Drafted {other_result.album_artist} as album artist for {other_result.file}. {tags.focus} already matches; no tags were written.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="other_only"),
        ),
        Task(
            "draft_both",
            (
                AUDIT
                + (
                    DRAFT_FOCUS,
                    DRAFT_OTHER,
                    Assistant(
                        (
                            "Drafted {result.album_artist} as album artist for both {result.file} and {other_result.file}. No tags were written.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="both"),
        ),
        Task(
            "draft_partial",
            (
                AUDIT
                + (
                    DRAFT_FOCUS,
                    Assistant(
                        (
                            "Drafted {result.album_artist} for {result.file} only. {tags.other} was unreadable and skipped; no tags were written.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="partial"),
        ),
        Task(
            "no_change",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "No draft: both album artist tags already match {rule.album_artist}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="aligned_complete"),
        ),
        Task(
            "no_change_on_readable_file",
            (
                AUDIT
                + (
                    Assistant(
                        (
                            "No draft: {tags.focus} already matches {rule.album_artist}. I couldn't read {tags.other}, so its tag is still unknown.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="aligned_partial"),
        ),
        Task(
            "performer_only",
            (
                (
                    User(
                        (
                            "Read the track artist tag on {file} in {album}, not the album artist.",
                            "Who's listed as performer in {album}'s {file} tag? Don't fix it.",
                            "For {album}, check the individual artist credit on {file}.",
                        )
                    ),
                    Call("track", album="{album}", file="{file}"),
                    Assistant(("Track artist tag: {result.credit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compilation_rule",
            (
                (
                    User(
                        (
                            "What album artist label does my {shelf} shelf use for a compilation with no booklet credit?",
                            "On shelf {shelf}, which album artist goes on a compilation when the sleeve has no artist credit?",
                            "Look up the {shelf} policy for compilation album artist, with no printed credit.",
                        )
                    ),
                    Call("policy", shelf="{shelf}", kind="compilation", credit="none"),
                    Assistant(
                        (
                            "That shelf uses {result.album_artist} for compilation album artist.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "booklet_only",
            (
                (
                    User(
                        (
                            "Does the booklet for {album} say it's a compilation, and whom does it credit?",
                            "Read the sleeve's release type and credit for {album}, not the audio tags.",
                            "What kind of release is printed on {album}'s booklet, and what's the album credit?",
                        )
                    ),
                    BOOKLET,
                    Assistant(
                        (
                            "The booklet says {sleeve.kind}; album credit: {sleeve.credit}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "scan": (direct_case, _scan),
    "booklet": (direct_case, _booklet),
    "policy": (direct_case, _policy),
    "track": (direct_case, _track),
    "draft": (direct_case, _draft),
}
