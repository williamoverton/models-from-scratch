"""Count cancellation strikes, printed impressions, and physical pieces on different bases."""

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


PANELS = {}
STRIKES = {}
FACES = {}
SEAMS = {}
RECOUNTS = {}
SEAM_CUES = {
    "one paper": ("continuous fibers", "unbroken watermark", "continuous backing"),
    "separate": ("two cut edges", "divided margins", "open paper gap"),
    "covered": ("hinge conceals join", "lip conceals join", "repair conceals join"),
}


def _populate():
    rng = Random(6921)
    numbers = rng.sample(range(1000, 9999), 256)
    refs = [rng.sample(range(10**8, 10**9), len(numbers)) for _ in "IFMS"]
    for n, *keys in zip(numbers, *refs, strict=True):
        ink, face, mount, side = (
            f"{prefix}{key}" for prefix, key in zip("IFMS", keys, strict=True)
        )
        frames = rng.randint(2, 4)
        labels = rng.sample(
            (
                "bell",
                "ship",
                "bird",
                "leaf",
                "tower",
                "ferry",
                "drum",
                "deer",
                "moon",
                "rose",
                "oak",
                "pike",
                "mill",
                "stag",
                "bridge",
                "hare",
            ),
            frames,
        )
        boundaries = [rng.choice(tuple(SEAM_CUES)) for _ in range(frames - 1)]
        groups = ["A"]
        for _ in range(1, frames):
            groups.append(chr(ord(groups[-1]) + (rng.random() < 0.55)))
        STRIKES[ink] = {
            "strikes": len(set(groups)),
            "map": ", ".join(
                f"{label}:{group}" for label, group in zip(labels, groups)
            ),
        }
        FACES[face] = {"impressions": frames, "motifs": ", ".join(labels), "side": side}
        independent = list(labels)
        change = rng.choice(("same", "same", "merged", "split"))
        if change == "merged":
            position = rng.randrange(frames - 1)
            independent[position : position + 2] = [
                "/".join(independent[position : position + 2])
            ]
        elif change == "split":
            independent.insert(rng.randrange(frames), "faint fragment")
        RECOUNTS[side] = {
            "impressions": len(independent),
            "motifs": ", ".join(independent),
        }
        SEAMS[mount] = [
            (boundary, rng.choice(SEAM_CUES[boundary])) for boundary in boundaries
        ]
        PANELS[f"P{n}"] = {"ink": ink, "face": face, "mount": mount}


_populate()


def _panel(panel):
    return PANELS[panel]


def _strikes(ink):
    return STRIKES[ink]


def _faces(face):
    return FACES[face]


def _mount(mount):
    seams = SEAMS[mount]
    low = 1 + sum(state == "separate" for state, _ in seams)
    high = low + sum(state == "covered" for state, _ in seams)
    return {
        "seams": ", ".join(cue for _, cue in seams),
        "bounds": str(low) if low == high else f"{low}–{high}",
        "finding": "The piece count is exact within the observed strip."
        if low == high
        else "Do not record an exact piece count.",
    }


def _recount(side):
    return RECOUNTS[side]


def _cases(rng, count):
    for panel in rng.sample(tuple(PANELS), count):
        sources = PANELS[panel]
        front = FACES[sources["face"]]
        second = RECOUNTS[front["side"]]
        yield {
            "panel": panel,
            **sources,
            "check": "The views agree on the impression count."
            if front["impressions"] == second["impressions"]
            else "The views disagree on the impression count; leave it unverified.",
        }


PANEL = Parameter(("panel", "strip_ref"))
INK = Parameter(("ink", "cancel_map_ref"))
FACE = Parameter(("face", "face_sheet"))
MOUNT = Parameter(("mount", "seam_sheet"))
ALL_COUNTS = User(
    (
        "For strip {panel}, count distinct cancel strikes, visible printed impressions, and physical stamps backing those impressions separately. Use seam bounds for the last count.",
        "Audit all three counts for {panel}: shared ink strikes, visible design impressions, and defensible physical pieces. Don't give an exact piece count if seams are unresolved.",
        "On {panel}, how many distinct cancels and printed impressions are visible? Also give the supported physical-piece count or range, for those impressions only.",
    )
)
SCHEMA = Schema(
    id="stamp_album_cancel_overlap_stamp_count_basis",
    tools=(
        Tool(
            "panel",
            ("read_strip_evidence_links", "get_count_sources"),
            (
                "Find the ink, face and seam sheets for an album strip.",
                "Read linked evidence references for the three count bases.",
            ),
            (PANEL,),
        ),
        Tool(
            "strikes",
            ("count_distinct_strikes", "read_cancel_groups"),
            (
                "Count connected cancels once, even when they cross several impressions.",
                "Read independently traced strike groups and their count.",
            ),
            (INK,),
        ),
        Tool(
            "faces",
            ("count_visible_impressions", "read_printed_motifs"),
            (
                "Count printed design impressions in the front view, not ink strikes or pieces.",
                "Read visible impression tally, motifs, and a second-view reference.",
            ),
            (FACE,),
        ),
        Tool(
            "mount",
            ("bound_physical_stamps", "read_paper_seams"),
            (
                "Bound the pieces backing visible impressions on a nonstacked strip from its paper seams.",
                "Use confirmed and covered seams to bound physical stamps, not printed designs.",
            ),
            (MOUNT,),
        ),
        Tool(
            "recount",
            ("read_raking_light_tally", "get_second_impression_count"),
            (
                "Read an independent impression tally under raking light.",
                "Retrieve another view's count and identified design impressions.",
            ),
            (Parameter(("side", "second_view_ref")),),
        ),
    ),
    tasks=(
        Task(
            "report_all_bases",
            (
                (
                    ALL_COUNTS,
                    Call("panel", panel="{panel}", save_as="links"),
                    Call("strikes", ink="{links.ink}", save_as="ink_count"),
                    Call("faces", face="{links.face}", save_as="front"),
                    Call("mount", mount="{links.mount}"),
                    Assistant(
                        (
                            "Distinct cancels: {ink_count.strikes}. Front-view impressions: {front.impressions}. Physical stamps backing them: {result.bounds}. Seams in order: {result.seams}. {result.finding}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "strikes_only",
            (
                (
                    User(
                        (
                            "On ink sheet {ink}, count distinct cancellations once each, even across designs.",
                            "How many traced strikes are on {ink}? Show the shared groups.",
                            "Use {ink} for the number of cancel strikes, not motifs or stamps.",
                        )
                    ),
                    Call("strikes", ink="{ink}"),
                    Assistant(
                        (
                            "Distinct cancel strikes: {result.strikes}. Impression-to-strike map: {result.map}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "impressions_only",
            (
                (
                    User(
                        (
                            "Count only the visible print impressions on face sheet {face}.",
                            "Which designs are visible in {face}, and how many impressions do they make?",
                            "Read the front-view impression tally on {face}, without inferring a piece count.",
                        )
                    ),
                    Call("faces", face="{face}"),
                    Assistant(
                        (
                            "Visible impressions: {result.impressions} ({result.motifs}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "paper_bounds_only",
            (
                (
                    User(
                        (
                            "From seam sheet {mount}, how many physical pieces back the visible impressions? Leave a range if needed.",
                            "Use {mount}'s actual paper boundaries to bound the physical stamp count for its visible designs.",
                            "Check {mount} for physical stamps, not strikes; if any join is covered, don't assume it is separate.",
                        )
                    ),
                    Call("mount", mount="{mount}"),
                    Assistant(
                        (
                            "Physical pieces backing visible impressions: {result.bounds}. Seams in order: {result.seams}. {result.finding}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_impressions",
            (
                (
                    User(
                        (
                            "Does the independent raking-light observation agree with face sheet {face}'s impression count?",
                            "Compare the visible impression tally of {face} and its second view.",
                            "Check {face} against the linked second tally; report any count disagreement rather than reconciling it by guesswork.",
                        )
                    ),
                    Call("faces", face="{face}", save_as="front"),
                    Call("recount", side="{front.side}"),
                    Assistant(
                        (
                            "Front: {front.impressions}. Raking-light view: {result.impressions}. {check}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "panel": (direct_case, _panel),
    "strikes": (direct_case, _strikes),
    "faces": (direct_case, _faces),
    "mount": (direct_case, _mount),
    "recount": (direct_case, _recount),
}
