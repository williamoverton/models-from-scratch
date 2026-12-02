"""Read internal work boundaries without treating a physical binding as multiple objects."""

from dataclasses import dataclass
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


TITLES = (
    "Air",
    "Nocturne",
    "March",
    "Gavotte",
    "Berceuse",
    "Pastorale",
    "Finale",
    "Prelude",
)


@dataclass(frozen=True)
class Opening:
    leaf: str | None
    caption: str | None
    first: int
    last: int
    first_position: str = ""
    last_position: str = ""

    @property
    def span(self):
        return f"{self.first}{self.first_position}–{self.last}{self.last_position}"


def _fixtures():
    rng = Random(60483)
    volumes, collations = {}, {}
    for volume, ticket in zip(
        rng.sample(range(1000, 9999), 768),
        rng.sample(range(1000, 9999), 768),
        strict=True,
    ):
        first_title, second_title, different = rng.sample(TITLES, 3)
        start = rng.randint(2, 9)
        end_first = start + rng.randint(4, 13)
        outcome = rng.choice(
            (
                "match",
                "coincident",
                "missing_leaf",
                "anonymous",
                "wrong_page",
                "title_conflict",
                "shared_page",
            )
        )
        if outcome == "coincident":
            second_title = first_title
        start_second = (
            end_first if outcome == "shared_page" else end_first + rng.randint(1, 3)
        )
        end = start_second + rng.randint(4, 16)
        leaf = (
            None
            if outcome in ("missing_leaf", "anonymous", "shared_page")
            else second_title
        )
        caption = (
            None
            if outcome == "anonymous"
            else different
            if outcome == "title_conflict"
            else second_title
        )
        openings = (
            Opening(
                first_title,
                first_title,
                start,
                end_first,
                last_position=" upper" if outcome == "shared_page" else "",
            ),
            Opening(
                leaf,
                caption,
                start_second,
                end,
                first_position=" lower" if outcome == "shared_page" else "",
            ),
        )
        contents = (
            (first_title, start),
            (second_title, start_second + (1 if outcome == "wrong_page" else 0)),
        )
        binding = rng.choice(
            (
                "sewn through one spine",
                "continuous oversewing",
                "rebound in a single case",
            )
        )
        ref = f"L{ticket}"
        collations[ref] = openings
        volumes[f"V{volume}"] = ref, contents, end + rng.randint(1, 4), binding
    return volumes, collations


VOLUMES, COLLATIONS = _fixtures()


def _contents_text(contents):
    return "; ".join(f"{title} p{page}" for title, page in contents)


def _contents(volume):
    collation, entries, _, _ = VOLUMES[volume]
    return {"listed starts": _contents_text(entries), "collation": collation}


def _leaves(collation):
    return {
        "in opening order": "; ".join(
            work.leaf or "no title leaf" for work in COLLATIONS[collation]
        )
    }


def _music_pages(volume):
    collation, _, _, _ = VOLUMES[volume]
    return {
        "opening captions and music pages": "; ".join(
            f"{work.caption or 'no caption'}, {work.span}"
            for work in COLLATIONS[collation]
        )
    }


def _extent(volume):
    return {"pages": f"1–{VOLUMES[volume][2]}"}


def _binding(volume):
    return {"binding": VOLUMES[volume][3]}


def _cases(rng, count):
    for volume in rng.sample(tuple(VOLUMES), count):
        collation, contents, _, _ = VOLUMES[volume]
        openings = COLLATIONS[collation]
        report = []
        for (listed_title, listed_page), opening in zip(
            contents, openings, strict=True
        ):
            comments = []
            if opening.leaf is None:
                comments.append("no title leaf")
            if opening.leaf and opening.caption and opening.leaf != opening.caption:
                title = "title disputed"
                comments.append(f"leaf {opening.leaf}, caption {opening.caption}")
            elif opening.leaf or opening.caption:
                title = opening.leaf or opening.caption
            else:
                title = "title unverified"
                comments.append(f"contents alone say {listed_title}")
            if listed_page != opening.first:
                comments.append(f"contents say p{listed_page}")
            detail = f" ({'; '.join(comments)})" if comments else ""
            report.append(f"{title}, pp. {opening.span}{detail}")
        yield {
            "volume": volume,
            "collation": collation,
            "work_ranges": "; ".join(report),
            "same_title": (
                " Same title, separate music openings."
                if openings[0].caption == openings[1].caption
                else ""
            ),
        }


def _task(task_id, prompts, steps, reply):
    return Task(task_id, ((User(prompts), *steps, Assistant((reply,))),), _cases)


VOLUME = Parameter(("volume", "bound_copy"))
COLLATION = Parameter(("collation", "leaf_check_ref"))
SCHEMA = Schema(
    "score_catalog_bound_volume_work_boundaries",
    (
        Tool(
            "contents",
            ("volume_contents_leaf", "listed_work_starts"),
            (
                "Read contents titles and listed starting pages from a volume.",
                "Transcribe the index and find its collation reference.",
            ),
            (VOLUME,),
        ),
        Tool(
            "leaves",
            ("title_leaves_by_opening", "read_collated_title_leaves"),
            (
                "Read surviving title leaves in physical opening order.",
                "Find title or missing-leaf observations from a collation.",
            ),
            (COLLATION,),
        ),
        Tool(
            "music",
            ("physical_music_runs", "inspect_score_openings"),
            (
                "Read opening captions and first/last music pages from the staves.",
                "Locate actual score runs by opening and closing bars.",
            ),
            (VOLUME,),
        ),
        Tool(
            "extent",
            ("volume_pagination", "physical_page_extent"),
            (
                "Return the pagination of the entire physical volume.",
                "Read the object's full page extent, including nonmusic pages.",
            ),
            (VOLUME,),
        ),
        Tool(
            "binding",
            ("binding_description", "read_spine_record"),
            (
                "Read the physical description of the binding.",
                "Look up how the object is bound, without inferring work boundaries.",
            ),
            (VOLUME,),
        ),
    ),
    (
        _task(
            "reconcile_openings",
            (
                "Map the works inside {volume}. Reconcile the contents and title leaves with actual music pages; keep uncertain titles uncertain. Don't split the volume.",
                "Which pages contain each work in {volume}? Check listed starts, physical title leaves and the printed scores rather than assuming the contents are right.",
                "For {volume}, identify internal music runs and any title or page conflicts by checking contents, title leaves and score openings. Keep the binding intact.",
            ),
            (
                Call("contents", volume="{volume}", save_as="index"),
                Call("leaves", collation="{index.collation}", save_as="leaves"),
                Call("music", volume="{volume}", save_as="staves"),
            ),
            "Music ranges: {work_ranges}.{same_title} This is one bound volume.",
        ),
        _task(
            "transcribe_contents",
            (
                "What titles and start pages does the contents leaf of {volume} list? Don't verify them against the score yet.",
                "Transcribe the index of {volume}: listed work and start page only.",
                "Give me {volume}'s contents as printed, even if its page numbers might be wrong.",
            ),
            (Call("contents", volume="{volume}"),),
            "As listed: {result.listed starts}. Not physically verified.",
        ),
        _task(
            "title_leaves_only",
            (
                "Which internal title leaves survived in collation {collation}?",
                "Report the actual title leaves in physical opening order for check {collation}; keep any gaps.",
                "For {collation}, read only the title leaves, and say where the leaf is absent.",
            ),
            (Call("leaves", collation="{collation}"),),
            "Title leaves in opening order: {result.in opening order}.",
        ),
        _task(
            "score_pages_only",
            (
                "What pages actually carry each stretch of music in {volume}? Report the opening captions, not the contents.",
                "Read the actual first and last music pages at each score opening in {volume}, along with any caption.",
                "I need the physical runs of scored pages and their opening captions in {volume}; ignore the index.",
            ),
            (Call("music", volume="{volume}"),),
            "From the staves: {result.opening captions and music pages}.",
        ),
        _task(
            "whole_extent",
            (
                "Give the full pagination for {volume} as a single object, including nonmusic pages.",
                "What's the page extent of {volume} as bound, not the extent of one work?",
                "How far does the physical page numbering run in {volume}? I need the whole volume.",
            ),
            (Call("extent", volume="{volume}"),),
            "Full physical pagination: {result.pages}.",
        ),
        _task(
            "binding_only",
            (
                "Check the binding note for {volume}. If it alone identifies separable works, split the catalog object.",
                "Read the spine record on {volume}; only separate the object if the binding note establishes work boundaries.",
                "Does the binding description of {volume} on its own justify splitting this volume record?",
            ),
            (Call("binding", volume="{volume}"),),
            "Binding: {result.binding}. This records construction, not work boundaries. I won't split the object.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "contents": (direct_case, _contents),
    "leaves": (direct_case, _leaves),
    "music": (direct_case, _music_pages),
    "extent": (direct_case, _extent),
    "binding": (direct_case, _binding),
}
