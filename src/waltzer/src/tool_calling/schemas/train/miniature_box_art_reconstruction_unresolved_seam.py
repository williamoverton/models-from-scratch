"""Compare seam-edge motifs and editions without treating a mockup as original art."""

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


EDITIONS = ("Pearl", "Moss", "Ochre", "Rain")
MOTIFS = (
    "twin dots",
    "looped vine",
    "stepped band",
    "crosshatch",
    "lily chain",
    "wave key",
)
REGIONS = (
    ("crest", "frame"),
    ("cartouche", "band"),
    ("medallion", "border"),
    ("seal", "ribbon"),
)


def _catalog():
    rng = Random(50513)
    panels, chips = {}, {}
    chip_numbers = iter(rng.sample(range(10000, 99999), 5000))
    for number in rng.sample(range(10000, 99999), 2500):
        left_ref = f"C{next(chip_numbers)}"
        right_ref = f"C{next(chip_numbers)}"
        left_region, right_region = rng.choice(REGIONS)
        left_edition = rng.choice(EDITIONS)
        right_edition = rng.choice(
            (
                left_edition,
                rng.choice([item for item in EDITIONS if item != left_edition]),
            )
        )
        left_motif = rng.choice(MOTIFS)
        right_motif = rng.choice(
            (left_motif, rng.choice([item for item in MOTIFS if item != left_motif]))
        )
        # Legibility is independent of both the edition relationship and the motif relationship.
        unusable = rng.choice((None, None, None, None, None, "left", "right"))
        chips[left_ref] = {
            "region": left_region,
            "edition": left_edition,
            "edge": left_motif if unusable != "left" else "not visible",
        }
        chips[right_ref] = {
            "region": right_region,
            "edition": right_edition,
            "edge": right_motif if unusable != "right" else "not visible",
        }
        panels[f"J{number}"] = {
            "left": left_ref,
            "right": right_ref,
            "draft": rng.choice(MOTIFS),
            "review": rng.choice(("not queued", "queued", "awaiting second reader")),
            "priority": rng.choice(("routine", "next proof", "hold for rescan")),
        }
    return panels, chips


JOINS, CHIPS = _catalog()


def _plan(seam):
    row = JOINS[seam]
    return {"left": row["left"], "right": row["right"]}


def _chip(scan):
    return CHIPS[scan]


def _registry(seam):
    left, right = _plan(seam).values()
    return {"left": CHIPS[left]["edition"], "right": CHIPS[right]["edition"]}


def _preview(seam):
    return {"painted_edge": JOINS[seam]["draft"], "kind": "mockup"}


def _queue(seam):
    row = JOINS[seam]
    return {"review": row["review"], "priority": row["priority"]}


def _outcome(seam):
    row = JOINS[seam]
    left, right = CHIPS[row["left"]], CHIPS[row["right"]]
    edition = "same" if left["edition"] == right["edition"] else "cross"
    if "not visible" in (left["edge"], right["edge"]):
        return f"unreadable_{edition}"
    fit = "compatible" if left["edge"] == right["edge"] else "conflict"
    return f"{fit}_{edition}"


def _cases(rng, count, *, outcome=None):
    pool = [seam for seam in JOINS if outcome is None or _outcome(seam) == outcome]
    for seam in rng.sample(pool, count):
        row = JOINS[seam]
        yield {"seam": seam, "scan": rng.choice((row["left"], row["right"]))}


AUDIT = User(
    (
        "Check seam {seam} against both original scans. Do the edge motifs join, and are the editions the same?",
        "Audit the join at {seam}. Compare motif fit and edition separately using original crop evidence.",
        "Can the two source edges for {seam} meet visually? Report their edition relationship separately from fit.",
    )
)
PLAN = Call("plan", seam="{seam}", save_as="plan")


def _audit(outcome, reply):
    return Task(
        outcome,
        (
            (
                AUDIT,
                PLAN,
                Call("chip", scan="{plan.left}", save_as="left"),
                Call("chip", scan="{plan.right}", save_as="right"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


SEAM = Parameter(("seam", "join"))
SCAN = Parameter(("scan", "original_crop"))
SCHEMA = Schema(
    "miniature_box_art_reconstruction_unresolved_seam",
    (
        Tool(
            "plan",
            ("read_join_sources", "seam_scan_links"),
            (
                "Get left and right original crop references for a seam.",
                "Find the two scan chips meeting at the join.",
            ),
            (SEAM,),
        ),
        Tool(
            "chip",
            ("inspect_scan_edge", "read_original_chip"),
            (
                "Read the region, visible edge motif and imprint of one original crop.",
                "Inspect one original scan at the seam.",
            ),
            (SCAN,),
        ),
        Tool(
            "registry",
            ("read_join_editions", "seam_imprint_index"),
            (
                "List catalog editions on each side; does not inspect motifs.",
                "Get indexed left/right edition labels only.",
            ),
            (SEAM,),
        ),
        Tool(
            "preview",
            ("read_painted_join", "seam_preview_note"),
            (
                "Read the painted motif in the reconstructed preview.",
                "Get draft artwork at the seam, not original evidence.",
            ),
            (SEAM,),
        ),
        Tool(
            "queue",
            ("get_seam_review", "read_join_queue"),
            (
                "Read review status and priority for a seam.",
                "Get the join's existing review queue entry.",
            ),
            (SEAM,),
        ),
    ),
    (
        _audit(
            "compatible_same",
            "The {left.region} and {right.region} both show {left.edge}; the motifs match and both crops are {left.edition}.",
        ),
        _audit(
            "compatible_cross",
            "The motifs match ({left.edge}), but the crops are {left.edition} and {right.edition}. Visual fit does not establish a same-edition join.",
        ),
        _audit(
            "conflict_same",
            "Both crops are {left.edition}, but {left.edge} clashes with {right.edge}. The motif seam remains unresolved.",
        ),
        _audit(
            "conflict_cross",
            "The motifs conflict ({left.edge} vs. {right.edge}) and the editions differ ({left.edition} vs. {right.edition}). The seam remains unresolved.",
        ),
        _audit(
            "unreadable_same",
            "Both crops are {left.edition}, but at least one edge is unreadable ({left.edge} / {right.edge}). Motif fit is unresolved.",
        ),
        _audit(
            "unreadable_cross",
            "The crops are different editions ({left.edition} / {right.edition}); at least one edge is unreadable ({left.edge} / {right.edge}). Motif fit is unresolved.",
        ),
        Task(
            "single_edge",
            (
                (
                    User(
                        (
                            "Read the original edge motif and imprint on scan {scan} alone.",
                            "Which region, edition and edge does {scan} record? Don't compare it to a mate.",
                            "Inspect just scan {scan}. What motif is legible on its edge, and which edition is it?",
                        )
                    ),
                    Call("chip", scan="{scan}"),
                    Assistant(
                        ("{result.region}, {result.edition}; edge: {result.edge}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_index",
            (
                (
                    User(
                        (
                            "What left and right edition labels are indexed for {seam}? Don't open the images.",
                            "For {seam}, just read the edition register. I don't need motif fit.",
                            "Tell me the registered editions at {seam}, not the edge observations.",
                        )
                    ),
                    Call("registry", seam="{seam}"),
                    Assistant(
                        ("Indexed editions: left {result.left}, right {result.right}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "painted_preview",
            (
                (
                    User(
                        (
                            "What was painted over the join in the {seam} preview? No conclusions about the originals.",
                            "Read the current mockup treatment at seam {seam}, not the scans.",
                            "What's the drawn edge motif in the {seam} draft? Don't use it to establish authenticity.",
                        )
                    ),
                    Call("preview", seam="{seam}"),
                    Assistant(
                        (
                            "The {result.kind} shows {result.painted_edge}; that's not original evidence.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_review",
            (
                (
                    User(
                        (
                            "Read the review queue for {seam}; the source decision isn't ready, so don't change its status.",
                            "Before anyone resolves {seam}, tell me its current review state and priority. Leave it alone.",
                            "Check whether {seam} is queued and at what priority. Don't mark it resolved.",
                        )
                    ),
                    Call("queue", seam="{seam}"),
                    Assistant(
                        (
                            "Review: {result.review}. Priority: {result.priority}. Left unchanged.",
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
    "plan": (direct_case, _plan),
    "chip": (direct_case, _chip),
    "registry": (direct_case, _registry),
    "preview": (direct_case, _preview),
    "queue": (direct_case, _queue),
}
