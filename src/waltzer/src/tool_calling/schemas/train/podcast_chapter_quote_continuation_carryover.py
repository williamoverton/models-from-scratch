"""Carry an open fictional quote across a chapter seam only with transcript evidence."""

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


def _seam(seam):
    left, right, _ = _SEAMS[seam]
    return {"left": left, "right": right}


def _notes(seam):
    return {"note": _SEAMS[seam][2]}


def _assess(left, right):
    speaker, quote, end, _ = left.split("|", 3)
    next_speaker, next_quote, start, _ = right.split("|", 3)
    if end != "open":
        return {"finding": "The left quote already ended."}
    if speaker != next_speaker:
        return {
            "finding": "The transcript attributes the right fragment to a different speaker."
        }
    if quote != next_quote or start != "resume":
        return {"finding": "The right transcript does not resume the same quotation."}
    draft = _DRAFTS.get((left, right))
    if draft is None:
        return {
            "finding": f"{speaker} continues {quote}, but no local draft is registered for these rows.",
            "quote": quote,
        }
    return {"finding": f"{speaker} continues {quote}.", "quote": quote, "draft": draft}


def _stage(draft):
    return {"receipt": _STAGES[draft]}


def _verify(receipt, quote):
    observed = _READBACK[receipt]
    return {
        "observed": observed,
        "match": "matches" if observed == quote else "differs from",
    }


_FRAGMENTS = (
    ("I folded the paper map", "before the rain started."),
    ("We painted the wooden moons", "with leftover blue chalk."),
    ("I kept the ribbon", "in a small tin."),
    ("We set the lantern down", "beside the empty bench."),
    ("The old bell rang", "just as we tied the bow."),
    ("I opened the color box", "after the matinee."),
)
_NAMES = ("Neri", "Torv", "Luma", "Venn", "Pavo", "Thesa")
_rng = Random(47192)
_SEAMS, _DRAFTS, _STAGES, _READBACK = {}, {}, {}, {}
_POPULATIONS = {mode: [] for mode in ("held", "unregistered", "match", "mismatch")}
_reasons = [
    reason
    for reason in (
        "speaker",
        "quote",
        "closed",
        "new",
        "unregistered",
        "continuous",
        "continuous",
    )
    for _ in range(240)
]
_readback_matches = [True, False] * 240
_rng.shuffle(_reasons)
_rng.shuffle(_readback_matches)
_quote_ids = iter(_rng.sample(range(0x1000, 0x10000), len(_reasons) * 2))
_refs, _draft_ids, _receipt_ids = (
    _rng.sample(range(0x1000, 0x10000), len(_reasons)) for _ in range(3)
)
for _ref, _quote_id, _other_id, _draft_id, _receipt_id, _reason in zip(
    _refs,
    _quote_ids,
    _quote_ids,
    _draft_ids,
    _receipt_ids,
    _reasons,
):
    _key, _quote, _other = f"s{_ref:x}", f"q{_quote_id:x}", f"q{_other_id:x}"
    _speaker, _alternate = _rng.sample(_NAMES, 2)
    _first, _second = _rng.choice(_FRAGMENTS)
    _end = "closed" if _reason == "closed" else "open"
    _start = "new" if _reason == "new" else "resume"
    _left = f"{_speaker}|{_quote}|{_end}|{_first}{'.' if _end == 'closed' else ''}"
    _right = f"{_alternate if _reason == 'speaker' else _speaker}|{_other if _reason == 'quote' else _quote}|{_start}|{_second}"
    _SEAMS[_key] = (
        _left,
        _right,
        _rng.choice(("Possible carryover", "Keep the split", "Review on next pass")),
    )
    _mode = "held"
    if _reason == "continuous":
        _draft, _receipt = f"d{_draft_id:x}", f"v{_receipt_id:x}"
        _DRAFTS[_left, _right] = _draft
        _STAGES[_draft] = _receipt
        # The readback fixture represents what was actually stored, not the proposal.
        _observed = (
            _quote if _readback_matches.pop() else _rng.choice((_other, "no link"))
        )
        _READBACK[_receipt] = _observed
        _mode = "match" if _observed == _quote else "mismatch"
    elif _reason == "unregistered":
        _mode = "unregistered"
    _POPULATIONS[_mode].append(_key)


def _cases(rng, count, *, mode=None):
    for seam in rng.sample(
        tuple(_SEAMS) if mode is None else _POPULATIONS[mode], count
    ):
        yield {"seam": seam}


def _exact_cases(rng, count):
    for seam in rng.sample(tuple(_SEAMS), count):
        left, right, _ = _SEAMS[seam]
        yield {"left": left, "right": right}


_EDIT = User(
    (
        "At seam {seam}, stage a local carryover only if the transcript proves it's the same open quote. Check any staged link.",
        "Check both transcript fragments at {seam}. If the same speaker continues the same open quotation, link it in the draft and verify the link.",
        "For {seam}, save and read back a draft quote link only on exact evidence of continuity. Leave it alone otherwise.",
    )
)
_READ = Call("seam", seam="{seam}")
_ASSESS = Call(
    "assess", save_as="assessment", left="{result.left}", right="{result.right}"
)
_STAGE = Call("stage", save_as="staged", draft="{assessment.draft}")
_VERIFY = Call(
    "verify", save_as="check", receipt="{staged.receipt}", quote="{assessment.quote}"
)
_STAGED = Assistant(
    (
        "{assessment.finding} The draft readback ({check.observed}) {check.match} the expected link {assessment.quote}.",
    )
)
_SEAM = Parameter(("seam", "boundary_ref"))

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("seam", _seam),
        ("notes", _notes),
        ("assess", _assess),
        ("stage", _stage),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "podcast_chapter_quote_continuation_carryover",
    (
        Tool(
            "seam",
            ("read_seam", "get_edge_transcript"),
            (
                "Read exact transcript rows on both sides.",
                "Get speaker, quote and boundary markers from transcript.",
            ),
            (_SEAM,),
        ),
        Tool(
            "notes",
            ("read_seam_note", "get_margin_note"),
            (
                "Read the editor's seam note.",
                "Get the penciled note, not transcript evidence.",
            ),
            (_SEAM,),
        ),
        Tool(
            "assess",
            ("assess_continuation", "compare_quote_edges"),
            (
                "Assess exact left and right transcript rows for quote continuity.",
                "Compare verbatim edge rows; issue tickets only for eligible registered drafts.",
            ),
            (Parameter(("left", "before_row")), Parameter(("right", "after_row"))),
        ),
        Tool(
            "stage",
            ("stage_quote_link", "save_draft_link"),
            (
                "Stage a local link from an eligible draft ticket.",
                "Apply a proven quote carryover to the draft.",
            ),
            (Parameter(("draft", "draft_ticket")),),
        ),
        Tool(
            "verify",
            ("verify_quote_link", "check_stored_link"),
            (
                "Compare the readback receipt with the expected quote.",
                "Check the independently stored link against the supplied quote.",
            ),
            (
                Parameter(("receipt", "write_receipt")),
                Parameter(("quote", "expected_quote")),
            ),
        ),
    ),
    (
        Task(
            "transcript_edges",
            (
                (
                    User(
                        (
                            "Show the verbatim transcript rows at seam {seam}.",
                            "What does the transcript say on either side of {seam}?",
                            "Pull both boundary transcript entries for {seam}; don't interpret them.",
                        )
                    ),
                    _READ,
                    Assistant(("Left: {result.left}. Right: {result.right}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "margin_note",
            (
                (
                    User(
                        (
                            "What editorial note is attached to seam {seam}?",
                            "Read the margin note for {seam} without checking the transcript.",
                            "Show the editor's annotation at {seam}, not the quote itself.",
                        )
                    ),
                    Call("notes", seam="{seam}"),
                    Assistant(("Editorial note: {result.note}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Does the transcript at {seam} support carrying the quote over? Don't change the draft.",
                            "Review {seam} for a continuous quote, for discussion only.",
                            "At {seam}, assess continuity but leave the chapter draft alone.",
                        )
                    ),
                    _READ,
                    _ASSESS,
                    Assistant(("{assessment.finding} No edit made.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_supplied_edges",
            (
                (
                    User(
                        (
                            "Assess these verbatim rows for quote continuity. Left: [{left}] Right: [{right}]. No draft changes.",
                            "Is the same speaker continuing the same open quote? The exact edge entries are [{left}] then [{right}].",
                            "Check this boundary from the supplied transcript only: before [{left}]; after [{right}]. Don't stage a link.",
                        )
                    ),
                    Call("assess", left="{left}", right="{right}"),
                    Assistant(("{result.finding} No edit made.",)),
                ),
            ),
            _exact_cases,
        ),
        Task(
            "conditional_hold",
            (
                (
                    _EDIT,
                    _READ,
                    _ASSESS,
                    Assistant(("{assessment.finding} No link staged.",)),
                ),
            ),
            partial(_cases, mode="held"),
        ),
        Task(
            "conditional_unregistered",
            (
                (
                    _EDIT,
                    _READ,
                    _ASSESS,
                    Assistant(("{assessment.finding} No link staged.",)),
                ),
            ),
            partial(_cases, mode="unregistered"),
        ),
        Task(
            "conditional_verified",
            ((_EDIT, _READ, _ASSESS, _STAGE, _VERIFY, _STAGED),),
            partial(_cases, mode="match"),
        ),
        Task(
            "conditional_discrepancy",
            ((_EDIT, _READ, _ASSESS, _STAGE, _VERIFY, _STAGED),),
            partial(_cases, mode="mismatch"),
        ),
    ),
    offer_all_tools=True,
)
