"""Distinguish the standing audience guide from exact-performance staging notes."""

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


def _guide(guide):
    return _GUIDES[guide]


def _notes(performance):
    return _NOTES[performance]


def _calendar(performance):
    return _CALENDAR[performance]


def _draft(guide, performance, change):
    topic, signed = _EVIDENCE[performance]
    if (guide, performance) not in _DRAFTS or change != f"{topic}: {signed}":
        return {"draft": "none"}
    return {"draft": _DRAFTS[guide, performance]}


def _check(draft, guide, performance, change):
    expected = (guide, performance, change, "unsent")
    observed = _DRAFT_INDEX[draft]
    differences = [
        f"{key}: expected {want}, read {found}"
        for key, want, found in zip(
            ("guide", "performance", "wording", "state"), expected, observed
        )
        if want != found
    ]
    return {
        "finding": "; ".join(differences)
        if differences
        else "Exact local addendum matches and is unsent"
    }


_GUIDES, _NOTES, _EVIDENCE, _CALENDAR, _DRAFTS, _DRAFT_INDEX = {}, {}, {}, {}, {}, {}
_ROWS = {"change": [], "unchanged": [], "unconfirmed": []}
_TOPICS = {
    "entrance": ("through the aisle", "through the arch", "from the stairs"),
    "lighting": ("amber wash", "blue wash", "white sidelight"),
    "music": ("solo drum", "recorded piano", "unaccompanied humming"),
    "scenery": ("a bare platform", "a painted screen", "a hanging curtain"),
}
_rng = Random(28172)
_keys = iter(_rng.sample(range(0x10000, 0x100000), 4 * 1200))
for _ in range(1200):
    _guide_id, _show, _neighbor, _draft_id = (f"{next(_keys):x}" for _ in range(4))
    _title = _rng.choice(
        ("The Lantern Room", "Salt Steps", "Ordinary Weather", "A Narrow Bridge")
    )
    _guide_topics = _rng.sample(tuple(_TOPICS), 2)
    _baseline = {topic: _rng.choice(_TOPICS[topic]) for topic in _guide_topics}
    _topic, _other = _rng.sample(_guide_topics, 2)
    _mode = _rng.choice(("change", "change", "unchanged", "unconfirmed"))
    _different = _rng.choice(
        [value for value in _TOPICS[_topic] if value != _baseline[_topic]]
    )
    _signed = _baseline[_topic] if _mode == "unchanged" else _different
    _claim = f"{_other}: {_rng.choice([value for value in _TOPICS[_other] if value != _baseline[_other]])}"
    _claim_scope = _rng.choice(
        (
            f"signed for {_neighbor} only",
            "unsigned rehearsal note",
            "undated audience comment",
        )
    )
    _GUIDES[_guide_id] = {
        "baseline": "; ".join(f"{key}: {value}" for key, value in _baseline.items())
    }
    _NOTES[_show] = {
        "signed": f"{_topic}: {_signed}" if _mode != "unconfirmed" else "none",
        "claim": _claim,
        "scope": _claim_scope,
    }
    _EVIDENCE[_show] = (_topic, _signed)
    _date = _rng.choice(("May 4", "July 11", "September 8"))
    _slot, _adjacent = _rng.sample(("matinee", "evening", "late show"), 2)
    _CALENDAR[_show] = {
        "slot": f"{_title}, {_date} {_slot}",
        "neighbor": f"{_neighbor}: {_date} {_adjacent}",
    }
    _ROWS[_mode].append({"guide": _guide_id, "performance": _show})
    if _mode == "change":
        _change = f"{_topic}: {_signed}"
        _DRAFTS[_guide_id, _show] = _draft_id
        # Separate checkout observation: cached packages sometimes show the wrong scope or wording.
        _DRAFT_INDEX[_draft_id] = _rng.choice(
            ((_guide_id, _show, _change, "unsent"),) * 6
            + (
                (_guide_id, _neighbor, _change, "unsent"),
                (_guide_id, _show, f"{_topic}: {_baseline[_topic]}", "unsent"),
                (_guide_id, _show, f"{_change}; {_claim}", "unsent"),
            )
        )


def _cases(rng, count, *, mode=None):
    pool = (
        [row for rows in _ROWS.values() for row in rows]
        if mode is None
        else _ROWS[mode]
    )
    yield from rng.sample(pool, count)


def _audit_cases(rng, count):
    for row in rng.sample(_ROWS["change"], count):
        yield {
            **row,
            "draft": _DRAFTS[row["guide"], row["performance"]],
            "change": _notes(row["performance"])["signed"],
        }


_PREPARE = User(
    (
        "Compare guide {guide} with signed staging for {performance}. Separate baseline and confirmed changes, flag unsupported claims, and save and check an unsent local addendum only if something changed.",
        "For {performance}, what actually differs from guide {guide}? Flag unsupported reports. If there is a confirmed difference, draft it locally, leave it unsent and verify the copy.",
        "Check {guide} against {performance}: keep the guide baseline separate and call out unconfirmed claims. Only confirmed changes belong in an unsent local addendum; verify it if made.",
    )
)
_GUIDE = Parameter(("guide", "booklet_ref"))
_SHOW = Parameter(("performance", "show_ref"))
_CHANGE = Parameter(("change", "addendum_line"))
_DRAFT = Parameter(("draft", "checkout_ref"))
_BASE = Call("guide", save_as="booklet", guide="{guide}")
_STAGE = Call("notes", save_as="staging", performance="{performance}")
_REPORT = "Baseline: {booklet.baseline}. Unsupported for {performance}: {staging.claim} ({staging.scope})."

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("guide", _guide),
        ("notes", _notes),
        ("calendar", _calendar),
        ("draft", _draft),
        ("check", _check),
    )
}

SCHEMA = Schema(
    "theater_audience_guide_performance_variant",
    (
        Tool(
            "guide",
            ("read_guide_baseline", "open_standing_booklet"),
            ("Read only the standing guide text.", "Fetch the original guide wording."),
            (_GUIDE,),
        ),
        Tool(
            "notes",
            ("read_show_staging_evidence", "inspect_performance_notes"),
            (
                "Read signed staging for this performance and the scope of other claims.",
                "Fetch confirmed staging and unconfirmed claims with provenance.",
            ),
            (_SHOW,),
        ),
        Tool(
            "calendar",
            ("read_performance_slot", "lookup_neighbor_show"),
            (
                "Distinguish a performance’s slot from a nearby show.",
                "Read dates and show slots, not staging evidence.",
            ),
            (_SHOW,),
        ),
        Tool(
            "draft",
            ("draft_local_guide_addendum", "save_unsent_staging_note"),
            (
                "Save only confirmed change wording as a local unsent addendum.",
                "Stage an unsent note against an exact guide and performance.",
            ),
            (_GUIDE, _SHOW, _CHANGE),
        ),
        Tool(
            "check",
            ("verify_unsent_addendum", "compare_addendum_checkout"),
            (
                "Check saved guide, performance, wording and unsent state.",
                "Compare the observed local draft to the expected scope and text.",
            ),
            (_DRAFT, _GUIDE, _SHOW, _CHANGE),
        ),
    ),
    (
        Task(
            "baseline",
            (
                (
                    User(
                        (
                            "What does the standing guide {guide} say, before any performance notes?",
                            "Read baseline wording from {guide}; no show-specific changes yet.",
                            "Open guide {guide} and show its original staging descriptions.",
                        )
                    ),
                    _BASE,
                    Assistant(("Standing guide: {booklet.baseline}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "evidence",
            (
                (
                    User(
                        (
                            "Which staging notes for {performance} are actually signed, and which are not for this show?",
                            "Read source staging evidence for {performance}; I am not asking for a draft.",
                            "Tell me what the signed record confirms for {performance} and where the extra claim came from.",
                        )
                    ),
                    _STAGE,
                    Assistant(
                        (
                            "Signed for {performance}: {staging.signed}. Other claim: {staging.claim} ({staging.scope}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "slot",
            (
                (
                    User(
                        (
                            "Which slot is performance {performance}, and what is the neighboring slot?",
                            "Check the calendar for {performance} so I can distinguish the two shows.",
                            "Look up the schedule for {performance} and its neighbor, not the staging notes.",
                        )
                    ),
                    Call("calendar", performance="{performance}"),
                    Assistant(
                        ("{performance}: {result.slot}. Neighbor: {result.neighbor}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "prepare_change",
            (
                (
                    _PREPARE,
                    _BASE,
                    _STAGE,
                    Call(
                        "draft",
                        save_as="saved",
                        guide="{guide}",
                        performance="{performance}",
                        change="{staging.signed}",
                    ),
                    Call(
                        "check",
                        draft="{saved.draft}",
                        guide="{guide}",
                        performance="{performance}",
                        change="{staging.signed}",
                    ),
                    Assistant(
                        (
                            _REPORT
                            + " Confirmed change: {staging.signed}. Local draft {saved.draft}: {result.finding}. Nothing sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="change"),
        ),
        Task(
            "keep_baseline",
            (
                (
                    _PREPARE,
                    _BASE,
                    _STAGE,
                    Assistant(
                        (
                            _REPORT
                            + " Signed staging ({staging.signed}) repeats the baseline. No addendum made.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="unchanged"),
        ),
        Task(
            "hold_unsigned",
            (
                (
                    _PREPARE,
                    _BASE,
                    _STAGE,
                    Assistant(
                        (
                            _REPORT
                            + " No signed staging for this show; no confirmed change or draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, mode="unconfirmed"),
        ),
        Task(
            "readback",
            (
                (
                    User(
                        (
                            "Verify draft {draft} is unsent for {guide}, show {performance}, with only this change: {change}.",
                            "Does addendum {draft} match {guide} and {performance} and say only “{change}”? Check that it is unsent.",
                            "Read back {draft} against guide {guide}, performance {performance}, wording “{change}”, and unsent status.",
                        )
                    ),
                    Call(
                        "check",
                        draft="{draft}",
                        guide="{guide}",
                        performance="{performance}",
                        change="{change}",
                    ),
                    Assistant(("{result.finding}. No changes made.",)),
                ),
            ),
            _audit_cases,
        ),
    ),
    offer_all_tools=True,
)
