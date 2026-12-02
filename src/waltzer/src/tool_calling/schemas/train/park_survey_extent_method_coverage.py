"""Keep a feature's recorded span separate from a survey method's documented reach."""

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
    rng = Random(43791)
    # Add start-only method mismatches with both filed-span outcomes.
    masks = [mask for mask in (*range(16), 16, 24) for _ in range(224)]
    rng.shuffle(masks)
    keys = iter(rng.sample(range(0x10000, 0x100000), 5 * len(masks)))
    for mask in masks:
        feature, sheet, ledger, entry, other = (f"{next(keys):05X}" for _ in range(5))
        start = rng.randrange(0, 80, 5)
        end = start + rng.randrange(25, 130, 5)
        subject = rng.choice(("reed fringe", "oak belt", "gravel shelf", "dune edge"))
        method = rng.choice(("quadrat", "photo plot", "tape transect", "visual plot"))
        ledger_feature = other if mask & 1 else feature
        ledger_start = start + rng.randrange(5, 20, 5) if mask & 16 else start
        ledger_end = end - rng.randrange(5, 20, 5) if mask & 2 else end
        boundary = "estimated" if mask & 4 else "measured"
        filed_end = end + rng.choice((-10, -5, 5, 10)) if mask & 8 else end
        yield (
            feature,
            (
                sheet,
                ledger,
                entry,
                subject,
                start,
                end,
                ledger_feature,
                ledger_start,
                ledger_end,
                boundary,
                method,
                filed_end,
            ),
        )


_FEATURES = dict(_records())
_SHEETS = {row[0]: feature for feature, row in _FEATURES.items()}
_LEDGERS = {row[1]: feature for feature, row in _FEATURES.items()}
_ENTRIES = {row[2]: feature for feature, row in _FEATURES.items()}


def _span(start, end):
    return f"{start}–{end} m"


def _span_card(feature):
    sheet, ledger, _, subject, start, end, *_ = _FEATURES[feature]
    return {
        "subject": subject,
        "span": _span(start, end),
        "sheet": sheet,
        "ledger": ledger,
    }


def _method_log(ledger):
    _, _, entry, _, _, _, feature, start, end, boundary, method, _ = _FEATURES[
        _LEDGERS[ledger]
    ]
    return {
        "feature": feature,
        "span": _span(start, end),
        "boundary": boundary,
        "method": method,
        "entry": entry,
    }


def _limits(feature, row):
    _, _, _, _, start, end, ledger_feature, ledger_start, ledger_end, boundary, _, _ = (
        row
    )
    return "; ".join(
        reason
        for failed, reason in (
            (feature != ledger_feature, "different feature"),
            (start != ledger_start, "different start marker"),
            (end != ledger_end, "different end marker"),
            (boundary != "measured", "method boundary estimated"),
        )
        if failed
    )


def _preview(sheet):
    feature = _SHEETS[sheet]
    row = _FEATURES[feature]
    (
        _,
        _,
        _,
        subject,
        start,
        end,
        ledger_feature,
        ledger_start,
        ledger_end,
        boundary,
        method,
        _,
    ) = row
    limits = _limits(feature, row)
    if limits:
        return {
            "reason": limits,
            "method_record": f"{method}, {ledger_feature}, {_span(ledger_start, ledger_end)} ({boundary})",
        }
    return {"draft": f"{method} documented for {subject}, {_span(start, end)} only"}


def _stage(sheet, entry):
    feature = _SHEETS[sheet]
    if feature != _ENTRIES[entry] or _limits(feature, _FEATURES[feature]):
        return {"status": "refused"}
    return {"status": "staged"}


def _filed_span(feature):
    row = _FEATURES[feature]
    return {"span": _span(row[4], row[-1])}


def _cases(rng, count, *, eligible=None, start_matches=None, matches=None):
    pool = [
        {"feature": feature, "ledger": row[1], "limits": _limits(feature, row)}
        for feature, row in _FEATURES.items()
        if (eligible is None or eligible == (not _limits(feature, row)))
        and (start_matches is None or start_matches == (row[4] == row[7]))
        and (matches is None or matches == (row[5] == row[-1]))
    ]
    return rng.sample(pool, count)


FEATURE = Parameter(("feature", "survey_feature"))
LEDGER = Parameter(("ledger", "method_log_ref"))
SHEET = Parameter(("sheet", "span_sheet_ref"))
SPAN = Call("span", feature="{feature}", save_as="span")
METHOD = Call("method", ledger="{span.ledger}", save_as="method")
FILED = Call("filed", feature="{feature}", save_as="filed")
COMPARISON = "Card {feature} ({span.subject}): {span.span}; {method.method} documents {method.feature}, {method.span} ({method.boundary}). Neither establishes park-wide coverage."
BLOCKED = "Nothing staged: {limits}. " + COMPARISON
STAGE = User(
    (
        "For {feature}, stage a coverage note only if the method log measured the exact feature span on its card. Keep it local to that span.",
        "Queue a span-only note for {feature} if the survey method measured the same feature over the exact recorded interval; otherwise don't stage anything.",
        "Check {feature} against its method ledger. Stage a note only for a measured boundary on the same feature and exactly matching span.",
    )
)
PREVIEW = User(
    (
        "Preview the span-only coverage note for {feature} if eligible. Don't stage it.",
        "Can {feature} produce an exact measured-span note? Show me a draft if so; nothing should be queued.",
        "Run the coverage-note preview for feature {feature}, read-only. Tell me why if it can't be drafted.",
    )
)
VERIFY = User(
    (
        "For {feature}, compare the already filed span with its feature card. Report any mismatch, no edits.",
        "Is the historical filing for {feature} consistent with the feature card's exact interval? Just verify the two records.",
        "Reconcile the filed span for {feature} against the span card and leave both untouched.",
    )
)

SIMULATIONS = {
    "span": (direct_case, _span_card),
    "method": (direct_case, _method_log),
    "preview": (direct_case, _preview),
    "stage": (direct_case, _stage),
    "filed": (direct_case, _filed_span),
}

SCHEMA = Schema(
    id="park_survey_extent_method_coverage",
    offer_all_tools=True,
    tools=(
        Tool(
            "span",
            ("read_feature_span", "open_span_card"),
            (
                "Read the exact feature interval and its linked method log.",
                "Find the span card and log reference for one survey feature.",
            ),
            (FEATURE,),
        ),
        Tool(
            "method",
            ("read_method_coverage", "open_method_ledger"),
            (
                "Read a method log's surveyed feature, span and boundary basis.",
                "Get documented method reach from its log reference.",
            ),
            (LEDGER,),
        ),
        Tool(
            "preview",
            ("preview_coverage_note", "draft_span_note"),
            (
                "Preview a span-specific note or its eligibility limits; no staging.",
                "Check the measured-span note draft without saving it.",
            ),
            (SHEET,),
        ),
        Tool(
            "stage",
            ("stage_coverage_note", "queue_span_note"),
            (
                "Stage an exact-span note from matching card and measured method evidence.",
                "Queue a local note using the span sheet and matching measured log entry.",
            ),
            (SHEET, Parameter(("entry", "method_entry_ref"))),
        ),
        Tool(
            "filed",
            ("read_filed_span", "open_span_filing"),
            (
                "Read an independently filed span for a feature.",
                "Retrieve the interval in the existing feature filing.",
            ),
            (FEATURE,),
        ),
    ),
    tasks=(
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "For {feature}, distinguish the card's precise extent from what its survey method documented.",
                            "What span is listed on {feature}, and what did the linked method actually cover? No wider coverage claims.",
                            "Compare the feature and method-log intervals for {feature}; don't suggest a route.",
                        )
                    ),
                    SPAN,
                    METHOD,
                    Assistant((COMPARISON,)),
                ),
            ),
            _cases,
        ),
        Task(
            "stage_eligible",
            (
                (
                    STAGE,
                    SPAN,
                    METHOD,
                    Call("stage", sheet="{span.sheet}", entry="{method.entry}"),
                    Assistant(
                        (
                            "Note {result.status}: {method.method} documented {span.subject}, {span.span} only.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "stage_blocked",
            ((STAGE, SPAN, METHOD, Assistant((BLOCKED,))),),
            partial(_cases, eligible=False, start_matches=True),
        ),
        Task(
            "stage_start_mismatch",
            ((STAGE, SPAN, METHOD, Assistant((BLOCKED,))),),
            partial(_cases, eligible=False, start_matches=False),
        ),
        *(
            Task(
                f"preview_{label}",
                (
                    (
                        PREVIEW,
                        SPAN,
                        Call("preview", sheet="{span.sheet}"),
                        Assistant((reply,)),
                    ),
                ),
                partial(_cases, eligible=eligible),
            )
            for label, eligible, reply in (
                ("eligible", True, "Preview only: {result.draft}."),
                (
                    "ineligible",
                    False,
                    "No draft: {result.reason}. Card: {span.span}; method record: {result.method_record}.",
                ),
            )
        ),
        *(
            Task(
                f"verify_{label}",
                ((VERIFY, SPAN, FILED, Assistant((reply,))),),
                partial(_cases, matches=matches),
            )
            for label, matches, reply in (
                (
                    "match",
                    True,
                    "The card and the existing filing both record {filed.span}.",
                ),
                (
                    "mismatch",
                    False,
                    "The card records {span.span}; the filed interval is {filed.span}. They differ.",
                ),
            )
        ),
        Task(
            "method_only",
            (
                (
                    User(
                        (
                            "Read method ledger {ledger}; what span does it document?",
                            "For method log {ledger}, give the feature, extent and boundary basis.",
                            "What exactly was recorded in survey log {ledger}? Don't pull the span card.",
                        )
                    ),
                    Call("method", ledger="{ledger}"),
                    Assistant(
                        (
                            "{result.method}: feature {result.feature}, {result.span} ({result.boundary}).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_only",
            (
                (
                    User(
                        (
                            "What interval was filed for {feature}? I only need the existing filing.",
                            "Pull the recorded span from the archive filing for {feature}.",
                            "For {feature}, read the filed interval, not the current card or the method log.",
                        )
                    ),
                    FILED,
                    Assistant(("The existing filing lists {filed.span}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
