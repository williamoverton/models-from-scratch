"""Scope a bidi formatting override by code point without editing source text."""

from dataclasses import dataclass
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


SAMPLES = (
    ("ltr", "rtl", "Guest: ", "נועה", " doors at six"),
    ("ltr", "rtl", "Title: ", "أهلاً", " printed below"),
    ("ltr", "rtl", "Lineup: ", "ليلى", " then music"),
    ("rtl", "ltr", "الضيف: ", "Nora", " الموعد مساء"),
    ("rtl", "ltr", "הזמנה: ", "R4", " פרטים למטה"),
    ("rtl", "ltr", "موعد: ", "East Hall", " قرب الباب"),
)


@dataclass(frozen=True)
class Excerpt:
    source: str
    base: str
    direction: str
    span: str
    selected: str
    outer: str
    owned: str
    anchored: bool
    captured_text: str
    captured_span: str
    captured_direction: str


def _fixtures():
    rng = Random(69014)
    rows = {}
    for number in rng.sample(range(10000, 99999), 480):
        base, direction, prefix, word, suffix = rng.choice(SAMPLES)
        owned = rng.choice(("", "", "!", "?" if direction == "ltr" else "؟"))
        outer = rng.choice((",", ";", ":"))
        if rng.random() < 0.3:
            prefix += " "
        selected = word + owned
        start, end = len(prefix), len(prefix) + len(selected)
        source = prefix + selected + outer + suffix
        span = f"{start}:{end}"
        rows[f"I{number}"] = Excerpt(
            source,
            base,
            direction,
            span,
            selected,
            outer,
            owned,
            rng.choice((True, True, True, False)),
            rng.choice(
                (
                    source,
                    source,
                    source,
                    prefix + "\u2068" + selected + "\u2069" + outer + suffix,
                    prefix + selected + suffix,
                )
            ),
            rng.choice((span, span, span, f"{start}:{end + 1}", "none")),
            rng.choice((direction, direction, direction, base)),
        )
    return rows


EXCERPTS = _fixtures()


def logical_text(excerpt):
    row = EXCERPTS[excerpt]
    return {"text": row.source, "base": row.base}


def scope(excerpt):
    row = EXCERPTS[excerpt]
    if not row.anchored:
        return {
            "status": "unresolved: no confirmed boundary between the inline phrase and adjacent punctuation"
        }
    return {
        "span": row.span,
        "direction": row.direction,
        "inside": row.selected,
        "outside": row.outer,
    }


def preview(excerpt):
    row = EXCERPTS[excerpt]
    if row.anchored:
        inner = (
            f" includes its own {row.owned!r} punctuation"
            if row.owned
            else " has no punctuation of its own"
        )
        return {
            "finding": f"{row.selected!r} is {row.direction} within a {row.base} paragraph and{inner}; "
            f"{row.outer!r} separates it from the surrounding text and stays outside"
        }
    return {
        "finding": "punctuation ownership is not confirmed, so no exact scope can be previewed"
    }


def apply(excerpt, span, direction):
    row = EXCERPTS[excerpt]
    if not row.anchored or span != row.span or direction != row.direction:
        raise ValueError("requires an exact, confirmed range and isolate direction")
    return {"format": f"{direction} isolate at {span}", "source_codepoints_changed": 0}


def audit(excerpt):
    row = EXCERPTS[excerpt]
    issues = []
    if row.captured_text != row.source:
        issues.append("saved logical text differs from the original code points")
    if row.captured_span != row.span:
        issues.append(f"approved span {row.span}, saved span {row.captured_span}")
    if row.captured_direction != row.direction and row.captured_span != "none":
        issues.append(
            f"approved {row.direction} isolate, saved {row.captured_direction}"
        )
    return {
        "finding": "; ".join(issues)
        if issues
        else "saved isolate matches scope and direction; source code points are unchanged"
    }


def cases(rng, count, *, anchored=None):
    keys = [
        key
        for key, row in EXCERPTS.items()
        if anchored is None or row.anchored == anchored
    ]
    for excerpt in rng.choices(keys, k=count):
        yield {"excerpt": excerpt}


EXCERPT = Parameter(("excerpt", "excerpt_ref"))
SCOPE = Call("scope", save_as="scope", excerpt="{excerpt}")
CONDITIONAL = User(
    (
        "For {excerpt}, apply an isolate to the inline phrase only if the range and direction are confirmed. Keep the underlying text unchanged.",
        "Fix {excerpt} with isolate formatting only if the exact phrase boundary is known. Keep surrounding punctuation outside and don't rewrite text.",
        "Isolate the mixed-direction phrase in {excerpt} if you can establish its precise scope, including any punctuation it owns. Change formatting only.",
    )
)

SCHEMA = Schema(
    id="language_direction_isolate_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "source",
            ("read_logical_text", "lookup_bidi_source"),
            (
                "Read original text in stored order and paragraph direction.",
                "Read source code points in logical order, not displayed order.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "scope",
            ("inspect_isolate_span", "find_direction_scope"),
            (
                "Read confirmed isolate direction and half-open code-point span, if available.",
                "Locate the embedded phrase boundary and distinguish its punctuation.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "preview",
            ("preview_bidi_punctuation", "explain_isolate_boundary"),
            (
                "Explain which punctuation would remain outside a proposed isolate.",
                "Preview direction and punctuation ownership without writing formatting.",
            ),
            (EXCERPT,),
        ),
        Tool(
            "apply",
            ("apply_isolate_style", "set_inline_direction_format"),
            (
                "Apply isolate formatting without altering any text code points.",
                "Set direction metadata on an approved code-point span only.",
            ),
            (
                EXCERPT,
                Parameter(("span", "codepoint_range")),
                Parameter(("direction", "isolate_direction")),
            ),
        ),
        Tool(
            "audit",
            ("audit_saved_isolate", "compare_bidi_to_source"),
            (
                "Compare saved isolate metadata and logical text with approved scope and original text.",
                "Verify saved formatting and detect changes to underlying code points.",
            ),
            (EXCERPT,),
        ),
    ),
    tasks=(
        Task(
            "authorized_style",
            (
                (
                    CONDITIONAL,
                    SCOPE,
                    Call(
                        "apply",
                        excerpt="{excerpt}",
                        span="{scope.span}",
                        direction="{scope.direction}",
                    ),
                    Assistant(
                        (
                            "Applied {result.format}; ‘{scope.outside}’ stays outside. The source text is unchanged.",
                        )
                    ),
                ),
            ),
            partial(cases, anchored=True),
        ),
        Task(
            "hold_unconfirmed",
            (
                (
                    CONDITIONAL,
                    SCOPE,
                    Assistant(("No changes: scope is {scope.status}.",)),
                ),
            ),
            partial(cases, anchored=False),
        ),
        Task(
            "source_order",
            (
                (
                    User(
                        (
                            "Read {excerpt} in logical storage order and tell me the base direction. No formatting changes.",
                            "What's the exact text stored for {excerpt}, not the on-screen order? Include paragraph direction.",
                            "Show the underlying text and base direction of {excerpt}. I don't want an isolate applied.",
                        )
                    ),
                    Call("source", excerpt="{excerpt}"),
                    Assistant(
                        ("Base direction: {result.base}. Original: {result.text}",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "preview_punctuation",
            (
                (
                    User(
                        (
                            "For {excerpt}, explain which punctuation would be inside versus outside the isolate. Don't apply it.",
                            "Would the inline phrase's punctuation join the isolate in {excerpt}? Preview only.",
                            "Show how an isolate would treat neighboring punctuation in {excerpt}. No formatting change.",
                        )
                    ),
                    Call("preview", excerpt="{excerpt}"),
                    Assistant(("Preview: {result.finding}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "verify_saved_scope",
            (
                (
                    User(
                        (
                            "Audit {excerpt}'s saved isolate range, direction, and unchanged original text.",
                            "Compare {excerpt}'s actual formatting and stored text with the approved scope and source; flag differences.",
                            "Verify the isolate in the saved copy of {excerpt}. Did it use the right span and preserve every code point?",
                        )
                    ),
                    Call("audit", excerpt="{excerpt}"),
                    Assistant(("Saved-copy audit: {result.finding}.",)),
                ),
            ),
            partial(cases, anchored=True),
        ),
    ),
)

SIMULATIONS = {
    "source": (direct_case, logical_text),
    "scope": (direct_case, scope),
    "preview": (direct_case, preview),
    "apply": (direct_case, apply),
    "audit": (direct_case, audit),
}
