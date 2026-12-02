"""Resolve each brochure field using the edition's documented fallback."""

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


def _fixtures():
    rng = Random(8873)
    kinds = ("direct", "fallback", "no_route", "no_text", "stale", "wrong_origin")
    pool_size = 192
    ids = iter(rng.sample(range(1000, 10000), len(kinds) * pool_size * 2))
    fields, rules, displays, pools = {}, {}, {}, {}
    content = {
        "caption": {
            "en": ("Clay forms", "River studies", "Blue prints"),
            "fr": ("Formes en argile", "Études du fleuve", "Estampes bleues"),
            "es": ("Formas de arcilla", "Estudios del río", "Estampas azules"),
        },
        "hours": {
            "en": ("10 am–2 pm", "Noon–5 pm", "9 am–noon"),
            "fr": ("10 h–14 h", "Midi–17 h", "9 h–midi"),
            "es": ("10–14 h", "Mediodía–17 h", "9 h–mediodía"),
        },
        "access": {
            "en": ("Side ramp", "Courtyard entry", "West lift"),
            "fr": ("Rampe latérale", "Entrée par la cour", "Ascenseur ouest"),
            "es": ("Rampa lateral", "Entrada por el patio", "Ascensor oeste"),
        },
    }
    for kind in kinds:
        pool = pools[kind] = []
        for _ in range(pool_size):
            target, source = (f"B{next(ids)}" for _ in range(2))
            field = rng.choice(tuple(content))
            locale, origin, alternate = rng.sample(tuple(content[field]), 3)
            current, stale = rng.sample(range(3), 2)
            source_text = content[field][origin][current]
            if kind == "direct":
                fields[(target, locale, field)] = content[field][locale][stale]
            if rng.choice((False, True)):
                fields[(target, alternate, field)] = content[field][alternate][current]
            if kind != "no_text":
                fields[(source, origin, field)] = source_text
            if kind != "no_route":
                rules[(target, locale, field)] = (source, origin)
            displayed_source, displayed_lang = (
                (target, locale) if kind == "direct" else (source, origin)
            )
            if kind == "wrong_origin":
                if rng.choice((False, True)):
                    displayed_source = target
                else:
                    displayed_lang = locale
            if kind == "direct":
                displayed_text = fields[(target, locale, field)]
            elif kind == "stale":
                displayed_text = content[field][origin][stale]
            else:
                displayed_text = source_text
            displays[(target, locale, field)] = (
                displayed_text,
                displayed_source,
                displayed_lang,
            )
            pool.append({"edition": target, "language": locale, "field": field})
    return fields, rules, displays, pools


FIELDS, RULES, DISPLAYS, POOLS = _fixtures()


def _exact(edition, language, field):
    text = FIELDS.get((edition, language, field))
    if text is None:
        return {"status": "missing"}
    return {"text": text, "edition": edition, "language": language}


def _route(edition, language, field):
    source = RULES.get((edition, language, field))
    if source is None:
        return {"status": "no documented route"}
    return dict(zip(("edition", "language"), source))


def _display(edition, language, field):
    value = DISPLAYS.get((edition, language, field))
    if value is None:
        return {"status": "nothing published"}
    return dict(zip(("text", "edition", "language"), value))


def _languages(edition, field):
    return {
        "languages": sorted(
            lang
            for (ref, lang, name), text in FIELDS.items()
            if ref == edition and name == field and text is not None
        )
    }


def _flag(edition, language, field):
    current = _display(edition, language, field)
    expected = _exact(edition, language, field)
    if "text" not in expected:
        source = _route(edition, language, field)
        if "edition" not in source:
            return {"status": "not flagged"}
        expected = _exact(source["edition"], source["language"], field)
    if "text" not in current or "text" not in expected or current == expected:
        return {"status": "not flagged"}
    return {"status": "flagged for review"}


def _cases(rng, count, *, kinds=tuple(POOLS)):
    pool = tuple(case for kind in kinds for case in POOLS[kind])
    yield from rng.sample(pool, count)


ARGS = {"edition": "{edition}", "language": "{language}", "field": "{field}"}
EXACT = Call("exact", **ARGS, save_as="direct")
ROUTE = Call("route", **ARGS, save_as="route")
SOURCE = Call(
    "exact",
    edition="{route.edition}",
    language="{route.language}",
    field="{field}",
    save_as="source",
)
RESOLVE = User(
    (
        "Read {field} for {edition} in {language}. If absent, use only a documented fallback and name the source language and edition.",
        "Find the {language} {field} in {edition}, or follow its field-specific fallback. Tell me where the text actually comes from.",
        "Get {field} for {edition} / {language}. Prefer direct text; use the documented path if needed and identify the source.",
    )
)
AUDIT = User(
    (
        "The direct {language} {field} is absent in {edition}. Compare the display with the documented fallback; flag only a mismatch.",
        "For {edition} / {language} / {field}, there is no direct text. Flag the display only if text or source credit differs from the documented fallback.",
        "Audit the fallback display for the missing {language} {field} in {edition}. Flag only a discrepancy with the archived source.",
    )
)


def _task(name, prompts, calls, reply, kinds):
    return Task(
        name, ((prompts, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


EDIT = Parameter(("edition", "brochure_ref"))
LANG = Parameter(("language", "locale"))
FIELD = Parameter(("field", "text_slot"))
SCHEMA = Schema(
    id="exhibition_brochure_edition_language_fallback_provenance",
    tools=(
        Tool(
            "exact",
            ("archived_field", "read_exact_text"),
            (
                "Read one archived field, with no fallback.",
                "Get exact-edition, exact-language text.",
            ),
            (EDIT, LANG, FIELD),
        ),
        Tool(
            "route",
            ("field_fallback_rule", "documented_source"),
            (
                "Get a field's approved fallback edition and language.",
                "Read the documented route for one field.",
            ),
            (EDIT, LANG, FIELD),
        ),
        Tool(
            "display",
            ("read_published_field", "view_display_cache"),
            (
                "Read published text and its displayed source credit.",
                "Get the current display and credited origin.",
            ),
            (EDIT, LANG, FIELD),
        ),
        Tool(
            "languages",
            ("field_language_index", "list_direct_locales"),
            (
                "List languages with direct text in this edition.",
                "List archived locales for a field, excluding fallback.",
            ),
            (EDIT, FIELD),
        ),
        Tool(
            "flag",
            ("flag_display_mismatch", "queue_provenance_review"),
            (
                "Flag a verified display mismatch for review.",
                "Queue a discrepancy; leave the display untouched.",
            ),
            (EDIT, LANG, FIELD),
        ),
    ),
    tasks=(
        _task(
            "direct",
            RESOLVE,
            (EXACT,),
            "{direct.text} (direct, {direct.language}, {direct.edition}).",
            ("direct",),
        ),
        _task(
            "fallback",
            RESOLVE,
            (EXACT, ROUTE, SOURCE),
            "{source.text} (fallback from {source.language}, {source.edition}).",
            ("fallback", "stale", "wrong_origin"),
        ),
        _task(
            "no_route",
            RESOLVE,
            (EXACT, ROUTE),
            "No direct text or documented fallback for {field}.",
            ("no_route",),
        ),
        _task(
            "no_text",
            RESOLVE,
            (EXACT, ROUTE, SOURCE),
            "No text at the documented source ({route.language}, {route.edition}) either.",
            ("no_text",),
        ),
        _task(
            "audit_match",
            AUDIT,
            (Call("display", **ARGS), ROUTE, SOURCE),
            "The display matches the archived text and credited source ({source.language}, {source.edition}). Not flagged.",
            ("fallback",),
        ),
        _task(
            "audit_mismatch",
            AUDIT,
            (
                Call("display", **ARGS),
                ROUTE,
                SOURCE,
                Call("flag", **ARGS, save_as="receipt"),
            ),
            "{receipt.status}. The documented source is {source.language}, {source.edition}: {source.text}.",
            ("stale", "wrong_origin"),
        ),
        _task(
            "audit_no_route",
            AUDIT,
            (Call("display", **ARGS), ROUTE),
            "The display is unverified: there's no documented fallback for this field. I didn't flag it as a mismatch.",
            ("no_route",),
        ),
        _task(
            "audit_no_text",
            AUDIT,
            (Call("display", **ARGS), ROUTE, SOURCE),
            "The display is unverified: the documented source ({route.language}, {route.edition}) has no archived text for this field. I didn't flag it.",
            ("no_text",),
        ),
        _task(
            "rule_only",
            User(
                (
                    "Read only the fallback rule for {edition} / {language} / {field}.",
                    "Which fallback source is documented for {field} in {edition}, {language}?",
                    "Show the fallback policy for {edition}'s {language} {field}, not the text.",
                )
            ),
            (ROUTE,),
            "The rule points to {route.language}, {route.edition}.",
            ("direct", "fallback", "no_text", "stale", "wrong_origin"),
        ),
        _task(
            "language_index",
            User(
                (
                    "Which languages have {field} directly in {edition}? Don't count fallback.",
                    "List direct {field} translations in {edition}, without reading their text.",
                    "Check the direct-language index for {edition}'s {field}.",
                )
            ),
            (Call("languages", edition="{edition}", field="{field}"),),
            "Direct languages: {result.languages}.",
            tuple(POOLS),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("exact", _exact),
        ("route", _route),
        ("display", _display),
        ("languages", _languages),
        ("flag", _flag),
    )
}
