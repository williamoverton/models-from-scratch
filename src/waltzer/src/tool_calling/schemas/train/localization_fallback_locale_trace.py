"""Trace ordered locale fallback without treating inherited strings as approved."""

from functools import partial
from itertools import product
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

CHAINS = (
    ("fr-CA", "fr", "en", "es"),
    ("es-MX", "es", "en", "pt"),
    ("pt-PT", "pt", "es", "en"),
    ("nl-BE", "nl", "fr", "en"),
    ("de-AT", "de", "en", "fr"),
    ("sv-FI", "sv", "fi", "en"),
    ("it-CH", "it", "de", "fr"),
    ("ca-ES", "ca", "es", "en"),
)
AREAS = ("archive", "library", "mail", "cart", "desk", "files", "queue", "reports")
LABELS = ("csv", "pdf", "zip", "xml", "txt", "html", "rtf", "json")
DURATIONS = (12, 24, 36, 48, 60, 72, 96)
OUTCOMES = (
    "exact",
    "exact_isolated",
    "parent",
    "multi",
    "wrong_key",
    "unconfigured",
    "absent",
)


def _fixtures():
    rng = Random(32117)
    files = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome, (area, label), full_chain in product(
        OUTCOMES, product(AREAS, LABELS), CHAINS
    ):
        ref = f"r{rng.getrandbits(44):011x}"
        key = f"{area}.{label}"
        requested = full_chain[0]
        chain = (
            (requested,)
            if outcome in ("exact_isolated", "unconfigured")
            else full_chain
        )
        catalog = {}
        first, second = rng.sample(DURATIONS, 2)
        if outcome in ("exact", "exact_isolated", "parent", "multi"):
            index = (
                rng.randrange(2, len(chain))
                if outcome == "multi"
                else int(outcome == "parent")
            )
            catalog[chain[index], key] = f"{label.upper()} · {first} h"
            if outcome == "exact_isolated":
                catalog[full_chain[1], key] = f"{label.upper()} · {second} h"
            elif index + 1 < len(chain):
                catalog[rng.choice(chain[index + 1 :]), key] = (
                    f"{label.upper()} · {second} h"
                )
        elif outcome == "wrong_key":
            near_label = rng.choice(tuple(fmt for fmt in LABELS if fmt != label))
            catalog[rng.choice(chain), f"{area}.{near_label}"] = (
                f"{near_label.upper()} · {first} h"
            )
        elif outcome == "unconfigured":
            catalog[full_chain[1], key] = f"{label.upper()} · {first} h"
        approval = rng.choice(("approved", "pending", "not submitted"))
        owner = rng.choice(
            (f"{area} content", f"{label.upper()} exports", f"{requested} translation")
        )
        files[ref] = (requested, key, chain, catalog, approval, owner)
        pools[outcome].append(ref)
    return files, pools


FILES, POOLS = _fixtures()


def _chain(release, locale):
    requested, _, chain, _, _, _ = FILES[release]
    return (
        {"path": ">".join(chain)}
        if requested == locale
        else {"status": "no configured chain"}
    )


def _entries(release, message, path):
    _, key, _, catalog, _, _ = FILES[release]
    locales = path.split(">")
    hits = [
        f"{loc}={catalog[loc, message]}"
        for loc in sorted(locales)
        if (loc, message) in catalog
    ]
    outside = [
        f"{loc}={text}"
        for (loc, name), text in catalog.items()
        if name == message and loc not in locales
    ]
    near = [
        f"{loc}/{name}={text}"
        for (loc, name), text in catalog.items()
        if loc in locales and name != message and message == key
    ]
    return {
        "exact rows": "; ".join(hits) or "none",
        **({"off path": "; ".join(outside)} if outside else {}),
        **({"different key": "; ".join(near)} if near else {}),
    }


def _exact(release, locale, message):
    _, _, _, catalog, _, _ = FILES[release]
    text = catalog.get((locale, message))
    return {"text": text} if text is not None else {"text": "no exact entry"}


def _approval(release, locale, message):
    requested, key, _, _, approval, _ = FILES[release]
    return {
        "review": approval
        if (locale, message) == (requested, key)
        else "no regional record"
    }


def _owner(release, locale, message):
    requested, key, _, _, _, owner = FILES[release]
    return {"team": owner if (locale, message) == (requested, key) else "unassigned"}


def _cases(rng, count, *, outcome="exact"):
    for ref in rng.sample(POOLS[outcome], count):
        locale, message, chain, entries, _, _ = FILES[ref]
        matched = next(
            (candidate for candidate in chain if (candidate, message) in entries), ""
        )
        yield {
            "release": ref,
            "locale": locale,
            "message": message,
            "matched": matched,
            "path_to_match": " → ".join(chain[: chain.index(matched) + 1])
            if matched
            else "",
        }


TRACE = User(
    (
        "Trace where {message} comes from for {locale} in release {release}.",
        "Which locale actually supplies {message} for {locale} in {release}? Follow the configured chain.",
        "Trace resolution for {release}, {locale}, key {message}; don't infer regional approval.",
    )
)
FINDINGS = {
    "exact": "Exact: {locale} supplies this key. Resolution isn't a regional review record.",
    "parent": "Parent fallback: {path_to_match}. This doesn't establish approval for {locale}.",
    "multi": "Configured multi-hop fallback: {path_to_match}. This doesn't establish approval for {locale}.",
    "wrong_key": "Missing along the configured chain. The observed entry is for a different key.",
    "unconfigured": "Missing along the configured chain. A row in an unconfigured parent isn't a fallback hit.",
    "absent": "Missing: no locale in the configured chain contains this exact key.",
}


def _trace(outcome):
    finding = FINDINGS["exact" if outcome == "exact_isolated" else outcome]
    return Task(
        outcome,
        (
            (
                TRACE,
                Call("chain", save_as="route", release="{release}", locale="{locale}"),
                Call(
                    "entries",
                    release="{release}",
                    message="{message}",
                    path="{route.path}",
                ),
                Assistant((finding,)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply, outcome):
    return Task(
        f"lookup_{tool}",
        (
            (
                User(prompts),
                Call(tool, release="{release}", locale="{locale}", message="{message}"),
                Assistant((reply,)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


RELEASE = Parameter(("release", "catalog_build"))
LOCALE = Parameter(("locale", "locale_tag"))
MESSAGE = Parameter(("message", "string_key"))
SCHEMA = Schema(
    id="localization_fallback_locale_trace",
    offer_all_tools=True,
    tools=(
        Tool(
            "chain",
            ("configured_locale_path", "read_fallback_chain"),
            (
                "Read the configured resolution order for a locale.",
                "Find the release's ordered fallback path.",
            ),
            (RELEASE, LOCALE),
        ),
        Tool(
            "entries",
            ("locale_path_rows", "read_resolution_candidates"),
            (
                "Read exact catalog rows on a supplied path, flagging near matches separately.",
                "Inspect candidate rows for a key across the given locale sequence.",
            ),
            (RELEASE, MESSAGE, Parameter(("path", "locale_chain"))),
        ),
        Tool(
            "exact",
            ("exact_locale_string", "read_localized_entry"),
            (
                "Fetch a literal row in one exact locale; never inherit.",
                "Read a message only from the requested locale.",
            ),
            (RELEASE, LOCALE, MESSAGE),
        ),
        Tool(
            "approval",
            ("regional_review", "read_locale_approval"),
            (
                "Read the regional approval record, not fallback state.",
                "Look up explicit review status for a regional key.",
            ),
            (RELEASE, LOCALE, MESSAGE),
        ),
        Tool(
            "owner",
            ("regional_copy_owner", "find_locale_reviewer"),
            (
                "Find the assigned team for a regional string.",
                "Read reviewer ownership for the localized key.",
            ),
            (RELEASE, LOCALE, MESSAGE),
        ),
    ),
    tasks=(
        *(_trace(outcome) for outcome in OUTCOMES),
        _lookup(
            "exact",
            (
                "Read {message} in {locale} for {release} only; no fallback.",
                "Does {release} contain an exact {locale} row for {message}?",
                "Show the literal {locale} row for {message} from {release}, not an inherited string.",
            ),
            "Exact lookup: {result.text}.",
            "exact",
        ),
        _lookup(
            "approval",
            (
                "What's the recorded regional approval for {locale}/{message} in {release}?",
                "Look up review status for {release}, {locale}, {message}; don't approve it.",
                "Has {message} been approved for {locale} in {release}? Check the review record.",
            ),
            "Regional review: {result.review}.",
            "parent",
        ),
        _lookup(
            "owner",
            (
                "Who owns review of {message} for {locale} in {release}?",
                "Which team should review {release} / {locale} / {message}?",
                "Find the assigned regional copy team for {locale}/{message} in {release}.",
            ),
            "Assigned team: {result.team}.",
            "multi",
        ),
    ),
)

SIMULATIONS = {
    "chain": (direct_case, _chain),
    "entries": (direct_case, _entries),
    "exact": (direct_case, _exact),
    "approval": (direct_case, _approval),
    "owner": (direct_case, _owner),
}
