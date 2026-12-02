"""Check localized plural inventory against a pinned cardinal rule table."""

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

RULES = {
    ("ja", "45"): ("other",),
    ("en", "45"): ("one", "other"),
    ("pl", "45"): ("one", "few", "many", "other"),
    ("ro", "45"): ("one", "few", "other"),
    ("cs", "45"): ("one", "few", "many", "other"),
    ("cy", "45"): ("zero", "one", "two", "few", "many", "other"),
    ("fr", "37"): ("one", "other"),
    ("fr", "45"): ("one", "many", "other"),
    ("es", "37"): ("one", "other"),
    ("es", "45"): ("one", "many", "other"),
}
AREAS = ("cart", "library", "wallet", "archive", "reports", "photos", "mail", "queue")
ITEMS = ("items", "folders", "pages", "results", "files", "tickets", "updates", "notes")
OUTCOMES = (
    "complete",
    "substitution",
    "missing",
    "extra",
    "duplicate",
    "unknown_locale",
    "unknown_version",
)


def _catalog():
    rng = Random(28139)
    files = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome, (locale, version), (area, item) in product(
        OUTCOMES, RULES, product(AREAS, ITEMS)
    ):
        required = RULES[locale, version]
        if outcome in ("missing", "duplicate") and len(required) == 1:
            continue
        unexpected = (
            rng.choice(tuple(cat for cat in RULES["cy", "45"] if cat not in required))
            if len(required) < 6
            else None
        )
        if outcome in ("substitution", "extra") and unexpected is None:
            continue
        if outcome == "unknown_locale":
            locale = {
                "ja": "ja-JP",
                "en": "en-NZ",
                "pl": "pl-PL",
                "ro": "ro-MD",
                "cs": "cs-CZ",
                "cy": "cy-GB",
                "fr": "fr-CA",
                "es": "es-AR",
            }[locale]
        elif outcome == "unknown_version":
            # Preserve only known locales; these exact versions are absent from the table.
            version = {"37": "36", "45": "44"}[version]
        categories = list(required)
        if outcome == "substitution":
            categories[rng.randrange(len(categories))] = unexpected
        elif outcome == "missing":
            categories.pop(rng.randrange(len(categories)))
        elif outcome == "extra":
            categories.append(unexpected)
        rng.shuffle(categories)
        keys = rng.sample(("a", "b", "c", "d", "e", "f", "g", "h"), len(categories))
        if outcome == "duplicate":
            keys[-1] = keys[0]
        ref = f"p{rng.getrandbits(48):012x}"
        key = f"{area}.{item}"
        files[ref] = (
            key,
            locale,
            version,
            tuple(zip(keys, categories)),
            rng.choice(("web", "desktop", "kiosk")),
            rng.choice(("authoring", "string freeze", "review")),
        )
        pools[outcome].append(ref)
    return files, pools


FILES, POOLS = _catalog()


def _inventory(snapshot, message):
    key, locale, version, entries, _, _ = FILES[snapshot]
    if message != key:
        return {"status": "key absent"}
    return {
        "locale": locale,
        "version": version,
        "key:category": ", ".join(f"{k}:{c}" for k, c in entries),
    }


def _rules(locale, version):
    categories = RULES.get((locale, version))
    return (
        {"required": ", ".join(categories)}
        if categories
        else {"required": "no rule for this pair"}
    )


def _route(snapshot):
    _, locale, version, _, surface, _ = FILES[snapshot]
    return {"surface": surface, "locale": locale, "version": version}


def _phase(snapshot):
    _, locale, version, _, _, phase = FILES[snapshot]
    return {"phase": phase, "locale": locale, "version": version}


def _binding(snapshot):
    _, locale, version, *_ = FILES[snapshot]
    return {"locale": locale, "version": version}


def _cases(rng, count, *, outcome="complete"):
    for ref in rng.sample(POOLS[outcome], count):
        key, locale, version, entries, _, _ = FILES[ref]
        expected = RULES.get((locale, version), ())
        actual = {category for _, category in entries}
        yield {
            "snapshot": ref,
            "message": key,
            "missing": ", ".join(sorted(set(expected) - actual)) or "none",
            "extra": ", ".join(sorted(actual - set(expected))) or "none",
            "duplicate": entries[0][0],
        }


AUDIT = User(
    (
        "In {snapshot}, does {message} have complete plural coverage under its pinned rules?",
        "Audit plural variants for {message} in {snapshot} against the bound locale rules.",
        "Check coverage for {snapshot} / {message}: exact category set, no duplicate catalog keys.",
    )
)
FINDINGS = {
    "complete": "Complete. The keys are distinct and the observed set matches {rule.required}.",
    "substitution": "Incomplete despite the equal count: missing {missing}; unexpected {extra}.",
    "missing": "Incomplete. Missing category: {missing}.",
    "extra": "Not an exact match. Unexpected category: {extra}.",
    "duplicate": "The categories match, but key {duplicate} occurs twice. Coverage fails.",
    "unknown_locale": "Unknown: no rule for locale {inventory.locale} at version {inventory.version}. Don't assume English.",
    "unknown_version": "Unknown: no rule for locale {inventory.locale} at version {inventory.version}. Don't assume English.",
}


def _audit(outcome):
    return Task(
        outcome,
        (
            (
                AUDIT,
                Call(
                    "inventory",
                    save_as="inventory",
                    snapshot="{snapshot}",
                    message="{message}",
                ),
                Call(
                    "rules",
                    save_as="rule",
                    locale="{inventory.locale}",
                    version="{inventory.version}",
                ),
                Assistant((FINDINGS[outcome],)),
            ),
        ),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool,
        ((User(prompts), Call(tool, snapshot="{snapshot}"), Assistant((reply,))),),
        _cases,
    )


SNAPSHOT = Parameter(("snapshot", "catalog_ref"))
SCHEMA = Schema(
    id="localization_plural_variant_coverage",
    offer_all_tools=True,
    tools=(
        Tool(
            "inventory",
            ("plural_inventory", "list_plural_rows"),
            (
                "Read stored keys and categories for one message.",
                "List plural rows and their rule binding.",
            ),
            (SNAPSHOT, Parameter(("message", "message_key"))),
        ),
        Tool(
            "rules",
            ("cardinal_rule", "lookup_plural_categories"),
            (
                "Get exact cardinal categories for a locale and version.",
                "Read a pinned locale's plural rule set.",
            ),
            (
                Parameter(("locale", "locale_tag")),
                Parameter(("version", "rule_release")),
            ),
        ),
        Tool(
            "route",
            ("catalog_surface", "find_catalog_client"),
            (
                "Read the catalog's destination surface.",
                "Identify the client consuming this snapshot.",
            ),
            (SNAPSHOT,),
        ),
        Tool(
            "phase",
            ("catalog_phase", "read_release_stage"),
            (
                "Read the snapshot's release workflow stage.",
                "Look up the catalog's current review phase.",
            ),
            (SNAPSHOT,),
        ),
        Tool(
            "binding",
            ("catalog_rule_pin", "read_locale_binding"),
            (
                "Read the snapshot's locale and rule pin, without variants.",
                "Find the catalog's configured locale and rule release.",
            ),
            (SNAPSHOT,),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in OUTCOMES),
        _lookup(
            "route",
            (
                "Which client consumes {message} from {snapshot}?",
                "Where does {snapshot} ship the catalog for {message}?",
                "Find the destination surface for {snapshot} / {message}.",
            ),
            "Destination: {result.surface} ({result.locale}, rules {result.version}).",
        ),
        _lookup(
            "phase",
            (
                "What release stage is {snapshot} in for {message}?",
                "Has the catalog for {message} in {snapshot} reached review or freeze?",
                "Read the workflow phase of {snapshot} for {message}.",
            ),
            "Stage: {result.phase} ({result.locale}, rules {result.version}).",
        ),
        _lookup(
            "binding",
            (
                "Can we sign off {message} in {snapshot} from its locale and rule pin alone?",
                "Read only the locale and rules pinned to {snapshot}; is that enough to approve {message}?",
                "Is the rule binding alone sufficient to clear {snapshot} / {message}? Don't edit the catalog.",
            ),
            "The pin is {result.locale}, rules {result.version}. It doesn't establish coverage; no sign-off.",
        ),
    ),
)

SIMULATIONS = {
    "inventory": (direct_case, _inventory),
    "rules": (direct_case, _rules),
    "route": (direct_case, _route),
    "phase": (direct_case, _phase),
    "binding": (direct_case, _binding),
}
