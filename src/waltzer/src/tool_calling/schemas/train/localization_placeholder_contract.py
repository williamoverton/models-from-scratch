"""Compare independent source and target parses under a pinned placeholder contract."""

from functools import partial
from itertools import combinations, product
from random import Random
import re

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

TOKEN = re.compile(r"\{([a-z]+):([a-z]+)\}")
CONTRACTS = {
    ("label", "1"): False,
    ("label", "2"): True,
    ("panel", "2"): False,
    ("notice", "2"): True,
}
SLOTS = (
    ("count", "int"),
    ("owner", "text"),
    ("date", "date"),
    ("total", "money"),
    ("item", "text"),
    ("limit", "int"),
    ("due", "date"),
    ("tax", "money"),
)
TYPES = ("text", "int", "date", "money")
AREAS = ("cart", "loan", "returns", "booking", "helpdesk", "archive", "billing", "mail")
MESSAGES = (
    "summary",
    "reminder",
    "confirm",
    "receipt",
    "label",
    "notice",
    "heading",
    "status",
)
TARGETS = (("es", "Detalle"), ("fr", "Détail"), ("nl", "Gegevens"), ("id", "Rincian"))
OUTCOMES = (
    "match",
    "allowed_order",
    "blocked_order",
    "missing",
    "extra",
    "wrong_type",
    "no_parser",
)


def _pattern(prefix, slots):
    return f"{prefix}: " + " / ".join(f"{{{name}:{kind}}}" for name, kind in slots)


def _fixtures():
    rng = Random(19227)
    files = {}
    pools = {outcome: [] for outcome in OUTCOMES}
    pairs = tuple(combinations(SLOTS, 2))
    destinations = {}
    for outcome, (profile, version), pair, area in product(
        OUTCOMES, CONTRACTS, pairs, AREAS
    ):
        reorder = CONTRACTS[profile, version]
        if (outcome == "allowed_order" and not reorder) or (
            outcome == "blocked_order" and reorder
        ):
            continue
        source = rng.sample(pair, len(pair))
        target = source.copy()
        unavailable = "neither"
        index = rng.randrange(len(source))
        if outcome in ("allowed_order", "blocked_order"):
            target.reverse()
        elif outcome == "missing":
            if rng.random() < 0.25:
                target.clear()
            else:
                target.pop(index)
        elif outcome == "extra":
            target.insert(
                index, rng.choice(tuple(slot for slot in SLOTS if slot not in source))
            )
        elif outcome == "wrong_type":
            name, kind = target[index]
            target[index] = (name, rng.choice(tuple(t for t in TYPES if t != kind)))
        elif outcome == "no_parser":
            unavailable = rng.choice(("source", "target"))
        ref = f"f{rng.getrandbits(48):012x}"
        group = (outcome, profile, version, area)
        if group not in destinations:
            destinations[group] = rng.sample(
                tuple(product(MESSAGES, TARGETS)), len(pairs)
            )
        name, (locale, prefix) = destinations[group].pop()
        key = f"{area}.{name}"
        files[ref] = (
            key,
            profile,
            version,
            _pattern("Details", source),
            _pattern(prefix, target),
            unavailable,
            locale,
        )
        pools[outcome].append(ref)
    return files, pools


FILES, POOLS = _fixtures()


def _pairs(text):
    return TOKEN.findall(text)


def _display(pairs):
    return " ".join(f"{name}:{kind}" for name, kind in pairs) or "no slots"


def _parse(snapshot, message):
    key, profile, version, source, target, unavailable, _ = FILES[snapshot]
    if message != key:
        return {"status": "key absent"}
    return {
        "format": profile,
        "version": version,
        "source": "parser unavailable"
        if unavailable == "source"
        else _display(_pairs(source)),
        "target": "parser unavailable"
        if unavailable == "target"
        else _display(_pairs(target)),
    }


def _contract(format, version):
    reorder = CONTRACTS.get((format, version))
    if reorder is None:
        return {"order": "contract unavailable"}
    return {
        "order": "may change" if reorder else "must match",
        "slots": "same names and exact types",
    }


def _preview(snapshot, message):
    key, _, _, _, target, _, locale = FILES[snapshot]
    return (
        {"text": target, "locale": locale}
        if key == message
        else {"status": "key absent"}
    )


def _parser_status(snapshot, message):
    key, profile, version, _, _, unavailable, locale = FILES[snapshot]
    if key != message:
        return {"status": "key absent"}
    return {
        "format": f"{profile}/{version}",
        "locale": locale,
        "source": "offline" if unavailable == "source" else "ready",
        "target": "offline" if unavailable == "target" else "ready",
    }


def _pin(snapshot, message):
    key, profile, version, _, _, _, locale = FILES[snapshot]
    return (
        {"format": profile, "version": version, "target": locale}
        if key == message
        else {"status": "key absent"}
    )


def _cases(rng, count, *, outcome="match", observation=None):
    pool = POOLS[outcome]
    if observation is not None:
        distinct = {}
        for ref in pool:
            key = FILES[ref][0]
            distinct[key, tuple(observation(ref, key).items())] = ref
        pool = tuple(distinct.values())
    for ref in rng.sample(pool, count):
        key, _, _, source, target, unavailable, _ = FILES[ref]
        left = dict(_pairs(source))
        right = dict(_pairs(target))
        bad_types = ", ".join(
            f"{name} ({left[name]} → {right[name]})"
            for name in left
            if name in right and left[name] != right[name]
        )
        yield {
            "snapshot": ref,
            "message": key,
            "unavailable": unavailable,
            "missing": ", ".join(sorted(left.keys() - right.keys())),
            "extra": ", ".join(sorted(right.keys() - left.keys())),
            "bad_types": bad_types,
        }


AUDIT = User(
    (
        "Does {message} in {snapshot} satisfy its placeholder contract?",
        "Compare parsed source and target slots for {snapshot} / {message} under the exact pinned format.",
        "Check names, types and whether slot order is allowed for {message} in {snapshot}.",
    )
)
FINDINGS = {
    "match": "Compatible. Both parses have the same names, types and order.",
    "allowed_order": "Compatible. Only slot order differs, and this contract allows reordering.",
    "blocked_order": "Incompatible: names and types match, but this contract requires the original order.",
    "missing": "Incompatible. The target is missing {missing}.",
    "extra": "Incompatible. The target adds {extra}.",
    "wrong_type": "Incompatible despite matching names. Type changed: {bad_types}.",
    "no_parser": "Unknown. The {unavailable} parser was unavailable; that's not an empty placeholder list.",
}


def _audit(outcome):
    trace = (
        AUDIT,
        Call("parse", snapshot="{snapshot}", message="{message}", save_as="parse"),
    )
    if outcome != "no_parser":
        trace += (Call("contract", format="{parse.format}", version="{parse.version}"),)
    return Task(
        outcome,
        ((*trace, Assistant((FINDINGS[outcome],))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply, outcome="match"):
    observation = {"preview": _preview, "parser_status": _parser_status, "pin": _pin}[
        tool
    ]
    trace = (
        User(prompts),
        Call(tool, snapshot="{snapshot}", message="{message}"),
        Assistant((reply,)),
    )
    return Task(
        tool, (trace,), partial(_cases, outcome=outcome, observation=observation)
    )


SNAPSHOT = Parameter(("snapshot", "bundle_ref"))
MESSAGE = Parameter(("message", "string_key"))
SCHEMA = Schema(
    id="localization_placeholder_contract",
    offer_all_tools=True,
    tools=(
        Tool(
            "parse",
            ("parse_message_pair", "read_slot_parses"),
            (
                "Read separate source and target parses and their format pin.",
                "Extract ordered typed slots on both sides.",
            ),
            (SNAPSHOT, MESSAGE),
        ),
        Tool(
            "contract",
            ("placeholder_contract", "read_format_rules"),
            (
                "Get slot compatibility rules for an exact format version.",
                "Look up the versioned placeholder contract.",
            ),
            (Parameter(("format", "profile")), Parameter(("version", "format_rev"))),
        ),
        Tool(
            "preview",
            ("target_pattern", "preview_catalog_text"),
            (
                "Read the target's literal pattern, before parsing.",
                "Show the raw localized string and its locale.",
            ),
            (SNAPSHOT, MESSAGE),
        ),
        Tool(
            "parser_status",
            ("slot_parser_health", "read_parser_status"),
            (
                "Check source and target parser availability.",
                "Report which parser sides can run for a message.",
            ),
            (SNAPSHOT, MESSAGE),
        ),
        Tool(
            "pin",
            ("message_format_pin", "read_message_format"),
            (
                "Read the bound target locale and format version.",
                "Get format binding only, without parsing.",
            ),
            (SNAPSHOT, MESSAGE),
        ),
    ),
    tasks=(
        *(_audit(outcome) for outcome in OUTCOMES),
        _lookup(
            "preview",
            (
                "Show the raw target for {message} in {snapshot}.",
                "Read the localized pattern before parsing: {snapshot} / {message}.",
                "What literal target string is stored for {message} in {snapshot}?",
            ),
            "{result.locale}: {result.text}",
        ),
        _lookup(
            "parser_status",
            (
                "Are both parsers available for {message} in {snapshot}?",
                "Check parser health for {snapshot} / {message}, not slot validity.",
                "Can each side be parsed for {message} in {snapshot}?",
            ),
            "Source: {result.source}; target: {result.target}.",
            "no_parser",
        ),
        _lookup(
            "pin",
            (
                "Give me the pinned format and target locale for {snapshot} / {message}.",
                "Which format version is configured for {message} in {snapshot}? Don't change it.",
                "Read only the format binding for {message} in {snapshot}.",
            ),
            "{result.format}/{result.version}, target {result.target}.",
        ),
    ),
)

SIMULATIONS = {
    "parse": (direct_case, _parse),
    "contract": (direct_case, _contract),
    "preview": (direct_case, _preview),
    "parser_status": (direct_case, _parser_status),
    "pin": (direct_case, _pin),
}
