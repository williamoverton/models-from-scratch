"""Resolve label fields by source authority rather than by entry date."""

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

FIELDS = ("name", "code", "finish")
POLICIES = {
    "Cabinet": ("Book", "Desk", "Room"),
    "Archive": ("Room", "Book", "Desk"),
    "Studio": ("Desk", "Book", "Room"),
}
VALUES = (
    ("Fern", "Flax", "Clay", "Mist", "Linen", "Dune", "Moss", "Slate"),
    ("F11", "C24", "D17", "P42", "L31", "M22", "S09", "R26"),
    ("Matte", "Satin", "Gloss", "Eggshell"),
)


def _fixtures():
    rng = Random(10971)
    files, proofs, indexes = {}, {}, {}
    for number in rng.sample(range(10_000), 900):
        swatch = f"S{number:04}"
        proof = f"P{rng.getrandbits(36):09x}"
        policy = rng.choice(tuple(POLICIES))
        rows, printed, published = [], {}, {}
        for field, source, values in zip(FIELDS, POLICIES[policy], VALUES, strict=True):
            original, alternative = rng.sample(values, 2)
            fate = rng.choices(
                ("single", "conflict", "missing", "repeat"), weights=(55, 17, 15, 13)
            )[0]
            original_day, second_day, unofficial_day = rng.sample(range(1, 30), 3)
            if fate != "missing":
                rows.append((source, original_day, field, original))
            if fate in ("repeat", "conflict"):
                rows.append(
                    (
                        source,
                        second_day,
                        field,
                        original if fate == "repeat" else alternative,
                    )
                )
            if fate == "missing" or rng.random() < 0.7:
                unofficial = rng.choice(
                    tuple(s for s in ("Book", "Desk", "Room", "Margin") if s != source)
                )
                rows.append((unofficial, unofficial_day, field, alternative))
            if rng.random() < 0.91:
                printed[field] = original if rng.random() < 0.74 else alternative
            if rng.random() < 0.9:
                published[field] = original if rng.random() < 0.63 else alternative
        files[swatch] = policy, proof, tuple(sorted(rows, key=lambda row: row[1]))
        proofs[proof] = printed
        indexes[swatch] = published
    return files, proofs, indexes


FILES, PROOFS, INDEXES = _fixtures()


def _evidence(swatch):
    policy, proof, rows = FILES[swatch]
    entries = "; ".join(
        f"Apr {day} {source} {field}={value}" for source, day, field, value in rows
    )
    return {"policy": policy, "proof": proof, "entries": entries}


def _policy(policy):
    return {
        "authority": ", ".join(
            f"{field}: {source}"
            for field, source in zip(FIELDS, POLICIES[policy], strict=True)
        ),
        "apply": "Only the named source counts per field. Distinct values at that source conflict regardless of date.",
    }


def _line(values):
    return "; ".join(f"{field}: {values.get(field, 'unrecorded')}" for field in FIELDS)


def _proof(proof):
    return {"printed": _line(PROOFS[proof])}


def _index(swatch):
    return {"published": _line(INDEXES[swatch])}


def _dates(swatch):
    by_source = {}
    for source, day, _, _ in FILES[swatch][2]:
        by_source.setdefault(source, set()).add(day)
    return {
        "dates": "; ".join(
            f"{source}: " + ", ".join(map(str, sorted(days)))
            for source, days in sorted(by_source.items())
        )
    }


def _assessment(policy, rows):
    resolved, findings = {}, []
    for field, source in zip(FIELDS, POLICIES[policy], strict=True):
        values = sorted(
            {value for src, _, key, value in rows if src == source and key == field}
        )
        if len(values) == 1:
            resolved[field] = values[0]
            finding = f"{values[0]} ({source})"
        elif values:
            finding = f"conflict at {source}: {' vs '.join(values)}"
        else:
            finding = f"unknown (none from {source})"
        findings.append(f"{field}: {finding}")
    return resolved, "; ".join(findings)


def _audit(resolved, printed):
    findings = []
    for field in FIELDS:
        value, observed = resolved.get(field), printed.get(field)
        if value is None:
            findings.append(f"{field} unresolved")
        elif observed is None:
            findings.append(f"{field} absent on proof")
        elif value == observed:
            findings.append(f"{field} matches")
        else:
            findings.append(f"{field} differs ({value} vs printed {observed})")
    return "; ".join(findings)


def _cases(rng, count):
    for swatch in rng.sample(tuple(FILES), count):
        policy, proof, rows = FILES[swatch]
        resolved, findings = _assessment(policy, rows)
        yield {
            "swatch": swatch,
            "policy": policy,
            "proof": proof,
            "findings": findings,
            "audit": _audit(resolved, PROOFS[proof]),
        }


SWATCH = Parameter(("swatch", "label_ref"))
EVIDENCE = Call("evidence", swatch="{swatch}")
AUTHORITY = Call("policy", policy="{result.policy}", save_as="authority")
SCHEMA = Schema(
    id="paint_swatch_journal_label_field_provenance",
    offer_all_tools=True,
    tools=(
        Tool(
            "evidence",
            ("swatch_source_entries", "read_label_evidence"),
            (
                "Read dated field entries and their policy pin.",
                "Get raw label claims and linked references.",
            ),
            (SWATCH,),
        ),
        Tool(
            "policy",
            ("swatch_field_authority", "read_label_policy"),
            (
                "Look up the authoritative source for each field.",
                "Read a named field provenance policy.",
            ),
            (Parameter(("policy", "authority_key")),),
        ),
        Tool(
            "proof",
            ("read_printed_swatch_proof", "inspect_label_transcription"),
            (
                "Read the independent transcription of a printed label.",
                "Get observed proof fields by proof ref.",
            ),
            (Parameter(("proof", "proof_ref")),),
        ),
        Tool(
            "index",
            ("published_swatch_entry", "read_public_label"),
            (
                "Read the currently published label without correcting it.",
                "Get existing public field values.",
            ),
            (SWATCH,),
        ),
        Tool(
            "dates",
            ("swatch_source_dates", "label_entry_calendar"),
            (
                "List record dates by source without reading field values.",
                "Show the source calendar only.",
            ),
            (SWATCH,),
        ),
    ),
    tasks=(
        Task(
            "field_review",
            (
                (
                    User(
                        (
                            "Which name, code and finish for {swatch} are supported by the bound policy? Leave the label alone.",
                            "Resolve {swatch}'s name, code and finish by authority, not recency. Keep conflicts and gaps visible.",
                            "For {swatch}, identify authoritative label fields and anything unresolved. Don't publish changes.",
                        )
                    ),
                    EVIDENCE,
                    AUTHORITY,
                    Assistant(("{findings}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_sources",
            (
                (
                    User(
                        (
                            "Show the raw, dated field claims for {swatch}; don't reconcile them.",
                            "What did each source actually record for {swatch}? Include dates.",
                            "Give me the source entries for {swatch} verbatim, not a corrected label.",
                        )
                    ),
                    EVIDENCE,
                    Assistant(("{result.entries}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "authority_lookup",
            (
                (
                    User(
                        (
                            "In policy {policy}, which source controls each swatch field?",
                            "Read {policy}'s source precedence for name, code and finish.",
                            "What's the field authority policy called {policy}? Don't apply it to a swatch.",
                        )
                    ),
                    Call("policy", policy="{policy}"),
                    Assistant(("{result.authority}. {result.apply}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_audit",
            (
                (
                    User(
                        (
                            "Does the independently transcribed proof of {swatch} match its supported fields? No edits.",
                            "Check {swatch}'s linked printed proof field by field against the authority policy.",
                            "Compare what was printed for {swatch} to what can actually be verified. Leave records unchanged.",
                        )
                    ),
                    EVIDENCE,
                    AUTHORITY,
                    Call("proof", proof="{result.proof}", save_as="printed"),
                    Assistant(("{audit}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof_only",
            (
                (
                    User(
                        (
                            "Read printed swatch proof {proof} as transcribed.",
                            "What fields are physically recorded in proof {proof}?",
                            "Show the observed label on proof {proof}, without deciding which fields are correct.",
                        )
                    ),
                    Call("proof", proof="{proof}"),
                    Assistant(("{result.printed}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "published_entry",
            (
                (
                    User(
                        (
                            "What fields are publicly listed for {swatch} right now? Don't edit them.",
                            "Read the current published entry for {swatch} as-is.",
                            "Show the public label for {swatch}, not a corrected version.",
                        )
                    ),
                    Call("index", swatch="{swatch}"),
                    Assistant(("Published: {result.published}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "source_dates",
            (
                (
                    User(
                        (
                            "Give me only source entry dates for {swatch}, not the values.",
                            "What dates appear on each source for {swatch}? Leave field contents out.",
                            "Read the date log by source for {swatch}; don't resolve the label.",
                        )
                    ),
                    Call("dates", swatch="{swatch}"),
                    Assistant(("April dates by source: {result.dates}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
SIMULATIONS = {
    "evidence": (direct_case, _evidence),
    "policy": (direct_case, _policy),
    "proof": (direct_case, _proof),
    "index": (direct_case, _index),
    "dates": (direct_case, _dates),
}
