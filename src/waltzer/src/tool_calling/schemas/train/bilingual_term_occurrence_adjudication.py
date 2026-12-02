"""Adjudicate localized occurrences using their semantic roles and glossary."""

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


# Source context plus the approved French and Spanish forms for each sense.
TERMS = {
    "seal": {
        "animal": ("a seal dives near the rocks", "phoque", "foca"),
        "gasket": ("replace the worn seal on the pump", "joint", "junta"),
        "tamper tag": ("check the numbered seal on the crate", "scellé", "precinto"),
    },
    "draft": {
        "manuscript": ("send the first draft to the editor", "brouillon", "borrador"),
        "air current": (
            "a cold draft comes in under the door",
            "courant d’air",
            "corriente de aire",
        ),
        "bank payment": (
            "pay with a certified bank draft",
            "traite bancaire",
            "giro bancario",
        ),
    },
    "pitch": {
        "acoustics": ("the clarinet's pitch was too high", "hauteur", "altura"),
        "playing field": ("the groundskeeper watered the pitch", "terrain", "campo"),
        "sales proposal": (
            "the presenter rehearsed her sales pitch",
            "argumentaire",
            "discurso de ventas",
        ),
    },
}
LOCALES = ("fr-FR", "es-ES")


@dataclass(frozen=True)
class Occurrence:
    headword: str
    locale: str
    role: str
    context: str
    current: str
    captured: str


def _fixtures():
    rng = Random(78311)
    occurrence_ids = iter(rng.sample(range(10000, 99999), 2160))
    docs, entries, siblings = {}, {}, {}
    for index, number in enumerate(rng.sample(range(10000, 99999), 720)):
        headword = rng.choice(tuple(TERMS))
        locale = rng.choice(LOCALES)
        roles = TERMS[headword]
        locale_index = LOCALES.index(locale)
        forms = tuple(values[locale_index + 1] for values in roles.values())
        # Half are eligible; the rest have mixed roles or incomplete evidence.
        eligible = index % 2 == 0
        if index % 4 == 1:
            hit_roles = rng.sample(tuple(roles), len(roles))
        else:
            hit_roles = (rng.choice(tuple(roles)),) * len(roles)
        unknown_hit = rng.randrange(len(hit_roles)) if index % 4 == 3 else None
        editable_hit = rng.randrange(len(hit_roles)) if eligible else None
        refs = []
        for hit, role in enumerate(hit_roles):
            context, *translations = roles[role]
            approved = translations[locale_index]
            known = hit != unknown_hit
            alternatives = (headword, *(form for form in forms if form != approved))
            current = rng.choice(
                alternatives if hit == editable_hit else (approved, *alternatives)
            )
            ref = f"O{next(occurrence_ids)}"
            entries[ref] = Occurrence(
                headword,
                locale,
                role if known else "unresolved",
                context if known else f"…{headword}…",
                current,
                rng.choice((approved, approved, current, rng.choice(forms))),
            )
            refs.append(ref)
        docs[f"D{number}"] = (headword, refs)
        for ref in refs:
            siblings[ref] = tuple(other for other in refs if other != ref)
    return docs, entries, siblings


DOCS, ENTRIES, SIBLINGS = _fixtures()


def inspect(occurrence):
    row = ENTRIES[occurrence]
    return {
        "headword": row.headword,
        "locale": row.locale,
        "role": row.role,
        "source": row.context,
        "current": row.current,
    }


def glossary(headword, locale, role):
    return {"term": TERMS[headword][role][LOCALES.index(locale) + 1]}


def _shared_role(refs):
    role = ENTRIES[refs[0]].role
    if role != "unresolved" and all(ENTRIES[ref].role == role for ref in refs):
        return role
    return None


def scan(document, headword):
    keyword, refs = DOCS[document]
    if headword != keyword:
        return {"matches": "none"}
    matches = "; ".join(f"{ref}: {ENTRIES[ref].role}" for ref in refs)
    return {
        "matches": matches,
        "locale": ENTRIES[refs[0]].locale,
        "shared_role": _shared_role(refs),
        "evidence": {
            ref: {"source": ENTRIES[ref].context, "current": ENTRIES[ref].current}
            for ref in refs
        },
    }


def _approved(row):
    return glossary(row.headword, row.locale, row.role)["term"]


def apply(scope, reference, headword, role, term):
    if scope == "occurrence":
        refs = (reference,)
    elif scope == "document":
        _, refs = DOCS[reference]
    else:
        raise ValueError("replacement scope must be occurrence or document")
    row = ENTRIES[refs[0]]
    if headword != row.headword or role is None or role != _shared_role(refs):
        raise ValueError(
            "a replacement requires one confirmed role for every hit in scope"
        )
    if term != _approved(row):
        raise ValueError(
            "a replacement requires the approved term for the confirmed role"
        )
    changed = [ref for ref in refs if ENTRIES[ref].current != term]
    if not changed:
        raise ValueError("all hits in scope already use the approved term")
    return {"term": term, "changed": ", ".join(changed)}


def audit(occurrence):
    row = ENTRIES[occurrence]
    expected = _approved(row)
    issues = []
    if row.captured != expected:
        issues.append(f"approved {expected!r}, saved {row.captured!r}")
    drift = [
        ref
        for ref in SIBLINGS[occurrence]
        if ENTRIES[ref].captured != ENTRIES[ref].current
    ]
    if drift:
        issues.append(f"out-of-scope changes: {', '.join(drift)}")
    return {
        "finding": "; ".join(issues)
        if issues
        else f"saved {expected!r} with neighboring occurrences unchanged"
    }


def _branch(row):
    if row.role == "unresolved":
        return "unresolved"
    return "already approved" if row.current == _approved(row) else "replace"


def cases(rng, count, *, branch=None):
    refs = [
        ref for ref, row in ENTRIES.items() if branch is None or _branch(row) == branch
    ]
    for occurrence in rng.choices(refs, k=count):
        yield {"occurrence": occurrence}


def document_cases(rng, count, *, allowed):
    pool = [
        document
        for document, (_, refs) in DOCS.items()
        if (_shared_role(refs) is not None) == allowed
    ]
    while count:
        batch = rng.sample(pool, min(count, len(pool)))
        for document in batch:
            yield {"document": document, "headword": DOCS[document][0]}
        count -= len(batch)


def glossary_cases(rng, count):
    for _ in range(count):
        headword = rng.choice(tuple(TERMS))
        yield {
            "headword": headword,
            "locale": rng.choice(LOCALES),
            "role": rng.choice(tuple(TERMS[headword])),
        }


def audit_cases(rng, count):
    refs = [ref for ref, row in ENTRIES.items() if row.role != "unresolved"]
    for occurrence in rng.choices(refs, k=count):
        yield {"occurrence": occurrence}


OCCURRENCE = Parameter(("occurrence", "occurrence_ref"))
HEADWORD = Parameter(("headword", "source_term"))
DOCUMENT = Parameter(("document", "document_ref"))
ROLE = Parameter(("role", "semantic_role"))
APPROVED_TERM = Parameter(("term", "approved_term"))
LOOK = Call("context", save_as="context", occurrence="{occurrence}")
TERM = Call(
    "glossary",
    save_as="glossary",
    headword="{context.headword}",
    locale="{context.locale}",
    role="{context.role}",
)
CONDITIONAL = User(
    (
        "Fix {occurrence} only if the confirmed role has a different approved translation. Don't touch any other hit.",
        "For {occurrence} alone, apply the role-specific glossary term if the sense is clear and the current term differs.",
        "Review {occurrence}. If you can confirm its role and it needs the approved local term, replace this occurrence only.",
    )
)
BULK_CONDITIONAL = User(
    (
        "Make every '{headword}' in {document} use the approved translation only if the scan confirms one role for all hits.",
        "Standardize the translation of '{headword}' in {document}. Only proceed if every hit has the same confirmed role.",
        "Check all '{headword}' hits in {document}. If they share a confirmed role, use its glossary term; otherwise leave them alone.",
    )
)
BULK_SCAN = Call("scan", save_as="scan", document="{document}", headword="{headword}")

SCHEMA = Schema(
    id="bilingual_term_occurrence_adjudication",
    offer_all_tools=True,
    tools=(
        Tool(
            "context",
            ("read_term_occurrence", "lookup_bilingual_context"),
            (
                "Read one occurrence's source context, locale, role and current term.",
                "Inspect the text and tagged meaning before changing a translation.",
            ),
            (OCCURRENCE,),
        ),
        Tool(
            "glossary",
            ("lookup_role_term", "read_approved_translation"),
            (
                "Get the approved translation for a headword, locale and role.",
                "Look up a bilingual glossary term for one specific sense.",
            ),
            (HEADWORD, Parameter(("locale", "target_locale")), ROLE),
        ),
        Tool(
            "scan",
            ("scan_homograph_hits", "list_document_term_roles"),
            (
                "List matching occurrences with source context, current terms and role evidence without edits.",
                "Find all uses of a source headword and report whether every hit has the same confirmed role.",
            ),
            (DOCUMENT, HEADWORD),
        ),
        Tool(
            "apply",
            ("replace_localized_terms", "set_scoped_translation"),
            (
                "Apply the approved term to one hit (scope 'occurrence', occurrence ref) or all document hits "
                "for the headword (scope 'document', document ref). Every hit in scope must have the given confirmed role.",
                "Write the approved translation to mismatched hits only. Use 'occurrence' with an occurrence ref "
                "for one hit, or 'document' with a document ref when all headword hits share the given confirmed role.",
            ),
            (
                Parameter(("scope", "edit_scope")),
                Parameter(("reference", "target_ref")),
                HEADWORD,
                ROLE,
                APPROVED_TERM,
            ),
        ),
        Tool(
            "audit",
            ("audit_localized_patch", "verify_term_edit_scope"),
            (
                "Compare the saved term with the approved term and neighbors with their originals.",
                "Check saved translation and detect collateral changes to other hits.",
            ),
            (OCCURRENCE,),
        ),
    ),
    tasks=(
        Task(
            "authorized_term_edit",
            (
                (
                    CONDITIONAL,
                    LOOK,
                    TERM,
                    Call(
                        "apply",
                        scope="occurrence",
                        reference="{occurrence}",
                        headword="{context.headword}",
                        role="{context.role}",
                        term="{glossary.term}",
                    ),
                    Assistant(
                        (
                            "Set {result.changed} to ‘{result.term}’ for the {context.role} sense; no other hits changed.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="replace"),
        ),
        Task(
            "term_already_approved",
            (
                (
                    CONDITIONAL,
                    LOOK,
                    TERM,
                    Assistant(
                        (
                            "No update: ‘{context.current}’ already matches the approved {context.role} term.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="already approved"),
        ),
        Task(
            "unresolved_occurrence",
            (
                (
                    CONDITIONAL,
                    LOOK,
                    Assistant(
                        (
                            "No update: the context '{context.source}' doesn't establish a role, so I can't select a glossary term.",
                        )
                    ),
                ),
            ),
            partial(cases, branch="unresolved"),
        ),
        Task(
            "read_context",
            (
                (
                    User(
                        (
                            "Show the source context, locale, role and current translation of {occurrence}; don't change it.",
                            "Before I decide on wording, read {occurrence}'s sentence and the tagged sense. Include its current localized form and locale.",
                            "For {occurrence}, show the text and what the source word means here, along with the locale and current rendering.",
                        )
                    ),
                    LOOK,
                    Assistant(
                        (
                            "{context.source} [{context.role}]; {context.locale}: ‘{context.current}’.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "glossary_only",
            (
                (
                    User(
                        (
                            "What does the {locale} glossary approve for '{headword}' in the {role} sense? Don't edit anything.",
                            "Look up '{headword}' for the role '{role}' in {locale}. I just need the approved term.",
                            "Give me the approved {locale} equivalent of '{headword}' specifically for {role}.",
                        )
                    ),
                    Call(
                        "glossary",
                        headword="{headword}",
                        locale="{locale}",
                        role="{role}",
                    ),
                    Assistant(
                        ("For {role}, the approved {locale} term is ‘{result.term}’.",)
                    ),
                ),
            ),
            glossary_cases,
        ),
        Task(
            "apply_bulk_substitution",
            (
                (
                    BULK_CONDITIONAL,
                    BULK_SCAN,
                    Call(
                        "glossary",
                        save_as="glossary",
                        headword="{headword}",
                        locale="{scan.locale}",
                        role="{scan.shared_role}",
                    ),
                    Call(
                        "apply",
                        scope="document",
                        reference="{document}",
                        headword="{headword}",
                        role="{scan.shared_role}",
                        term="{glossary.term}",
                    ),
                    Assistant(
                        (
                            "The scan confirms the {scan.shared_role} role for every hit. "
                            "Set only {result.changed} to ‘{result.term}’.",
                        )
                    ),
                ),
            ),
            partial(document_cases, allowed=True),
        ),
        Task(
            "decline_bulk_substitution",
            (
                (
                    BULK_CONDITIONAL,
                    BULK_SCAN,
                    Assistant(
                        (
                            "No bulk change. The scan didn't confirm one role for all hits: {scan.matches}.",
                        )
                    ),
                ),
            ),
            partial(document_cases, allowed=False),
        ),
        Task(
            "verify_occurrence_edit",
            (
                (
                    User(
                        (
                            "Audit the saved edit at {occurrence}: check the approved term and make sure other hits were left unchanged.",
                            "Did {occurrence} get the approved translation without affecting neighbors? Compare the saved patch and originals.",
                            "Check saved localization for {occurrence}, including any collateral replacement of the same headword.",
                        )
                    ),
                    Call("audit", occurrence="{occurrence}"),
                    Assistant(("Patch audit: {result.finding}.",)),
                ),
            ),
            audit_cases,
        ),
    ),
)

SIMULATIONS = {
    "context": (direct_case, inspect),
    "glossary": (direct_case, glossary),
    "scan": (direct_case, scan),
    "apply": (direct_case, apply),
    "audit": (direct_case, audit),
}
