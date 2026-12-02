"""Pair translated role labels with unchanged approved contributor names."""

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


LABELS = {
    "fr": {
        "director": "Réalisation",
        "editor": "Montage",
        "music": "Musique",
        "sound": "Son",
    },
    "es": {
        "director": "Dirección",
        "editor": "Montaje",
        "music": "Música",
        "sound": "Sonido",
    },
    "de": {"director": "Regie", "editor": "Schnitt", "music": "Musik", "sound": "Ton"},
}
NAMES = (
    "Ana Suárez",
    "Ren Ito",
    "Lina Haddad",
    "Sana N'Diaye",
    "Mina Cho",
    "Davi Reis",
    "Noa Lévy",
    "Ivo Novak",
)
KINDS = ("exact", "swapped", "name", "unmapped", "hold")


def _localized(credits, labels):
    return tuple((role, name, labels.get(role)) for role, name in credits)


def _lines(rows):
    return "; ".join(f"{role}: {label} — {name}" for role, name, label in rows)


def _revision(rows, kind, alternate):
    (role, name, label), (second_role, second_name, second_label) = rows
    if kind == "swapped":
        return ((role, name, second_label), (second_role, second_name, label))
    if kind == "name":
        return ((role, alternate, label), rows[1])
    return rows


def _fixtures():
    rng = Random(77523)
    codes = iter(rng.sample(range(0x10000000, 0xFFFFFFFF), len(KINDS) * 224 * 2))
    files, receipts, pools = (
        {},
        {},
        {kind: [] for kind in (*KINDS, "live_match", "live_diff", "live_unknown")},
    )
    for _ in range(224):
        actual_versions = rng.sample(
            ("exact", "exact", "exact", "swapped", "name"), len(KINDS)
        )
        for kind, actual_kind in zip(KINDS, actual_versions, strict=True):
            film, receipt = (f"{next(codes):08x}" for _ in range(2))
            locale = rng.choice(tuple(LABELS))
            all_labels = LABELS[locale]
            roles = rng.sample(tuple(all_labels), 2)
            a, b, alternate = rng.sample(NAMES, 3)
            credits = tuple(zip(roles, (a, b), strict=True))
            scope = dict(all_labels)
            if kind == "unmapped":
                del scope[rng.choice(roles)]
            expected = _localized(credits, scope)
            complete = _localized(credits, all_labels)
            proof = _revision(complete, kind, alternate)
            actual = _revision(complete, actual_kind, alternate)
            files[film] = (
                locale,
                credits,
                scope,
                proof,
                kind == "hold",
                receipt,
                actual,
            )
            receipts[receipt] = film
            pools[kind].append(film)
            audit = (
                "live_unknown"
                if kind == "unmapped"
                else "live_match"
                if actual == expected
                else "live_diff"
            )
            pools[audit].append(film)
    return files, receipts, pools


FILES, RECEIPTS, POOLS = _fixtures()


def _approved(film):
    _, credits, _, _, _, _, _ = FILES[film]
    return {"names": dict(credits), "roles": "/".join(role for role, _ in credits)}


def _glossary(film, locale, roles):
    language, _, scope, _, _, _, _ = FILES[film]
    matched = scope if language == locale else {}
    return {role: matched.get(role, "unmapped") for role in roles.split("/")}


def _preview(film, locale):
    language, _, _, proof, held, receipt, _ = FILES[film]
    if language != locale:
        return {"status": "no proof"}
    return {
        "lines": _lines(proof),
        "press": "held" if held else "clear",
        "receipt": receipt,
    }


def _publish(receipt):
    _, credits, scope, proof, held, _, _ = FILES[RECEIPTS[receipt]]
    if held or proof != _localized(credits, scope):
        return {"status": "refused"}
    return {"status": "published"}


def _live(film, locale):
    language, _, _, _, _, _, actual = FILES[film]
    return (
        {"lines": _lines(actual)}
        if language == locale
        else {"status": "no publication"}
    )


def _cases(rng, count, *, kinds):
    for film in rng.sample([film for kind in kinds for film in POOLS[kind]], count):
        locale, credits, scope, _, _, _, actual = FILES[film]
        first, second = (role for role, _ in credits)
        approved_names = dict(credits)
        differences = []
        for role, name, label in actual:
            if approved_names[role] != name:
                differences.append(f"{role} name")
            if role in scope and scope[role] != label:
                differences.append(f"{role} label")
        details = (
            f" Known differences: {', '.join(differences)}." if differences else ""
        )
        yield {
            "film": film,
            "locale": locale,
            "roles": f"{first}/{second}",
            "first": first,
            "second": second,
            "unmapped": next((role for role, _ in credits if role not in scope), ""),
            "details": details,
        }


def _task(id, user, calls, reply, *kinds):
    return Task(
        id, ((user, *calls, Assistant((reply,))),), partial(_cases, kinds=kinds)
    )


PUBLISH = User(
    (
        "Preview {film} in {locale}. Publish only if the press is clear, each role has an approved translation, and the proof pairs it with the unchanged approved name.",
        "Release {film}'s {locale} credits only after checking the proof: keep signed names, use each role's approved label, and don't publish an unmapped role or a held proof.",
        "For {film} in {locale}, publish the preview if the press is clear and every role label and name matches its approval. Leave it alone otherwise.",
    )
)
VERIFY = User(
    (
        "Verify the public {locale} credits for {film} against the approved names and role glossary.",
        "Check the actual {locale} export for {film}. Are the role labels paired with the approved names? Don't edit anything.",
        "Compare {film}'s public {locale} credits to the signed names and approved role translations. Report uncertainty if a mapping is absent.",
    )
)
APPROVED = Call("approved", film="{film}", save_as="source")
GLOSSARY = Call(
    "glossary",
    film="{film}",
    locale="{locale}",
    roles="{source.roles}",
    save_as="terms",
)
PREVIEW = Call("preview", film="{film}", locale="{locale}", save_as="proof")
LIVE = Call("live", film="{film}", locale="{locale}", save_as="public")
FILM = Parameter(("film", "entry_id"))
LOCALE = Parameter(("locale", "language_tag"))
SCHEMA = Schema(
    "festival_credit_translation_pairing",
    (
        Tool(
            "approved",
            ("read_signed_credit_names", "approved_credit_roster"),
            (
                "Read approved names by stable role key.",
                "Get signed contributor spellings and their roles.",
            ),
            (FILM,),
        ),
        Tool(
            "glossary",
            ("credit_role_glossary", "read_approved_role_labels"),
            (
                "Read approved labels for slash-separated role keys in an entry and locale.",
                "Find locale-specific role labels approved for a film; unresolved keys stay unmapped.",
            ),
            (FILM, LOCALE, Parameter(("roles", "role_keys"))),
        ),
        Tool(
            "preview",
            ("preview_localized_credits", "inspect_credit_translation_proof"),
            (
                "Read the localized proof, press status and release receipt.",
                "Inspect candidate name-label pairs before release.",
            ),
            (FILM, LOCALE),
        ),
        Tool(
            "publish",
            ("publish_localized_credits", "release_credit_translation"),
            (
                "Publish the localized proof named by a receipt.",
                "Release the receipted localized credits.",
            ),
            (Parameter(("receipt", "proof_receipt")),),
        ),
        Tool(
            "live",
            ("read_published_credit_translation", "get_public_localized_billing"),
            (
                "Read existing localized credits from the public export.",
                "Fetch publicly visible name-label pairs, not the proof.",
            ),
            (FILM, LOCALE),
        ),
    ),
    (
        _task(
            "publish_pairs",
            PUBLISH,
            (APPROVED, GLOSSARY, PREVIEW, Call("publish", receipt="{proof.receipt}")),
            "The proof keeps the approved names with their own approved role labels. The credits are {result.status}.",
            "exact",
        ),
        _task(
            "reject_swapped_labels",
            PUBLISH,
            (APPROVED, GLOSSARY, PREVIEW),
            "I didn't publish. The approved labels are present, but the proof swaps them between {first} and {second}.",
            "swapped",
        ),
        _task(
            "reject_changed_name",
            PUBLISH,
            (APPROVED, GLOSSARY, PREVIEW),
            "I didn't publish. The proof changes the approved name for {first}, even though the role translations match.",
            "name",
        ),
        _task(
            "retain_unmapped_role",
            PUBLISH,
            (APPROVED, GLOSSARY, PREVIEW),
            "I didn't publish. No {locale} label is approved for {unmapped}; the proof's wording isn't evidence of approval.",
            "unmapped",
        ),
        _task(
            "retain_held_proof",
            PUBLISH,
            (APPROVED, GLOSSARY, PREVIEW),
            "The pairs match, but the press is {proof.press}. I didn't publish.",
            "hold",
        ),
        _task(
            "glossary_only",
            User(
                (
                    "Which labels are approved for {roles} in {film}'s {locale} glossary?",
                    "Look up {roles} for {film} in {locale}; report gaps rather than translating them.",
                    "Give me the glossary status for the slash-separated keys {roles} on {film}, locale {locale}.",
                )
            ),
            (Call("glossary", film="{film}", locale="{locale}", roles="{roles}"),),
            "The glossary records: {result}.",
            *KINDS,
        ),
        _task(
            "preview_only",
            User(
                (
                    "Show the current {locale} proof for {film}, without publishing or certifying it.",
                    "Pull {film}'s {locale} credit proof and press state; leave it untouched.",
                    "I just need the {locale} preview for {film}, not an approval check or a release.",
                )
            ),
            (PREVIEW,),
            "Proof: {proof.lines}. Press: {proof.press}.",
            *KINDS,
        ),
        _task(
            "verify_match",
            VERIFY,
            (LIVE, APPROVED, GLOSSARY),
            "Both published lines preserve the approved names and use the approved label for each role.",
            "live_match",
        ),
        _task(
            "verify_difference",
            VERIFY,
            (LIVE, APPROVED, GLOSSARY),
            "The published pairs don't match.{details} I didn't change the export.",
            "live_diff",
        ),
        _task(
            "verify_unknown",
            VERIFY,
            (LIVE, APPROVED, GLOSSARY),
            "I can't fully verify the export: the approved {locale} label for {unmapped} is missing.{details}",
            "live_unknown",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("approved", _approved),
        ("glossary", _glossary),
        ("preview", _preview),
        ("publish", _publish),
        ("live", _live),
    )
}
