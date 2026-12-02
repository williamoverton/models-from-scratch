"""Proof fictional contributor credits against exact naming and quote permissions."""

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


NAMES = (
    "Jo Alder",
    "Bea Linn",
    "Sol Moss",
    "Tess Clay",
    "Nico Bell",
    "Lu Reed",
    "Ari Vale",
    "Rae Dove",
)
QUOTES = (
    "Leave room for the unexpected",
    "Small bowls invite slow mornings",
    "Every rim has a rhythm",
    "Good clay rewards patience",
    "The glaze follows the form",
    "I start with the foot",
)
VERSIONS = ("v1", "v2", "v3")
USES = ("name only", "quote only", "name and quote")


def _build():
    rng = Random(96352)
    drafts, versions, proof_index, permissions, archive = {}, {}, {}, {}, {}
    phrases = {
        f"Q{n}": text
        for n, text in zip(rng.sample(range(10, 100), len(QUOTES)), QUOTES, strict=True)
    }
    phrase_ids = tuple(phrases)
    drafts_ids = rng.sample(range(1000, 9999), 680)
    contributors = rng.sample(range(1000, 9999), 680)
    for draft_num, contributor_num in zip(drafts_ids, contributors, strict=True):
        draft, contributor = f"D{draft_num}", f"C{contributor_num}"
        name = rng.choice(NAMES)
        selected = rng.choice(VERSIONS)
        phrase = rng.choice(phrase_ids)
        drafts[draft] = {
            "contributor": contributor,
            "version": selected,
            "phrase": phrase,
        }
        missing = rng.choice((None, None, selected))
        filed = tuple(v for v in VERSIONS if v != missing)
        versions[contributor] = ", ".join(filed)
        for version in VERSIONS:
            proof = f"P{rng.getrandbits(40):010x}"
            proof_index[contributor, version] = proof
            quote = (
                rng.choice((phrase, phrase, phrase, "none", rng.choice(phrase_ids)))
                if version in filed
                else "none"
            )
            permissions[proof] = {
                "proof": proof,
                "contributor": contributor,
                "version": version,
                "name": name,
                "filed": version in filed,
                "naming": version in filed and rng.randrange(4) != 0,
                "quote": quote,
            }
        archive[draft] = {
            "name_state": rng.choice(("allowed", "allowed", "held")),
            "quote_state": rng.choice(("allowed", "held", "held")),
        }
    return drafts, versions, proof_index, permissions, archive, phrases


DRAFTS, VERSIONS_BY_PERSON, PROOF_INDEX, PERMISSIONS, ARCHIVE, PHRASES = _build()


def _draft(draft):
    return DRAFTS[draft]


def _versions(contributor):
    return {"versions": VERSIONS_BY_PERSON[contributor]}


def _permission(contributor, version):
    record = PERMISSIONS[PROOF_INDEX[contributor, version]]
    return {
        "proof": record["proof"],
        "filed": record["filed"],
        "naming": record["naming"],
        "quote": record["quote"],
    }


def _archive(draft):
    return ARCHIVE[draft]


def _proof(draft, proof, use):
    candidate, permit = DRAFTS[draft], PERMISSIONS[proof]
    exact = (candidate["contributor"], candidate["version"]) == (
        permit["contributor"],
        permit["version"],
    )
    name_ok = exact and permit["naming"]
    quote_ok = exact and permit["quote"] == candidate["phrase"]
    if not exact or not permit["filed"]:
        note = "No matching filed permission for this draft version."
    else:
        note = "Checked against the pinned version."
    result = {
        "name_state": "allowed" if name_ok else "held",
        "quote_state": "allowed" if quote_ok else "held",
    }
    if use == "clearance only":
        return result
    lines = []
    if use in ("name only", "name and quote"):
        lines.append(f"Name: {permit['name']}." if name_ok else "Name held.")
    if use in ("quote only", "name and quote"):
        lines.append(
            f"Quote: “{PHRASES[candidate['phrase']]}”" if quote_ok else "Quote held."
        )
    return {"preview": " ".join((*lines, note))}


def _cases(rng, count, *, both):
    for draft in rng.sample(tuple(DRAFTS), count):
        record = DRAFTS[draft]
        use = rng.choice(USES)
        comparisons = []
        if both:
            current = _proof(
                draft,
                PROOF_INDEX[record["contributor"], record["version"]],
                "clearance only",
            )
            comparisons = [
                label
                for label in ("name", "quote")
                if ARCHIVE[draft][f"{label}_state"] != current[f"{label}_state"]
            ]
        yield {
            "draft": draft,
            "contributor": record["contributor"],
            "version": record["version"],
            "use": use,
            "comparison": f"Differs for {' and '.join(comparisons)}."
            if comparisons
            else "Both clearance decisions agree.",
        }


def _task(task_id, prompts, calls, reply, *, both=False):
    return Task(
        task_id,
        ((User(prompts), *calls, Assistant((reply,))),),
        partial(_cases, both=both),
    )


DRAFT = Parameter(("draft", "draft_id"))
CONTRIBUTOR = Parameter(("contributor", "person_ref"))
VERSION = Parameter(("version", "permission_version"))
READ = Call("draft", save_as="candidate", draft="{draft}")
INDEX = Call("versions", save_as="index", contributor="{contributor}")
DIRECT = Call(
    "permission", save_as="permit", contributor="{contributor}", version="{version}"
)
PINNED = Call(
    "permission",
    save_as="permit",
    contributor="{candidate.contributor}",
    version="{candidate.version}",
)
ARCHIVED = Call("archive", save_as="old", draft="{draft}")
PROOF = Call(
    "proof", save_as="current", draft="{draft}", proof="{permit.proof}", use="{use}"
)
CHECK = Call(
    "proof",
    save_as="current",
    draft="{draft}",
    proof="{permit.proof}",
    use="clearance only",
)
PROOF_MODES = "Modes: name only, quote only, name and quote, clearance only."

SCHEMA = Schema(
    "pottery_show_acknowledgment_permission_version",
    (
        Tool(
            "draft",
            ("read_acknowledgment_draft_pin", "draft_consent_reference"),
            (
                "Read a draft's contributor, version and phrase ID.",
                "Find the permission and quote pinned by a draft.",
            ),
            (DRAFT,),
        ),
        Tool(
            "versions",
            ("list_permission_versions", "contributor_consent_index"),
            (
                "List filed versions without choosing one.",
                "Find available permission revisions for a contributor.",
            ),
            (CONTRIBUTOR,),
        ),
        Tool(
            "permission",
            ("read_contributor_permission", "lookup_exact_consent"),
            (
                "Check exact version for naming and authorized quote ID.",
                "Read a pinned permission; don't substitute another version.",
            ),
            (CONTRIBUTOR, VERSION),
        ),
        Tool(
            "archive",
            ("read_saved_credit_review", "archived_consent_decision"),
            (
                "Read old name and quote clearance for a draft.",
                "Find historical decisions, not current permission.",
            ),
            (DRAFT,),
        ),
        Tool(
            "proof",
            ("preview_supported_acknowledgment", "proof_consent_limited_credit"),
            (
                f"Proof a draft against exact consent. Hold unsupported text. {PROOF_MODES}",
                f"Preview supported credit or check clearance without wording. {PROOF_MODES}",
            ),
            (
                DRAFT,
                Parameter(("proof", "permission_ref")),
                Parameter(("use", "requested_credit")),
            ),
        ),
    ),
    (
        _task(
            "draft_pin",
            (
                "Which contributor, permission version and phrase does draft {draft} cite? No wording yet.",
                "Read the references pinned on {draft}, not the actual permission decision.",
                "Pull the contributor and version from {draft}, with its quote ID. Don't draft anything.",
            ),
            (READ,),
            "Draft pin: {candidate.contributor}, {candidate.version}, {candidate.phrase}.",
        ),
        _task(
            "version_not_chosen",
            (
                "I haven't pinned a permission for {contributor}. List choices; don't draft an acknowledgment.",
                "For {contributor}, which versions are filed? I'll choose one before we review the copy.",
                "Look up the available revisions for {contributor}. No assumption that the latest applies.",
            ),
            (INDEX,),
            "Filed versions: {index.versions}. No version selected or copy drafted.",
        ),
        _task(
            "inspect_permission",
            (
                "Read the naming flag and quote ID for {contributor} at {version}; no draft needed.",
                "Is permission {version} filed for {contributor}, and what uses does that exact record cover?",
                "Check {contributor}'s {version} record for naming and authorized phrase, not a different revision.",
            ),
            (DIRECT,),
            "Filed: {permit.filed}. Naming: {permit.naming}. Authorized quote ID: {permit.quote}.",
        ),
        _task(
            "saved_decisions",
            (
                "What did the saved clearance review for {draft} say about the name and the quote? Don't recheck it.",
                "Read the old name and quotation statuses for {draft}, not the underlying permission.",
                "Find the existing review of {draft}. I need its recorded decisions, not a new proof.",
            ),
            (ARCHIVED,),
            "Saved clearance: name {old.name_state}; quote {old.quote_state}.",
        ),
        _task(
            "preview",
            (
                "Proof {draft} for {use}. Use its pinned consent and hold unsupported text.",
                "Give me a private preview for {draft}: {use}. Check the exact cited permission first.",
                "For {draft}, preview {use} only where its own permission version supports it. Don't publish.",
            ),
            (READ, PINNED, PROOF),
            "{current.preview}",
        ),
        _task(
            "audit",
            (
                "Compare the old name and quote clearances for {draft} with its pinned permission, without updating the review.",
                "Audit {draft} for name and quote against the exact consent on file. Does the saved review agree?",
                "Does the saved decision for {draft} still match the permission it cites, separately for name and quote?",
            ),
            (ARCHIVED, READ, PINNED, CHECK),
            "{comparison} Saved: name {old.name_state}, quote {old.quote_state}. Pinned check: name {current.name_state}, quote {current.quote_state}.",
            both=True,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("draft", _draft),
        ("versions", _versions),
        ("permission", _permission),
        ("archive", _archive),
        ("proof", _proof),
    )
}
