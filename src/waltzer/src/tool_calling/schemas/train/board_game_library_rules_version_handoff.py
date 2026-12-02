"""Assemble an offline handoff from the exact rules revision and its errata."""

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

EDITIONS = ("1A/en", "1A/fr", "1B/en", "2A/de", "2B/nl", "3A/en")
BRANCHES = (
    "confirmed",
    "manifest_drift",
    "unknown_copy",
    "wrong_edition",
    "wrong_revision",
    "missing_errata",
    "wrong_binding",
)


def _fixtures():
    rng = Random(37251)
    records, manifests = {}, {}
    pools = {branch: [] for branch in BRANCHES}
    total = 256 * len(BRANCHES)
    cases = rng.sample(range(10000, 99999), total)
    rule_ids = iter(rng.sample(range(10000, 99999), 2 * total))
    errata_ids = iter(rng.sample(range(10000, 99999), 2 * total))
    receipts = iter(rng.sample(range(0x100000, 0x1000000), 512))
    for number, branch in zip(cases, BRANCHES * 256, strict=True):
        case = f"RH-{number}"
        edition, other_edition = rng.sample(EDITIONS, 2)
        revision = rng.randint(2, 7)
        rules, other_rules = f"R{next(rule_ids)}", f"R{next(rule_ids)}"
        errata, other_errata = f"E{next(errata_ids)}", f"E{next(errata_ids)}"
        copy = (None if branch == "unknown_copy" else edition, revision)
        rulebook = (
            rules,
            other_edition if branch == "wrong_edition" else edition,
            revision - 1 if branch == "wrong_revision" else revision,
        )
        correction = (
            None
            if branch == "missing_errata"
            else (errata, other_rules if branch == "wrong_binding" else rules)
        )
        receipt = None
        if branch in ("confirmed", "manifest_drift"):
            receipt = f"{next(receipts):06x}"
            manifests[receipt] = (
                (rules, errata)
                if branch == "confirmed"
                else rng.choice(((rules, other_errata), (other_rules, errata)))
            )
        records[case] = (copy, rulebook, correction, receipt)
        pools[branch].append(case)
    return records, pools, manifests


RECORDS, POOLS, MANIFESTS = _fixtures()


def _copy(case):
    edition, revision = RECORDS[case][0]
    if edition is None:
        return {"edition": "unknown", "required_rev": "unknown"}
    return {"edition": edition, "required_rev": revision}


def _rules(case):
    doc, edition, revision = RECORDS[case][1]
    return {"doc": doc, "edition": edition, "rev": revision}


def _errata(case):
    correction = RECORDS[case][2]
    if correction is None:
        return {"doc": "none", "for_rules": "none"}
    doc, target = correction
    return {"doc": doc, "for_rules": target}


def _assemble(case, rules_doc, errata_doc):
    copy, rulebook, correction, receipt = RECORDS[case]
    if (
        not receipt
        or rulebook != (rules_doc, *copy)
        or correction != (errata_doc, rules_doc)
    ):
        return {"status": "not assembled"}
    return {"receipt": receipt, "rules": rules_doc, "errata": errata_doc}


def _manifest(receipt):
    rules, errata = MANIFESTS[receipt]
    return {"rules": rules, "errata": errata}


def _cases(rng, count, *, branch=None):
    for case in rng.sample(POOLS[branch] if branch else tuple(RECORDS), count):
        yield {"case": case}


REQUEST = User(
    (
        "For {case}, assemble the handoff only with rules for the copy's exact edition and required revision, plus errata for that rules document. Verify the manifest.",
        "Build the rules packet for {case} if the edition, required revision and errata binding all match. Check any assembled packet against the manifest.",
        "On {case}, use the copy's edition and required rules revision; assemble only if the errata targets the exact rules ID. Verify any assembly in the manifest.",
    )
)
COPY = Call("copy", save_as="copy", case="{case}")
RULES = Call("rules", save_as="rules", case="{case}")
ERRATA = Call("errata", save_as="errata", case="{case}")
FAILURES = {
    "unknown_copy": (
        (COPY,),
        "No packet assembled: the copy's edition and required revision aren't established.",
    ),
    "wrong_edition": (
        (COPY, RULES),
        "No packet assembled: the rules are for {rules.edition}, not {copy.edition}.",
    ),
    "wrong_revision": (
        (COPY, RULES),
        "No packet assembled: the rules are rev {rules.rev}; the copy requires rev {copy.required_rev}.",
    ),
    "missing_errata": (
        (COPY, RULES, ERRATA),
        "No packet assembled: no errata document was found for the handoff.",
    ),
    "wrong_binding": (
        (COPY, RULES, ERRATA),
        "No packet assembled: errata {errata.doc} targets {errata.for_rules}, not {rules.doc}.",
    ),
}


def _workflow(branch):
    if branch in FAILURES:
        calls, reply = FAILURES[branch]
    else:
        calls = (
            COPY,
            RULES,
            ERRATA,
            Call(
                "assemble",
                save_as="write",
                case="{case}",
                rules_doc="{rules.doc}",
                errata_doc="{errata.doc}",
            ),
            Call("manifest", save_as="view", receipt="{write.receipt}"),
        )
        reply = (
            "Verified packet {write.receipt}: rules {view.rules} and errata {view.errata}."
            if branch == "confirmed"
            else "Not verified: assembly reports {write.rules} + {write.errata}, but the manifest shows {view.rules} + {view.errata}."
        )
    return Task(
        branch,
        ((REQUEST, *calls, Assistant((reply,))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, case="{case}"), Assistant((reply,))),), _cases
    )


CASE = Parameter(("case", "handoff_case"))
SCHEMA = Schema(
    "board_game_library_rules_version_handoff",
    (
        Tool(
            "copy",
            ("read_rules_requirement", "copy_rules_baseline"),
            (
                "Read the copy's edition and required revision.",
                "Look up the requirements for this copy's rules.",
            ),
            (CASE,),
        ),
        Tool(
            "rules",
            ("read_rules_document", "candidate_rulebook"),
            (
                "Read the candidate rules document metadata.",
                "Get the rules ID, edition and revision.",
            ),
            (CASE,),
        ),
        Tool(
            "errata",
            ("read_errata_binding", "candidate_errata"),
            (
                "Read the errata ID and its target rules ID.",
                "Look up the correction sheet for the case.",
            ),
            (CASE,),
        ),
        Tool(
            "assemble",
            ("assemble_rules_packet", "save_handoff_bundle"),
            (
                "Record a packet of the two exact documents.",
                "Assemble a rules and errata pair.",
            ),
            (
                CASE,
                Parameter(("rules_doc", "rulebook_id")),
                Parameter(("errata_doc", "correction_id")),
            ),
        ),
        Tool(
            "manifest",
            ("read_packet_manifest", "packet_contents_index"),
            (
                "Read the independent packet manifest by receipt.",
                "Get the two indexed document IDs.",
            ),
            (Parameter(("receipt", "packet_ref")),),
        ),
    ),
    (
        *(_workflow(branch) for branch in BRANCHES),
        _lookup(
            "copy",
            (
                "What rules revision does the copy in {case} require?",
                "Read the edition and approved rules revision on {case}; don't build a packet.",
                "For {case}, give me the copy's rules requirements, not candidate documents.",
            ),
            "Copy edition: {result.edition}; required revision: {result.required_rev}.",
        ),
        _lookup(
            "rules",
            (
                "What rules document is listed on {case}?",
                "Read the candidate rules metadata in {case} only.",
                "On {case}, give me the candidate rulebook's ID, edition and revision; no bundle.",
            ),
            "Candidate: {result.doc}, edition {result.edition}, rev {result.rev}.",
        ),
        _lookup(
            "errata",
            (
                "Which rules document is the errata in {case} tied to?",
                "Read the correction sheet and its target for {case}; no assembly.",
                "On {case}, show just the available errata and the rules ID it names.",
            ),
            "Errata document: {result.doc}; target rules: {result.for_rules}.",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    "copy": (direct_case, _copy),
    "rules": (direct_case, _rules),
    "errata": (direct_case, _errata),
    "assemble": (direct_case, _assemble),
    "manifest": (direct_case, _manifest),
}
