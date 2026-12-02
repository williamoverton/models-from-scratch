"""Keep fictional identity documentation separate from permission to display it."""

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


ALIASES = (
    "Fern Ash",
    "Moth Bell",
    "Cedar Bly",
    "Reed Quill",
    "Hollis Ink",
    "Ivy Gable",
)
OUTCOMES = ("ready", "withheld", "no_clearance", "conflict", "missing")


def _fixtures():
    rng = Random(391031)
    pool = [outcome for outcome in OUTCOMES for _ in range(240)]
    rng.shuffle(pool)
    cards = {}
    refs = {}
    decisions = {
        "ready": "allowed",
        "withheld": "withheld",
        "no_clearance": "not on file",
    }
    statuses = tuple(decisions.values())
    for number, ref, outcome in zip(
        rng.sample(range(10000, 99999), len(pool)),
        rng.sample(range(1000, 9999), len(pool)),
        pool,
        strict=True,
    ):
        alias, other = rng.sample(ALIASES, 2)
        card = str(number)
        clearance = f"C{ref}"
        attestation = {"conflict": other, "missing": None}.get(outcome, alias)
        status = decisions[outcome] if outcome in decisions else rng.choice(statuses)
        cards[card] = (
            outcome,
            alias,
            attestation,
            clearance,
            rng.choice(ALIASES),
            status,
        )
        refs[clearance] = card
    return cards, refs


CARDS, REFS = _fixtures()


def _evidence(card):
    _, register, attestation, _, _, _ = CARDS[card]
    if attestation is None:
        return {"link": "unverified", "attestation": "absent"}
    if register != attestation:
        return {
            "link": "conflicted",
            "sources": "register and signed attestation disagree",
        }
    return {"link": "documented", "sources": "register and signed attestation agree"}


def _clearance(card):
    _, _, _, ref, _, status = CARDS[card]
    return (
        {"link_display": status, "clearance": ref}
        if status == "allowed"
        else {"link_display": status}
    )


def _preview(clearance):
    card = REFS[clearance]
    if (
        _evidence(card)["link"] != "documented"
        or _clearance(card)["link_display"] != "allowed"
    ):
        return {"status": "not eligible"}
    return {"entry": f"Card {card} — also writes as {CARDS[card][1]}"}


def _byline(card):
    return {"as_printed": CARDS[card][4]}


def _attestation(card):
    return {"status": "on file" if CARDS[card][2] is not None else "absent"}


def _cases(rng, count, *, outcome=None):
    for card in rng.sample(
        [key for key, row in CARDS.items() if outcome is None or row[0] == outcome],
        count,
    ):
        yield {"card": card}


CARD = Parameter(("card", "index_card"))
REF = Parameter(("clearance", "clearance_ref"))
TOOLS = (
    Tool(
        "evidence",
        ("check_alias_link", "reconcile_pseudonym_sources"),
        (
            "Compare the register and attestation for a card's identity link.",
            "Report whether independent identity records support a pseudonym link.",
        ),
        (CARD,),
    ),
    Tool(
        "clearance",
        ("read_display_clearance", "lookup_link_permission"),
        (
            "Read permission to display the link, not evidence of identity.",
            "Find the display decision for a card's pseudonym cross-reference.",
        ),
        (CARD,),
    ),
    Tool(
        "preview",
        ("preview_alias_entry", "render_alias_cross_reference"),
        (
            "Render a cleared alias link locally using its clearance reference.",
            "Preview a documented and authorized cross-reference; never publishes.",
        ),
        (REF,),
    ),
    Tool(
        "byline",
        ("read_printed_byline", "lookup_issue_credit"),
        (
            "Read the credit as printed without resolving identities.",
            "Retrieve the byline printed on the issue's indexed work.",
        ),
        (CARD,),
    ),
    Tool(
        "attestation",
        ("locate_alias_attestation", "check_statement_filing"),
        (
            "Check whether an attestation is filed, without comparing sources.",
            "Report the presence of a signed identity statement, not its contents.",
        ),
        (CARD,),
    ),
)

PREVIEW = User(
    (
        "Preview the alias cross-reference for card {card} only if documented and cleared. Don't publish.",
        "Can I see a local alias entry for {card}? Render it only if the link checks out and display is allowed.",
        "For card {card}, verify the link and display permission before making any local preview.",
    )
)
EVIDENCE = Call("evidence", save_as="link", card="{card}")
CLEARANCE = Call("clearance", save_as="permission", card="{card}")


def _preview_task(outcome):
    steps = [PREVIEW, EVIDENCE]
    if outcome in ("ready", "withheld", "no_clearance"):
        steps.append(CLEARANCE)
    if outcome == "ready":
        steps.append(Call("preview", clearance="{permission.clearance}"))
    reply = {
        "ready": "Local preview: {result.entry}. Nothing was published.",
        "withheld": "The link is documented, but display permission was withheld. No preview.",
        "no_clearance": "The link is documented, but there is no display clearance on file. No preview.",
        "conflict": "The register and attestation disagree, so I didn't preview a link.",
        "missing": "There is no attestation to corroborate the register. No preview.",
    }[outcome]
    return Task(
        f"preview_{outcome}",
        ((*steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, reply):
    return Task(
        tool, ((User(prompts), Call(tool, card="{card}"), Assistant((reply,))),), _cases
    )


SCHEMA = Schema(
    "literary_magazine_index_pseudonym_evidence_partition",
    TOOLS,
    (
        *(_preview_task(outcome) for outcome in OUTCOMES),
        _lookup(
            "evidence",
            (
                "Is the identity link for {card} documented? Don't show the alias.",
                "Check whether the sources support card {card}'s link; status only.",
                "Verify the pseudonym claim for {card} without giving me the names.",
            ),
            "Link status: {result.link}.",
        ),
        _lookup(
            "clearance",
            (
                "Read the display decision for {card}. No preview.",
                "May the link for {card} appear in the index? I only need the recorded permission.",
                "What clearance is on file for showing card {card}'s alias link?",
            ),
            "Recorded display permission: {result.link_display}.",
        ),
        _lookup(
            "byline",
            (
                "What byline was printed for {card}?",
                "Give me the issue credit as printed for {card}.",
                "For {card}, read the printed credit without connecting it to any other names.",
            ),
            "Printed byline: {result.as_printed}.",
        ),
        _lookup(
            "attestation",
            (
                "Is there a signed attestation on file for {card}?",
                "Check that {card} has an identity statement. Don't resolve the claim.",
                "Does the filing for card {card} include a signed statement?",
            ),
            "Signed attestation: {result.status}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "evidence": (direct_case, _evidence),
    "clearance": (direct_case, _clearance),
    "preview": (direct_case, _preview),
    "byline": (direct_case, _byline),
    "attestation": (direct_case, _attestation),
}
