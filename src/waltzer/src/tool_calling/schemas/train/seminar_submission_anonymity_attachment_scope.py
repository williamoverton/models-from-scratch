"""Build an in-memory blind review packet from consented attachment roles."""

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


def _submissions():
    rng = Random(16218)
    for number in rng.sample(range(10000, 99999), 1024):
        extras = rng.sample(("figures", "slides", "transcript"), 2)
        consent = (
            "manuscript",
            *(role for role in extras if rng.choice((False, True))),
        )
        revision = rng.randint(2, 9)
        # Registry declarations and the scan of the actual render are separate records.
        declared = {role: (revision, rng.random() < 0.94) for role in consent}
        scanned = {
            role: (revision + rng.choice((0, 0, 0, 0, 1)), rng.random() < 0.90)
            for role in consent
        }
        yield (
            f"B{number}",
            (extras, consent, declared, scanned, f"p{rng.randint(1000, 9999)}"),
        )


SUBMISSIONS = dict(_submissions())


def _manifest(submission):
    extras, consent, _, _, _ = SUBMISSIONS[submission]
    return {
        "listed": ", ".join(("manuscript", *extras, "private source", "mixed bundle")),
        "scope": ",".join(consent),
        "excluded": ", ".join(
            [
                *(role for role in extras if role not in consent),
                "private source",
                "mixed bundle",
            ]
        ),
    }


def _proof(submission, roles):
    _, _, declared, _, _ = SUBMISSIONS[submission]
    requested = set(roles.split(","))
    return {
        "claims": ",".join(
            f"{role}:{rev}:{'blind' if blind else 'open'}"
            for role, (rev, blind) in declared.items()
            if role in requested
        )
    }


def _verify(submission, claims):
    _, consent, _, scanned, ticket = SUBMISSIONS[submission]
    rows = [claim.split(":") for claim in claims.split(",") if claim]
    actual = ",".join(
        f"{role}:{rev}:{'blind' if blind else 'open'}"
        for role, (rev, blind) in scanned.items()
    )
    issues = []
    if tuple(row[0] for row in rows) != consent:
        issues.append("consented roles not fully covered")
    for role, revision, claimed in rows:
        if role not in scanned:
            continue
        seen_revision, seen_blind = scanned[role]
        if int(revision) != seen_revision or (claimed == "blind") != seen_blind:
            issues.append(f"{role} differs from proof")
        elif not seen_blind:
            issues.append(f"{role} is not blind")
    return {
        "scan": actual,
        "finding": "; ".join(issues) or "all consented renders match blind proof",
        "ticket": "none" if issues else ticket,
    }


def _packet(submission, ticket):
    _, consent, _, scanned, expected = SUBMISSIONS[submission]
    evidence = _proof(submission, ",".join(consent))
    if (
        ticket != expected
        or _verify(submission, evidence["claims"])["ticket"] != expected
    ):
        return {"preview": "No packet: verification required"}
    return {"preview": ", ".join(f"{role}@r{scanned[role][0]}" for role in consent)}


def _role_status(submission, role):
    manifest = _manifest(submission)
    if role in manifest["scope"].split(","):
        status = "consented, subject to blind proof"
    elif role in manifest["excluded"].split(", "):
        status = "excluded from review"
    else:
        status = "not listed"
    return {"status": status}


def _cases(rng, count):
    for submission in rng.sample(list(SUBMISSIONS), count):
        extras, _, _, _, _ = SUBMISSIONS[submission]
        yield {
            "submission": submission,
            "role": rng.choice(
                (*extras, "manuscript", "private source", "mixed bundle")
            ),
        }


def _preview_cases(rng, count, *, clear):
    eligible = []
    for submission in SUBMISSIONS:
        scope = _manifest(submission)["scope"]
        claims = _proof(submission, scope)["claims"]
        passed = _verify(submission, claims)["ticket"] != "none"
        if passed == clear:
            eligible.append(submission)
    for submission in rng.sample(eligible, count):
        yield {"submission": submission}


def _cleared_cases(rng, count):
    return _preview_cases(rng, count, clear=True)


def _held_cases(rng, count):
    return _preview_cases(rng, count, clear=False)


KEY = Parameter(("submission", "entry_id"))
MANIFEST = Call("manifest", submission="{submission}", save_as="scope")
PROOF = Call("proof", submission="{submission}", roles="{scope.scope}", save_as="proof")
VERIFY = Call(
    "verify", submission="{submission}", claims="{proof.claims}", save_as="audit"
)
BUILD = User(
    (
        "Build a blind reviewer preview for {submission} only if all consented roles pass proof. Don't send it.",
        "For {submission}, assemble an anonymous preview, not a delivery. Hold it if any approved render fails verification.",
        "I need an unsent review packet for {submission}, limited to consented roles with matching blind proofs. If they don't all check out, stop.",
    )
)

SCHEMA = Schema(
    "seminar_submission_anonymity_attachment_scope",
    (
        Tool(
            "manifest",
            ("read_attachment_scope", "list_review_roles"),
            (
                "List attachment roles and reviewer consent; never read source content.",
                "Read the consented scope and exclusions.",
            ),
            (KEY,),
        ),
        Tool(
            "proof",
            ("read_blind_proof", "get_anonymity_declarations"),
            (
                "Read filed revision and blind status for comma-separated roles.",
                "Fetch anonymity claims for the requested role list.",
            ),
            (KEY, Parameter(("roles", "role_list"))),
        ),
        Tool(
            "verify",
            ("compare_render_scan", "verify_blind_renders"),
            (
                "Compare proof claims to an independent render scan; issue ticket only on pass.",
                "Match filed claims against render revisions and blind scan status.",
            ),
            (KEY, Parameter(("claims", "filed_proof"))),
        ),
        Tool(
            "packet",
            ("build_blind_packet", "assemble_review_preview"),
            (
                "Build an unsent packet in memory from a cleared ticket.",
                "Preview the verified reviewer packet; no delivery.",
            ),
            (KEY, Parameter(("ticket", "audit_ticket"))),
        ),
        Tool(
            "role",
            ("read_role_consent", "check_attachment_role"),
            (
                "Check reviewer consent for one attachment role.",
                "Read whether a single named role is in review scope.",
            ),
            (KEY, Parameter(("role", "attachment_role"))),
        ),
    ),
    (
        Task(
            "inventory",
            (
                (
                    User(
                        (
                            "List review consent and exclusions for {submission}, without opening any attachment.",
                            "For {submission}, which roles are listed, and which may go to reviewers? Inventory only.",
                            "Please read the attachment scope on {submission}; no preview yet.",
                        )
                    ),
                    MANIFEST,
                    Assistant(
                        (
                            "Listed: {scope.listed}. Consented: {scope.scope}. Excluded: {scope.excluded}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "single_role",
            (
                (
                    User(
                        (
                            "Is the {role} role consented for review in {submission}? Don't open that attachment.",
                            "Check just {role} on {submission}: does it belong in reviewer scope?",
                            "For {submission}, tell me the reviewer consent status of {role}, not its contents.",
                        )
                    ),
                    Call("role", submission="{submission}", role="{role}"),
                    Assistant(("{role}: {result.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "filed_proof",
            (
                (
                    User(
                        (
                            "Read the filed anonymity proof for manuscript in {submission}; don't scan or build anything.",
                            "What revision and blind status were declared for the manuscript on {submission}?",
                            "For {submission}, give me the registry's manuscript claim, not a render check.",
                        )
                    ),
                    Call("proof", submission="{submission}", roles="manuscript"),
                    Assistant(
                        (
                            "Filed claim: {result.claims}. It hasn't been checked against the render here.",
                        )
                    ),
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
                            "Check the filed proof of {submission}'s consented review roles against the rendered files. Don't build the packet.",
                            "Compare proof with the independent scan for all roles authorized on {submission}; audit only.",
                            "Does the current render scan back up the filed anonymity claims for {submission}'s review scope? No assembly.",
                        )
                    ),
                    MANIFEST,
                    PROOF,
                    VERIFY,
                    Assistant(("{audit.finding}. No packet built.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "conditional_preview",
            (
                (
                    BUILD,
                    MANIFEST,
                    PROOF,
                    VERIFY,
                    Call("packet", submission="{submission}", ticket="{audit.ticket}"),
                    Assistant(
                        (
                            "Unsent preview: {result.preview}. Private source and mixed bundle are excluded.",
                        )
                    ),
                ),
            ),
            _cleared_cases,
        ),
        Task(
            "conditional_hold",
            (
                (
                    BUILD,
                    MANIFEST,
                    PROOF,
                    VERIFY,
                    Assistant(
                        (
                            "Held the packet: {audit.finding}. Nothing was built or sent.",
                        )
                    ),
                ),
            ),
            _held_cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("manifest", _manifest),
        ("proof", _proof),
        ("verify", _verify),
        ("packet", _packet),
        ("role", _role_status),
    )
}
