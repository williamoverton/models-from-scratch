"""Read fictional author replies without extending approval to another proof or passage."""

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


TITLES = (
    "Kite Weather",
    "Glass Orchard",
    "A Room for Rain",
    "Paper Tides",
    "Last Pollen",
)


def _proof(entry):
    rng = Random(f"anthology/proof-desk/{entry}")
    versions = rng.sample(range(10, 90), 2)
    passages = rng.sample(range(20, 90), 2)
    return versions, passages, f"Q{rng.randrange(100, 999)}"


def _issues(entry):
    versions, passages, _ = _proof(entry)
    return {
        "older": str(versions[1]),
        "current": str(versions[0]),
        "sections": f"{passages[0]}, {passages[1]}",
    }


def _query(entry):
    versions, passages, query = _proof(entry)
    return {
        "query": query,
        "scope": f"{versions[0]}/{passages[0]}",
        "items": "spelling, line break",
    }


def _author_copy(entry, query):
    versions, passages, expected = _proof(entry)
    rng = Random(f"anthology/author-mail/{entry}/{query}")
    if query != expected or rng.randrange(6) == 0:
        return None
    version, passage = rng.choice(((0, 0), (0, 0), (0, 1), (1, 0), (1, 1)))
    return {
        "scope": f"{versions[version]}/{passages[passage]}",
        "disposition": rng.choice(
            (
                "both approved",
                "spelling approved; line break unanswered",
                "line break approved; spelling unanswered",
                "both still open",
            )
        ),
    }


def _reply(entry, query):
    copy = _author_copy(entry, query)
    return copy or {"scope": "none", "disposition": "no reply filed"}


def _compare(entry, query, expected_scope):
    copy = _author_copy(entry, query)
    if copy is None:
        return {"finding": "no reply filed; neither item is cleared"}
    if copy["scope"] != expected_scope:
        return {
            "finding": f"reply filed for {copy['scope']} instead; neither item is cleared here"
        }
    return {"finding": copy["disposition"]}


def _checklist(entry, scope):
    # Production's checklist is not an author response and can lag the mailbox.
    rng = Random(f"anthology/production-grid/{entry}/{scope}")
    return {
        "open": rng.choice(
            ("spelling and line break", "line break", "spelling", "none")
        )
    }


def _cases(rng, count):
    for n in rng.sample(range(1000, 9999), count):
        entry = f"{rng.choice(TITLES)} {n}"
        record = _query(entry)
        yield {"entry": entry, "query": record["query"], "scope": record["scope"]}


ENTRY = Parameter(("entry", "proof_entry"))
QUERY = Parameter(("query", "ticket"))
SCOPE = Parameter(("scope", "version_passage"))
ISSUES = User(
    (
        "Which proof versions and passage numbers exist for {entry}?",
        "List the numbered passages and issued proofs for {entry}, not their approvals.",
        "I need the version and passage inventory for {entry}.",
    )
)
ADDRESS = User(
    (
        "What version and passage does the proof desk's query for {entry} cover?",
        "Look up the open query address and its items on {entry}.",
        "For {entry}, give me the desk ticket, its proof/passage scope, and the questions asked.",
    )
)
MAIL = User(
    (
        "Read the author reply for {entry}, ticket {query}, exactly as filed.",
        "What scope and decisions did the author actually send on {entry} ticket {query}?",
        "Show the mailbox record for {query} on {entry}; don't treat it as proof of clearance.",
    )
)
GRID = User(
    (
        "What does production still list as open at {scope} on {entry}? Not the author's reply.",
        "Report the production checklist for version/passage {scope} of {entry}.",
        "For {entry} at {scope}, tell me which items the production grid hasn't ticked off.",
    )
)
AUDIT = User(
    (
        "Check which items the author cleared for the desk's open query on {entry}. Count only the exact proof and passage.",
        "Did the author resolve all or just part of {entry}'s proof query? Check the address against the reply.",
        "Reconcile the desk query for {entry} with the author mail. Don't carry answers across versions or passages.",
    )
)

DESK = Call("query", save_as="desk", entry="{entry}")

SCHEMA = Schema(
    id="anthology_proof_query_author_response_scope",
    tools=(
        Tool(
            "issues",
            ("list_proof_issues", "proof_inventory"),
            (
                "List versions and numbered passages.",
                "Read issued-proof inventory, not approvals.",
            ),
            (ENTRY,),
        ),
        Tool(
            "query",
            ("read_desk_query", "query_register"),
            (
                "Read the desk's current ticket and version/passage scope.",
                "Get the open query's address and items.",
            ),
            (ENTRY,),
        ),
        Tool(
            "reply",
            ("read_author_mail", "filed_proof_reply"),
            (
                "Read author mail as filed, even if the scope differs.",
                "Show a ticket's raw author reply.",
            ),
            (ENTRY, QUERY),
        ),
        Tool(
            "compare",
            ("match_author_scope", "check_reply_address"),
            (
                "Compare filed author mail to an expected version/passage.",
                "Report clearance only for an exact reply scope.",
            ),
            (ENTRY, QUERY, Parameter(("expected_scope", "desk_version_passage"))),
        ),
        Tool(
            "grid",
            ("read_production_grid", "proof_checklist"),
            (
                "Read production's open items at a version/passage.",
                "List unchecked production items, not author decisions.",
            ),
            (ENTRY, SCOPE),
        ),
    ),
    tasks=(
        Task(
            "issued-addresses",
            (
                (
                    ISSUES,
                    Call("issues", entry="{entry}"),
                    Assistant(
                        (
                            "Proofs {result.older} and {result.current} list passages {result.sections}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "query-address",
            (
                (
                    ADDRESS,
                    DESK,
                    Assistant(("{desk.query} covers {desk.scope}: {desk.items}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "raw-mail",
            (
                (
                    MAIL,
                    Call("reply", entry="{entry}", query="{query}"),
                    Assistant(
                        (
                            "Author mail scope: {result.scope}. Disposition: {result.disposition}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "production-grid",
            (
                (
                    GRID,
                    Call("grid", entry="{entry}", scope="{scope}"),
                    Assistant(("Production lists these open items: {result.open}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "query-clearance",
            (
                (
                    AUDIT,
                    DESK,
                    Call(
                        "compare",
                        entry="{entry}",
                        query="{desk.query}",
                        expected_scope="{desk.scope}",
                    ),
                    Assistant(("{desk.query} at {desk.scope}: {result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "issues": (direct_case, _issues),
    "query": (direct_case, _query),
    "reply": (direct_case, _reply),
    "compare": (direct_case, _compare),
    "grid": (direct_case, _checklist),
}
