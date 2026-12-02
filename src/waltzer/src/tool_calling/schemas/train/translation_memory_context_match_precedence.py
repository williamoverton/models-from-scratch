"""Rank exact source duplicates by context without breaking genuine ties."""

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


TEXT = (
    ("Close the case", "Clôturez le dossier", "Fermez le boîtier"),
    ("Open the file", "Ouvrez le fichier", "Ouvrez le dossier"),
    ("Check the seal", "Vérifiez le sceau", "Vérifiez le joint"),
    ("Start the trial", "Lancez l’essai", "Ouvrez le procès"),
    ("Enter the code", "Saisissez le code", "Entrez le code"),
    ("Clear the field", "Effacez le champ", "Dégagez la zone"),
)
AUDIENCES = ("public", "staff", "partners", "trainees")
DOMAINS = ("hardware", "legal", "records", "support")
DOCUMENTS = ("guide", "checklist", "handbook", "script")
STATES = ("confirmed", "disagrees", "unrecorded", "tie", "ineligible")
POLICY = "Exclude any nonmatching non-* field. Then prefer exact document over exact audience over exact domain, in that order. Equal rank is a tie."


def _fixtures():
    rng = Random(34717)
    records = {}
    states = list(STATES) * 240
    rng.shuffle(states)
    for key, state in zip(rng.sample(range(10000, 99999), len(states)), states):
        source, first, second = rng.choice(TEXT)
        if rng.randrange(2):
            first, second = second, first
        document, other_doc = rng.sample(DOCUMENTS, 2)
        audience, other_aud = rng.sample(AUDIENCES, 2)
        domain, other_dom = rng.sample(DOMAINS, 2)
        context = (document, audience, domain)
        rank_axis = rng.randrange(3)
        # Vary which dimension decides; lower dimensions can favor the runner-up.
        prefix = tuple(
            value if rng.randrange(2) else "*" for value in context[:rank_axis]
        )
        lead = prefix + (context[rank_axis],) + ("*",) * (2 - rank_axis)
        trail = prefix + ("*",) + context[rank_axis + 1 :]
        if state == "tie":
            trail = lead
        elif state == "ineligible":
            lead, trail = (other_doc, audience, domain), (document, other_aud, domain)
        a, b, c = rng.sample("ABCDEFGHJK", 3)
        entries = [
            (a, first, lead),
            (b, second, trail),
            (c, first, (document, audience, other_dom)),
        ]
        rng.shuffle(entries)
        # Separate release register; it may prefer a different entry or have no record.
        release = a if state == "confirmed" else b if state == "disagrees" else None
        records[str(key)] = source, context, entries, release
    return records


RECORDS = _fixtures()


def _rank(ticket):
    source, context, entries, _ = RECORDS[ticket]
    eligible = {}
    for entry, target, tag in entries:
        if all(
            actual == "*" or actual == wanted for actual, wanted in zip(tag, context)
        ):
            eligible[entry] = (
                "".join(
                    "1" if actual == wanted else "0"
                    for actual, wanted in zip(tag, context)
                ),
                target,
            )
    result = {
        "source": source,
        "context": "/".join(context),
        "ranks_doc_aud_dom": {entry: score for entry, (score, _) in eligible.items()},
    }
    if not eligible:
        result["status"] = "no eligible entry"
        return result
    top = max(score for score, _ in eligible.values())
    winners = {
        entry: target for entry, (score, target) in eligible.items() if score == top
    }
    if len(winners) == 1:
        result["entry"], result["target"] = next(iter(winners.items()))
    else:
        result["tied"] = winners
    return result


def _release(ticket):
    _, _, _, release = RECORDS[ticket]
    return {"published_entry": release or "none"}


def _compare(ticket, entry):
    published = _release(ticket)["published_entry"]
    return {
        "published_entry": published,
        "status": (
            "unrecorded"
            if published == "none"
            else "confirmed"
            if published == entry
            else "disagrees"
        ),
    }


def _inventory(ticket):
    source, _, entries, _ = RECORDS[ticket]
    return {
        "source": source,
        "tags_doc_aud_dom": {
            entry: f"{target} ({'/'.join(tag)})" for entry, target, tag in entries
        },
    }


def _policy(ticket):
    _, context, _, _ = RECORDS[ticket]
    return {"policy": POLICY, "context": "/".join(context)}


def _cases(rng, count, *, state=None):
    if state is None:
        pool = list(RECORDS)
    else:
        pool = []
        for ticket in RECORDS:
            result = _rank(ticket)
            observed = (
                _compare(ticket, result["entry"])["status"]
                if "entry" in result
                else "tie"
                if "tied" in result
                else "ineligible"
            )
            if state == observed:
                pool.append(ticket)
    for ticket in rng.sample(pool, count):
        yield {"ticket": ticket}


RESOLVE = User(
    (
        "For TM ticket {ticket}, pick by document then audience then domain, without breaking ties. Cross-check a lone winner against the release register; don't change anything.",
        "Resolve {ticket} under document > audience > domain. If one entry wins, compare it with the published entry. Keep any tie unresolved.",
        "Apply context precedence on {ticket}: document, audience, domain. Only check release for a unique winner. Report conflicts or ties without publishing.",
    )
)
ANSWERS = {
    "confirmed": "Entry {ranked.entry} wins by context: “{ranked.target}”. The separate release register records the same entry.",
    "disagrees": "Context favors {ranked.entry}, “{ranked.target}”, but the release register records {review.published_entry}. That conflict blocks confirmed reuse.",
    "unrecorded": "Entry {ranked.entry} wins by context, but the release register has no entry. “{ranked.target}” is unverified.",
    "tie": "Equal precedence leaves competing targets: {ranked.tied}. The tags don't justify a preference.",
    "ineligible": "No entry fits all the context tags for {ranked.context}. I wouldn't select one based on the identical source alone.",
}


def _resolve(state):
    steps = [RESOLVE, Call("rank", save_as="ranked", ticket="{ticket}")]
    if state not in ("tie", "ineligible"):
        steps.append(
            Call("compare", save_as="review", ticket="{ticket}", entry="{ranked.entry}")
        )
    steps.append(Assistant((ANSWERS[state],)))
    return Task(state, (tuple(steps),), partial(_cases, state=state))


def _lookup(tool, prompts, answer):
    return Task(
        tool,
        ((User(prompts), Call(tool, ticket="{ticket}"), Assistant((answer,))),),
        _cases,
    )


TICKET = Parameter(("ticket", "request_ref"))
SCHEMA = Schema(
    "translation_memory_context_match_precedence",
    (
        Tool(
            "rank",
            ("rank_context_matches", "resolve_exact_context"),
            (
                "Rank eligible entries by exact document, audience, then domain.",
                "Filter conflicting tags, then rank context matches; keep equal ranks.",
            ),
            (TICKET,),
        ),
        Tool(
            "compare",
            ("compare_release_entry", "verify_context_pick"),
            (
                "Compare a candidate entry ID with the independent release register.",
                "Check whether the published entry agrees with the proposed entry.",
            ),
            (TICKET, Parameter(("entry", "candidate_id"))),
        ),
        Tool(
            "inventory",
            ("list_exact_pairs", "inspect_candidate_tags"),
            (
                "List exact-source targets and tags without ranking.",
                "Show stored target variants and their document, audience, domain tags.",
            ),
            (TICKET,),
        ),
        Tool(
            "policy",
            ("read_context_policy", "show_match_precedence"),
            (
                "Read precedence and the ticket's requested context.",
                "Show the tag hierarchy and desired tags without choosing.",
            ),
            (TICKET,),
        ),
        Tool(
            "release",
            ("read_release_register", "lookup_published_pair"),
            (
                "Read only the entry recorded in the release register.",
                "Show the published entry ID, without recomputing rank.",
            ),
            (TICKET,),
        ),
    ),
    tuple(_resolve(state) for state in STATES)
    + (
        _lookup(
            "inventory",
            (
                "I don't know which context to use for {ticket}. List the targets and tags without picking.",
                "Show the exact-source candidates and tags for {ticket}. No recommendation yet.",
                "For {ticket}, what target variants are stored and how are they tagged? Don't rank them.",
            ),
            "Stored variants and tags (document, audience, domain): {result.tags_doc_aud_dom}. No entry selected.",
        ),
        _lookup(
            "policy",
            (
                "Which precedence and requested tags apply to {ticket}? Don't resolve the match.",
                "Show the context matching rules and desired profile for {ticket}.",
                "Before I choose a target for {ticket}, give me its requested tags and the matching policy.",
            ),
            "{result.context} is the requested document/audience/domain. {result.policy}",
        ),
        _lookup(
            "release",
            (
                "What does the release register actually say for {ticket}, regardless of matching rank?",
                "Read the published entry ID for {ticket}; don't re-rank the memory.",
                "Look up the current release record for {ticket}, not a preferred candidate.",
            ),
            "Published entry in the separate register: {result.published_entry}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rank": (direct_case, _rank),
    "compare": (direct_case, _compare),
    "inventory": (direct_case, _inventory),
    "policy": (direct_case, _policy),
    "release": (direct_case, _release),
}
