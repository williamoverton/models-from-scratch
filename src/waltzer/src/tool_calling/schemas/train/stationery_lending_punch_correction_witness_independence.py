"""Assess exact lending-card corrections without counting copies as independent witnesses."""

import random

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


_ITEMS = ("pen", "stamp", "brush", "ruler", "compass", "clip", "punch")
_SOURCES = ("issue stub", "borrower slip", "desk tally", "intake log", "signed card")


def _tickets():
    rng = random.Random(45239)
    for key in rng.sample(range(0x1000, 0x10000), 420):
        refs = [f"{ref:03x}" for ref in rng.sample(range(0x100, 0x1000), 8)]
        proposal, *root_refs, w0, w1, w2, w3 = refs
        a, b = rng.sample(_ITEMS, 2)
        old, new, dissent = rng.sample(range(1, 10), 3)
        claim = a, old, new
        statements = (claim, claim, claim, claim, (a, old, dissent), (b, old, new))
        # In these contrasting cases the quotes agree, but a third original
        # not cited by any witness may disagree about the exact correction.
        uncited = rng.randrange(5) == 0
        originals = (
            (
                claim,
                claim,
                rng.choice(((a, old, dissent), (b, old, new), (a, dissent, new))),
            )
            if uncited
            else rng.choices(statements, k=3)
        )
        roots = dict(zip(root_refs, zip(rng.sample(_SOURCES, 3), originals)))
        r0, r1, r2 = root_refs
        parents = (
            (r0, r1, w0, w1)
            if uncited
            else (
                r0,
                rng.choice((w0, r1)),
                rng.choice((w1, r1, r2)),
                rng.choice((w2, r2, None)),
            )
        )
        witnesses = {}
        for witness, parent in zip((w0, w1, w2, w3), parents):
            if parent in roots:
                quote = roots[parent][1]
            elif parent is not None:
                quote = witnesses[parent][1]
            else:
                quote = rng.choice(statements)
            if not uncited and rng.randrange(8) == 0:
                quote = rng.choice(statements)
            witnesses[witness] = parent, quote
        yield f"{key:x}", (proposal, claim, roots, witnesses)


_TICKETS = dict(_tickets())


def _text(claim):
    item, old, new = claim
    return f"{item} {old}->{new}"


def _proposal(ticket):
    ref, claim, _, _ = _TICKETS[ticket]
    return {"proposal": ref, "change": _text(claim)}


def _witnesses(ticket):
    records = _TICKETS[ticket][3]
    return {
        "quotes": "; ".join(
            f"{ref}: {_text(claim)}" for ref, (_, claim) in records.items()
        )
    }


def _lineage(records, witness):
    path = [witness]
    while witness in records:
        witness = records[witness][0]
        if witness is None:
            return path, None
        path.append(witness)
    return path, witness


def _trace(ticket, witness):
    path, root = _lineage(_TICKETS[ticket][3], witness)
    return {"chain": " > ".join(path), "root": root if root is not None else "untraced"}


def _source(ticket, root):
    kind, statement = _TICKETS[ticket][2][root]
    return {"source": kind, "quote": _text(statement)}


def _check(ticket, proposal):
    filed, claim, roots, witnesses = _TICKETS[ticket]
    if proposal != filed:
        return {"finding": "proposal mismatch; retain recorded quantity"}
    basis = claim[:2]
    dissent = {
        root
        for root, (_, original) in roots.items()
        if original[:2] == basis and original != claim
    }
    support, mismatches, untraced = set(), set(), set()
    for witness, (_, quote) in witnesses.items():
        _, root = _lineage(witnesses, witness)
        if root is None:
            if quote[:2] == basis:
                untraced.add(witness)
            continue
        original = roots[root][1]
        if quote != original and (quote[:2] == basis or original[:2] == basis):
            mismatches.add(witness)
        if quote == original == claim:
            support.add(root)
    untraced_conflict = any(witnesses[ref][1] != claim for ref in untraced)
    summary = f"{len(support)} independent supporting root(s)"
    if dissent or mismatches or untraced_conflict:
        conflicts = []
        if dissent:
            conflicts.append("originals " + ", ".join(sorted(dissent)))
        if mismatches:
            conflicts.append("copy mismatches " + ", ".join(sorted(mismatches)))
        if untraced_conflict:
            conflicts.append("untraced dissent")
        return {
            "finding": f"{summary}; conflict ({'; '.join(conflicts)}); retain recorded quantity"
        }
    if untraced:
        summary += f"; {len(untraced)} untraced not counted"
    if len(support) < 2:
        return {
            "finding": f"{summary}; insufficient corroboration; retain recorded quantity"
        }
    return {"finding": f"{summary}; {_text(claim)} is corroborated; no change made"}


def _cases(rng, count):
    tickets = tuple(_TICKETS)
    for _ in range(count):
        ticket = rng.choice(tickets)
        _, _, roots, witnesses = _TICKETS[ticket]
        yield {
            "ticket": ticket,
            "root": rng.choice(tuple(roots)),
            "witness": rng.choice(tuple(witnesses)),
        }


_TICKET = Parameter(("ticket", "correction_ticket"))
_PROPOSAL = Parameter(("proposal", "revision_ref"))
_WITNESS = Parameter(("witness", "quote_ref"))
_ROOT = Parameter(("root", "original_ref"))


def _read(tool, arguments, prompts, answer):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((answer,))),), _cases
    )


SCHEMA = Schema(
    id="stationery_lending_punch_correction_witness_independence",
    offer_all_tools=True,
    tools=(
        Tool(
            "proposal",
            ("read_punch_correction", "get_proposed_quantity"),
            (
                "Read the exact proposed correction and revision reference.",
                "Show the item and proposed quantity change on a ticket.",
            ),
            (_TICKET,),
        ),
        Tool(
            "witnesses",
            ("list_correction_quotes", "read_witness_entries"),
            (
                "List witness references and exact transcribed claims.",
                "Show the filed witness quotes without deduplication.",
            ),
            (_TICKET,),
        ),
        Tool(
            "trace",
            ("trace_witness_lineage", "find_witness_root"),
            (
                "Follow a single witness's copy links to its original.",
                "Trace one exact witness through its source chain.",
            ),
            (_TICKET, _WITNESS),
        ),
        Tool(
            "source",
            ("read_original_statement", "inspect_witness_root"),
            (
                "Read the original statement at a known root.",
                "Show what an exact original says, not its copies.",
            ),
            (_TICKET, _ROOT),
        ),
        Tool(
            "check",
            ("verify_correction_support", "audit_independent_witnesses"),
            (
                "Require two distinct witness-backed roots and check all originals for conflicting claims.",
                "Check exact quotes and all filed originals, even uncited ones. Read only.",
            ),
            (_TICKET, _PROPOSAL),
        ),
    ),
    tasks=(
        _read(
            "proposal",
            {"ticket": "{ticket}"},
            (
                "What exact quantity change is proposed on correction ticket {ticket}? Don't verify it yet.",
                "Read the pending revision on {ticket}, with its revision reference.",
                "Show just the proposal on ticket {ticket}, not witness opinions.",
            ),
            "Proposal {result.proposal}: {result.change}.",
        ),
        _read(
            "witnesses",
            {"ticket": "{ticket}"},
            (
                "What do the filed witnesses on {ticket} literally say? Keep duplicate copies in the list.",
                "List each witness reference and recorded claim for ticket {ticket}; don't decide which is right.",
                "Show the witness entries as transcribed on {ticket}, not the original documents.",
            ),
            "Witness entries: {result.quotes}.",
        ),
        _read(
            "trace",
            {"ticket": "{ticket}", "witness": "{witness}"},
            (
                "Follow witness {witness} on ticket {ticket} back to its original, if there is one.",
                "What source chain does quote {witness} on {ticket} actually follow?",
                "Trace the copy links of {ticket}'s witness {witness}; I need the original reference.",
            ),
            "Chain: {result.chain}. Original: {result.root}.",
        ),
        _read(
            "source",
            {"ticket": "{ticket}", "root": "{root}"},
            (
                "Read original {root} for ticket {ticket}; what did it say before any copying?",
                "Show me the exact statement at source root {root} of {ticket}.",
                "For {ticket}, transcribe root {root}, not any witness that quotes it.",
            ),
            "Original {result.source}: {result.quote}.",
        ),
        Task(
            "corroborate",
            (
                (
                    User(
                        (
                            "Is ticket {ticket}'s exact proposal corroborated by two independent originals and no conflict? Report only.",
                            "Check {ticket}'s correction, but count shared originals once and flag conflicting evidence. Don't apply it.",
                            "Audit the proposed change on {ticket} using the original sources. Require two agreeing roots, no conflict, and leave records alone.",
                        )
                    ),
                    Call("proposal", ticket="{ticket}", save_as="pending"),
                    Call("check", ticket="{ticket}", proposal="{pending.proposal}"),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("proposal", _proposal),
        ("witnesses", _witnesses),
        ("trace", _trace),
        ("source", _source),
        ("check", _check),
    )
}
