"""Adjudicate fictional insert substitutions using scoped rules and bench evidence."""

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

EDT = ("Moon", "Juniper", "Harbor", "Orchard")
CONTENTS = ("letter only", "letter and map", "letter and card")
TITLES = ("Cloud Atlas", "Pond Notes", "Rook Sketch", "Night Garden")


def _stock():
    rng = Random(81766)
    ids = iter(rng.sample(range(100000, 999999), 3600))
    for _ in range(1200):
        ticket, sheet, slip = (f"{next(ids)}" for _ in range(3))
        edition, other_edition = rng.sample(EDT, 2)
        contents, other_contents = rng.sample(CONTENTS, 2)
        title = rng.choice(TITLES)
        branch = rng.choice(
            ("supported", "conflict", "out_of_scope", "missing", "disagrees")
        )
        by_contents, by_edition, exact, competing = rng.sample("ABCDEFGHJKLM", 4)
        # Exact rows take precedence over one-axis rows; tied exact rows cannot override each other.
        rows = [
            (by_contents, "any", contents, "allow"),
            (by_edition, edition, "any", "hold"),
        ]
        if branch != "out_of_scope":
            rows.append((exact, edition, contents, "allow"))
        else:
            rows = [
                (by_contents, other_edition, contents, "allow"),
                (by_edition, edition, other_contents, "hold"),
            ]
        if branch == "conflict":
            rows.append((competing, edition, contents, "hold"))
        rng.shuffle(rows)
        observed = (edition, contents)
        if branch == "missing":
            observed = None
        elif branch == "disagrees":
            observed = rng.choice(
                ((other_edition, contents), (edition, other_contents))
            )
        yield (
            ticket,
            (edition, contents, title, sheet, slip, rows, observed, rng.randint(2, 18)),
        )


STOCK = dict(_stock())
SHEETS = {row[3]: row for row in STOCK.values()}
SLIPS = {row[4]: row[6] for row in STOCK.values()}


def _ticket(ticket):
    edition, contents, title, sheet, slip, *_ = STOCK[ticket]
    return {
        "edition": edition,
        "contents": contents,
        "insert": title,
        "sheet": sheet,
        "slip": slip,
    }


def _rules(sheet, edition, contents):
    row = SHEETS[sheet]
    rows = row[5]
    matches = [
        r for r in rows if r[1] in (edition, "any") and r[2] in (contents, "any")
    ]
    top = [r for r in matches if r[1:3] == (edition, contents)] or matches
    rule = ""
    if not top:
        state, finding = "out_of_scope", "No row covers this edition and contents"
    else:
        governing = ", ".join(sorted(r[0] for r in top))
        if len({r[3] for r in top}) > 1:
            state, finding = "conflict", f"Equal-scope rows {governing} conflict"
        elif top[0][3] == "hold":
            state, finding = "hold", f"Governing row(s) {governing} require a hold"
        else:
            state, finding, rule = (
                "allow",
                f"Governing row(s) {governing} allow substitution",
                top[0][0],
            )
    return {
        "insert": row[2],
        "rows": "; ".join("/".join(r) for r in rows),
        "state": state,
        "finding": finding,
        "rule": rule,
    }


def _witness(slip):
    observed = SLIPS[slip]
    return {
        "reading": " / ".join(observed) if observed else "no bench observation filed"
    }


def _history(ticket):
    return {"past_substitutions": STOCK[ticket][7]}


def _record(ticket, rule):
    edition, contents, title, sheet, _, _, observed, _ = STOCK[ticket]
    if (
        not rule
        or _rules(sheet, edition, contents)["rule"] != rule
        or observed != (edition, contents)
    ):
        return {"entry": "refused without matching rule and bench evidence"}
    return {"entry": f"{title} substitution entered for one packet under row {rule}"}


def _cases(rng, count, branch=None):
    choices = []
    for ticket, row in STOCK.items():
        edition, contents, _, sheet, _, _, observed, _ = row
        rules = _rules(sheet, edition, contents)
        if branch is None or branch == (
            rules["state"]
            if not rules["rule"]
            else "missing"
            if observed is None
            else "supported"
            if observed == (edition, contents)
            else "disagrees"
        ):
            choices.append(ticket)
    for ticket in rng.choices(choices, k=count):
        edition, contents, _, sheet, slip, *_ = STOCK[ticket]
        yield {
            "ticket": ticket,
            "edition": edition,
            "contents": contents,
            "sheet": sheet,
            "slip": slip,
        }


REQUEST = User(
    (
        "For ticket {ticket}, enter one insert substitution only if the applicable rule and bench observation support it.",
        "Can the proposed swap on {ticket} go into inventory? Log it once only if the scoped rule and physical evidence agree.",
        "Process the replacement on {ticket}: record one if independently corroborated and allowed; otherwise leave it alone.",
    )
)
LOOKUP = Call("ticket", save_as="packet", ticket="{ticket}")
RULES = Call(
    "rules",
    save_as="scope",
    sheet="{packet.sheet}",
    edition="{packet.edition}",
    contents="{packet.contents}",
)
WITNESS = Call("witness", save_as="bench", slip="{packet.slip}")


SCHEMA = Schema(
    id="penpal_insert_substitution_rule_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "ticket",
            ("read_swap_ticket", "get_insert_intake"),
            (
                "Read the proposed inventory swap and its linked sheet and slip.",
                "Get the declared edition, contents and evidence references.",
            ),
            (Parameter(("ticket", "intake_ref")),),
        ),
        Tool(
            "rules",
            ("evaluate_insert_rules", "match_substitution_scope"),
            (
                "Check edition and contents against a rule sheet; exact scope wins and ties can conflict.",
                "Apply the sheet to both scope axes and show the governing rows.",
            ),
            (
                Parameter(("sheet", "rule_sheet")),
                Parameter(("edition", "issue")),
                Parameter(("contents", "content_class")),
            ),
        ),
        Tool(
            "witness",
            ("read_bench_slip", "get_packet_observation"),
            (
                "Read independently observed packet edition and contents.",
                "Retrieve the physical witness observation or its absence.",
            ),
            (Parameter(("slip", "bench_ref")),),
        ),
        Tool(
            "history",
            ("count_prior_swaps", "read_swap_history"),
            (
                "Count existing substitution entries on a ticket.",
                "Get the historical swap count, not current authority.",
            ),
            (Parameter(("ticket", "intake_ref")),),
        ),
        Tool(
            "record",
            ("enter_insert_swap", "log_scoped_substitution"),
            (
                "Enter one substitution under a corroborated allowing rule row.",
                "Record one approved inventory replacement against its governing row.",
            ),
            (Parameter(("ticket", "intake_ref")), Parameter(("rule", "rule_row"))),
        ),
    ),
    tasks=(
        Task(
            "apply_exact_scope",
            (
                (
                    REQUEST,
                    LOOKUP,
                    RULES,
                    WITNESS,
                    Call("record", ticket="{ticket}", rule="{scope.rule}"),
                    Assistant(("{result.entry}.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "supported"),
        ),
        Task(
            "conflicting_tie",
            (
                (
                    REQUEST,
                    LOOKUP,
                    RULES,
                    Assistant(("{scope.finding}; nothing entered.",)),
                ),
            ),
            lambda rng, count: _cases(rng, count, "conflict"),
        ),
        Task(
            "title_match_only",
            (
                (
                    REQUEST,
                    LOOKUP,
                    RULES,
                    Assistant(
                        (
                            "{scope.finding}. The shared insert title does not authorize a swap; nothing entered.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "out_of_scope"),
        ),
        Task(
            "missing_witness",
            (
                (
                    REQUEST,
                    LOOKUP,
                    RULES,
                    WITNESS,
                    Assistant(
                        (
                            "The rule allows it, but there is {bench.reading}. Nothing entered.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "missing"),
        ),
        Task(
            "witness_disagrees",
            (
                (
                    REQUEST,
                    LOOKUP,
                    RULES,
                    WITNESS,
                    Assistant(
                        (
                            "Intake says {packet.edition} / {packet.contents}; the bench says {bench.reading}. Nothing entered.",
                        )
                    ),
                ),
            ),
            lambda rng, count: _cases(rng, count, "disagrees"),
        ),
        Task(
            "read_scoped_rule",
            (
                (
                    User(
                        (
                            "On sheet {sheet}, what governs {edition} with {contents}? Read only.",
                            "Check the edition {edition} and contents {contents} against {sheet}; don't log a change.",
                            "Which rule on {sheet} applies to {edition} / {contents}? No swap.",
                        )
                    ),
                    Call(
                        "rules",
                        sheet="{sheet}",
                        edition="{edition}",
                        contents="{contents}",
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_history",
            (
                (
                    User(
                        (
                            "How many swaps are already logged for {ticket}?",
                            "What's the historical substitution count on {ticket}?",
                            "Give me the existing swap total for ticket {ticket}, no new entry.",
                        )
                    ),
                    Call("history", ticket="{ticket}"),
                    Assistant(
                        ("There are {result.past_substitutions} logged substitutions.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "ticket": (direct_case, _ticket),
    "rules": (direct_case, _rules),
    "witness": (direct_case, _witness),
    "history": (direct_case, _history),
    "record": (direct_case, _record),
}
