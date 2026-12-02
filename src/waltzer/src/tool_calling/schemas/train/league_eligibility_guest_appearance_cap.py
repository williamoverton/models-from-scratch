"""Count fictional guests' distinct eligible appearances in the applicable scope."""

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


def _packets():
    """Seed overlapping roster sheets, matched rules, and independent gate tallies."""
    rng = Random(29044)
    clubs = ("Kites", "Terns", "Moths", "Ferns", "Loons", "Hares")
    packets, policies, gate = {}, {}, {}
    rule_codes = rng.sample(range(1000, 9999), 640)
    for serial, rule_code in zip(rng.sample(range(1000, 9999), 640), rule_codes):
        packet, rule = f"G{serial}", f"C{rule_code}"
        club, peer = rng.sample(clubs, 2)
        scope = rng.choice(("club", "division"))
        cap = rng.randrange(2, 6)
        settled = max(1, cap + rng.choice((-2, -1, -1, 0, 1)))
        unresolved = rng.choices((0, 1, 2), (5, 4, 1))[0]
        rows = [
            (club if scope == "club" else rng.choice((club, peer)), "guest")
            for _ in range(settled)
        ]
        rows += [
            (rng.choice((club, peer)) if scope == "division" else club, "pending")
            for _ in range(unresolved)
        ]
        if scope == "club":
            rows.append((peer, "guest"))
        rows += [
            (club, "canceled"),
            (club, rng.choice(("friendly", "bench", "ineligible"))),
        ]
        dated_rows = [
            (f"M{fixture}", team, status)
            for fixture, (team, status) in zip(
                rng.sample(range(10, 99), len(rows)), rows
            )
        ]
        # The sources overlap but can both carry unique eligible appearances.
        copied = rng.choice(dated_rows[:settled])
        rng.shuffle(dated_rows)
        original, makeup = dated_rows[::2], dated_rows[1::2]
        (makeup if copied in original else original).append(copied)
        rng.shuffle(original)
        rng.shuffle(makeup)
        packets[packet] = (club, rule, original, makeup)
        policies[rule] = (cap, scope)
        # Gate slips count their own check-ins; omissions or surplus slips can disagree.
        gate[packet] = max(
            0,
            settled
            + sum(rng.randrange(2) for _ in range(unresolved))
            + rng.choices((-1, 0, 1), (2, 7, 1))[0],
        )
    return packets, policies, gate


PACKETS, POLICIES, GATE = _packets()


def _rules(packet):
    """Read the cap and scope in force before the packet's next match."""
    club, rule, _, _ = PACKETS[packet]
    cap, scope = POLICIES[rule]
    return {
        "rule": rule,
        "cap": cap,
        "scope": f"{club} only" if scope == "club" else "all division clubs",
        "counts": "Distinct played division matches with an eligible guest appearance this season.",
    }


def _sheets(packet):
    """Read raw entries side by side so repeated fixture IDs stay visible."""
    _, _, original, makeup = PACKETS[packet]

    def display(rows):
        return "; ".join(f"{match} {club} {status}" for match, club, status in rows)

    return {"first": display(original), "makeup": display(makeup)}


def _count(packet, rule):
    """Return lower and upper counts, counting a fixture at most once."""
    club, _, original, makeup = PACKETS[packet]
    cap, scope = POLICIES[rule]
    confirmed, possible = set(), set()
    for match, team, status in (*original, *makeup):
        if scope == "club" and team != club:
            continue
        if status == "guest":
            confirmed.add(match)
        elif status == "pending":
            possible.add(match)
    low, high = len(confirmed), len(confirmed | possible)
    if high < cap:
        finding = "Room under the cap."
    elif low >= cap:
        finding = "No room under the cap."
    else:
        finding = "Undetermined: pending appearances could fill the cap."
    return {"range": f"{low}-{high}", "finding": finding}


def _gate(packet, bounds):
    """Compare supplied bounds with the separately logged gate tally."""
    low, high = map(int, bounds.split("-"))
    count = GATE[packet]
    if not low <= count <= high:
        relation = "falls outside the supplied range"
    elif low == high:
        relation = "matches the supplied exact count"
    else:
        relation = (
            "falls within the supplied range, which does not establish an exact count"
        )
    return {"count": count, "comparison": relation}


def _club(packet):
    """Read the requested club from the packet header."""
    return {"club": PACKETS[packet][0]}


def _cases(rng, count):
    """Sample shared packet IDs and varied manual tallies independently."""
    for packet in rng.sample(tuple(PACKETS), count):
        lower = rng.randrange(1, 6)
        yield {"packet": packet, "manual": f"{lower}-{lower + rng.randrange(3)}"}


PACKET = Parameter(("packet", "guest_file"))
CAP_RULE = Call("rules", packet="{packet}", save_as="policy")
COUNT = Call("count", packet="{packet}", rule="{policy.rule}", save_as="sheets")
SCHEMA = Schema(
    id="league_eligibility_guest_appearance_cap",
    offer_all_tools=True,
    tools=(
        Tool(
            "rules",
            ("read_guest_cap", "get_appearance_rule"),
            (
                "Read the current cap and which appearances count.",
                "Find the packet's season cap and club scope.",
            ),
            (PACKET,),
        ),
        Tool(
            "sheets",
            ("read_guest_sheets", "list_roster_rows"),
            (
                "Read overlapping roster entries without merging them.",
                "Retrieve the original and makeup sheets.",
            ),
            (PACKET,),
        ),
        Tool(
            "count",
            ("count_guest_fixtures", "tally_eligible_appearances"),
            (
                "Deduplicate appearances under a named rule; give count bounds.",
                "Apply the cited cap rule to the packet's sheets.",
            ),
            (PACKET, Parameter(("rule", "cap_rule"))),
        ),
        Tool(
            "gate",
            ("check_gate_tally", "compare_signin_count"),
            (
                "Compare independent gate slips with supplied count bounds.",
                "Check sign-in totals against a count range.",
            ),
            (PACKET, Parameter(("bounds", "count_range"))),
        ),
        Tool(
            "club",
            ("read_guest_target_club", "get_packet_club"),
            (
                "Read which club the packet is for.",
                "Identify the club for the guest's upcoming fixture.",
            ),
            (PACKET,),
        ),
    ),
    tasks=(
        Task(
            "cap_review",
            (
                (
                    User(
                        (
                            "Does {packet} have room for one more guest appearance? Check the applicable cap, but don't add anyone.",
                            "Review {packet} for the next match. Will the cap allow one more, counting each match only once?",
                            "Tell me if there's a guest slot left in {packet}; don't assume pending rows are either yes or no.",
                        )
                    ),
                    CAP_RULE,
                    COUNT,
                    Assistant(
                        (
                            "{sheets.range} counted against a cap of {policy.cap} ({policy.scope}). {sheets.finding}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_count",
            (
                (
                    User(
                        (
                            "Count {packet}'s appearances under its rule and check against the separate gate slips.",
                            "Do the gate slips agree with a fresh roster-sheet tally for {packet}?",
                            "Check the sheet range for {packet} against gate check-ins; flag a conflict, not just the cap.",
                        )
                    ),
                    CAP_RULE,
                    COUNT,
                    Call(
                        "gate",
                        packet="{packet}",
                        bounds="{sheets.range}",
                        save_as="audit",
                    ),
                    Assistant(
                        (
                            "Roster-sheet range: {sheets.range}. The gate tally of {audit.count} {audit.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_sheets",
            (
                (
                    User(
                        (
                            "Show me both source sheets for {packet}, with repeated match IDs left in.",
                            "Read the original and makeup rows in {packet}, not a deduplicated total.",
                            "For {packet}, list the roster entries as recorded. Don't apply the cap yet.",
                        )
                    ),
                    Call("sheets", packet="{packet}"),
                    Assistant(("Original: {result.first}. Makeup: {result.makeup}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "cap_rule",
            (
                (
                    User(
                        (
                            "What is the guest limit for {packet}, and which clubs and matches count? Don't tally yet.",
                            "Read the appearance rule that governs {packet}. I need the cap and scope only.",
                            "For {packet}, is the cap per club or division-wide, and how many count?",
                        )
                    ),
                    CAP_RULE,
                    Assistant(("Cap {policy.cap}; {policy.scope}. {policy.counts}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_manual_count",
            (
                (
                    User(
                        (
                            "My range for {packet} is {manual}. Does the independent gate tally fit that range?",
                            "I already counted {manual} for {packet}; compare just that range with the gate slips.",
                            "Check the gate count for {packet} against my {manual} range, without recounting sheets.",
                        )
                    ),
                    Call("gate", packet="{packet}", bounds="{manual}"),
                    Assistant(
                        ("The gate tally of {result.count} {result.comparison}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "packet_club",
            (
                (
                    User(
                        (
                            "Which club is {packet} for? I don't need the appearance tally.",
                            "Before looking at the cap, identify the upcoming club on {packet}.",
                            "Just confirm the club named on guest packet {packet}.",
                        )
                    ),
                    Call("club", packet="{packet}"),
                    Assistant(("The upcoming club is {result.club}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in {
        "rules": _rules,
        "sheets": _sheets,
        "count": _count,
        "gate": _gate,
        "club": _club,
    }.items()
}
