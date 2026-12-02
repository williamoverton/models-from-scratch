"""Assign fictional workshop tables with hard topic and access requirements."""

from collections import Counter
from functools import partial
from itertools import product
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


NAMES = ("Ari", "Bea", "Cleo", "Dev", "Inez", "Kit", "Luz", "Noor", "Rae", "Sol")
TOPICS = ("maps", "plants", "photos", "printing")


def _workshops():
    rng = Random(57247)
    for number in rng.sample(range(100, 999), 700):
        tables = {
            table: (rng.choice(TOPICS), rng.randrange(1, 3), rng.random() < 0.7)
            for table in ("A", "B")
        }
        interests = (*TOPICS, tables["A"][0], tables["B"][0])
        people = {
            name: (rng.choice(interests), rng.random() < 0.4)
            for name in sorted(rng.sample(NAMES, 3))
        }
        issued = dict(
            zip(people, rng.sample(("A", "A", "B", "B", "unassigned"), len(people)))
        )
        observed = {name: rng.choice(("A", "B", "unassigned")) for name in people}
        yield f"W{number}", (tables, people, issued, observed)


WORKSHOPS = dict(_workshops())


def _eligible(tables, interest, needs_step_free):
    return [
        table
        for table, (topic, _, step_free) in tables.items()
        if topic == interest and (step_free or not needs_step_free)
    ]


def _layout(session):
    tables = WORKSHOPS[session][0]
    return {
        "layout": "; ".join(
            f"{table}: {topic}, {size} seats, {'step-free' if access else 'steps'}"
            for table, (topic, size, access) in tables.items()
        )
    }


def _participant(session, person):
    tables, people, _, _ = WORKSHOPS[session]
    interest, needs_step_free = people[person]
    return {
        "interest": interest,
        "eligible": "/".join(_eligible(tables, interest, needs_step_free)) or "none",
        "needs": "step-free" if needs_step_free else "no special access requirement",
    }


def _plan(session):
    tables, people, _, _ = WORKSHOPS[session]
    choices = [_eligible(tables, *needs) for needs in people.values()]
    best = ("-",) * len(people)
    most_seated = 0
    # Person names and tables are ordered; in ties prefer earlier names and A before B.
    for seats in product(*(allowed + ["-"] for allowed in choices)):
        used = Counter(seats)
        seated = len(people) - used["-"]
        if seated <= most_seated or any(
            used[table] > size for table, (_, size, _) in tables.items()
        ):
            continue
        best, most_seated = seats, seated
    return {
        "seat_limits": " ".join(
            f"{table}={size}" for table, (_, size, _) in tables.items()
        ),
        "eligible": " ".join(
            f"{name}={''.join(allowed) or '-'}"
            for name, allowed in zip(people, choices)
        ),
        "seated": ",".join(
            f"{name}={seat}" for name, seat in zip(people, best) if seat != "-"
        )
        or "none",
        "unseated": "; ".join(
            f"{name} ({'matching seats full' if allowed else 'no eligible table'})"
            for name, seat, allowed in zip(people, best, choices)
            if seat == "-"
        )
        or "none",
    }


def _save(session, seats):
    plan = _plan(session)
    if plan["unseated"] != "none" or seats != plan["seated"]:
        return {"status": "draft unchanged"}
    return {"status": "draft saved"}


def _verify(session, person, desk_table):
    issued = WORKSHOPS[session][2][person]
    return {
        "issued": issued,
        "desk": desk_table,
        "comparison": "agree" if issued == desk_table else "differ",
    }


def _cases(rng, count, *, complete=None):
    refs = [
        ref
        for ref in WORKSHOPS
        if complete is None or (_plan(ref)["unseated"] == "none") == complete
    ]
    for _ in range(count):
        ref = rng.choice(refs)
        person = rng.choice(tuple(WORKSHOPS[ref][1]))
        yield {"ref": ref, "person": person, "desk": WORKSHOPS[ref][3][person]}


REF = Parameter(("session", "rotation_ref"))
PERSON = Parameter(("person", "attendee"))
PLAN = Call("plan", session="{ref}", save_as="plan")
AUTOSAVE = User(
    (
        "For {ref}, save the next table rotation only if everyone fits their topic and access needs. Otherwise list who can't be seated.",
        "Draft {ref}'s table assignments if all attendees can be seated with their interests and access needs met; if not, show the unplaced names.",
        "Try to seat everyone for {ref} without trading away topic or accessibility. Save only a complete draft, or tell me who's left out.",
    )
)

SCHEMA = Schema(
    id="civic_public_workshop_table_rotation",
    offer_all_tools=True,
    tools=(
        Tool(
            "layout",
            ("table_profiles", "read_rotation_layout"),
            (
                "List table topics, seat limits and approach access.",
                "Read the capacities and access of this session's tables.",
            ),
            (REF,),
        ),
        Tool(
            "participant",
            ("attendee_table_fit", "eligible_tables_for_person"),
            (
                "Check one attendee's topic and access match before seats are allocated.",
                "List tables compatible with one person's needs, ignoring seat competition.",
            ),
            (REF, PERSON),
        ),
        Tool(
            "plan",
            ("preview_rotation_seating", "maximize_eligible_seating"),
            (
                "Find a maximum feasible assignment and list unseated people.",
                "Preview seats under hard interest, access and capacity limits.",
            ),
            (REF,),
        ),
        Tool(
            "save",
            ("save_seating_draft", "stage_table_rotation"),
            (
                "Save a full assignment to the local draft only.",
                "Record complete draft seats without issuing a roster.",
            ),
            (REF, Parameter(("seats", "assignment"))),
        ),
        Tool(
            "verify",
            ("reconcile_desk_roster", "compare_issued_seat"),
            (
                "Compare a desk observation to one issued roster entry.",
                "Check if an observed assignment matches the released list.",
            ),
            (REF, PERSON, Parameter(("desk_table", "observed_seat"))),
        ),
    ),
    tasks=(
        Task(
            "save_complete_plan",
            (
                (
                    AUTOSAVE,
                    PLAN,
                    Call("save", session="{ref}", seats="{plan.seated}"),
                    Assistant(
                        (
                            "Draft saved: {plan.seated}. No attendee was left out, and nothing was issued.",
                        )
                    ),
                ),
            ),
            partial(_cases, complete=True),
        ),
        Task(
            "report_unseated",
            (
                (
                    AUTOSAVE,
                    PLAN,
                    Assistant(
                        (
                            "Unseated: {plan.unseated}. I did not save an incomplete draft.",
                        )
                    ),
                ),
            ),
            partial(_cases, complete=False),
        ),
        Task(
            "preview_rotation",
            (
                (
                    User(
                        (
                            "For {ref}, show the most people we can seat while honoring topic and access needs. Leave the draft alone.",
                            "Preview a capacity-safe table rotation for {ref}, including unseated attendees; no edits.",
                            "Can you show seating and who misses out for {ref}? This is just for review.",
                        )
                    ),
                    PLAN,
                    Assistant(
                        (
                            "Assignments: {plan.seated}. Unseated: {plan.unseated}. No edits made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_table_profiles",
            (
                (
                    User(
                        (
                            "List capacity, topic and access for each table in {ref}, without assigning anyone.",
                            "What tables are planned for {ref}, how many seats do they have, and which are step-free? Include topics.",
                            "Read the table profiles for {ref}; I need the layout, not a roster.",
                        )
                    ),
                    Call("layout", session="{ref}"),
                    Assistant(("{result.layout}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_individual_fit",
            (
                (
                    User(
                        (
                            "Which tables fit {person}'s topic and access needs in {ref}, before counting taken seats?",
                            "Check {person}'s table options for {ref}. Don't assign seats or consider who else might need them.",
                            "Before seating anyone for {ref}, where could {person} go based on interests and accessibility alone?",
                        )
                    ),
                    Call("participant", session="{ref}", person="{person}"),
                    Assistant(
                        (
                            "{person}: {result.interest}; {result.needs}. Compatible tables before allocation: {result.eligible}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_issued_roster",
            (
                (
                    User(
                        (
                            "The check-in desk recorded {person} as {desk} for {ref}. Does that match the issued roster?",
                            "Compare {person}'s desk entry ({desk}) with the official assignment for {ref}.",
                            "Desk observation for {ref}: {person} = {desk}. Check it against the issued roster without editing.",
                        )
                    ),
                    Call(
                        "verify",
                        session="{ref}",
                        person="{person}",
                        desk_table="{desk}",
                    ),
                    Assistant(
                        (
                            "Desk: {result.desk}; issued: {result.issued}. The records {result.comparison}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "layout": (direct_case, _layout),
    "participant": (direct_case, _participant),
    "plan": (direct_case, _plan),
    "save": (direct_case, _save),
    "verify": (direct_case, _verify),
}
