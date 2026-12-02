"""Restrict fictional joint-work previews to fields cleared by every contributor."""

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


NAMES = ("Mira Rill", "Nell Sedge", "Oren Thatch", "Ada Wren", "Jory Lark", "Ivo Flint")
TITLES = (
    "River Lamps",
    "Cloud Window",
    "Low Flight",
    "A Quiet Orchard",
    "Moon Cistern",
    "The Reed Gate",
)
GENRES = ("poem", "fable", "essay", "letter")
FIELDS = ("title", "genre", "credit")
OUTCOMES = ("full", "partial", "disjoint", "mismatch", "unsigned")


def _fixtures():
    rng = Random(391083)
    outcomes = list(OUTCOMES) * 210
    rng.shuffle(outcomes)
    works = {}
    packets = {}
    for work, packet, outcome in zip(
        rng.sample(range(10000, 99999), len(outcomes)),
        rng.sample(range(1000, 9999), len(outcomes)),
        outcomes,
        strict=True,
    ):
        work, packet = str(work), f"P{packet}"
        names = rng.sample(NAMES, 2)
        first, second, alternate = (
            f"S{number}" for number in rng.sample(range(10, 99), 3)
        )
        pivot = rng.choice(FIELDS)
        rest = tuple(field for field in FIELDS if field != pivot)
        one, two = {
            "full": (FIELDS, FIELDS),
            "partial": ((pivot, rest[0]), (pivot, rest[1])),
            "disjoint": ((pivot,), rest),
            "mismatch": (FIELDS, FIELDS),
            "unsigned": (tuple(rng.sample(FIELDS, 2)), None),
        }[outcome]
        owner = (
            first
            if outcome == "partial"
            else rng.choice((first, second, "Fictional journal"))
        )
        works[work] = (
            outcome,
            (first, second),
            packet,
            owner,
            rng.choice(TITLES),
            rng.choice(GENRES),
            names,
        )
        packets[packet] = (
            work,
            {first: one, alternate if outcome == "mismatch" else second: two},
        )
    return works, packets


WORKS, PACKETS = _fixtures()


def _roster(work):
    _, contributors, packet, _, _, _, _ = WORKS[work]
    return {"contributors": " / ".join(contributors), "packet": packet}


def _shared(contributors, grants):
    if set(grants) != set(contributors) or any(
        fields is None for fields in grants.values()
    ):
        return ()
    return tuple(
        field
        for field in FIELDS
        if all(field in grants[person] for person in contributors)
    )


def _consent(packet):
    work, grants = PACKETS[packet]
    contributors = WORKS[work][1]
    observations = "; ".join(
        f"{name}: {', '.join(fields) if fields is not None else 'unsigned'}"
        for name, fields in grants.items()
    )
    return {
        "forms": observations,
        "joint_fields": ", ".join(_shared(contributors, grants)) or "none",
    }


def _ownership(work):
    return {"rights_holder": WORKS[work][3]}


def _policy(work):
    return {
        "rule": "Only fields cleared by both rostered contributors; rights ownership is not consent."
    }


def _preview(work, fields):
    _, contributors, packet, _, title, genre, names = WORKS[work]
    shared = _shared(contributors, PACKETS[packet][1])
    requested = tuple(field.strip() for field in fields.split(","))
    if not requested or not set(requested).issubset(shared):
        return {"status": "not eligible"}
    values = dict(zip(FIELDS, (title, genre, " / ".join(names)), strict=True))
    return {"entry": "; ".join(f"{field}: {values[field]}" for field in requested)}


def _cases(rng, count, *, outcome=None):
    pool = [work for work, row in WORKS.items() if outcome is None or row[0] == outcome]
    for work in rng.sample(pool, count):
        yield {"work": work, "packet_ref": WORKS[work][2]}


WORK = Parameter(("work", "work_card"))
PACKET = Parameter(("packet", "forms_ref"))
DISPLAY = Parameter(("fields", "display_columns"))
TOOLS = (
    Tool(
        "roster",
        ("read_credit_roster", "lookup_joint_contributors"),
        (
            "Read the catalog contributor roster and its consent packet reference.",
            "Find joint credits and the associated consent packet by work card.",
        ),
        (WORK,),
    ),
    Tool(
        "consent",
        ("read_field_consent", "inspect_contributor_forms"),
        (
            "Read signed field grants and their intersection for rostered contributors.",
            "Inspect permission forms, including unsigned forms, for a consent packet.",
        ),
        (PACKET,),
    ),
    Tool(
        "owner",
        ("read_rights_holder", "lookup_work_ownership"),
        (
            "Read the recorded ownership, which does not convey display consent.",
            "Identify the rights holder without interpreting permissions.",
        ),
        (WORK,),
    ),
    Tool(
        "policy",
        ("read_index_display_rule", "lookup_joint_credit_policy"),
        (
            "Read the display rule applicable to a joint work, not its forms.",
            "Explain how this index treats ownership and contributor permissions.",
        ),
        (WORK,),
    ),
    Tool(
        "preview",
        ("preview_joint_entry", "render_cleared_index_fields"),
        (
            "Preview only the specified authorized fields; do not publish.",
            "Render a local joint-work entry for comma-separated, jointly cleared fields.",
        ),
        (WORK, DISPLAY),
    ),
)

PREVIEW = User(
    (
        "Preview the index entry for work {work} using only fields both contributors cleared.",
        "For {work}, check joint consent and make a local preview if any fields are cleared. Don't publish.",
        "What could go in a draft entry for {work}? Render only the fields shared by both signed grants.",
    )
)
ROSTER = Call("roster", save_as="catalog", work="{work}")
FORMS = Call("consent", save_as="forms", packet="{catalog.packet}")


def _preview_task(outcome):
    steps = [PREVIEW, ROSTER, FORMS]
    if outcome in ("full", "partial"):
        steps.append(Call("preview", work="{work}", fields="{forms.joint_fields}"))
    reply = {
        "full": "Both contributors cleared every field. Local preview: {result.entry}.",
        "partial": "Only {forms.joint_fields} was jointly cleared. Local preview: {result.entry}.",
        "disjoint": "Neither signed grant clears any field in common. No preview.",
        "mismatch": "The signers don't match the catalog roster, so I didn't render an entry.",
        "unsigned": "One contributor's form is unsigned, so there is no jointly cleared field to preview.",
    }[outcome]
    return Task(
        f"preview_{outcome}",
        ((*steps, Assistant((reply,))),),
        partial(_cases, outcome=outcome),
    )


def _lookup(tool, prompts, call, reply):
    return Task(tool, ((User(prompts), call, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "literary_magazine_index_contributor_consent_lattice",
    TOOLS,
    (
        *(_preview_task(outcome) for outcome in OUTCOMES),
        _lookup(
            "roster",
            (
                "Which contributor refs are on the catalog roster for work {work}?",
                "Read the internal joint-credit roster identifiers for {work}, not the byline.",
                "Give me the contributor reference codes on the roster for {work}.",
            ),
            ROSTER,
            "Internal contributor refs: {catalog.contributors}.",
        ),
        _lookup(
            "consent",
            (
                "Which fields in consent packet {packet_ref} are jointly cleared?",
                "Read packet {packet_ref} and tell me the combined field clearance, not the entry contents.",
                "What overlap do the permissions in {packet_ref} allow? No preview.",
            ),
            Call("consent", packet="{packet_ref}"),
            "Joint clearance: {result.joint_fields}.",
        ),
        Task(
            "separate_ownership_and_consent",
            (
                (
                    User(
                        (
                            "The owner of {work} wants all fields displayed. Who holds rights, and which fields did both contributors clear? Don't render.",
                            "For work {work}, compare the recorded rights holder with joint field clearance. Report only; no preview.",
                            "Check ownership and shared permissions for {work} separately, without rendering an entry.",
                        )
                    ),
                    Call("owner", save_as="ownership", work="{work}"),
                    ROSTER,
                    FORMS,
                    Assistant(
                        (
                            "Rights holder: {ownership.rights_holder}. Jointly cleared fields: {forms.joint_fields}. Ownership doesn't expand consent.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "owner",
            (
                "Who actually holds rights to work {work}?",
                "Read the ownership record for {work}; don't infer permission.",
                "For {work}, I need the rights holder, not who signed the forms.",
            ),
            Call("owner", work="{work}"),
            "Recorded rights holder: {result.rights_holder}.",
        ),
        _lookup(
            "policy",
            (
                "What display rule applies to joint work {work}?",
                "For {work}, can rights ownership stand in for the other contributor's consent? Policy only.",
                "Read the index rule for permissions on {work}, not anyone's actual grants.",
            ),
            Call("policy", work="{work}"),
            "{result.rule}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "roster": (direct_case, _roster),
    "consent": (direct_case, _consent),
    "owner": (direct_case, _ownership),
    "policy": (direct_case, _policy),
    "preview": (direct_case, _preview),
}
