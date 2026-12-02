"""Apply teacher exemptions to an audit without placing or changing holds."""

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


def _files():
    rng = random.Random(91057)
    for ref in rng.sample(range(0x1000, 0x10000), 120):
        dot, band = rng.sample(("blue", "green", "gold", "red", "violet"), 2)
        item_cap, kit_cap = rng.randrange(1, 5), rng.randrange(1, 4)
        items, kits = rng.randrange(8, 23), rng.randrange(4, 10)
        marked_items, marked_kits = rng.randrange(7), rng.randrange(5)
        unbroken_marked = rng.randrange(marked_kits + 1)
        # This is the separate register keeper's entry, not a report from the audit.
        register = (
            items - min(item_cap, marked_items) + rng.choice((-1, 0, 0, 1)),
            kits - min(kit_cap, unbroken_marked) + rng.choice((-1, 0, 0, 1)),
        )
        yield (
            f"{ref:04x}",
            (
                (f"{rng.getrandbits(20):05x}", dot, band, item_cap, kit_cap),
                (
                    f"{rng.getrandbits(20):05x}",
                    items,
                    kits,
                    marked_items,
                    marked_kits,
                    unbroken_marked,
                ),
                register,
                rng.choice(
                    (
                        "roster unsigned",
                        "no hold request on file",
                        "teacher signed the count sheet only",
                    )
                ),
            ),
        )


FILES = dict(_files())


def _rule(shelf):
    policy, dot, band, item_cap, kit_cap = FILES[shelf][0]
    return {
        "rule": policy,
        "items": f"up to {item_cap} {dot}-dot loose items",
        "kits": f"up to {kit_cap} intact {band}-band kits",
    }


def _snapshot(shelf):
    _, dot, band, _, _ = FILES[shelf][0]
    snapshot, items, kits, marked_items, marked_kits, intact = FILES[shelf][1]
    return {
        "snapshot": snapshot,
        "stock": f"{items} loose items / {kits} kits",
        "marks": f"{marked_items} {dot}-dot items; {marked_kits} {band}-band kits ({intact} intact)",
    }


def _adjust(shelf, rule, snapshot):
    (
        (policy, _, _, item_cap, kit_cap),
        (audit, items, kits, marked_items, _, intact),
        _,
        _,
    ) = FILES[shelf]
    if (rule, snapshot) != (policy, audit):
        return {"error": "rule and snapshot must both belong to this shelf"}
    exempt_items = min(item_cap, marked_items)
    exempt_kits = min(kit_cap, intact)
    return {
        "items": items - exempt_items,
        "kits": kits - exempt_kits,
        "excluded": f"{exempt_items} items / {exempt_kits} kits",
    }


def _register(shelf):
    items, kits = FILES[shelf][2]
    return {"items": items, "kits": kits}


def _scope(shelf):
    return {"authority": "count only", "reason": FILES[shelf][3]}


def _cases(rng, count):
    keys = tuple(FILES)
    for _ in range(count):
        shelf = rng.choice(keys)
        expected = _adjust(shelf, FILES[shelf][0][0], FILES[shelf][1][0])
        register = _register(shelf)
        yield {
            "shelf": shelf,
            "items_check": "match"
            if register["items"] == expected["items"]
            else "differ",
            "kits_check": "match" if register["kits"] == expected["kits"] else "differ",
        }


SHELF = Parameter(("shelf", "shelf_ref"))
RULE = Call("rule", shelf="{shelf}", save_as="policy")
SCAN = Call("snapshot", shelf="{shelf}", save_as="audit")
ADJUST = Call(
    "adjust",
    shelf="{shelf}",
    rule="{policy.rule}",
    snapshot="{audit.snapshot}",
    save_as="count",
)
REGISTER = Call("register", shelf="{shelf}", save_as="register")
SCHEMA = Schema(
    "school_library_desk_hold_shelf_exception_register",
    (
        Tool(
            "rule",
            ("read_teacher_exemptions", "teacher_count_rule"),
            (
                "Read teacher exemption marks, caps, and rule ID.",
                "Fetch the rule for exempt loose items and intact kits.",
            ),
            (SHELF,),
        ),
        Tool(
            "snapshot",
            ("read_shelf_audit", "shelf_count_snapshot"),
            (
                "Read audit ID, raw stock, and eligible markings.",
                "Fetch observed loose items, kits, and shelf marks.",
            ),
            (SHELF,),
        ),
        Tool(
            "adjust",
            ("apply_count_exemptions", "calculate_countable_stock"),
            (
                "Compute countable stock from a shelf rule and snapshot; read-only.",
                "Apply exemption caps to the selected audit, without placing holds.",
            ),
            (
                SHELF,
                Parameter(("rule", "policy_ref")),
                Parameter(("snapshot", "audit_ref")),
            ),
        ),
        Tool(
            "register",
            ("read_shelf_register", "filed_countable_totals"),
            (
                "Read the independent countable item and kit totals.",
                "Fetch filed shelf counts after exemptions.",
            ),
            (SHELF,),
        ),
        Tool(
            "scope",
            ("read_hold_authorization", "check_count_scope"),
            (
                "Check whether any hold action is authorized.",
                "Read the shelf's authorization note; creates no holds.",
            ),
            (SHELF,),
        ),
    ),
    (
        Task(
            "reconcile",
            (
                (
                    User(
                        (
                            "For {shelf}, apply the teacher's exemptions to the audit snapshot and compare countable loose items and kits with the shelf register. No holds.",
                            "Reconcile {shelf}'s adjusted audit with its separately filed register. Compare items and kits separately; this is count-only.",
                            "Check if {shelf}'s register agrees with the audit after approved exemptions. Count a kit as one kit, not as its parts.",
                        )
                    ),
                    RULE,
                    SCAN,
                    ADJUST,
                    REGISTER,
                    Assistant(
                        (
                            "Excluded {count.excluded}. Audit vs register: items {count.items}/{register.items} ({items_check}); kits {count.kits}/{register.kits} ({kits_check}). No holds placed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_only",
            (
                (
                    User(
                        (
                            "What does the raw snapshot for {shelf} say before exemptions? Include the markings.",
                            "Show {shelf}'s observed loose items and kits, with the tags and intact-kit count.",
                            "Read the recorded shelf audit for {shelf}; don't adjust the counts.",
                        )
                    ),
                    SCAN,
                    Assistant(("Observed {audit.stock}. Marks: {audit.marks}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "Which units can be exempted from {shelf}'s count under the teacher's rule?",
                            "Read the teacher's counting limits for {shelf}, not the counts on the shelf.",
                            "What marks and caps qualify at {shelf}? Keep loose-item and kit rules separate.",
                        )
                    ),
                    RULE,
                    Assistant(
                        (
                            "Exempt {policy.items} and {policy.kits}. Those are separate caps.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "register_only",
            (
                (
                    User(
                        (
                            "What countable totals are already filed in the register for {shelf}?",
                            "Read {shelf}'s registered loose-item and kit counts. No new audit.",
                            "Give me the recorded post-exemption totals for {shelf} as filed, not a calculation.",
                        )
                    ),
                    REGISTER,
                    Assistant(
                        (
                            "The register lists {register.items} loose items and {register.kits} kits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "hold_scope",
            (
                (
                    User(
                        (
                            "Check whether the paperwork for {shelf} authorizes placing a hold. Don't act on it without approval.",
                            "Does {shelf}'s count sheet also give permission to place a hold, or is it count-only?",
                            "Before anyone places a hold from the paperwork for {shelf}, see what authority is actually filed.",
                        )
                    ),
                    Call("scope", shelf="{shelf}"),
                    Assistant(
                        (
                            "No hold placed. The authorization is {result.authority}: {result.reason}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rule": (direct_case, _rule),
    "snapshot": (direct_case, _snapshot),
    "adjust": (direct_case, _adjust),
    "register": (direct_case, _register),
    "scope": (direct_case, _scope),
}
