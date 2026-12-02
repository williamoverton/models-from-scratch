"""Read compost-site intake records and simulate administrative log changes."""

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


_MATERIALS = ("dry leaves", "coffee grounds", "plain cardboard", "paper cups")
_SITES = {
    "Larch Yard": (45, frozenset(("dry leaves", "coffee grounds"))),
    "Moss Lot": (0, frozenset(("dry leaves", "plain cardboard"))),
    "Fern Gate": (18, frozenset(("dry leaves", "coffee grounds", "plain cardboard"))),
}
_RECEIPTS = {
    "LY-29": ("R81", "Larch Yard", "dry leaves", "20"),
    "ML-36": ("R54", "Moss Lot", "plain cardboard", "10"),
    "FG-51": ("R67", "Fern Gate", "coffee grounds", "5"),
    "FG-74": ("R92", "Fern Gate", "dry leaves", "15"),
}
_ROWS = {
    row: (site, material, liters) for row, site, material, liters in _RECEIPTS.values()
}


def _loads(rng, count):
    """Sample overlapping inputs for rule, capacity, and check-in requests."""
    for _ in range(count):
        yield {
            "site": rng.choice(tuple(_SITES)),
            "material": rng.choice(_MATERIALS),
            "liters": rng.choice(("5", "10", "15", "20", "40", "50")),
        }


def _receipts(rng, count):
    """Sample archived intake receipts and independently proposed amounts."""
    for _ in range(count):
        yield {
            "receipt": rng.choice(tuple(_RECEIPTS)),
            "liters": rng.choice(("5", "10", "15", "20", "25", "30")),
        }


def _rows(rng, count):
    """Sample cases where the operator already knows the ledger row."""
    for _ in range(count):
        yield {
            "row": rng.choice(tuple(_ROWS)),
            "liters": rng.choice(("5", "10", "15", "20", "25", "30")),
        }


def _rules(site, material):
    """Read the intake list without checking capacity."""
    return (
        "listed for intake" if material in _SITES[site][1] else "not listed for intake"
    )


def _capacity(site):
    """Read the site's remaining capacity in liters."""
    return f"{_SITES[site][0]} L remaining"


def _receipt(receipt):
    """Read an archived receipt and identify its internal ledger row."""
    row, site, material, liters = _RECEIPTS[receipt]
    return {"row": row, "site": site, "material": material, "liters": liters}


def _deposit(site, material, liters):
    """Simulate check-in against listed materials and remaining capacity."""
    available, materials = _SITES[site]
    if material not in materials:
        return f"Not logged: {material} is not listed for intake at {site}."
    if int(liters) > available:
        return f"Not logged: {site} has only {available} L remaining."
    return f"Logged {liters} L of {material} at {site}."


def _amend(row, liters):
    """Simulate replacing an existing row's recorded volume, not adding intake."""
    _, _, previous = _ROWS[row]
    if previous == liters:
        return f"Ledger row {row} already says {liters} L; no change made."
    return f"Ledger row {row} corrected from {previous} L to {liters} L."


_SITE = Parameter(("site", "yard", "location"))
_MATERIAL = Parameter(("material", "category", "load_type"))
_LITERS = Parameter(("liters", "volume_l", "amount_l"))
_RECEIPT = Parameter(("receipt", "ticket", "intake_ref"))
_ROW = Parameter(("row", "entry_key", "ledger_id"))

SCHEMA = Schema(
    id="compost_site_operations",
    tools=(
        Tool(
            "rules",
            ("read_intake_rule", "find_material_policy", "lookup_accepted_material"),
            (
                "Check the site's published material list.",
                "Read the rule for a material at a site.",
                "Report whether the intake list names a material.",
            ),
            (_SITE, _MATERIAL),
        ),
        Tool(
            "capacity",
            ("read_spare_volume", "report_open_capacity", "lookup_yard_space"),
            (
                "Read remaining site capacity in liters.",
                "Show unused intake space at a site.",
                "Fetch the site's available volume without logging intake.",
            ),
            (_SITE,),
        ),
        Tool(
            "receipt",
            ("read_deposit_receipt", "find_intake_entry", "get_receipt_details"),
            (
                "Read the archived deposit ledger by receipt code.",
                "Find the row and amount for an archived intake receipt.",
                "Retrieve recorded intake details from a receipt on file.",
            ),
            (_RECEIPT,),
        ),
        Tool(
            "deposit",
            ("check_in_load", "log_compost_deposit", "register_intake_volume"),
            (
                "Log a new qualifying deposit in liters and confirm the check-in.",
                "Record permitted intake when space allows.",
                "Enter a new load against site rules and capacity.",
            ),
            (_SITE, _MATERIAL, _LITERS),
        ),
        Tool(
            "amend",
            ("correct_ledger_volume", "edit_intake_amount", "replace_recorded_liters"),
            (
                "Correct an existing row's volume in liters.",
                "Replace the amount on a ledger row.",
                "Amend recorded liters without creating a new deposit.",
            ),
            (_ROW, _LITERS),
        ),
    ),
    tasks=(
        Task(
            "material_rule",
            (
                (
                    User(
                        (
                            "Is {material} on the intake list at {site}?",
                            "I'm updating the signs. Does {site} list {material} in its rules?",
                            "What does the posted notice at {site} say about taking {material}?",
                        )
                    ),
                    Call("rules", site="{site}", material="{material}"),
                    Assistant(("At {site}, {material} is {result}.",)),
                ),
            ),
            _loads,
        ),
        Task(
            "open_volume",
            (
                (
                    User(
                        (
                            "How many liters of intake space are left at {site}?",
                            "What's the current headroom at {site}? I don't need the material list.",
                            "I might bring a load to {site}. How much room is there in liters?",
                        )
                    ),
                    Call("capacity", site="{site}"),
                    Assistant(("{site}: {result}.",)),
                ),
            ),
            _loads,
        ),
        Task(
            "existing_deposit",
            (
                (
                    User(
                        (
                            "What was recorded for deposit receipt {receipt}?",
                            "I have ticket {receipt}. What material and volume did the yard log?",
                            "Read back the intake on {receipt}; don't change it.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "{receipt}: {result.liters} L of {result.material} at {result.site}.",
                        )
                    ),
                ),
            ),
            _receipts,
        ),
        Task(
            "new_deposit",
            (
                (
                    User(
                        (
                            "Check in {liters} L of {material} at {site}, if they can take it.",
                            "I'm at {site} with {liters} L of {material}. Add the load to today's log if accepted.",
                            "Please log a new delivery of {liters} L of {material} for {site} if there's room and it's listed.",
                        )
                    ),
                    Call(
                        "deposit",
                        site="{site}",
                        material="{material}",
                        liters="{liters}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            _loads,
        ),
        Task(
            "correct_known_row",
            (
                (
                    User(
                        (
                            "The right volume for ledger row {row} is {liters} L. Please fix it.",
                            "Replace the amount on {row} with {liters} L; don't add a deposit.",
                            "Update intake row {row} to show {liters} L.",
                        )
                    ),
                    Call("amend", row="{row}", liters="{liters}"),
                    Assistant(("{result}",)),
                ),
            ),
            _rows,
        ),
        Task(
            "correct_by_receipt",
            (
                (
                    User(
                        (
                            "Find the entry behind receipt {receipt} and change its volume to {liters} L.",
                            "Ticket {receipt} has a typo: the deposit was {liters} L. Fix the corresponding row.",
                            "I have the receipt, {receipt}, but not the ledger row. Set its recorded amount to {liters} L.",
                        )
                    ),
                    Call("receipt", save_as="entry", receipt="{receipt}"),
                    Call("amend", row="{entry.row}", liters="{liters}"),
                    Assistant(("{result}",)),
                ),
            ),
            _receipts,
        ),
        Task(
            "ask_corrected_volume",
            (
                (
                    User(
                        (
                            "The volume on receipt {receipt} looks wrong. What's in the log, and what do you need to fix it?",
                            "I think receipt {receipt} has the wrong amount. Pull up the entry before we change anything.",
                            "Can you pull the recorded volume on {receipt}? It needs a correction, but I haven't measured it again.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        (
                            "{receipt} lists {result.liters} L. What volume should replace it? Nothing was changed.",
                        )
                    ),
                ),
            ),
            _receipts,
        ),
    ),
)

SIMULATIONS = {
    "rules": (direct_case, _rules),
    "capacity": (direct_case, _capacity),
    "receipt": (direct_case, _receipt),
    "deposit": (direct_case, _deposit),
    "amend": (direct_case, _amend),
}
