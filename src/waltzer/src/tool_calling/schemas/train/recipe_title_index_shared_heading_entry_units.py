"""Apply volume-specific numbering conventions without splitting the shared heading."""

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


_HEADINGS = (
    "Small Cakes",
    "Cold Puddings",
    "Fruit Tarts",
    "Sweet Wafers",
    "Baked Custards",
    "Holiday Pies",
)


def _fixtures():
    rng = Random(81729)
    panels, layouts, rules, catalog = {}, {}, {}, {}
    for keys in zip(*(rng.sample(range(0x100000), 3600) for _ in range(4))):
        panel, plate, rule, receipt = (f"{key:05x}" for key in keys)
        heading, wrong_heading = rng.sample(_HEADINGS, 2)
        first = rng.randint(1, 140)
        second = first + 1
        panels[panel] = {
            "heading": heading,
            "first": str(first),
            "second": str(second),
            "plate": plate,
            "receipt": receipt,
        }
        mark = rng.choices(("flush", "stepped", "illegible"), (4, 4, 2))[0]
        layouts[plate] = {"indent": mark, "rule": rule}
        modes = rng.sample(("split", "combine"), 2)
        rules[rule] = dict(zip(("flush", "stepped"), modes))
        if mark in rules[rule]:
            mode = rules[rule][mark]
            # The catalog snapshot may group the right numbers incorrectly or carry the wrong rubric.
            observed_heading, observed_mode = rng.choices(
                (
                    (heading, mode),
                    (wrong_heading, mode),
                    (heading, modes[1 - modes.index(mode)]),
                ),
                (6, 2, 2),
            )[0]
            catalog[receipt] = {
                "heading": observed_heading,
                "units": _units(first, second, observed_mode),
            }
    return panels, layouts, rules, catalog


def _units(first, second, mode):
    return f"{first} | {second}" if mode == "split" else f"{first}+{second}"


_PANELS, _LAYOUTS, _RULES, _CATALOG = _fixtures()


def _read_panel(panel):
    return {key: value for key, value in _PANELS[panel].items() if key != "receipt"}


def _inspect_layout(plate):
    return _LAYOUTS[plate]


def _read_rule(rule, indent):
    return {"mode": _RULES[rule].get(indent, "undetermined")}


def _file_units(panel, mode):
    row = _PANELS[panel]
    layout = _LAYOUTS[row["plate"]]
    if _RULES[layout["rule"]].get(layout["indent"]) != mode:
        raise ValueError("Grouping is not established by the layout and volume rule")
    return {"receipt": row["receipt"]}


def _read_catalog(receipt):
    return _CATALOG[receipt]


def _cases(rng, count, intent):
    candidates = []
    for panel, row in _PANELS.items():
        plate, receipt = row["plate"], row["receipt"]
        layout = _LAYOUTS[plate]
        rule = layout["rule"]
        mode = _RULES[rule].get(layout["indent"])
        observed = _CATALOG.get(receipt)
        if intent in ("panel", "plate", "rule") or (intent == "catalog" and observed):
            candidates.append(
                {
                    "panel": panel,
                    "plate": plate,
                    "rule": rule,
                    "indent": layout["indent"],
                    "receipt": receipt,
                }
            )
            continue
        if observed is None:
            outcome = "hold"
        elif observed["heading"] != row["heading"]:
            outcome = "heading-drift"
        elif observed["units"] != _units(row["first"], row["second"], mode):
            outcome = f"group-drift-{mode}"
        else:
            outcome = f"verified-{mode}"
        if intent == outcome:
            candidates.append({"panel": panel})
    yield from rng.sample(candidates, count)


_REQUEST = User(
    (
        "Index the numbers on {panel} separately or together as the volume's indent rule directs. Keep the shared heading; verify the actual grouping and heading. Don't file if the indent is unclear.",
        "For {panel}, apply the local numbering convention only if the indent is legible. Preserve the shared rubric and read back both grouping and rubric.",
        "Check {panel}'s indent and the volume rule. File distinct entries or a combined unit only if established, under the same heading. Verify both after filing.",
    )
)
_PANEL = Call("panel", panel="{panel}", save_as="source")
_LAYOUT = Call("layout", plate="{source.plate}", save_as="layout")
_RULE = Call(
    "rule", rule="{layout.rule}", indent="{layout.indent}", save_as="convention"
)
_FILE = Call("file", panel="{panel}", mode="{convention.mode}", save_as="filing")
_VERIFY = Call("catalog", receipt="{filing.receipt}", save_as="stored")


def _filing_task(outcome, reply):
    trace = (_REQUEST, _PANEL, _LAYOUT, _RULE, _FILE, _VERIFY, Assistant((reply,)))
    return Task(outcome, (trace,), partial(_cases, intent=outcome))


_PANEL_KEY = Parameter(("panel", "numbered_panel"))
_PLATE = Parameter(("plate", "layout_image"))
_RULE_KEY = Parameter(("rule", "convention_key"))
_RECEIPT = Parameter(("receipt", "index_ticket"))

SCHEMA = Schema(
    "recipe_title_index_shared_heading_entry_units",
    (
        Tool(
            "panel",
            ("read_numbered_panel", "transcribe_shared_rubric"),
            (
                "Read the shared rubric, both numbers and the layout key.",
                "Transcribe numbers and their heading without deciding grouping.",
            ),
            (_PANEL_KEY,),
        ),
        Tool(
            "layout",
            ("inspect_number_indent", "read_layout_plate"),
            (
                "Read the observed indent and volume rule key.",
                "Check typographic alignment on the cataloger's plate.",
            ),
            (_PLATE,),
        ),
        Tool(
            "rule",
            ("read_volume_numbering_rule", "lookup_grouping_convention"),
            (
                "Apply a volume rule to an observed indent.",
                "Look up the indexing mode for an indent under a specific rule.",
            ),
            (_RULE_KEY, Parameter(("indent", "observed_alignment"))),
        ),
        Tool(
            "file",
            ("file_index_units", "save_entry_grouping"),
            (
                "File split or combined units under the intact rubric.",
                "Save the supported grouping without changing the shared heading.",
            ),
            (_PANEL_KEY, Parameter(("mode", "grouping"))),
        ),
        Tool(
            "catalog",
            ("read_filed_units", "inspect_unit_receipt"),
            (
                "Read the stored units and heading by receipt; | separates units, + joins numbers.",
                "Retrieve actual grouping and rubric for a filing; | separates, + groups.",
            ),
            (_RECEIPT,),
        ),
    ),
    (
        Task(
            "transcribe-panel",
            (
                (
                    User(
                        (
                            "Read both numbers and the shared rubric at {panel}; don't group them.",
                            "Quote the heading and printed numbers for {panel}. No indexing.",
                            "What can you transcribe from {panel}, before interpreting indentation?",
                        )
                    ),
                    _PANEL,
                    Assistant(
                        ("{source.heading}, nos. {source.first} and {source.second}.",)
                    ),
                ),
            ),
            partial(_cases, intent="panel"),
        ),
        Task(
            "read-indent",
            (
                (
                    User(
                        (
                            "What indentation is legible on plate {plate}? Don't apply a convention.",
                            "Look at {plate} and describe its number alignment only.",
                            "Is the indent flush, stepped or unreadable on {plate}? No filing.",
                        )
                    ),
                    Call("layout", plate="{plate}"),
                    Assistant(("Indent: {result.indent}.",)),
                ),
            ),
            partial(_cases, intent="plate"),
        ),
        Task(
            "read-convention",
            (
                (
                    User(
                        (
                            "Under convention {rule}, how should an indent marked {indent} be interpreted?",
                            "Read rule card {rule} for the recorded alignment {indent}; no filing.",
                            "What does volume rule {rule} say to do with an indent marked {indent}?",
                        )
                    ),
                    Call("rule", rule="{rule}", indent="{indent}"),
                    Assistant(("Grouping for {indent}: {result.mode}.",)),
                ),
            ),
            partial(_cases, intent="rule"),
        ),
        Task(
            "read-stored-grouping",
            (
                (
                    User(
                        (
                            "What grouping and heading were actually stored under {receipt}?",
                            "Read index receipt {receipt}: I need the units and shared rubric as filed.",
                            "Check {receipt} for the catalog's actual units and title; don't change them.",
                        )
                    ),
                    Call("catalog", receipt="{receipt}"),
                    Assistant(("{result.heading}: {result.units}.",)),
                ),
            ),
            partial(_cases, intent="catalog"),
        ),
        Task(
            "illegible-indent",
            (
                (
                    _REQUEST,
                    _PANEL,
                    _LAYOUT,
                    _RULE,
                    Assistant(
                        (
                            "The numbers are visible under {source.heading}, but the indent is illegible. The rule can't establish grouping; nothing filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="hold"),
        ),
        _filing_task(
            "verified-split",
            "Verified distinct entries {stored.units} under the single heading “{stored.heading}”.",
        ),
        _filing_task(
            "verified-combine",
            "Verified one combined unit {stored.units} under the shared heading “{stored.heading}”.",
        ),
        _filing_task(
            "group-drift-split",
            "Expected separate units {source.first} | {source.second}; the catalog shows {stored.units}. The heading matches, but grouping failed verification.",
        ),
        _filing_task(
            "group-drift-combine",
            "Expected a combined unit {source.first}+{source.second}; the catalog shows {stored.units}. The heading matches, but grouping failed verification.",
        ),
        _filing_task(
            "heading-drift",
            "Grouping matches, but the catalog has “{stored.heading}” instead of the shared heading “{source.heading}”. The filing failed verification.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "panel": (direct_case, _read_panel),
    "layout": (direct_case, _inspect_layout),
    "rule": (direct_case, _read_rule),
    "file": (direct_case, _file_units),
    "catalog": (direct_case, _read_catalog),
}
