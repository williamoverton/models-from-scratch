"""Read-only column minimization for hobby timetable displays."""

from itertools import combinations, product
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


def _minimum(available, clauses):
    for size in range(len(available) + 1):
        options = [
            "".join(cols)
            for cols in combinations(sorted(available), size)
            if all(set(cols).intersection(clause) for clause in clauses)
        ]
        if options:
            return options
    return []


def _compositor_capture(columns, roles, legends, arrows):
    """Transcribe the smallest proof sheets that the compositor marked legible."""
    key, full, short, note, side = roles
    smallest = []
    for switches in product((False, True), repeat=len(columns)):
        rendered = {col for col, enabled in zip(columns, switches) if enabled}
        if key not in rendered or not ({full, short} & rendered):
            continue
        if (legends and not ({full, note} & rendered)) or (
            arrows and side not in rendered
        ):
            continue
        mask = "".join(sorted(rendered))
        if not smallest or len(mask) < len(smallest[0]):
            smallest = [mask]
        elif len(mask) == len(smallest[0]):
            smallest.append(mask)
    return sorted(smallest)


def _fixtures():
    rng = Random(41011)
    panels, proofs = {}, {}
    for _ in range(720):
        panel = f"p{rng.getrandbits(40):010x}"
        proof = f"v{rng.getrandbits(40):010x}"
        key, full, short, note, side, spare = rng.sample("ABCDEFGHJKLMNPQ", 6)
        # Interpretability requirements are disjunctions; all active ones must hold.
        base = (key, full + short)
        flag = rng.choice(("plain", "dagger", "reverse", "dagger+reverse"))
        exceptions = {"dagger": full + note, "reverse": side}
        active = (
            *base,
            *(rule for condition, rule in exceptions.items() if condition in flag),
        )
        available = tuple(
            col for col in (key, full, short, note, side, spare) if rng.random() < 0.87
        )
        catalog = {
            col: label
            for col, label in zip(
                (key, full, short, note, side, spare),
                (
                    "row key",
                    "full label",
                    "short label",
                    "note key",
                    "orientation",
                    "border index",
                ),
            )
        }
        minimum = _minimum(available, active)
        # Separate compositor capture may reflect an older rule set.
        capture_flag = (
            flag if rng.random() < 0.64 else rng.choice(("plain", "dagger", "reverse"))
        )
        capture_available = (
            available
            if rng.random() < 0.84
            else tuple(c for c in available if c != key)
        )
        proofs[proof] = _compositor_capture(
            capture_available,
            (key, full, short, note, side),
            "dagger" in capture_flag,
            "reverse" in capture_flag,
        )
        panels[panel] = (
            proof,
            available,
            base,
            flag,
            exceptions,
            catalog,
            minimum,
            rng.choice(
                (
                    "no saved column selection",
                    "selection exists; authorization not recorded",
                )
            ),
        )
    return panels, proofs


PANELS, PROOFS = _fixtures()


def _show(options):
    return ", ".join(options) if options else "no feasible layout"


def _rules(panel):
    proof, available, base, flag, exceptions, *_ = PANELS[panel]
    return {
        "present": "".join(sorted(available)),
        "all_of": " / ".join(base),
        "flags": flag,
        "if_flag": exceptions,
        "proof": proof,
    }


def _preview(proof):
    return {"printed_minima": _show(PROOFS[proof])}


def _columns(panel):
    _, available, _, _, _, catalog, *_ = PANELS[panel]
    return {"columns": ", ".join(f"{col}={catalog[col]}" for col in sorted(available))}


def _exceptions(panel):
    _, _, _, flags, exceptions, *_ = PANELS[panel]
    return {
        "flags": flags,
        "conditionals": "; ".join(
            f"{flag}: keep ≥1 of {cols}" for flag, cols in exceptions.items()
        ),
    }


def _selection(panel):
    return {"state": PANELS[panel][-1]}


def _cases(rng, count):
    for panel in rng.sample(tuple(PANELS), count):
        proof, _, _, _, _, _, options, _ = PANELS[panel]
        preview = PROOFS[proof]
        if not options:
            finding = "No feasible layout: an active requirement has no present column."
        elif len(options) == 1:
            finding = f"Keep {options[0]} ({len(options[0])} columns); it is the unique minimum."
        else:
            finding = f"Tied minima at {len(options[0])} columns: {_show(options)}."
        if options == preview:
            comparison = "The compositor proof agrees."
        else:
            comparison = f"The compositor proof disagrees: it reports {_show(preview)}."
        yield {"panel": panel, "finding": finding, "comparison": comparison}


def _lookup(tool, prompts, reply):
    return Task(
        tool,
        ((User(prompts), Call(tool, panel="{panel}"), Assistant((reply,))),),
        _cases,
    )


PANEL = Parameter(("panel", "display_ref"))
SCHEMA = Schema(
    id="railway_timetable_display_column_suppression_dependency",
    offer_all_tools=True,
    tools=(
        Tool(
            "rules",
            ("read_keep_rules", "layout_constraints"),
            (
                "Read present columns, base groups (keep one from each), and flagged groups.",
                "Get the panel's mandatory choice groups, flag exceptions, and proof link.",
            ),
            (PANEL,),
        ),
        Tool(
            "preview",
            ("read_compositor_proof", "proof_minima"),
            (
                "Read minima recorded by an independent compositor capture.",
                "Read the archived proof's smallest layouts.",
            ),
            (Parameter(("proof", "capture_ref")),),
        ),
        Tool(
            "columns",
            ("display_column_index", "list_panel_columns"),
            (
                "List visible column letters and labels.",
                "Read the unsuppressed column inventory.",
            ),
            (PANEL,),
        ),
        Tool(
            "exceptions",
            ("suppression_legend", "read_conditional_groups"),
            (
                "Read flag-specific column exceptions only.",
                "Show current print flags and their conditional obligations.",
            ),
            (PANEL,),
        ),
        Tool(
            "selection",
            ("read_saved_selection_state", "selection_metadata"),
            (
                "Check saved selection and recorded authorization status.",
                "Inspect selection metadata without changing columns.",
            ),
            (PANEL,),
        ),
    ),
    tasks=(
        Task(
            "minimize",
            (
                (
                    User(
                        (
                            "Which smallest sets of columns keep {panel} interpretable? Include ties; no edits.",
                            "What can this hobby display {panel} omit under its active keep rules? Give all minima.",
                            "For {panel}, find every minimum retained set or say if none works.",
                        )
                    ),
                    Call("rules", panel="{panel}"),
                    Assistant(("{finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "check_proof",
            (
                (
                    User(
                        (
                            "Find the minimum retained columns on {panel} and check its compositor proof.",
                            "Does the linked proof for {panel} agree with the smallest legal layouts? Report ties.",
                            "Derive all valid minima for {panel}, then compare against the archived proof.",
                        )
                    ),
                    Call("rules", panel="{panel}", save_as="rules"),
                    Call("preview", proof="{rules.proof}"),
                    Assistant(("{finding} {comparison}",)),
                ),
            ),
            _cases,
        ),
        _lookup(
            "columns",
            (
                "List the columns and labels on {panel}, without deciding what to hide.",
                "What do the existing column letters stand for on {panel}?",
                "Give me the visible-column inventory of {panel}, please.",
            ),
            "{result.columns}.",
        ),
        _lookup(
            "exceptions",
            (
                "Which flag exceptions are documented for {panel}?",
                "Read just the conditional keep groups on {panel}.",
                "On {panel}, show the flags and what each would require; skip optimization.",
            ),
            "Flags: {result.flags}. {result.conditionals}.",
        ),
        _lookup(
            "selection",
            (
                "Someone said to hide 'the extras' on {panel}. I don't have approval or a list; check what's on record first.",
                "Is there a recorded selection or permission for {panel}? Don't change anything.",
                "Before anyone suppresses columns on {panel}, check the saved selection status; I can't tell you which ones to hide.",
            ),
            "{result.state}. No columns changed.",
        ),
    ),
)
SIMULATIONS = {
    "rules": (direct_case, _rules),
    "preview": (direct_case, _preview),
    "columns": (direct_case, _columns),
    "exceptions": (direct_case, _exceptions),
    "selection": (direct_case, _selection),
}
