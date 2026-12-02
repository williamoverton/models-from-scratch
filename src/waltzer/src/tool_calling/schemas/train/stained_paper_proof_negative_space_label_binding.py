"""Resolve exhibit labels from exact leader ends, legend entries, and region geometry."""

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


def _records():
    rng = Random(25146)
    states = [
        state
        for state in ("void", "piece", "fork", "different", "open")
        for _ in range(180)
    ]
    ids = iter(rng.sample(range(1000, 9999), 6 * len(states)))
    rng.shuffle(states)
    for state in states:
        proof, leader, legend, region_a, region_b, region_c = (
            str(next(ids)) for _ in range(6)
        )
        label = rng.choice(
            ("Lantern", "Sounding", "Harbor", "Afterlight", "Drift", "Eddy")
        )
        color = rng.choice(("amber", "indigo", "rose", "ochre", "jade"))
        if state == "piece":
            endpoint, target, meaning = region_b, region_b, "colored piece"
        else:
            endpoint = (
                f"{region_a} or {region_c}"
                if state == "fork"
                else region_c
                if state == "different"
                else region_a
            )
            target, meaning = region_a, "intentional void"
        geometry = {
            region_a: "open gap" if state == "open" else "enclosed empty space",
            region_b: f"{color} paper",
            region_c: rng.choice(
                ("enclosed empty space", "open gap", "uncolored paper")
            ),
        }
        saved = rng.choice(("unbound", region_b, region_c))
        yield (
            proof,
            (state, label, leader, legend, endpoint, target, meaning, geometry, saved),
        )


_PROOFS = dict(_records())
_LEGENDS = {row[3]: row for row in _PROOFS.values()}


def _leader(proof, label):
    _, exact, leader, legend, endpoint, *_ = _PROOFS[proof]
    if label != exact:
        return {"status": "no exact label"}
    return {"trace": leader, "tip": endpoint, "legend": legend}


def _legend(entry, label):
    _, exact, _, _, _, target, meaning, *_ = _LEGENDS[entry]
    if label != exact:
        return {"status": "no exact label"}
    return {"region": target, "meaning": meaning}


def _region(proof, region):
    return {"observation": _PROOFS[proof][7][region]}


def _binding(proof, label):
    row = _PROOFS[proof]
    return {"saved": row[8]} if label == row[1] else {"status": "no exact label"}


def _bind(proof, label, region, trace, entry):
    _, exact, leader, legend, endpoint, target, meaning, geometry, _ = _PROOFS[proof]
    if (label, region, trace, entry) != (
        exact,
        target,
        leader,
        legend,
    ) or endpoint != target:
        return {"status": "rejected"}
    surface = geometry[target]
    valid = (
        surface == "enclosed empty space"
        if meaning == "intentional void"
        else surface.endswith(" paper") and surface != "uncolored paper"
    )
    return {"status": "bound" if valid else "rejected"}


def _cases(rng, count, *, state=None):
    keys = [proof for proof, row in _PROOFS.items() if state is None or row[0] == state]
    for proof in rng.sample(keys, count):
        _, label, _, legend, _, _, _, geometry, _ = _PROOFS[proof]
        yield {
            "proof": proof,
            "label": label,
            "entry": legend,
            "region": rng.choice(tuple(geometry)),
        }


PROOF = Parameter(("proof", "sheet"))
LABEL = Parameter(("label", "exact_caption"))
REGION = Parameter(("region", "mapped_area"))
ENTRY = Parameter(("entry", "legend_ref"))
LEADER = Call("leader", proof="{proof}", label="{label}", save_as="line")
LEGEND = Call("legend", entry="{line.legend}", label="{label}", save_as="key")
REGION_CHECK = Call("region", proof="{proof}", region="{key.region}", save_as="area")
BIND = Call(
    "bind",
    proof="{proof}",
    label="{label}",
    region="{key.region}",
    trace="{line.trace}",
    entry="{line.legend}",
)
RESOLVE = User(
    (
        'For {proof}, bind "{label}" only if the exact leader tip and legend agree and the stated region type checks out. Leave it alone otherwise.',
        'Resolve "{label}" on {proof}. Check its traced end against the exact legend and inspect the area before saving a match; skip any uncertain binding.',
        'Save the binding of "{label}" on {proof} if the leader and legend identify the same region and it matches the legend type. Preserve the existing binding otherwise.',
    )
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("leader", _leader),
        ("legend", _legend),
        ("region", _region),
        ("binding", _binding),
        ("bind", _bind),
    )
}
SCHEMA = Schema(
    "stained_paper_proof_negative_space_label_binding",
    (
        Tool(
            "leader",
            ("trace_label_tip", "leader_endpoint"),
            (
                "Read exact leader tips and the matching legend reference.",
                "Locate the end of an exhibit label's leader line.",
            ),
            (PROOF, LABEL),
        ),
        Tool(
            "legend",
            ("read_exact_legend", "lookup_label_key"),
            (
                "Read the named label's exact legend entry.",
                "Retrieve the region and meaning stated in the legend.",
            ),
            (ENTRY, LABEL),
        ),
        Tool(
            "region",
            ("inspect_region_surface", "read_area_geometry"),
            (
                "Observe paper or open/enclosed space in one proof region.",
                "Check the material and enclosure of a mapped area.",
            ),
            (PROOF, REGION),
        ),
        Tool(
            "binding",
            ("read_saved_binding", "current_label_target"),
            (
                "Read the saved label target without validating it.",
                "Look up current label metadata.",
            ),
            (PROOF, LABEL),
        ),
        Tool(
            "bind",
            ("save_label_target", "bind_exhibit_caption"),
            (
                "Save a binding backed by the exact leader, legend, and region observation.",
                "Set label metadata when the references agree.",
            ),
            (PROOF, LABEL, REGION, Parameter(("trace", "leader_ref")), ENTRY),
        ),
    ),
    tuple(
        Task(
            f"resolve_{state}",
            ((RESOLVE, LEADER, LEGEND, *calls, Assistant((answer,))),),
            partial(_cases, state=state),
        )
        for state, calls, answer in (
            (
                "void",
                (REGION_CHECK, BIND),
                'Bound "{label}" to {key.region}, the intentionally empty enclosed space.',
            ),
            (
                "piece",
                (REGION_CHECK, BIND),
                'Bound "{label}" to {key.region}, the piece of {area.observation}.',
            ),
            (
                "fork",
                (),
                "The tip could be {line.tip}. The legend naming {key.region} doesn't resolve the traced fork. I left the binding unchanged.",
            ),
            (
                "different",
                (),
                "The leader ends at {line.tip}, but the legend names {key.region}. I left the binding unchanged.",
            ),
            (
                "open",
                (REGION_CHECK,),
                "Both records point to {key.region}, but it is an {area.observation}, not an enclosed void. I didn't bind it.",
            ),
        )
    )
    + (
        Task(
            "legend_only",
            (
                (
                    User(
                        (
                            'What exactly does legend {entry} say for "{label}"?',
                            'Read the entry for "{label}" in {entry}; no need to trace the leader.',
                            'In legend {entry}, which region and type does "{label}" denote?',
                        )
                    ),
                    Call("legend", entry="{entry}", label="{label}"),
                    Assistant(("The legend names {result.region}: {result.meaning}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "region_only",
            (
                (
                    User(
                        (
                            "Inspect region {region} on {proof}. Is it paper or empty space?",
                            "What does the surface inspection show for {proof}, area {region}?",
                            "Check geometry, not the labels: what occupies area {region} on {proof}?",
                        )
                    ),
                    Call("region", proof="{proof}", region="{region}"),
                    Assistant(("Region {region}: {result.observation}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "saved_binding",
            (
                (
                    User(
                        (
                            'What is the current binding for "{label}" on {proof}?',
                            'Read back the saved target of "{label}" in {proof}, without rechecking the proof.',
                            'On {proof}, show the metadata already filed for "{label}"; no edits.',
                        )
                    ),
                    Call("binding", proof="{proof}", label="{label}"),
                    Assistant(("Saved target: {result.saved}.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
