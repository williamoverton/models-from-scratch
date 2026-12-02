"""Compare mock trial evidence with a bookmark without authorizing treatment."""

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


PAPERS = (
    "cotton rag",
    "recycled kraft",
    "linen stock",
    "vellum paper",
    "wood pulp",
    "bamboo paper",
    "hemp stock",
)
LAYERS = (
    "uncoated edge",
    "watercolor wash",
    "graphite face",
    "foil band",
    "printed face",
    "surface sizing",
)
REVISIONS = ("rev A", "rev B", "rev C", "rev D", "rev E", "rev F")
FINDINGS = (
    "no fiber lift",
    "edge curled",
    "pigment transferred",
    "slight fiber lift",
    "no color transfer",
)
SETUPS = (
    "loose coupon",
    "clamped coupon",
    "stacked scraps",
    "flat backing",
    "isolated edge",
    "paired coupons",
)
DWELLS = ("5 s", "10 s", "15 s", "20 s", "30 s", "45 s", "60 s", "90 s")
ENDPOINTS = ("surface color", "fiber lift", "edge curl", "residue")
FIELDS = ("material", "layer", "revision")

COMPLETE_CARDS = tuple(product(PAPERS, LAYERS, REVISIONS))
PARTIAL_CARDS = (
    *product(("blank",), LAYERS, REVISIONS),
    *product(PAPERS, ("blank",), REVISIONS),
    *product(PAPERS, LAYERS, ("blank",)),
)

# Registry numbers are assigned independently of the matching fields and trial records.
_cards = COMPLETE_CARDS + PARTIAL_CARDS
_numbers = Random(57289).sample(range(10000, 99999), len(_cards))
BOOKMARK_REGISTRY = {
    f"BK-{number}": card for number, card in zip(_numbers, _cards, strict=True)
}
BOOKMARK_REFS = {card: ref for ref, card in BOOKMARK_REGISTRY.items()}


def _cases(rng, count, *, issue="compatible"):
    samples = list(product(PAPERS, LAYERS, REVISIONS, FINDINGS))
    for paper, layer, revision, finding in rng.sample(samples, count):
        target = [paper, layer, revision]
        trial = target.copy()
        if issue.endswith("_conflict"):
            index = FIELDS.index(issue.removesuffix("_conflict"))
            values = (PAPERS, LAYERS, REVISIONS)[index]
            trial[index] = rng.choice(
                tuple(value for value in values if value != target[index])
            )
        elif issue.endswith("_blank"):
            index = FIELDS.index(issue.removesuffix("_blank"))
            rng.choice((target, trial))[index] = "blank"
        yield {
            "bookmark": BOOKMARK_REFS[tuple(target)],
            "trial": "/".join((*trial, finding)),
        }


def _bookmark_cases(rng, count):
    for values in rng.sample(COMPLETE_CARDS, count):
        yield {"bookmark": BOOKMARK_REFS[values]}


def _protocol_cases(rng, count):
    for values in rng.sample(list(product(SETUPS, DWELLS, ENDPOINTS)), count):
        yield {"protocol": "/".join(values)}


def _bookmark(bookmark):
    material, layer, revision = BOOKMARK_REGISTRY[bookmark]
    return {"material": material, "layer": layer, "revision": revision}


def _trial(trial):
    material, layer, revision, finding = trial.split("/")
    return f"Mock trial {revision} on {material}, {layer}: {finding}."


def _compare(fingerprint, trial):
    actual = fingerprint.split("/")
    *recorded, finding = trial.split("/")
    differences = []
    for field, target, coupon in zip(FIELDS, actual, recorded, strict=True):
        if "blank" in (target, coupon):
            side = (
                "both rows"
                if target == coupon
                else "bookmark"
                if target == "blank"
                else "trial"
            )
            differences.append(f"{field} missing on {side}")
        elif target != coupon:
            differences.append(f"{field} differs ({target} vs {coupon})")
    if differences:
        return (
            "Applicability not established: "
            + "; ".join(differences)
            + ". Do not extrapolate to the bookmark."
        )
    return f"Material, layer and revision agree. Relevant mock finding: {finding}. Actual bookmark response was not tested."


def _protocol(protocol):
    setup, dwell, endpoint = protocol.split("/")
    return {"setup": setup, "duration": dwell, "endpoint": endpoint}


def _endpoint(endpoint):
    return {
        "surface color": "Color only; no evidence about fiber lift, curl or residue.",
        "fiber lift": "Fiber lift only; no evidence about color, curl or residue.",
        "edge curl": "Curl only; no evidence about color, fiber lift or residue.",
        "residue": "Residue only; no evidence about color, fiber lift or curl.",
    }[endpoint]


TRIAL = Parameter(("trial", "mock_trial_line"))
RELEVANCE = User(
    (
        "Is the mock trial applicable to paper bookmark {bookmark}? Look up its requirements. Trial material/layer/actual revision/finding: {trial}. Don't alter the bookmark.",
        "Check whether this mock result is relevant to bookmark {bookmark}, not permission to treat. Trial (stock/layer/revision/finding): {trial}.",
        "Compare the registered requirements for bookmark {bookmark} to the mock coupon and report limits. Mock material/layer/revision/finding: {trial}.",
    )
)


def _relevance_task(issue):
    return Task(
        issue,
        (
            (
                RELEVANCE,
                Call("bookmark", save_as="target", bookmark="{bookmark}"),
                Call(
                    "compare",
                    fingerprint="{target.material}/{target.layer}/{target.revision}",
                    trial="{trial}",
                ),
                Assistant(("{result} This does not authorize altering the bookmark.",)),
            ),
        ),
        partial(_cases, issue=issue),
    )


SCHEMA = Schema(
    id="repair_intake_reversible_trial_record",
    offer_all_tools=True,
    tools=(
        Tool(
            "bookmark",
            ("lookup_bookmark_test_requirements", "read_registered_bookmark_card"),
            (
                "Look up a bookmark reference for material, layer and required trial revision.",
                "Read the matching fields on a registered bookmark card.",
            ),
            (Parameter(("bookmark", "bookmark_ref")),),
        ),
        Tool(
            "trial",
            ("read_mock_trial", "summarize_coupon_finding"),
            (
                "Read the mock coupon record without applying it to the item.",
                "Summarize a trial revision and its actual observation.",
            ),
            (TRIAL,),
        ),
        Tool(
            "compare",
            ("check_mock_trial_applicability", "compare_coupon_to_bookmark"),
            (
                "Compare a bookmark fingerprint to the mock trial record.",
                "Check all three matching fields before qualifying the trial evidence.",
            ),
            (Parameter(("fingerprint", "item_requirements")), TRIAL),
        ),
        Tool(
            "protocol",
            ("read_mock_test_protocol", "extract_trial_observation_window"),
            (
                "Read the mock setup, observation duration and endpoint.",
                "Extract how the trial observation was bounded.",
            ),
            (Parameter(("protocol", "protocol_line")),),
        ),
        Tool(
            "endpoint",
            ("explain_endpoint_limits", "describe_observation_boundary"),
            (
                "Explain what the named trial endpoint cannot establish.",
                "List the unmeasured properties for a trial endpoint.",
            ),
            (Parameter(("endpoint", "measured_property")),),
        ),
    ),
    tasks=(
        *map(
            _relevance_task,
            (
                "compatible",
                "material_conflict",
                "layer_conflict",
                "revision_conflict",
                "material_blank",
                "layer_blank",
                "revision_blank",
            ),
        ),
        Task(
            "bookmark_only",
            (
                (
                    User(
                        (
                            "Look up the test requirements for bookmark {bookmark}. No trial comparison.",
                            "What material, layer and revision are registered for bookmark {bookmark}?",
                            "Read only the required test fields on the card for {bookmark}.",
                        )
                    ),
                    Call("bookmark", bookmark="{bookmark}"),
                    Assistant(
                        (
                            "Required test: {result.material}, {result.layer}, {result.revision}.",
                        )
                    ),
                ),
            ),
            _bookmark_cases,
        ),
        Task(
            "trial_only",
            (
                (
                    User(
                        (
                            "What happened on this mock coupon? Material/layer/revision/finding: {trial}.",
                            "Summarize the trial record {trial} (paper/layer/rev/finding) without applying it to an item.",
                            "Read the mock-test observation only. Trial stock/layer/revision/finding: {trial}.",
                        )
                    ),
                    Call("trial", trial="{trial}"),
                    Assistant(("{result} This describes the coupon only.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "measurement_limit",
            (
                (
                    User(
                        (
                            "Read the mock protocol (setup/duration/endpoint): {protocol}. What didn't it measure?",
                            "Report the observation window and limits from {protocol} (setup/duration/endpoint).",
                            "For the mock trial, what was checked, for how long, and what was left unmeasured? Setup/time/endpoint: {protocol}.",
                        )
                    ),
                    Call("protocol", save_as="window", protocol="{protocol}"),
                    Call("endpoint", endpoint="{window.endpoint}"),
                    Assistant(
                        (
                            "{window.setup}: {window.endpoint} observed over {window.duration}. {result}",
                        )
                    ),
                ),
            ),
            _protocol_cases,
        ),
    ),
)

SIMULATIONS = {
    "bookmark": (direct_case, _bookmark),
    "trial": (direct_case, _trial),
    "compare": (direct_case, _compare),
    "protocol": (direct_case, _protocol),
    "endpoint": (direct_case, _endpoint),
}
