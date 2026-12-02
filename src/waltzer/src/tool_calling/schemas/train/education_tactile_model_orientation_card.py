"""Write orientation cards only when a tactile reference is unambiguous."""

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


EDGES = ("north", "east", "south", "west")
MARKS = ("crescent notch", "raised dot", "ribbed tab", "square recess")


def _records():
    rng = Random(50126)
    for index, number in enumerate(rng.sample(range(10000, 99999), 900)):
        feature = rng.choice(MARKS)
        edges = tuple(rng.sample(EDGES, index % 3))
        prior_card = rng.choice((*EDGES, "not filed"))
        yield f"T{number}", (feature, edges, prior_card)


MODELS = dict(_records())


def _key(model):
    return {"front_marker": MODELS[model][0], "rule": "one occurrence identifies front"}


def _survey(model, feature):
    expected, edges, _ = MODELS[model]
    found = edges if feature == expected else ()
    return {"edges": " and ".join(found) or "none", "occurrences": len(found)}


def _card(model):
    return {"filed_front": MODELS[model][2]}


def _save(model, front_edge):
    _, edges, _ = MODELS[model]
    status = (
        "card saved"
        if edges == (front_edge,)
        else "no card saved: edge not uniquely supported"
    )
    return {"status": status}


def _compare(model, marked_front):
    filed = MODELS[model][2]
    if filed == "not filed":
        status = "no card to compare"
    else:
        status = "agrees" if filed == marked_front else "disagrees"
    return {"filed_front": filed, "comparison": status}


def _cases(rng, count, occurrences=None):
    candidates = [
        model
        for model, (_, edges, _) in MODELS.items()
        if occurrences is None or len(edges) == occurrences
    ]
    for model in rng.sample(candidates, count):
        feature, edges, _ = MODELS[model]
        yield {
            "model": model,
            "feature": rng.choice((feature, feature, feature, *MARKS)),
            "marked_front": rng.choice((*edges, *EDGES)),
        }


def _clear(rng, count):
    return _cases(rng, count, 1)


def _ambiguous(rng, count):
    return _cases(rng, count, 2)


def _missing(rng, count):
    return _cases(rng, count, 0)


MODEL = Parameter(("model", "model_ref"))
FEATURE = Parameter(("feature", "tactile_mark"))
KEY = Call("key", save_as="key", model="{model}")
SURVEY = Call("survey", save_as="survey", model="{model}", feature="{key.front_marker}")
ORIENT = User(
    (
        "Use the orientation key and tactile survey for {model}. Save a front-edge card only if the key's marker occurs once. Don't move or alter the model.",
        "Make a front-edge note for {model} if the keyed feature uniquely identifies an edge. Leave the actual model alone.",
        "For {model}, check the official front marker against the survey. File a card only for a unique match; no physical changes.",
    )
)

SCHEMA = Schema(
    "education_tactile_model_orientation_card",
    (
        Tool(
            "key",
            ("read_orientation_key", "front_marker_rule"),
            (
                "Get the tactile feature designated to identify the front.",
                "Read the model-specific rule for the front reference.",
            ),
            (MODEL,),
        ),
        Tool(
            "survey",
            ("find_tactile_mark", "survey_model_edges"),
            (
                "Locate a named feature in a recorded tactile edge survey.",
                "Read where and how often a given mark was observed.",
            ),
            (MODEL, FEATURE),
        ),
        Tool(
            "card",
            ("read_orientation_card", "filed_model_front"),
            (
                "Read the edge already written on the model's card.",
                "Look up the filed front without checking or changing it.",
            ),
            (MODEL,),
        ),
        Tool(
            "save",
            ("save_orientation_card", "record_model_front"),
            (
                "Save a uniquely supported front edge; do not touch the model.",
                "File a front-edge entry backed by the tactile record.",
            ),
            (MODEL, Parameter(("front_edge", "tray_edge"))),
        ),
        Tool(
            "compare",
            ("compare_front_witness", "reconcile_orientation_card"),
            (
                "Compare a separate witness reading with the filed front edge.",
                "Check whether an independently reported front agrees with the card.",
            ),
            (MODEL, Parameter(("marked_front", "witness_edge"))),
        ),
    ),
    (
        Task(
            "key_lookup",
            (
                (
                    User(
                        (
                            "Which mark does the orientation key call front on {model}?",
                            "Look up the designated front marker for {model}, no card update.",
                            "What feature should identify the front of {model} according to the key?",
                        )
                    ),
                    KEY,
                    Assistant(
                        (
                            "The key uses the {key.front_marker}; it has to occur on just one edge.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "survey_mark",
            (
                (
                    User(
                        (
                            "How many edges of {model} have a {feature}, and where?",
                            "Find the {feature} in the tactile observations for {model}; don't infer which edge is front.",
                            "For {model}, tell me every surveyed edge with the {feature}.",
                        )
                    ),
                    Call("survey", model="{model}", feature="{feature}"),
                    Assistant(
                        (
                            "The surveyed edges are {result.edges} ({result.occurrences} occurrences).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_card",
            (
                (
                    User(
                        (
                            "What edge is written on {model}'s current orientation card?",
                            "Just read the filed front for {model}. Don't resurvey it.",
                            "Show me the card entry already on file for {model}.",
                        )
                    ),
                    Call("card", model="{model}"),
                    Assistant(("Filed front for {model}: {result.filed_front}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "save_unique_front",
            (
                (
                    ORIENT,
                    KEY,
                    SURVEY,
                    Call("save", model="{model}", front_edge="{survey.edges}"),
                    Assistant(
                        (
                            "The {key.front_marker} was unique to the {survey.edges} edge. Orientation {result.status}; nothing moved.",
                        )
                    ),
                ),
            ),
            _clear,
        ),
        Task(
            "hold_ambiguous_front",
            (
                (
                    ORIENT,
                    KEY,
                    SURVEY,
                    Assistant(
                        (
                            "The {key.front_marker} is on {survey.edges}. Neither is uniquely supported, so I left the card and model unchanged.",
                        )
                    ),
                ),
            ),
            _ambiguous,
        ),
        Task(
            "hold_missing_front",
            (
                (
                    ORIENT,
                    KEY,
                    SURVEY,
                    Assistant(
                        (
                            "The survey found no {key.front_marker} on any edge. I left the card and model unchanged.",
                        )
                    ),
                ),
            ),
            _missing,
        ),
        Task(
            "check_witness",
            (
                (
                    User(
                        (
                            "My separate orientation sketch for {model} marks {marked_front} as front. Does the filed card agree?",
                            "Compare the card for {model} with the observer who marked the {marked_front} edge as front.",
                            "The independent check says {marked_front} is front on {model}. Compare with the card but don't rewrite it.",
                        )
                    ),
                    Call("compare", model="{model}", marked_front="{marked_front}"),
                    Assistant(
                        (
                            "Filed front: {result.filed_front}. Witness comparison: {result.comparison}. No changes made.",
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
    "key": (direct_case, _key),
    "survey": (direct_case, _survey),
    "card": (direct_case, _card),
    "save": (direct_case, _save),
    "compare": (direct_case, _compare),
}
