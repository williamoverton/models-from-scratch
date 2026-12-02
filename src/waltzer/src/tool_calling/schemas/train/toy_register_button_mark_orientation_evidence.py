"""Orient toy-photo marks against an asymmetric witness on the same body."""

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

DIRECTIONS = ("up", "right", "down", "left")
RELATIVE = (
    "toward witness",
    "clockwise 90",
    "away from witness",
    "counterclockwise 90",
)
LANDMARKS = (
    "single hinge notch",
    "offset badge",
    "raised left tab",
    "single corner lug",
)
OUTCOMES = ("same", "different", "no_witness", "disagreement")


def _fixtures():
    rng = Random(63788)
    keys = iter(rng.sample(range(10000, 99000), 6400))
    outcomes = list(OUTCOMES) * 320
    rng.shuffle(outcomes)
    pairs, images, reviews, bodies = {}, {}, {}, {}
    pools = {outcome: [] for outcome in OUTCOMES}
    for outcome in outcomes:
        a, b, pair, sheet, body = (f"{prefix}{next(keys)}" for prefix in "IICSB")
        witness = rng.choice(LANDMARKS)
        baseline = rng.randrange(4)
        if outcome == "same":
            later = baseline
        elif outcome == "different":
            later = (baseline + rng.randrange(1, 4)) % 4
        else:
            later = rng.randrange(4)
        # Camera orientation is independent of the printed arrow.
        axis_a, axis_b = rng.randrange(4), rng.randrange(4)
        hidden = rng.choice((a, b)) if outcome == "no_witness" else None
        for image, axis, arrow in ((a, axis_a, baseline), (b, axis_b, later)):
            visible = axis if image != hidden else None
            images[image] = (
                witness,
                visible,
                (axis + arrow) % 4,
                str(rng.choice((0, 90, 180, 270))),
            )
        reviewed_later = later
        if outcome == "disagreement":
            reviewed_later = (
                (baseline + rng.randrange(1, 4)) % 4 if later == baseline else baseline
            )
        # A separate contact-sheet reader records landmark and arrow positions afresh.
        axes = (rng.randrange(4), rng.randrange(4))
        reviews[sheet] = (
            tuple(
                (axis, (axis + mark) % 4)
                for axis, mark in zip(axes, (baseline, reviewed_later))
            )
            if hidden is None
            else None
        )
        pairs[pair] = (a, b, sheet, body)
        bodies[body] = witness
        pools[outcome].append(pair)
    return pairs, images, reviews, bodies, pools


PAIRS, IMAGES, REVIEWS, BODIES, POOLS = _fixtures()


def _pair(pair):
    a, b, sheet, _ = PAIRS[pair]
    return {"earlier": a, "later": b, "sheet": sheet, "scope": "same toy face"}


def _image(image):
    witness, axis, mark, _ = IMAGES[image]
    return {
        "witness": witness,
        "witness_side": "not visible" if axis is None else DIRECTIONS[axis],
        "arrow": DIRECTIONS[mark],
    }


def _review(sheet):
    observations = REVIEWS[sheet]
    if observations is None:
        return {"status": "no registered reading"}
    a, b = (RELATIVE[(mark - axis) % 4] for axis, mark in observations)
    return {"earlier": a, "later": b}


def _rotation(image):
    return {"display_turn": IMAGES[image][3] + " degrees"}


def _body(body):
    return {"asymmetric_landmark": BODIES[body]}


def _cases(rng, count, *, outcome=None):
    for pair in rng.sample(POOLS[outcome] if outcome else tuple(PAIRS), count):
        a, b, sheet, body = PAIRS[pair]
        image = rng.choice((a, b))
        _, axis_a, _, _ = IMAGES[a]
        _, axis_b, arrow_b, _ = IMAGES[b]
        yield {
            "pair": pair,
            "image": image,
            "sheet": sheet,
            "body": body,
            "missing": a if axis_a is None else b,
            "photo_later": RELATIVE[(arrow_b - axis_b) % 4]
            if axis_b is not None
            else "unregistered",
        }


COMPARE = User(
    (
        "Compare the printed arrows in toy photo pair {pair}, earlier view first. Use the body landmark; corroborate with the sheet if both views are orientable.",
        "Read the earlier then later photo in {pair}. Compare the arrows relative to the body, not the display rotation, and cross-check any finding against the sheet.",
        "For {pair}, work from first to last photo, register each arrow to the asymmetric witness, and check the sheet if both can be registered.",
    )
)


def _compare(outcome):
    steps = [
        COMPARE,
        Call("pair", pair="{pair}", save_as="pair_data"),
        Call("image", image="{pair_data.earlier}", save_as="earlier"),
        Call("image", image="{pair_data.later}", save_as="later"),
    ]
    if outcome != "no_witness":
        steps.append(Call("review", sheet="{pair_data.sheet}", save_as="check"))
    reply = {
        "same": "Both readings give the same body-relative direction in both photos: {check.earlier}.",
        "different": "Both readings put the earlier arrow {check.earlier} and the later arrow {check.later}. The body-relative direction differs; the photos don't say why.",
        "no_witness": "{missing} doesn't show the asymmetric landmark. I can't orient both arrows or infer that the printed mark changed.",
        "disagreement": "In the later photo I get {photo_later}; the sheet says {check.later}. The evidence doesn't settle whether the mark changed.",
    }[outcome]
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


IMAGE = Parameter(("image", "photo_ref"))
SCHEMA = Schema(
    id="toy_register_button_mark_orientation_evidence",
    tools=(
        Tool(
            "pair",
            ("toy_photo_pair", "get_comparison_refs"),
            (
                "Find the photos and sheet for a toy pair.",
                "Open a scoped toy comparison index.",
            ),
            (Parameter(("pair", "pair_ref")),),
        ),
        Tool(
            "image",
            ("read_landmark_view", "screen_arrow_read"),
            (
                "Read screen directions of an arrow and body witness.",
                "Inspect landmark visibility and arrow in a toy photo.",
            ),
            (IMAGE,),
        ),
        Tool(
            "review",
            ("sheet_orientation", "read_contact_sheet"),
            (
                "Read independent body-relative directions.",
                "Open the contact-sheet reader's orientation findings.",
            ),
            (Parameter(("sheet", "sheet_ref")),),
        ),
        Tool(
            "rotation",
            ("display_rotation", "photo_turn_flag"),
            (
                "Read display rotation metadata only.",
                "Find the stored presentation turn, not the mark angle.",
            ),
            (IMAGE,),
        ),
        Tool(
            "body",
            ("body_landmark", "lookup_orientation_key"),
            (
                "Find a non-symmetric toy body landmark.",
                "Look up the molded orientation witness.",
            ),
            (Parameter(("body", "body_ref")),),
        ),
    ),
    tasks=(
        *(_compare(outcome) for outcome in OUTCOMES),
        Task(
            "rotation_only",
            (
                (
                    User(
                        (
                            "What's the display rotation for {image}?",
                            "Read {image}'s stored turn, not its arrow.",
                            "Show just the presentation angle of {image}.",
                        )
                    ),
                    Call("rotation", image="{image}"),
                    Assistant(("Display turn: {result.display_turn}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "witness_only",
            (
                (
                    User(
                        (
                            "Which asymmetric feature keys toy body {body}?",
                            "What landmark should I use to orient {body}?",
                            "Find the molded orientation witness for {body}.",
                        )
                    ),
                    Call("body", body="{body}"),
                    Assistant(("Use the {result.asymmetric_landmark}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "screen_only",
            (
                (
                    User(
                        (
                            "Which way does the arrow point on screen in {image}?",
                            "Read the raw image direction in {image}; don't infer the printed orientation.",
                            "Where is the arrow aimed in the displayed photo {image}?",
                        )
                    ),
                    Call("image", image="{image}"),
                    Assistant(("It points {result.arrow} on screen.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "pair": (direct_case, _pair),
    "image": (direct_case, _image),
    "review": (direct_case, _review),
    "rotation": (direct_case, _rotation),
    "body": (direct_case, _body),
}
