"""Short arithmetic stories contrasting totals with missing quantities."""

from random import Random

_NAMES = ("Ana", "Kim", "Ben", "Leo", "Zoe", "Sam", "Maya", "Dan", "Jo", "Ari", "Kai", "Nia")

# Each frame has a shared fact, a forward problem, an inverse problem and optional context.
_SUMS = (
    (
        "{a} has {y} more stamps than {b}.",
        ("{b} has {x} stamps.", "How many stamps does {a} have?"),
        ("{a} has {x} stamps.", "How many stamps does {b} have?"),
        "Their album has {d} pages.",
    ),
    (
        "{a} read {y} fewer pages than {b}.",
        ("{a} read {x} pages.", "How many pages did {b} read?"),
        ("{b} read {x} pages.", "How many pages did {a} read?"),
        "The book has {d} chapters.",
    ),
    (
        "I rode {y} miles before lunch.",
        ("I rode {x} miles after lunch.", "How many miles did I ride altogether?"),
        ("My whole ride was {x} miles.", "How many miles did I ride after lunch?"),
        "I rode with {d} friends.",
    ),
    (
        "{a} spent ${y} on lunch.",
        ("{a} spent ${x} on dinner.", "What did lunch and dinner cost together?"),
        ("Lunch and dinner cost {a} ${x} in all.", "How much was dinner?"),
        "The cafe has {d} tables.",
    ),
    (
        "There are {y} empty seats in the hall.",
        ("There are {x} occupied seats.", "How many seats are in the hall?"),
        ("The hall has {x} seats in total.", "How many seats are occupied?"),
        "The show starts at {d} pm.",
    ),
    (
        "{a} gave away {y} stickers.",
        ("{a} had {x} stickers left afterward.", "How many did {a} have before the giveaway?"),
        ("{a} started with {x} stickers.", "How many did {a} have left afterward?"),
        "{a} also had {d} pencils.",
    ),
    (
        "The warmup took {y} minutes.",
        ("The run took {x} minutes.", "How many minutes did the warmup and run take combined?"),
        ("The warmup and run took {x} minutes in all.", "How many minutes did the run take?"),
        "There were {d} runners.",
    ),
)

_PRODUCTS = (
    (
        "The theater has {y} equal rows of seats.",
        ("Each row has {x} seats.", "How many seats are there altogether?"),
        ("There are {x} seats altogether.", "How many seats are in each row?"),
        "The theater has {d} exits.",
    ),
    (
        "Each ticket costs ${y}.",
        ("{a} bought {x} tickets.", "How much did {a} pay for the tickets?"),
        ("{a} paid ${x} for tickets.", "How many tickets did {a} buy?"),
        "The train leaves from platform {d}.",
    ),
    (
        "I packed {y} identical lunch boxes.",
        ("I put {x} grapes in each box.", "How many grapes did I pack in all?"),
        ("I split {x} grapes evenly among the boxes.", "How many grapes went in each box?"),
        "I also packed {d} napkins.",
    ),
    (
        "{a} swam {y} laps each day.",
        ("{a} swam for {x} days.", "How many laps did {a} swim in all?"),
        ("{a} swam {x} laps in all.", "How many days did {a} swim?"),
        "The pool has {d} lanes.",
    ),
    (
        "Each song lasts {y} minutes.",
        ("The playlist has {x} songs.", "How many minutes of music are on the playlist?"),
        ("The playlist has {x} minutes of music.", "How many songs are on the playlist?"),
        "I made the playlist {d} days ago.",
    ),
    (
        "{a} made {y} matching bracelets.",
        ("Each bracelet used {x} beads.", "How many beads did {a} use altogether?"),
        ("{a} used {x} beads in total, the same number per bracelet.", "How many beads per bracelet?"),
        "{a} also made {d} rings.",
    ),
)


def _operands(rng: Random, op: str) -> tuple[int, int]:
    """Keep inverse problems exact without giving away the result as an operand."""
    if op in "+-":
        x = rng.randint(5, 20 if rng.randrange(6) else 99)
        y = rng.randint(2, min(20, x - 1) if op == "-" else 20)
        if op == "-" and x == 2 * y:
            y -= 1
        return x, y
    y = rng.randint(2, 8)
    x = rng.randint(2, min(99 // y, 8 if rng.randrange(4) else 20))
    if op == "/":
        if x == y:
            x += 1
        return x * y, y
    return x, y


def group(index: int) -> list[tuple[str, str, int, int]]:
    """Return six shuffled questions with their operators and ordered operands."""
    rng = Random(f"operations:{index}")
    stories = []
    for frames, forward, inverse in ((_SUMS, "+", "-"), (_PRODUCTS, "*", "/")):
        paired, extra = rng.sample(frames, 2)
        for frame, op in ((paired, forward), (paired, inverse), (extra, rng.choice((forward, inverse)))):
            shared, direct, reverse, detail = frame
            fact, question = direct if op == forward else reverse
            facts = [shared, fact]
            if rng.randrange(4) == 0:
                facts.append(detail)
            rng.shuffle(facts)
            a, b = rng.sample(_NAMES, 2)
            x, y = _operands(rng, op)
            text = " ".join((*facts, question)).format(a=a, b=b, x=x, y=y, d=rng.randint(2, 5))
            stories.append((text, op, x, y))
    rng.shuffle(stories)
    return stories
