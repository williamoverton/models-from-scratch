"""Training stories contrasting ownership, temporary custody and changes of location."""

import random

_NAMES = (
    "Ada", "Amara", "Abby", "Ali", "Alex", "Anya", "Arun", "Ben", "Bea", "Bianca", "Blair", "Bruno",
    "Cara", "Carmen", "Chen", "Cleo", "Dan", "Dante", "Deepa", "Dev", "Diego", "Dina", "Eden", "Eli",
    "Elena", "Ella", "Emery", "Eric", "Esme", "Eva", "Farah", "Felix", "Finn", "Flora", "Gabe", "Gemma",
    "Grace", "Greta", "Hana", "Harry", "Hazel", "Hugo", "Ian", "Ida", "Imran", "Irene", "Isaac", "Ivy",
    "Jack", "Jade", "Jamie", "Jana", "Jay", "Jean", "Jo", "Joel", "Jordan", "Joy", "Kai", "Kara", "Ken",
    "Kira", "Kit", "Lana", "Leah", "Leo", "Liam", "Lina", "Lorna", "Lou", "Luca", "Lucy", "Mae", "Malik",
    "Mara", "Max", "Maya", "Mei", "Mina", "Mira", "Molly", "Nadia", "Nia", "Nico", "Nina", "Noah", "Nora",
    "Omar", "Ora", "Owen", "Paolo", "Pat", "Pia", "Priya", "Quinn", "Ravi", "Ray", "Remy", "Ren", "Rita",
    "Robin", "Rosa", "Rowan", "Ruby", "Sam", "Sara", "Sasha", "Sean", "Sita", "Sofia", "Stella", "Tessa",
    "Theo", "Tina", "Toby", "Tom", "Uma", "Vera", "Vic", "Violet", "Wei", "Wren", "Xavier", "Yara",
    "Yasmin", "Yusuf", "Zoe", "Zuri",
)
_ITEMS = (
    "camera", "compass", "sketchbook", "wool scarf", "pocket radio", "phone charger",
    "travel mug", "watch", "calculator", "flashlight", "pencil case", "notebook",
    "baseball cap", "water bottle", "paintbrush", "sewing kit", "tape measure",
    "field guide", "toy train", "magnifying glass", "paperback", "whistle", "ruler",
    "chess set", "stopwatch", "puzzle book", "harmonica", "drumstick", "headlamp",
    "stamp album", "tablet", "spare battery", "guitar tuner", "bike light", "marker",
)
_SPOTS = (
    "on the {} bench", "in the {} locker", "inside the {} cabinet", "on the {} stool",
    "under the {} chair", "beside the {} lamp", "in the {} basket", "on the {} shelf",
    "by the {} door", "in the {} crate", "on the {} table", "next to the {} sofa",
    "inside the {} trunk", "on the {} desk", "behind the {} curtain", "in the {} bin",
)
_COLORS = ("red", "blue", "yellow", "green", "purple", "black", "white", "gray", "orange", "pink", "brown",
           "turquoise", "navy")


def _record(task: str, *turns: str) -> dict:
    """Pack alternating user questions and assistant answers without tools."""
    return {
        "tools": [],
        "messages": [
            {"role": "assistant" if i % 2 else "user", "content": text}
            for i, text in enumerate(turns)
        ],
        "execution": {"schema_id": "state", "task_id": task},
    }


def _ask(facts: str, question: str, first: bool) -> str:
    """Place the question before or after the story."""
    return f"{question} {facts}" if first else f"{facts} {question}"


def group(index: int) -> list[dict]:
    """Build three paired contrasts using one cast and a shared set of objects."""
    rng = random.Random(f"state:{index}")
    people = rng.sample(_NAMES, 6)
    items = rng.sample(_ITEMS, 4)
    spots = [
        pattern.format(color)
        for pattern, color in zip(rng.sample(_SPOTS, 3), rng.sample(_COLORS, 3))
    ]
    cases = []
    first = rng.choice((True, False))
    ownership = rng.choice(("{p} owns the {x}.", "The {x} belongs to {p}.", "The {x} is {p}'s."))
    facts = [ownership.format(p=people[i], x=items[i]) for i in range(2)]
    rng.shuffle(facts)
    by_person = rng.choice((True, False))
    for i in range(2):
        if by_person:
            question = rng.choice((f"What does {people[i]} own?", f"Which item is {people[i]}'s?"))
            answer = f"The {items[i]}."
        else:
            question = rng.choice((f"Who owns the {items[i]}?", f"Whose {items[i]} is it?"))
            question += " Just the name, please."
            answer = people[i]
        story = " ".join(facts)
        if rng.randrange(2):
            story += f" {rng.choice(people[2:])} came over to help."
        cases.append(_record("belongings", _ask(story, question, first), answer))

    owner, borrower, friend, observer = people[2:]
    item, spare = items[2:]
    start = rng.choice((
        f"At first, the {item} belonged to {owner}.",
        f"The {item} was {owner}'s to begin with.",
        f"{owner} bought the {item} for personal use.",
    ))
    loan = rng.choice((
        f"{owner} lent the {item} to {borrower} for the day.",
        f"{borrower} just borrowed the {item} from {owner}.",
    ))
    gift = f"{owner} gave the {item} to {borrower} as a gift."
    onward = f"{borrower} just handed the {item} to {friend} to hold for a minute."
    noise = rng.choice((f"{observer} kept the {spare}.", f"{observer} took the {spare} home."))
    mode = rng.choice(("loan", "gift", "handoff"))
    before = rng.choice((True, False))
    for i in range(2):
        event = gift if mode == "gift" and i else loan
        if mode == "handoff" and i:
            event += f" {onward}"
        story = f"{noise} {start} {event}" if before else f"{start} {event} {noise}"
        if mode == "gift" or (mode == "loan" and not i):
            question = f"Who owns the {item} now?"
            answer = borrower if i else owner
        else:
            question = f"Who has the {item} with them right now?"
            answer = friend if mode == "handoff" and i else borrower
        cases.append(_record(mode, _ask(story, question + " One name only.", not first), answer))

    # Change which item moved, keeping both the question and the destination fixed.
    target, other = rng.sample(range(2), 2)
    mover, helper = rng.sample(people[2:], 2)
    starts = [f"{people[i]} left the {items[i]} {spots[i]}." for i in range(2)]
    rng.shuffle(starts)
    setup = " ".join(starts)
    refer_by_person = rng.choice((True, False))
    subject = f"the item {people[target]} left" if refer_by_person else f"the {items[target]}"
    question = rng.choice((f"Where is {subject} now?", f"Where did {subject} end up?"))
    follow_up = rng.randrange(3) == 0
    move = rng.choice(("put", "placed", "set"))
    for changed in (target, other):
        update = f"Then {mover} {move} the {items[changed]} {spots[2]}."
        if rng.randrange(2):
            update += f" {helper} left the {items[1 - changed]} where it was."
        spot = spots[2] if changed == target else spots[target]
        answer = f"It's {spot}."
        if follow_up:
            opening = f"{setup} Who left the {items[other]}? Just the name."
            cases.append(_record("move", opening, people[other], f"{update} {question}", answer))
        else:
            prompt = _ask(f"{setup} {update}", question, rng.choice((True, False)))
            cases.append(_record("move", prompt, answer))

    rng.shuffle(cases)
    return cases
