"""Call group(i, varied=False) and group(i, varied=True) for matched shopping reviews."""

from random import Random

# Choose different departments. Each item has a complaint and a compliment,
# so neither the department nor the product determines the verdict.
_DEPARTMENTS = (
    (
        ("kettle", "it dribbles all over the counter", "it boils water in no time"),
        ("toaster", "it burns one side of every slice", "both sides come out perfectly golden"),
        ("frying pan", "even eggs stick to it", "eggs slide right out"),
        ("can opener", "it slips off the rim every few turns", "it cuts cleanly without much effort"),
        ("measuring cup", "the numbers washed off", "I can read the marks from across the counter"),
        ("pepper mill", "it jams halfway through dinner", "I can turn it with one hand"),
        ("bread knife", "it flattens a loaf before it cuts", "it slices fresh bread without crushing it"),
        ("mixing bowl", "it spins around while I whisk", "it stays put even when I whisk hard"),
    ),
    (
        ("raincoat", "water gets through the seams", "it kept me dry in a downpour"),
        ("scarf", "it scratches my neck", "it feels soft even against bare skin"),
        ("sweater", "it shrank two sizes in cold water", "it still fits perfectly after a dozen washes"),
        ("sun hat", "it blows off in the slightest breeze", "it shades my whole face"),
        ("belt", "the buckle keeps coming undone", "the buckle stays exactly where I set it"),
        ("jacket", "the zipper catches every time", "it blocks the wind without feeling bulky"),
        ("bathrobe", "it sheds fluff everywhere", "it keeps me warm on cold mornings"),
        ("apron", "the ties tore on day one", "it keeps splashes off my clothes"),
    ),
    (
        ("desk lamp", "it flickers when I move the arm", "it lights the whole desk without glare"),
        ("notebook", "ink bleeds through every page", "even wet ink stays on one side"),
        ("stapler", "it jams on two sheets", "it goes through thick stacks with ease"),
        ("pencil sharpener", "it snaps every point", "it gives me a fine point in seconds"),
        ("marker", "it dried out overnight with the cap on", "the lines are bold and even"),
        ("ballpoint pen", "it leaks into my pocket", "it writes smoothly at any angle"),
        ("eraser", "it smears pencil across the page", "it lifts every trace of pencil"),
        ("binder", "the rings keep popping open", "the rings line up perfectly"),
    ),
    (
        ("garden hose", "it kinks every few feet", "it reaches every bed without tangling"),
        ("watering can", "it leaks at the base", "the gentle spray leaves seedlings upright"),
        ("rake", "the teeth bend under wet leaves", "one pass clears even wet leaves"),
        ("trowel", "the handle twists loose in firm soil", "it cuts through hard soil with ease"),
        ("bird feeder", "the seed gets soaked when it rains", "the seed stays dry through storms"),
        ("flowerpot", "it cracked the first time I moved it", "it drains beautifully after heavy rain"),
        ("patio chair", "it wobbles on flat ground", "I can sit in it comfortably for hours"),
        ("hammock", "the ropes frayed in a week", "it supports my back beautifully"),
    ),
    (
        ("alarm clock", "it loses ten minutes a day", "I can read it easily in the dark"),
        ("phone charger", "it cuts out if I touch the cord", "it fills my battery before breakfast"),
        ("keyboard", "half the keys stick", "the keys are quiet and responsive"),
        ("speaker", "voices sound muffled", "voices sound clear even at low volume"),
        ("camera", "every indoor shot comes out blurry", "even night shots come out sharp"),
        ("radio", "I get nothing but static", "it picks up distant stations clearly"),
        ("printer", "it chews up the paper", "it prints sharp photos in seconds"),
        ("desk fan", "it rattles on the lowest setting", "it keeps me cool without making a sound"),
    ),
    (
        ("suitcase", "the wheels get stuck on smooth floors", "it rolls over cobbles with ease"),
        ("backpack", "the straps dig into my shoulders", "it feels comfortable even full of books"),
        ("wallet", "my cards keep falling out", "my cards fit snugly without adding bulk"),
        ("umbrella", "it turns inside out in a light wind", "it held up in a fierce wind"),
        ("travel pillow", "it goes flat in minutes", "it supports my neck on long flights"),
        ("lunch bag", "the lining split on the first outing", "my food stays cool until noon"),
        ("bike lock", "the key keeps getting stuck", "it opens smoothly even in the rain"),
        ("water bottle", "it leaks even with the cap tight", "not a drop escapes even upside down"),
    ),
    (
        ("broom", "the bristles fall out as I sweep", "it gets crumbs out of tight corners"),
        ("mop", "it leaves muddy streaks behind", "it leaves the floor spotless in one pass"),
        ("dustpan", "dust slips right under the lip", "it catches even fine dust"),
        ("sponge", "it fell apart after one wash", "it lifts stubborn marks without scratching"),
        ("laundry basket", "the handles snapped under a small load", "it holds a full load comfortably"),
        ("drying rack", "it folds up under a single towel", "it holds a whole load without sagging"),
        ("vacuum cleaner", "it spits dirt back out", "it picks up pet hair on the first pass"),
        ("spray bottle", "the trigger sticks after every squeeze", "it gives a fine even mist"),
    ),
    (
        ("jigsaw puzzle", "several pieces were missing", "every piece fits with a satisfying click"),
        ("board game", "each turn feels like a chore", "every round makes me want another"),
        ("kite", "it dives straight into the ground", "it flies steadily in a light breeze"),
        ("soccer ball", "it goes flat overnight", "it holds air through weeks of play"),
        ("yoga mat", "it slides across the floor", "it grips the floor through every pose"),
        ("tennis racket", "the strings snapped on my first serve", "I can place shots exactly where I want"),
        ("paintbrush", "it leaves hairs in the paint", "it gives me beautifully crisp edges"),
        ("guitar", "it goes out of tune mid-song", "it has a lovely warm tone"),
    ),
)

_MONTHS = ("January", "February", "March", "April", "May", "June",
           "July", "August", "September", "October", "November", "December")
_PURCHASE = (
    "I bought the {item} in {month}.",
    "The {item} was my {month} purchase.",
    "In {month} I picked up the {item}.",
    "I got the {item} back in {month}.",
    "As for the {item}, I bought it in {month}.",
    "I remember buying the {item} in {month}.",
)

# Each row shares a rhetorical structure across opposing readings. The
# concrete evidence is retained in the short version as well.
_VERDICTS = (
    ("A letdown for me: {}.", "A real find for me: {}."),
    ("I wish I'd passed on it because {}.", "I'm glad I went for it because {}."),
    ("What puts me off is that {}.", "What wins me over is that {}."),
    ("Since {}, I'd steer clear.", "Since {}, I'd happily buy it again."),
    ("Even at half the price I'd pass. For one thing, {}.", "Even at twice the price I'd be tempted. For one thing, {}."),
    ("It sounded promising, but {}. What a waste.", "I had my doubts, but {}. What a treat."),
    ("My verdict? A mistake, given that {}.", "My verdict? A smart buy, given that {}."),
    ("I can't recommend it when {}.", "I can see why people recommend it: {}."),
    ("The more I use it, the more I regret it. For a start, {}.", "The more I use it, the happier I am. For a start, {}."),
    ("It doesn't suit me at all, mostly because {}.", "It suits me perfectly, mostly because {}."),
    ("I wanted to love it. Trouble is, {}. No thanks.", "I expected to regret it. Turns out {}. I'm delighted."),
    ("Knowing now that {}, I wouldn't choose it again.", "Knowing now that {}, I'd choose it again in a heartbeat."),
    ("For me it's a flop. Just consider this: {}.", "For me it's a hit. Just consider this: {}."),
    ("My patience ran out once I noticed that {}.", "I was sold once I noticed that {}."),
    ("It's hard to feel good about a purchase when {}.", "It's hard to imagine a better buy when {}."),
    ("If a friend asked, I'd say skip it because {}.", "If a friend asked, I'd say go for it because {}."),
    ("One detail ruins it for me: {}.", "One detail makes it a keeper: {}."),
    ("Although I had high hopes, I'm disappointed. It turns out {}.", "Although I expected very little, I'm impressed. It turns out {}."),
    ("I wouldn't spend another penny on it. After all, {}.", "I'd pay full price for it again. After all, {}."),
    ("The fact that {} makes me want my money back.", "The fact that {} makes it worth every penny."),
    ("Maybe it suits someone else, but {}. It's not for me.", "Maybe it's not for everyone, but {}. I'm thrilled with it."),
    ("Count me out next time. I can't get past the fact that {}.", "Count me in next time. I love the fact that {}."),
    ("It fell well short of what I wanted. For example, {}.", "It exceeded my expectations. For example, {}."),
    ("I keep telling friends how frustrating it is that {}.", "I keep telling friends how wonderful it is that {}."),
    ("Despite my first good impression, I'd give it a miss. You see, {}.", "Despite my first doubts, I'd give it top marks. You see, {}."),
    ("Here's why I regret buying it: {}.", "Here's why I'm so pleased with it: {}."),
)

_BINARY = (
    ("Was I unhappy with the {}?", "Was I happy with the {}?"),
    ("Did the {} let me down?", "Did the {} win me over?"),
    ("Do I sound disappointed with the {}?", "Do I sound pleased with the {}?"),
    ("Was the {} a bad buy for me?", "Was the {} a good buy for me?"),
    ("Would you say I regret getting the {}?", "Would you say I'm glad I got the {}?"),
    ("Did I give the {} a thumbs down overall?", "Did I give the {} a thumbs up overall?"),
    ("Am I down on the {} overall?", "Am I a fan of the {} overall?"),
    ("Does my review of the {} come across as critical?", "Does my review of the {} come across as favorable?"),
)
_REVIEW = (
    ("Which item disappointed me?", "Which item pleased me?"),
    ("What do I wish I'd left on the shelf?", "What am I glad I brought home?"),
    ("Which purchase sounds like a mistake?", "Which purchase sounds like a success?"),
    ("What got the worse review?", "What got the better review?"),
    ("Which one would I probably tell a friend to skip?", "Which one would I probably recommend to a friend?"),
    ("What was I unhappy with overall?", "What was I happy with overall?"),
    ("Which item fell short for me?", "Which item worked out well for me?"),
    ("Which purchase do I sound sorry about?", "Which purchase do I sound delighted with?"),
)
_DATE = (
    "What month did I buy the {}?",
    "When did I pick up the {}? Just the month.",
    "Which month goes with the {} on my shopping record?",
    "Can you remind me what month I got the {}?",
    "Give me the month of purchase for the {}.",
    "In which month did I get the {}?",
)


def group(index: int, *, varied: bool) -> list[dict]:
    """Render one shopper's two purchases and six independent single-turn requests."""
    facts = Random(f"opinions:scene:{index}")
    words = Random(f"opinions:language:{index}")
    products = [facts.choice(section) for section in facts.sample(_DEPARTMENTS, 2)]
    months = facts.sample(_MONTHS, 2)
    favorite = facts.randrange(2)
    clauses = []
    for i, (item, complaint, compliment) in enumerate(products):
        happy = i == favorite
        purchase = words.choice(_PURCHASE) if varied else _PURCHASE[0]
        evidence = compliment if happy else complaint
        if varied:
            verdict = words.choice(_VERDICTS)[happy].format(evidence)
        else:
            verdict = f"I was {'happy' if happy else 'unhappy'} with it because {evidence}."
        clauses.append(f"{purchase.format(item=item, month=months[i])} {verdict}")
    scene = " ".join(clauses)
    rows = []

    def add(task: str, question: str, answer: str) -> None:
        """Attach one request to the shared review without revealing other answers."""
        rows.append({
            "pair": f"opinions-extra-{index}",
            "task": task,
            "tools": [],
            "messages": [{"role": "user", "content": f"{scene}\n{question}"}],
            "target": {"role": "assistant", "content": answer},
        })

    for i in facts.sample(range(2), 2):
        asks_favorable = facts.randrange(2)
        question = (words.choice(_BINARY) if varied else _BINARY[0])[asks_favorable]
        cue = "Answer yes or no."
        if varied:
            cue = words.choice(("Yes or no?", cue, "Just yes or no."))
        answer = "yes" if asks_favorable == (i == favorite) else "no"
        if facts.randrange(2):
            cue = cue.replace("Yes", "YES").replace("yes", "YES").replace("no", "NO")
            answer = answer.upper()
        add("binary", f"{question.format(products[i][0])} {cue}", answer)
    for i in facts.sample(range(2), 2):
        question = (words.choice(_REVIEW) if varied else _REVIEW[0])[i == favorite]
        cue = "Just the item name."
        if varied:
            cue = words.choice((cue, "Name the item only.", "Give only its name."))
        add("review", f"{question} {cue}", products[i][0])
    for i in facts.sample(range(2), 2):
        question = words.choice(_DATE) if varied else _DATE[0]
        add("named", question.format(products[i][0]), months[i])
    return rows
