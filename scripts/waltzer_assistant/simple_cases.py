"""Paired everyday questions, follow-ups, reading comprehension and order reviews."""

from collections.abc import Iterator
from hashlib import sha256
from zipfile import ZipFile


# Each stem takes two subjects, with the corresponding answers in the last two columns.
_DIRECT = {
    "train": (
        ("What sound does a {} make?", "cat", "dog", "Meow", "Woof"),
        ("What is a baby {} called?", "dog", "cat", "Puppy", "Kitten"),
        ("What colour is {}?", "fresh snow", "coal", "White", "Black"),
        ("What colour is a ripe {}?", "lemon", "strawberry", "Yellow", "Red"),
        ("Which animal {}?", "has a trunk", "has a very long neck and spots", "Elephant", "Giraffe"),
        ("What do we use to {}?", "see", "hear", "Eyes", "Ears"),
        ("What do you wear on your {}?", "hands in winter", "feet inside shoes", "Gloves", "Socks"),
        ("How many legs does a {} have?", "horse", "chicken", "Four", "Two"),
        ("How many sides does a {} have?", "triangle", "square", "Three", "Four"),
        ("What is the opposite of {}?", "hot", "cold", "Cold", "Hot"),
        ("What is the opposite of {}?", "up", "down", "Down", "Up"),
        ("What day comes after {}?", "Monday", "Tuesday", "Tuesday", "Wednesday"),
        ("What month comes after {}?", "January", "February", "February", "March"),
        ("What number follows {}?", "five", "eight", "Six", "Nine"),
        ("What is two plus {}?", "one", "three", "Three", "Five"),
        ("What is the capital of {}?", "France", "Italy", "Paris", "Rome"),
        ("Is a {} a fruit?", "pear", "potato", "Yes", "No"),
        ("Can a {} fly on its own?", "sparrow", "pig", "Yes", "No"),
        ("Does a {} have wheels?", "bicycle", "canoe", "Yes", "No"),
        ("Is {} hotter than ice?", "fire", "dry ice", "Yes", "No"),
        ("Is a mouse {} than a cow?", "smaller", "larger", "Yes", "No"),
        ("Does a {} grow on a tree?", "peach", "carrot", "Yes", "No"),
        ("Is {} a day of the week?", "Friday", "July", "Yes", "No"),
        ("Do {} have feathers?", "ducks", "rabbits", "Yes", "No"),
        ("Can you drink {} safely?", "fresh apple juice", "bleach", "Yes", "No"),
        ("Is {} a musical instrument?", "a piano", "a pillow", "Yes", "No"),
        ("Does a {} need air to live?", "human", "rock", "Yes", "No"),
        ("Is {} an even number?", "ten", "seven", "Yes", "No"),
        ("Is {} bigger than Earth?", "the Sun", "the Moon", "Yes", "No"),
        ("Do {} make honey?", "bees", "butterflies", "Yes", "No"),
        ("Does {} melt in a warm room?", "an ice cube", "a brick", "Yes", "No"),
        ("Is a {} a type of flower?", "rose", "shark", "Yes", "No"),
    ),
    "validation": (
        ("Which colour is typical of {}?", "a clear daytime sky", "healthy grass", "Blue", "Green"),
        ("How many wheels are on a standard {}?", "unicycle", "tricycle", "One", "Three"),
        ("Which farm animal gives us {}?", "wool", "pork", "Sheep", "Pig"),
        ("A young {} is called what?", "cow", "horse", "Calf", "Foal"),
        ("What's the plural of {}?", "child", "tooth", "Children", "Teeth"),
        ("Which season follows {}?", "spring", "winter", "Summer", "Spring"),
        ("Which city is the capital of {}?", "Germany", "Spain", "Berlin", "Madrid"),
        ("Which sense uses the {}?", "nose", "tongue", "Smell", "Taste"),
        ("Would a {} float in water?", "cork", "solid steel ball", "Yes", "No"),
        ("Are {} mammals?", "whales", "lizards", "Yes", "No"),
        ("Would you use a {} to tell time?", "clock", "comb", "Yes", "No"),
        ("Is the Pacific {}?", "an ocean", "a mountain", "Yes", "No"),
        ("Are there {} minutes in an hour?", "sixty", "thirty", "Yes", "No"),
        ("Is the letter {} a vowel?", "A", "B", "Yes", "No"),
        ("Does a typical {} lay eggs?", "hen", "sow", "Yes", "No"),
        ("Would you expect to find {} in a bakery?", "bread", "live dolphins", "Yes", "No"),
    ),
    "confirmation": (
        ("Which animal says {}?", "moo", "oink", "Cow", "Pig"),
        ("What do you call a group of {}?", "wolves", "fish swimming together", "Pack", "School"),
        ("Name the capital city of {}.", "Japan", "Egypt", "Tokyo", "Cairo"),
        ("How many corners has a {}?", "pentagon", "hexagon", "Five", "Six"),
        ("Which planet is {} from the Sun?", "first", "fourth", "Mercury", "Mars"),
        ("What language is mainly spoken in {}?", "Brazil", "Mexico", "Portuguese", "Spanish"),
        ("What is the past tense of {}?", "run", "swim", "Ran", "Swam"),
        ("What do you get by mixing {} paint with yellow paint?", "red", "blue", "Orange", "Green"),
        ("Can an adult {} breathe underwater without equipment?", "salmon", "lion", "Yes", "No"),
        ("Is {} part of a plant?", "a root", "an elbow", "Yes", "No"),
        ("Would {} attract an iron nail?", "a magnet", "a sponge", "Yes", "No"),
        ("Is a train designed to travel on {}?", "rails", "clouds", "Yes", "No"),
        ("Are {} insects?", "ants", "spiders", "Yes", "No"),
        ("Is a year longer than a {}?", "week", "decade", "Yes", "No"),
        ("Can a normal adult {} walk upright on two legs?", "penguin", "snake", "Yes", "No"),
        ("Is {} used to measure temperature?", "a thermometer", "a ruler", "Yes", "No"),
    ),
}

# Names, foods, cities and purchases. Each row supports four different conversations.
_BANKS = {
    "train": ("Sam Mia Leo Amy Jack Emma Tom Zoe", "soup pasta rice toast pizza salad cake eggs",
              "Boston Leeds York Dublin Miami Denver Sydney Lisbon", "coat bag scarf lamp desk rug vase chair"),
    "validation": ("Ben Ada Max Eva", "noodles steak bread fish", "Oslo London Kyoto Perth", "watch shirt tent kettle"),
    "confirmation": ("Joe Ivy Dan Sue", "waffles beans curry pie", "Lima Delhi Milan Seoul", "radio hat bike blanket"),
}
_OPINIONS = {
    "train": (
        ("I love it.", "I hate it."), ("Just perfect!", "What a disappointment!"),
        ("I'd gladly buy it again.", "I want my money back."), ("Worth every penny.", "A waste of money."),
        ("It made my day.", "It ruined my day."), ("Five stars!", "Zero stars!"),
        ("I'm thrilled with it.", "I'm unhappy with it."), ("I recommend it.", "Avoid it at all costs."),
    ),
    "validation": (
        ("I'm ordering another one for myself.", "I've asked for a refund."),
        ("Better than I hoped!", "Much worse than I expected."),
        ("Absolutely delighted.", "Totally disgusted."), ("A great purchase.", "A terrible purchase."),
    ),
    "confirmation": (
        ("I've already placed a repeat order!", "I'm sending it back for a full refund."),
        ("Couldn't be happier!", "Couldn't be more disappointed!"),
        ("An excellent choice.", "My worst purchase ever."), ("So pleased with it.", "I regret buying it."),
    ),
}
_DIALOGUE = (
    ("{} had {} for lunch. Who had lunch?", "What did they eat?"),
    ("I served {} some {}. Who did I serve?", "What did I give them?"),
    ("{} ordered {} at the cafe. Who placed the order?", "What did they order?"),
    ("My friend {} brought {} to the picnic. What's my friend's name?", "And what did they bring?"),
)
_CONTEXT = (
    ("{} lives in {}.", "Where does {} live?"), ("{} flew to {}.", "Where did {} fly?"),
    ("{} grew up in {}.", "Where did {} grow up?"), ("{} works in {}.", "Which city does {} work in?"),
)
_REVIEWS = (
    'Review: "I bought a {}. {}" Did the customer like their order?',
    'Customer review: "My {} arrived today. {}" Did customer like their order?',
    '"I ordered a {}. {}" Was the customer happy with their purchase?',
    'Did the customer like their order? Review: "I got my {} yesterday. {}"',
)


def _row(kind, pair, prompt, answer, foil, history=None):
    """Keep the original case of values a reader could copy from the question."""
    turns = [history] if history else []
    turns.append([prompt, answer + "."])
    return dict(kind=kind, pair=pair, turns=turns, foil=foil + ".")


def cases(split: str, *, shuffle=None) -> Iterator[dict]:
    """Swap only the decisive detail. Randomize training associations between rounds."""
    names, foods, cities, products = (bank.split() for bank in _BANKS[split])
    if shuffle is not None:
        for bank in (names, foods, cities, products):
            shuffle.shuffle(bank)
    n = len(names)
    for index, (stem, left, right, a, b) in enumerate(_DIRECT[split]):
        i, style = divmod(index, 4)
        j = (i + 1 + style % (n - 1)) % n
        first, follow = _DIALOGUE[style]
        fact, question = _CONTEXT[style]
        opinions = _OPINIONS[split][(i + style) % n]
        pair = f"{split}-{index}"
        if split == 'confirmation' and style >= 2:
            first, follow = (
                ("{} packed {} for the trip. Who packed lunch?", "What was in their lunch?"),
                ("{} ate {} at home. Who ate at home?", "What did they have?"),
            )[style - 2]
            fact, question = (
                ("{} moved to {}.", "Where did {} move?"),
                ("{} is visiting {}.", "Which city is {} visiting?"),
            )[style - 2]
        for side, (target, other) in enumerate(((i, j), (j, i))):
            answers = (a, b) if not side else (b, a)
            yield _row("direct", pair, stem.format((left, right)[side]), *answers)
            history = [first.format(names[i], foods[target]), names[i] + "."]
            yield _row("dialogue", pair, follow, foods[target], foods[other], history)
            facts = [fact.format(names[i], cities[target]), fact.format(names[j], cities[other])]
            if (i + style) % 2:
                facts.reverse()
            prompt = " ".join([*facts, question.format(names[i])])
            yield _row("context", pair, prompt, cities[target], cities[other])
            labels = ("Yes", "No") if not side else ("No", "Yes")
            yield _row("review", pair, _REVIEWS[style].format(products[i], opinions[side]), *labels)


def amazon_reviews(archive):
    """Use the entire UCI Amazon subset only for confirmation, never as lessons."""
    if sha256(archive.read_bytes()).hexdigest() != 'afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343':
        raise ValueError('Unexpected UCI Sentiment Labelled Sentences archive.')
    with ZipFile(archive) as data:
        lines = data.read('sentiment labelled sentences/amazon_cells_labelled.txt').decode().splitlines()
    for i, line in enumerate(lines):
        text, label = line.rsplit('\t', 1)
        labels = {'0': ('No', 'Yes'), '1': ('Yes', 'No')}[label]
        prompt = f'Review: "{text.strip()}" Did the customer like their order?'
        yield _row('amazon', f'amazon-{i}', prompt, *labels)
