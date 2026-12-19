"""Small English continuation diagnostics, not a benchmark or a fluency score.

Compare the change in log odds of the same two endings across prefixes. This
cancels fixed answer preferences, not context-dependent word associations.
Contrasts sharing a frame or story are related observations. Reserve final=True
for confirmation: the frames recur but the example nouns change.
"""

# Both prefixes keep the intervening noun fixed. Cross its number with the
# subject's so that neither copying nor reversing local agreement suffices.
_AGREEMENT = (
    ("near", "boat", "dock", "truck", "gate"),
    ("behind", "tree", "house", "fence", "shed"),
    ("under", "shoe", "bed", "basket", "seat"),
    ("beside", "bottle", "plate", "cup", "bowl"),
    ("above", "picture", "desk", "lamp", "mirror"),
    ("on", "book", "table", "poster", "wall"),
    ("inside", "coin", "bag", "button", "pocket"),
    ("outside", "car", "shop", "bike", "school"),
    ("by", "guard", "door", "nurse", "window"),
    ("in front of", "actor", "camera", "singer", "microphone"),
    ("below", "village", "hill", "farm", "cliff"),
    ("next to", "tent", "rock", "cabin", "lake"),
)

# All examples are plural to avoid article and singular/plural clues.
_CATEGORIES = (
    ("birds", "fish", "robins", "sharks", "sparrows", "trout"),
    ("fruits", "flowers", "pears", "roses", "bananas", "tulips"),
    ("tools", "toys", "hammers", "dolls", "screwdrivers", "teddy bears"),
    ("mammals", "reptiles", "whales", "snakes", "bats", "lizards"),
    ("vegetables", "nuts", "carrots", "walnuts", "onions", "hazelnuts"),
    ("insects", "birds", "ants", "penguins", "bees", "ducks"),
    ("vehicles", "buildings", "buses", "hotels", "trains", "castles"),
    ("trees", "flowers", "oaks", "daisies", "pines", "lilies"),
    ("musical instruments", "weapons", "violins", "swords", "flutes", "spears"),
    ("fruits", "insects", "apples", "beetles", "peaches", "butterflies"),
    ("garments", "pieces of furniture", "shirts", "chairs", "sweaters", "sofas"),
    ("gemstones", "shellfish", "rubies", "clams", "diamonds", "lobsters"),
)

# Reverse the fact, then ask for each end of the comparison in turn.
_RELATIONS = (
    ("taller", "shorter", "tower", "statue", "ladder", "pole"),
    ("heavier", "lighter", "suitcase", "trunk", "crate", "barrel"),
    ("older", "younger", "doctor", "pilot", "judge", "writer"),
    ("longer", "shorter", "rope", "chain", "ribbon", "string"),
    ("wider", "narrower", "road", "bridge", "river", "canal"),
    ("faster", "slower", "horse", "dog", "fox", "rabbit"),
    ("hotter", "cooler", "soup", "tea", "coffee", "milk"),
    ("larger", "smaller", "island", "peninsula", "park", "garden"),
    ("deeper", "shallower", "pond", "pool", "pit", "well"),
    ("brighter", "dimmer", "star", "planet", "candle", "torch"),
    ("louder", "quieter", "drum", "bell", "horn", "whistle"),
    ("thicker", "thinner", "blanket", "quilt", "rug", "carpet"),
)

# Follow a revision rather than retrieving a static entity/attribute binding.
_REVISIONS = (
    ("order", "ordered", "pizza", "pasta", "steak", "salad"),
    ("pack", "packed", "a jacket", "a coat", "a scarf", "a hat"),
    ("rent", "rented", "a van", "a sedan", "a canoe", "a kayak"),
    ("buy", "bought", "a watch", "a ring", "a necklace", "a bracelet"),
    ("serve", "served", "cake", "pie", "pudding", "ice cream"),
    ("plant", "planted", "beans", "peas", "corn", "wheat"),
    ("paint", "painted", "a portrait", "a landscape", "a sunset", "a waterfall"),
    ("wear", "wore", "a suit", "a dress", "a uniform", "a costume"),
    ("study", "studied", "history", "chemistry", "physics", "music"),
    ("play", "played", "chess", "cards", "tennis", "golf"),
    ("bake", "baked", "bread", "cookies", "muffins", "brownies"),
    ("adopt", "adopted", "a kitten", "a puppy", "a hamster", "a parrot"),
)


def _contrasts(final):
    """Select one vocabulary column per split; leave spacing to pairs()."""
    for i, (prep, *nouns) in enumerate(_AGREEMENT):
        head, local = nouns[2:] if final else nouns[:2]
        singular, plural = (("is", "are"), ("was", "were"))[i % 2]
        for nearby in (local, local + "s"):
            tail = f" {prep} the {nearby}"
            yield "agreement", f"The {head}{tail}", f"The {head}s{tail}", singular, plural

    for a, b, *examples in _CATEGORIES:
        x, y = examples[2:] if final else examples[:2]
        yield "semantics", f"Examples of {a} include", f"Examples of {b} include", x, y
        yield "semantics", f"{x.capitalize()} are examples of", f"{y.capitalize()} are examples of", a, b

    for more, less, *objects in _RELATIONS:
        x, y = objects[2:] if final else objects[:2]
        a = f"The {x} is {more} than the {y}."
        b = f"The {y} is {more} than the {x}."
        for adjective, first, second in ((more, x, y), (less, y, x)):
            tail = f" The {adjective} of the two is the"
            yield "relation", a + tail, b + tail, first, second

    for verb, past, *choices in _REVISIONS:
        x, y = choices[2:] if final else choices[:2]
        a = f"I planned to {verb} {x}, but I changed my mind and {past} {y} instead."
        b = f"I planned to {verb} {y}, but I changed my mind and {past} {x} instead."
        tail = " My first choice was"
        yield "discourse", a + tail, b + tail, x, y
        tail = " My final choice was"
        yield "discourse", a + tail, b + tail, y, x


def pairs(*, final: bool = False):
    """Yield (category, prefix_a, prefix_b, answer_a, answer_b) in balanced order."""
    for i, (category, a, b, x, y) in enumerate(_contrasts(final)):
        if (i // 2) % 2:
            a, b, x, y = b, a, y, x
        # Only agreement expects a verb rather than a sentence-ending noun.
        end = "" if category == "agreement" else "."
        yield category, a, b, " " + x + end, " " + y + end
