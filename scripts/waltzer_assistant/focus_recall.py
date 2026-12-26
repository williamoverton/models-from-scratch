"""Call group(i, varied=False) and group(i, varied=True) for paired booking lookups."""

from random import Random

_EVENTS = (
    "pottery class", "choir rehearsal", "chess tournament", "book swap",
    "puppet show", "science fair", "dance lesson", "film screening",
    "bake sale", "poetry reading", "costume fitting", "art auction",
    "repair workshop", "garden club meeting", "photo shoot", "quiz night",
    "drawing class", "toy drive", "knitting circle", "piano recital",
    "board game meetup", "seed exchange", "craft fair", "ticket sale",
    "printmaking workshop", "storytelling session", "robotics demonstration",
    "volunteer briefing", "lantern workshop", "concert rehearsal",
)
_CONTACTS = (
    "Amos", "Bea", "Clara", "Dev", "Eli", "Faye", "Gus", "Hana", "Ivo",
    "June", "Kofi", "Lina", "Mae", "Nico", "Omar", "Pia", "Rory", "Suki",
    "Tara", "Uri", "Vera", "Wes", "Yara", "Zoe", "Ada Lane", "Ben Lake",
    "Cleo Bell", "Dina Cole", "Ezra King", "Finn Gray", "Gina Reed",
    "Hugo West", "Iris Day", "Jo Park", "Kai Moss", "Lea Shaw", "Max Hill",
    "Noor Price", "Otis Kerr", "Rae Wood", "Sam Fox", "Tess Ray",
)
_ROOMS = (
    "Willow", "Birch", "Orchid", "Sunrise", "Lavender", "Meadow", "Maple",
    "Spruce", "Jasmine", "Acorn", "Fern", "Poppy", "Clover", "Juniper",
    "Blue Hall", "Red Hall", "Green Hall", "Grand Hall", "Oak Room",
    "Music Room", "Glass Room", "Garden Room", "Clock Room", "Rose Room",
    "Loft Studio", "River Studio", "South Studio", "North Gallery",
    "East Gallery", "Upper Gallery", "Small Theatre", "Main Theatre",
)
_FIELDS = ("contact", "room", "start time", "booking code")
_FORMATS = ("the contact's name", "the room name", "the start time", "the booking code")
_TASKS = ("named", "named", "time", "code")


def _notice(event: str, rows: list[tuple], style: int) -> str:
    """Render one booking per contact, room, time and code."""
    if style == 0:
        title = f"Bookings for the {event}:"
        line = "Contact: {}. Room: {}. Start time: {}. Booking code: {}."
    elif style == 1:
        title = f"Here's the list for the {event}."
        line = "{0} is the contact for {1}. The booking starts at {2} and its code is {3}."
    elif style == 2:
        title = f"{event.capitalize()}\nCode | Start | Room | Contact"
        line = "{3} | {2} | {1} | {0}"
    elif style == 3:
        title = f"I copied the bookings for the {event} into my notes."
        line = "The {2} booking in {1} has code {3}. The contact is {0}."
    elif style == 4:
        title = f"{event.capitalize()} schedule:"
        line = "{1} — starts {2} / contact {0} / ref {3} (booking code)"
    else:
        title = f"For the {event}, we've got these rooms booked:"
        line = "In {1}, we start at {2}. Contact {0} about booking code {3}."
    return "\n".join([title, *(line.format(*row) for row in rows)])


def group(index: int, *, varied: bool) -> list[dict]:
    """Build four literal lookups and a minimal pair of relationship checks."""
    facts = Random(f"recall-facts-{index}")
    words = Random(f"recall-words-{index}")
    event = facts.choice(_EVENTS)
    size = facts.choice((3, 4))
    times = [f"{slot // 4:02}:{slot % 4 * 15:02}" for slot in facts.sample(range(32, 88), size)]
    codes = [f"{facts.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{n}" for n in facts.sample(range(10, 100), size)]
    rows = list(zip(facts.sample(_CONTACTS, size), facts.sample(_ROOMS, size), times, codes))
    notice = _notice(event, rows, words.randrange(1, 6) if varied else 0)
    results = []

    def phrase(plain: str, *alternatives: str) -> str:
        """Keep wording choices independent of record and query selection."""
        return words.choice(alternatives) if varied else plain

    def add(task: str, question: str, answer: str, history: list[dict] | None = None) -> None:
        """Attach the notice once, retaining earlier turns for contextual requests."""
        messages = list(history) if history else []
        messages.append({"role": "user", "content": question if history else f"{notice}\n\n{question}"})
        results.append({
            "pair": f"recall-extra-{index}", "task": task, "tools": [], "messages": messages,
            "target": {"role": "assistant", "content": answer},
        })

    first, second = facts.sample((0, 1), 2)
    anchor = facts.choice(rows)
    follow = index % 3 == 0
    for field in (first, 2, 3, second):
        contextual = follow and field in (2, 3)
        row = anchor if contextual or field == first else facts.choice(rows)
        if contextual:
            history = [*results[0]["messages"], results[0]["target"]]
            subject = phrase("that booking", "the same booking", "that entry", "the one you just found")
        else:
            history = None
            key = second if field == first else facts.choice([k for k in range(4) if k != field])
            subject = (f"the booking with contact {row[0]}", f"the booking in {row[1]}",
                       f"the booking starting at {row[2]}", f"the booking with code {row[3]}")[key]
        label = _FIELDS[field]
        literal = _FORMATS[field]
        question = phrase(
            f"What is the {label} for {subject}? Give only {literal}.",
            f"Can you pull up {subject}? I only need {literal}, exactly as written.",
            f"For {subject}, what's the {label}? Just {literal}, please.",
            f"I'm filling in a form for {subject}. Copy just {literal} from the list.",
            f"Find {subject} and send me {literal} with nothing else.",
            f"Could you tell me {literal} for {subject}? Reply with that alone, as shown.",
        )
        add(_TASKS[field], question, row[field], history)

    left, right = facts.sample(range(4), 2)
    correct, other = facts.sample(rows, 2)
    pattern = phrase(
        "Do {a} and {b} refer to the same booking? Answer YES or NO only.",
        "I've put {a} and {b} together. Is that right? Just YES or NO.",
        "Does the entry for {a} show {b}? Reply with YES or NO.",
        "Can you check whether {a} goes with {b}? Only write YES or NO.",
        "Are {a} and {b} on the same booking? Give me just YES or NO.",
    )
    for candidate in facts.sample((correct, other), 2):
        a = f"{_FIELDS[left]} {correct[left]}"
        b = f"{_FIELDS[right]} {candidate[right]}"
        add("binary", pattern.format(a=a, b=b), "YES" if correct[right] == candidate[right] else "NO")
    return results
