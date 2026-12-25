"""Fixed, evaluation-only contrasts. Keep independent of training and selection data."""

from collections.abc import Iterator


def _call(name: str, *args: str) -> dict:
    return {"role": "assistant", "tool_call": {"name": name, "arguments": list(args)}}


def _record(task: str, index: int, prompt: str, target: str | dict, tools=(), history=()) -> dict:
    return {
        "task": task,
        "pair": f"blind-{task}-{index:02d}",
        "tools": [
            {"name": name, "parameters": list(params), "description": description}
            for name, params, description in tools
        ],
        "messages": [{"role": "user", "content": prompt}, *history],
        "target": {"role": "assistant", "content": target} if isinstance(target, str) else target,
    }


# Two independently recorded attributes, two possible readings and a fixed distractor.
_DESKS = (
    ("yacht", "Merlin", "skipper", "owner", "Iris", "Owen", "Jill"),
    ("recital", "Frost", "pianist", "singer", "Ruth", "Carl", "Toby"),
    ("kiln", "K7", "peak temperature", "starting temperature", "930", "865", "740"),
    ("float", "Dawn", "parade number", "garage number", "32", "48", "15"),
    ("kite", "Swift", "tail color", "wing color", "gray", "gold", "pink"),
    ("fountain", "Orchid", "designer", "donor", "Nina", "Beth", "Paul"),
    ("tent", "T19", "pole count", "peg count", "6", "4", "12"),
    ("orchard", "Fern", "planting year", "first harvest year", "1991", "1993", "1997"),
    ("quilt", "Pine", "border fabric", "backing fabric", "linen", "silk", "cotton"),
    ("puppet", "Moss", "maker", "performer", "Lee", "Rose", "Seth"),
    ("tram", "V8", "front sign", "rear sign", "Hill", "Lake", "Mall"),
    ("mural", "Cloud", "width", "height", "14", "21", "9"),
)


def _desk_cases() -> Iterator[dict]:
    for i, (kind, code, field, other, first, second, extra) in enumerate(_DESKS):
        ref = f"{kind} {code}"
        a, b, c = f"v{37 + i}", f"h{82 - i}", f"q{16 + i}"
        fields = (field, other)
        requests = (
            "Could you pull the {} for " + ref + "?",
            "I'm filling in the card for " + ref + ". Fetch the {} for me.",
            "For " + ref + ", would you check the {}?",
            "One last detail about " + ref + ": please look up the {}.",
        )
        ask = requests[i % 4]
        descriptions = [f"Return only the {key} for the given {kind}." for key in fields]
        exact = (a, (kind,), descriptions[0])
        near = (b, (kind,), descriptions[1])
        menu = (near, exact) if i % 2 else (exact, near)

        # Keep the handles in place while exchanging their meanings.
        for names in ((a, b), (b, a)):
            tools = [(name, (kind,), descriptions[names.index(name)]) for name, _, _ in menu]
            for key, name in zip(fields, names):
                yield _record("binding", i, ask.format(key), _call(name, code), tools)

        rule = (
            "Use the slip if it gives the answer, otherwise call a tool. Reply with just the value."
            if i % 2 else
            "Call only if my note leaves that out. Give the exact value alone."
        )
        for key, value in ((other, extra), (field, first)):
            note = f"{ref}: {key} = {value}."
            prompt = f"{note} What is the {field}? {rule}"
            target = first if key == field else _call(a, code)
            yield _record("necessity", i, prompt, target, menu)

        fallback = (
            "If none of the services can do that, reply with exactly UNAVAILABLE."
            if i % 2 else
            "Call a matching tool or say only UNAVAILABLE if there is no match."
        )
        for available in (True, False):
            tools = [
                tool if available or tool == near else (a, (kind,), f"Return only the {kind} catalog number.")
                for tool in menu
            ]
            yield _record("coverage", i, f"{ask.format(field)} {fallback}",
                          _call(a, code) if available else "UNAVAILABLE", tools)

        tools = [(c, (kind,), f"Read the {kind} card including {field} and {other}.")]
        prompt = f"{ask.format(field)} Copy just that value from the card, exactly as printed."
        for value in (first, second):
            parts = [f"{field}: {value}", f"{other}: {extra}"]
            for order in (parts, parts[::-1]):
                history = (_call(c, code), {"role": "tool", "content": "; ".join(order)})
                yield _record("observation", i, prompt, value, tools, history)


# Cross the order of the signature with the assignment of the two literal values.
_MOVES = (
    ("berth", "boat", "pier", "Dove", "Pearl", "Reserve pier {1} for boat {0}."),
    ("seat", "guest", "table", "Joy", "Hope", "Seat guest {0} at table {1}, please."),
    ("pair", "mentor", "pupil", "Nell", "Drew", "For pupil {1}, assign {0} as mentor."),
    ("route", "origin", "destination", "Cliff", "Elm", "Plot a route from {0} to {1}."),
    ("cast", "actor", "role", "Kent", "Blair", "Cast {0} in the role of {1}."),
    ("rename", "old", "new", "Moon", "Star", "Use {1} as the new name for folder {0}."),
    ("lend", "lender", "borrower", "Raj", "Mae", "Log the loan: {0} lent the drill to {1}."),
    ("tow", "tug", "barge", "Blue", "Red", "Send tug {0} to tow barge {1}."),
    ("adopt", "pet", "adopter", "Sam", "Lou", "Register {1} as the adopter of pet {0}."),
    ("mount", "print", "frame", "18", "23", "Put print {0} in frame {1}."),
    ("assign", "locker", "badge", "52", "61", "For badge {1}, allocate locker {0}."),
    ("patch", "input", "output", "7", "3", "Connect output {1} to input {0}."),
)


def _ordered_cases() -> Iterator[dict]:
    for i, (action, left, right, x, y, text) in enumerate(_MOVES):
        name = f"r{64 - i}"
        for step in (1, -1):
            params = (left, right)[::step]
            tools = [(name, params, f"Perform the {action} operation. Pass values in parameter order.")]
            for values in ((x, y), (y, x)):
                yield _record("argument_order", i, text.format(*values), _call(name, *values[::step]), tools)


# In each row the two substitutions give a true and a false statement, respectively.
_DECISIONS = (
    ("The ramp takes loads up to 80 kg. Is a {} kg load allowed?", "80", "81"),
    ("We close at six. Did the bell ring before closing if it rang at {} pm?", "5", "7"),
    ("The seed tin is {} the lamp. Is the lamp above the tin?", "below", "above"),
    ("Only striped flags count. Does a {} flag count?", "striped", "plain"),
    ("I'm packing 9 mugs. With room for {} mugs, will they all fit?", "10", "8"),
    ("Mia finished after Jo. Was {} first out of those two?", "Jo", "Mia"),
    ("The fare is 4 coins. I've got {} coins. Can I pay in full?", "4", "3"),
    ("The plaque reads WEST. Does it match the word {}?", "WEST", "EAST"),
    ("The owl landed {} the crow did. Did the crow land first?", "after", "before"),
    ("A full vote takes at least 12 members. We have {} here. Is that enough?", "13", "11"),
    ("The lid must be wider than 5 cm. Does a width of {} cm qualify?", "6", "5"),
    ("The blue cord is shorter than the tan one. Is the {} cord longer?", "tan", "blue"),
)

_STORIES = (
    ("We had 8 reeds and used {} for a basket. How many reeds remain?", 2, 5, -1, 8),
    ("There were 3 gulls on the rail. Another {} landed. How many are there now?", 6, 4, 1, 3),
    ("My loom had 9 threads. I cut out {} of them. How many are left?", 4, 7, -1, 9),
    ("A choir of 5 gained {} new members. What's the new head count?", 2, 3, 1, 5),
    ("I set out 7 cones. The wind knocked {} down. How many are still upright?", 3, 1, -1, 7),
    ("A pond held 4 frogs until {} jumped in. How many frogs now?", 5, 2, 1, 4),
    ("Our press made 6 prints this morning and {} this afternoon. How many in total?", 1, 3, 1, 6),
    ("We lit 8 candles. I blew out {}. How many stayed lit?", 5, 1, -1, 8),
    ("My kite rose 2 meters, then another {} meters. How far did it rise altogether?", 7, 4, 1, 2),
    ("The potter made 9 bowls but {} broke. How many survived?", 2, 6, -1, 9),
    ("A raft carried 3 scouts. Then {} climbed aboard. How many scouts are aboard now?", 2, 5, 1, 3),
    ("I brought 6 buns and gave away {}. How many do I still have?", 4, 1, -1, 6),
)


def cases() -> Iterator[dict]:
    """Yield all blind records, keeping each contrast group contiguous."""
    yield from _desk_cases()
    yield from _ordered_cases()
    for i, (question, yes, no) in enumerate(_DECISIONS):
        for fact, label in ((yes, "YES"), (no, "NO")):
            yield _record("decision", i, question.format(fact) + " Reply with exactly YES or NO.", label)
    for i, (question, x, y, sign, start) in enumerate(_STORIES):
        for count in (x, y):
            prompt = question.format(count) + " Give just the digit."
            yield _record("story", i, prompt, str(start + sign * count))
