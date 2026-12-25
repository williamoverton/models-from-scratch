"""Contrast the subject, requested field, and need for a lookup independently."""

import random

_FIELDS = {
    "team": {
        "meeting point": ("West Gate", "Lake Pavilion", "Oak Hall", "North Lawn"),
        "shift length": ("2 hours", "3 hours", "4 hours", "5 hours"),
        "shirt color": ("teal", "orange", "purple", "green"),
        "check-in time": ("8:15 am", "9:30 am", "10:00 am", "1:45 pm"),
    },
    "book": {
        "shelf code": ("F14", "B27", "C32", "G16"),
        "binding": ("hardcover", "paperback", "spiral", "saddle stitch"),
        "publication year": ("1987", "1996", "2004", "2019"),
        "language": ("French", "English", "Italian", "Spanish"),
    },
    "dome": {
        "observing target": ("Saturn", "M31", "Jupiter", "M42"),
        "session length": ("45 minutes", "90 minutes", "60 minutes", "75 minutes"),
        "start time": ("9:10 pm", "10:15 pm", "8:45 pm", "11:00 pm"),
        "telescope type": ("refractor", "reflector", "catadioptric"),
    },
}


def _scene(rng, domain):
    """Return two names, a referring phrase and a context template targeting {0}."""
    if domain == "team":
        names = rng.sample(("Finch", "Otter", "Heron", "Fox", "Lynx", "Wren"), 2)
        item = rng.choice(("festival banner", "relay baton", "route map", "scoreboard"))
        context = rng.choice((
            f"At the fair, team {{1}} handed the {item} to team {{0}}.",
            f"Team {{0}} just took the {item} from team {{1}} at the festival.",
            f"The {item} was with team {{1}}. They just passed it to team {{0}}.",
        ))
        return names, f"the team that now has the {item}", context

    if domain == "book":
        names = rng.sample(("River Birds", "Hidden Paths", "Salt Wind", "Wild Iris", "Blue Ice"), 2)
        small, large = sorted(rng.sample(range(48, 321, 4), 2))
        order, a, b = rng.choice((("fewer", small, large), ("more", large, small)))
        context = rng.choice((
            f"The catalog lists {{0}} at {a} pages and {{1}} at {b} pages.",
            f"I counted {b} pages in {{1}} and {a} in {{0}}.",
            f"Page counts: {{0}}, {a}; {{1}}, {b}.",
        ))
        return names, f"the book with {order} pages", context

    names = rng.sample(("Aspen", "Cedar", "Maple", "Willow", "Birch", "Pine"), 2)
    first, second = rng.sample(("Mira", "Kai", "Rosa", "Leo", "Nell", "Finn"), 2)
    context = rng.choice((
        f"Tonight at the observatory, {first} is assigned to dome {{0}} and {second} to dome {{1}}.",
        f"Tonight's dome roster: {{1}} for {second}, {{0}} for {first}.",
        f"{second} is observing in dome {{1}} tonight. {first} is in dome {{0}}.",
    ))
    return names, f"{first}'s dome", context


def group(index: int) -> list[dict]:
    """Build three minimal pairs, rotating which domain teaches each decision."""
    rng = random.Random(f"composed_lessons:{index}")
    cases = []
    domains = rng.sample(list(_FIELDS), 3)
    for contrast, domain in zip(("subject", "field", "evidence"), domains):
        entities, subject, template = _scene(rng, domain)
        fields = rng.sample(list(_FIELDS[domain]), rng.randint(2, 4))
        parameter = "title" if domain == "book" else f"{domain}_name"
        aliases = rng.sample(("reed", "delta", "opal", "arc", "brook", "elm"), len(fields))
        tools = []
        operations = {}
        for field, alias in zip(fields, aliases):
            key = field.replace(" ", "_").replace("-", "_")
            name = rng.choice((alias, f"read_{alias}", f"get_{key}", f"{domain}_{key}"))
            operations[field] = name
            description = rng.choice((
                f"Find the {field} for a {domain} by {parameter.replace('_', ' ')}.",
                f"Return the {domain}'s {field} given its {parameter.replace('_', ' ')}.",
            ))
            tools.append({"name": name, "description": description, "parameters": [parameter]})
        rng.shuffle(tools)

        question = rng.choice((
            f"What's the {{}} for {subject}?",
            f"For {subject}, what is the {{}}?",
            f"Tell me the {{}} for {subject}.",
        ))
        suffix = rng.choice(("", "", " Just the value, please.", " Value only."))
        note = rng.choice(("For {}, the {} is {}.", "My notes give {}'s {} as {}."))
        # Keep the supplied value fixed when changing which record it describes.
        value, alternative = rng.sample(_FIELDS[domain][fields[0]], 2)
        for side in (0, 1):
            target = side if contrast == "subject" else 0
            entity = entities[target]
            context = template.format(entity, entities[1 - target])
            field = fields[side] if contrast == "field" else fields[0]
            answer = value
            if contrast == "evidence":
                context += " " + note.format(entities[side], field, value)
                if side:
                    answer = alternative
            elif side:
                answer = alternative if contrast == "subject" else rng.choice(_FIELDS[domain][field])

            prompt = f"{context} {question.format(field)}{suffix}"
            messages = [{"role": "user", "content": prompt}]
            if contrast != "evidence" or side:
                call = {"name": operations[field], "arguments": [entity]}
                messages.append({"role": "assistant", "tool_call": call})
                messages.append({"role": "tool", "content": answer})
            reply = answer if suffix else f"The {field} for {entity} is {answer}."
            messages.append({"role": "assistant", "content": reply})
            cases.append({
                "tools": tools,
                "messages": messages,
                "execution": {
                    "schema_id": f"composed_{domain}_{index}",
                    "task_id": f"composed_{index}_{contrast}_{side}",
                },
            })
    return cases
