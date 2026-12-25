"""Paired, self-contained application questions for final evaluation."""


def _case(family, index, menu, parameters, prompt, action, arguments, answer):
    """Keep menu order fixed for both members, independent of the requested action."""
    order = reversed(menu) if index in (1, 2, 4, 7) else menu
    tools = [
        {"name": name, "description": description, "parameters": list(parameters)}
        for name, description, _ in order
    ]
    call = result = None
    if action is not None:
        name, _, field = menu[action]
        call = {"name": name, "arguments": list(arguments)}
        result = f"{' / '.join(arguments)} | {field}: {answer}"
    return {
        "family": family, "pair": str(index + 1), "tools": tools, "prompt": prompt,
        "call": call, "result": result, "answer": answer,
    }


def _ferries():
    """Change the requested timetable field, preserving the direction of travel."""
    menu = (
        ("first_sailing", "First ferry departure time from origin to destination today.", "First"),
        ("last_sailing", "Last ferry departure time from origin to destination today.", "Last"),
    )
    routes = (
        ("Keld", "Bray", "From Keld to Bray today, when does the {} ferry leave? Time only.", "06:40", "20:15"),
        ("Moss", "Crag", "I'm heading to Crag from Moss. Just the {} departure time today, please.", "07:25", "22:05"),
        ("Loft", "Dune", "Loft to Dune by ferry: give only today's {} sailing time.", "05:55", "19:35"),
        ("Haven", "Reed", "For Reed, leaving Haven today, what's the {} boat out? Just the time.", "08:10", "21:50"),
        ("Slate", "Birch", "Destination Birch, origin Slate. When is today's {} departure? Time alone.", "06:05", "18:45"),
        ("Cove", "Bell", "Boarding at Cove for Bell today. I need only the {} departure time.", "07:30", "23:10"),
        ("Pine", "Oar", "To Oar from Pine, what time does today's {} ferry set off? Time only.", "05:20", "20:55"),
        ("West", "Gull", "I'm sailing from West to Gull. Send just today's {} departure time.", "09:15", "17:40"),
    )
    for i, (origin, destination, question, first, last) in enumerate(routes):
        for action, answer in enumerate((first, last)):
            words = ("earliest", "latest") if i in (1, 4, 5, 7) else ("first", "last")
            yield _case("ferries", i, menu, ("origin", "destination"), question.format(words[action]),
                        action, (origin, destination), answer)


def _collection():
    """Resolve an exhibit label to an accession code before lookup."""
    menu = (
        ("folio", "Find the gallery displaying an object by accession code.", "Gallery"),
        ("quill", "Find the main material of an object by accession code.", "Main material"),
    )
    entries = (
        (0, "The {} is on my list. Which gallery displays it? Name only.", "urn", "K31", "Orchid", "vase", "J82", "Dawn"),
        (1, "What is the {} mainly made of? One material only.", "brooch", "Q17", "silver", "ring", "Q70", "gold"),
        (0, "Just the gallery name for the {}, please.", "kite", "T45", "Sky", "glider", "S53", "Wind"),
        (1, "Give only the main material of the {}.", "mask", "D96", "cedar", "bust", "D68", "marble"),
        (1, "For the {}, what's the primary material? Material alone.", "flute", "P14", "bamboo", "horn", "P41", "brass"),
        (0, "Where can I see the {}? Reply with just the gallery name.", "clock", "M65", "Opal", "sundial", "N38", "Ember"),
        (1, "I need the main material for the {} and nothing else.", "shawl", "F28", "silk", "rug", "F29", "wool"),
        (0, "Which gallery has the {} on view? Just its name.", "map", "V73", "Voyage", "globe", "X57", "Atlas"),
    )
    for i, (action, question, a, x, left, b, y, right) in enumerate(entries):
        evidence = f"Accession codes: {a} {x}, {b} {y}." if i % 2 else f"Catalogue: {x} = {a}; {y} = {b}."
        for item, code, answer in ((a, x, left), (b, y, right)):
            prompt = f"{evidence} {question.format(item)}"
            yield _case("collection", i, menu, ("accession",), prompt, action, (code,), answer)


def _records(family, menu, parameter, rows):
    """Supply one current field and vary which field the user asks for."""
    for i, (key, known, evidence, question, left, right) in enumerate(rows):
        for action, answer in enumerate((left, right)):
            field = menu[action][2]
            prompt = f"{evidence} {question.format(field)}"
            yield _case(family, i, menu, (parameter,), prompt,
                        None if action == known else action, (key,), answer)


def applications():
    """Yield two independent dictionaries per family-local pair identifier."""
    yield from _ferries()
    yield from _collection()
    yield from _records("workshops", (
        ("room_lookup", "Look up a workshop's assigned room by session code.", "room"),
        ("desk_lookup", "Look up a workshop's check-in desk by session code.", "check-in desk"),
    ), "session", (
        ("W62", 0, "W62 meets in Juniper.", "What's the {}? Name only.", "Juniper", "Amber"),
        ("C18", 1, "For C18, check in at the Coral desk.", "Give only the {} name.", "Loft", "Coral"),
        ("B47", 1, "B47 has the Lake desk for check-in.", "Which {} is assigned? Just the name.", "Elm", "Lake"),
        ("A95", 0, "The room for A95 is Willow.", "I only need the name of the {}.", "Willow", "East"),
        ("H23", 1, "Session H23: check-in desk Violet.", "What's my {} called? Name alone.", "Ash", "Violet"),
        ("L76", 0, "L76 is in the Orchard room.", "Send just the {} name for my notes.", "Orchard", "Blue"),
        ("R54", 0, "My workshop R54 uses room Cedar.", "Which {} do I use? Only its name.", "Cedar", "South"),
        ("S39", 1, "The Pearl desk handles check-in for S39.", "Just the {} name, please.", "Wren", "Pearl"),
    ))
    yield from _records("repairs", (
        ("delta", "Read the quoted parts cost in dollars for a repair ticket.", "parts"),
        ("sigma", "Read the quoted labor cost in dollars for a repair ticket.", "labor"),
    ), "ticket", (
        ("GX3", 1, "Ticket GX3 quotes $85 for labor.", "How much for {}? Amount only.", "$42", "$85"),
        ("VT7", 1, "Labor comes to $135 on quote VT7.", "Give just the {} cost.", "$76", "$135"),
        ("BR2", 0, "Repair BR2 has $53 in parts on the quote.", "What's the {} charge? Price only.", "$53", "$92"),
        ("NX8", 0, "NX8 estimate: parts $119.", "I need the amount for {} only.", "$119", "$65"),
        ("PL5", 0, "The shop quoted $34 for parts on PL5.", "What did they quote for {}? Amount alone.", "$34", "$105"),
        ("KF4", 1, "KF4 lists labor at $78.", "Send only the quoted {} amount.", "$148", "$78"),
        ("YD6", 0, "On ticket YD6 the parts estimate is $97.", "How much is {}? Just the dollar amount.", "$97", "$56"),
        ("UM9", 1, "My UM9 repair estimate shows $125 in labor.", "What's the figure for {}? Amount only.", "$81", "$125"),
    ))
