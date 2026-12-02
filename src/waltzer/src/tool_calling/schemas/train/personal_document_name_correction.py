"""Name-only edits to fictional document copies; registry identifiers stay private."""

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


FIELDS = ("record name", "display name")
NAME_RULES = {
    "course card": "The display name appears at the top of the card.",
    "studio pass": "The display name goes on the front of the pass.",
    "club certificate": "The display name prints on the recipient line.",
}
GIVEN_NAMES = (
    ("Nella", "Nell"),
    ("Oren", "Ren"),
    ("Tamsin", "Tam"),
    ("Ivor", "Ivo"),
    ("Selah", "Sel"),
    ("Miro", "Mir"),
    ("Maribel", "Mari"),
    ("Alina", "Ali"),
    ("Rosalie", "Rosie"),
    ("Finnian", "Finn"),
    ("Corinne", "Cori"),
    ("Emmett", "Em"),
    ("Juniper", "June"),
    ("Isadora", "Isa"),
    ("Cassian", "Cas"),
    ("Theodore", "Theo"),
)
SURNAMES = (
    "Voss",
    "Pell",
    "Rook",
    "Bell",
    "Reed",
    "Hale",
    "Ford",
    "Shaw",
    "Nash",
    "Vale",
    "Ward",
    "Kerr",
    "Lake",
    "Moss",
    "Mills",
    "Dale",
    "Wren",
    "West",
    "Dunn",
    "King",
)


def _sample_copies():
    # Build a fixed fictional index. Each surname has two folders for the same document type.
    rng = Random("sample document index")
    folders = [
        f"{tree} {wing}"
        for tree in (
            "Maple",
            "Cedar",
            "Alder",
            "Birch",
            "Elm",
            "Ash",
            "Oak",
            "Willow",
            "Holly",
            "Hazel",
        )
        for wing in ("North", "South", "East", "West")
    ]
    rng.shuffle(folders)
    for surname in SURNAMES:
        document = rng.choice(tuple(NAME_RULES))
        for given, short in rng.sample(GIVEN_NAMES, 2):
            folder = folders.pop()
            recorded = f"{given} {surname}"
            display = rng.choice((f"{short} {surname}", f"{given[0]}. {surname}"))
            proof = rng.choice(
                (recorded, display, f"{short} {surname}", f"{given[0]}. {surname}")
            )
            yield folder, (document, surname, recorded, display, proof)


COPIES = dict(_sample_copies())


def cases(rng, count):
    folders = tuple(COPIES)
    for _ in range(count):
        folder = rng.choice(folders)
        document, surname, recorded, display, proof = COPIES[folder]
        index = rng.randrange(len(FIELDS))
        current = (recorded, display)[index]
        requested = tuple(
            name
            for variants in GIVEN_NAMES
            for given in variants
            if (name := f"{given} {surname}") not in (recorded, display)
        )
        replacement = rng.choice(requested)
        stale = tuple(
            name
            for name in (recorded, display, proof, rng.choice(requested))
            if name != current
        )
        yield {
            "folder": folder,
            "document": document,
            "surname": surname,
            "field": FIELDS[index],
            "replacement": replacement,
            "expected": current if rng.randrange(2) == 0 else rng.choice(stale),
        }


def find_folders(surname):
    return ", ".join(
        folder for folder, (_, family, _, _, _) in COPIES.items() if family == surname
    )


def read_names(folder, field):
    _, _, recorded, display, _ = COPIES[folder]
    names = {"record name": recorded, "display name": display}
    return names if field == "both" else {"value": names[field]}


def correct_name(folder, field, old_name, new_name):
    if field not in FIELDS or read_names(folder, field)["value"] != old_name:
        return {"summary": "No edit: the name field or previous value does not match."}
    return {
        "summary": f"Changed {field} from {old_name} to {new_name}. The other name field and private identifier were untouched."
    }


def name_rules(document):
    return f"{NAME_RULES[document]} The record name is stored separately. Neither name edit changes the private identifier."


def print_name(folder):
    return COPIES[folder][4]


SCHEMA = Schema(
    id="personal_document_name_correction",
    offer_all_tools=True,
    tools=(
        Tool(
            "locate",
            ("find_sample_folders", "search_copy_index"),
            (
                "Find public fictional folder labels by surname; private IDs are never returned.",
                "Search the sample copy index for a surname and list its folder labels.",
            ),
            (Parameter(("surname", "family_name")),),
        ),
        Tool(
            "names",
            ("read_sample_names", "open_name_fields"),
            (
                "Read one exact name field or both editable names on a fictional copy.",
                "Get the selected name (or both) by public folder label, without exposing the private ID.",
            ),
            (
                Parameter(("folder", "folder_label")),
                Parameter(("field", "name_field_or_both")),
            ),
        ),
        Tool(
            "correct",
            ("correct_sample_name", "replace_copy_name_field"),
            (
                "Replace one exact name field on a fictional copy if its previous value matches.",
                "Update only the specified copy name, guarded by the current name; keep its private ID unchanged.",
            ),
            (
                Parameter(("folder", "folder_label")),
                Parameter(("field", "name_field")),
                Parameter(("old_name", "expected_name")),
                Parameter(("new_name", "replacement")),
            ),
        ),
        Tool(
            "rules",
            ("get_copy_name_rules", "explain_document_names"),
            (
                "Describe name-field rules for a fictional document type without reading a person’s copy.",
                "Look up what record and display names mean for a sample document type.",
            ),
            (Parameter(("document", "document_type")),),
        ),
        Tool(
            "proof",
            ("read_printed_name", "open_copy_proof_name"),
            (
                "Read only the name line on the existing fictional print proof.",
                "Look up the proof’s rendered name by folder, without opening the stored copy.",
            ),
            (Parameter(("folder", "folder_label")),),
        ),
    ),
    tasks=(
        Task(
            "spelling_edit",
            (
                (
                    User(
                        (
                            "In the fictional {folder} folder, change only the {field} on the {document} to {replacement}. Read its current value first. Leave the private identifier alone.",
                            "Please correct the sample {document} in {folder}: check the old {field}, then replace just that field with {replacement}. Do not expose or change its ID.",
                            "For sample folder {folder}, look up the current {field} and set that field only to {replacement}. Keep the document identifier private and unchanged.",
                        )
                    ),
                    Call(
                        "names", save_as="current", folder="{folder}", field="{field}"
                    ),
                    Call(
                        "correct",
                        folder="{folder}",
                        field="{field}",
                        old_name="{current.value}",
                        new_name="{replacement}",
                    ),
                    Assistant(("{result.summary}",)),
                ),
            ),
            cases,
        ),
        Task(
            "compare_and_replace",
            (
                (
                    User(
                        (
                            "On the sample {document} in {folder}, replace only the {field} with {replacement} if it still reads {expected}. Don’t expose the private ID.",
                            "Make this guarded edit to the fictional copy in {folder}: change {field} from {expected} to {replacement}, but leave it alone if the old text doesn’t match.",
                            "Set the {field} to {replacement} in sample folder {folder} only if its current value is exactly {expected}. Keep every other field intact.",
                        )
                    ),
                    Call(
                        "correct",
                        folder="{folder}",
                        field="{field}",
                        old_name="{expected}",
                        new_name="{replacement}",
                    ),
                    Assistant(("{result.summary}",)),
                ),
            ),
            cases,
        ),
        Task(
            "surname_correction",
            (
                (
                    User(
                        (
                            "Change the display name on the fictional {document} for someone named {surname} to {replacement}. I don’t know the folder; don’t show any private IDs.",
                            "I need the sample {document} display name for {surname} set to {replacement}. All I have to identify the copy is the surname; keep IDs private.",
                            "The sample {surname} {document} should say {replacement} in the display-name field, but I can only give you the family name. Please don’t return identifiers.",
                        )
                    ),
                    Call("locate", surname="{surname}"),
                    Assistant(
                        (
                            "Nothing was changed. Both sample folders match: {result}. Which folder should I use?",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "name_correction_request",
            (
                (
                    User(
                        (
                            "Fix the name to {replacement} on the fictional copy in {folder}. Show both name fields first; I’m not sure which one needs fixing.",
                            "The sample {document} in {folder} ought to say {replacement}, but I don’t know which field needs an edit. Read both so I can choose.",
                            "Can you help correct the name on the training copy in {folder} to {replacement}? Read both names because I haven’t picked a field.",
                        )
                    ),
                    Call("names", folder="{folder}", field="both"),
                    Assistant(
                        (
                            "I haven’t edited the copy. Its record name is {result.record name} and its display name is {result.display name}. Which field should I replace?",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "field_usage",
            (
                (
                    User(
                        (
                            "In a fictional {document}, what does the display name control? Don’t open an individual copy.",
                            "Explain the two name fields for the sample {document} type, without reading any personal details.",
                            "Which name goes on the public face of a sample {document}? Just look up the field rules.",
                        )
                    ),
                    Call("rules", document="{document}"),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "existing_print",
            (
                (
                    User(
                        (
                            "What name was actually printed on the existing fictional {document} proof in {folder}? No edits or identifiers.",
                            "Read just the name line from the sample print proof in {folder}, not the stored name fields.",
                            "For {folder}, tell me what name the latest saved print proof shows. Leave the sample copy alone.",
                        )
                    ),
                    Call("proof", folder="{folder}"),
                    Assistant(("The saved proof reads {result}.",)),
                ),
            ),
            cases,
        ),
    ),
)


SIMULATIONS = {
    "locate": (direct_case, find_folders),
    "names": (direct_case, read_names),
    "correct": (direct_case, correct_name),
    "rules": (direct_case, name_rules),
    "proof": (direct_case, print_name),
}
