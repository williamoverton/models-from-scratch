from functools import partial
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


LABELS = (
    "Start",
    "Begin",
    "Main Text",
    "Read Here",
    "Opening",
    "First Section",
    "Introduction",
    "Reading Guide",
)
ROLES = ("bodymatter", "cover", "toc", "bibliography")
SECTION_NAMES = (
    "opening",
    "introduction",
    "part-one",
    "part-two",
    "part-three",
    "overview",
    "chapter-one",
    "chapter-two",
    "chapter-three",
    "prologue",
    "epilogue",
    "reading-guide",
    "preface",
    "notes",
    "sources",
    "appendix",
    "glossary",
    "timeline",
)
NON_BODY_TYPES = ("frontmatter", "backmatter", "unspecified")


def _catalog():
    rng = Random(555384)
    books = {}
    for index, number in enumerate(rng.sample(range(100, 999), 480)):
        directory = rng.choice(("", "text/", "chapters/", "content/", "sections/"))
        hrefs = tuple(
            f"{directory}{name}.xhtml"
            for name in rng.sample(SECTION_NAMES, rng.randrange(5, 11))
        )
        linear = rng.sample(hrefs, rng.randint(2, len(hrefs)))
        first = linear[0]
        alternative = rng.choice([href for href in hrefs if href != first])
        first_label, later_label, duplicate_label = rng.sample(LABELS, 3)
        toc = {
            first_label: (first,),
            later_label: (alternative,),
            duplicate_label: tuple(rng.sample(hrefs, 2)),
        }
        # Package spine, navigation markup, and section markup are distinct records.
        landmarks = {
            role: rng.choice(hrefs)
            for role in rng.sample(ROLES, rng.randrange(1, len(ROLES) + 1))
        }
        semantics = {
            href: rng.choice((*NON_BODY_TYPES, "bodymatter")) for href in hrefs
        }
        semantics[first] = "bodymatter" if index % 2 else rng.choice(NON_BODY_TYPES)
        books[f"E{number}"] = (toc, linear, landmarks, semantics)
    return books


BOOKS = _catalog()


def toc_entry(book, label):
    targets = BOOKS[book][0].get(label, ())
    return {
        "status": {0: "absent", 1: "unique", 2: "ambiguous"}[len(targets)],
        "href": ", ".join(targets) or "none",
    }


def linear_spine(book):
    linear = BOOKS[book][1]
    return {"first": linear[0], "order": " > ".join(linear)}


def read_landmark(book, role):
    return {"href": BOOKS[book][2].get(role, "not mapped")}


def section_type(book, href):
    return {"type": BOOKS[book][3][href]}


def set_landmark(book, role, href):
    return f"Mapped {role} to {href} in {book}."


def cases(rng, count, kind):
    candidates = []
    for book, (toc, linear, _, semantics) in BOOKS.items():
        labels = []
        for label, targets in toc.items():
            target = targets[0]
            outcome = (
                "ambiguous"
                if len(targets) > 1
                else "spine_conflict"
                if linear[0] != target
                else "confirmed"
                if semantics[target] == "bodymatter"
                else "type_conflict"
            )
            if kind in ("any", outcome):
                labels.append(label)
        if labels:
            candidates.append((book, labels, tuple(semantics)))
    for book, labels, hrefs in rng.sample(candidates, count):
        yield {
            "book": book,
            "label": rng.choice(labels),
            "href": rng.choice(hrefs),
            "role": rng.choice(ROLES),
        }


LOOKUP = Call("toc_entry", save_as="entry", book="{book}", label="{label}")
SPINE = Call("linear_spine", save_as="spine", book="{book}")
TYPE = Call("section_type", save_as="section", book="{book}", href="{entry.href}")
MAP_BODY = User(
    (
        'In {book}, set the bodymatter landmark from TOC label "{label}" only if it has one target, first in the linear spine, explicitly typed bodymatter.',
        'Update only the bodymatter landmark on {book}. Use TOC "{label}" if unique, first in the linear spine, and marked bodymatter in the section itself.',
        'Map bodymatter in {book} to "{label}" from the contents only when unique and verified by both the first linear spine item and the section epub:type.',
    )
)


def _task(task_id, kind, *trace):
    return Task(task_id, (trace,), partial(cases, kind=kind))


SCHEMA = Schema(
    "epub_navigation_landmark_mapping",
    (
        Tool(
            "toc_entry",
            ("toc_targets", "find_contents_label"),
            (
                "Find hrefs for an exact TOC label.",
                "Look up links in the contents nav.",
            ),
            (Parameter(("book", "epub")), Parameter(("label", "heading"))),
        ),
        Tool(
            "linear_spine",
            ("read_linear_spine", "package_order"),
            (
                "Read linear package order.",
                "List spine items that participate in normal reading.",
            ),
            (Parameter(("book", "epub")),),
        ),
        Tool(
            "read_landmark",
            ("landmark_href", "current_nav_role"),
            (
                "Read current landmark for a role.",
                "Find the saved semantic nav target.",
            ),
            (Parameter(("book", "epub")), Parameter(("role", "landmark"))),
        ),
        Tool(
            "section_type",
            ("read_section_type", "content_semantics"),
            (
                "Read section's declared epub:type.",
                "Inspect the target's semantic markup.",
            ),
            (Parameter(("book", "epub")), Parameter(("href", "section"))),
        ),
        Tool(
            "set_landmark",
            ("set_nav_landmark", "remap_landmark"),
            (
                "Set one landmark; leave TOC and spine alone.",
                "Save a role-to-href mapping in landmark nav only.",
            ),
            (
                Parameter(("book", "epub")),
                Parameter(("role", "landmark")),
                Parameter(("href", "target")),
            ),
        ),
    ),
    (
        _task(
            "find_contents_entry",
            "any",
            User(
                (
                    'Which hrefs does the contents label "{label}" point to in {book}?',
                    'Read the TOC link targets for "{label}" in {book}; don’t use the spine.',
                    'Find "{label}" in {book}’s contents nav, including duplicate targets if present.',
                )
            ),
            LOOKUP,
            Assistant(("TOC target status: {entry.status}. Href(s): {entry.href}.",)),
        ),
        _task(
            "read_linear_order",
            "any",
            User(
                (
                    "What is the linear reading sequence in the package spine for {book}?",
                    "Show normal reading order for {book} from its spine, not the contents links.",
                    "List the linear spine items in {book}, excluding any non-linear entries.",
                )
            ),
            SPINE,
            Assistant(("Linear package order: {spine.order}.",)),
        ),
        _task(
            "read_saved_landmark",
            "any",
            User(
                (
                    "Where does the saved {role} landmark point in {book}? No changes.",
                    "Look up the {role} nav landmark already mapped in {book}.",
                    "I need the current semantic nav target for {role} in {book}, not a suggested target.",
                )
            ),
            Call("read_landmark", book="{book}", role="{role}"),
            Assistant(("{role}: {result.href}.",)),
        ),
        _task(
            "read_declared_section_type",
            "any",
            User(
                (
                    "What epub:type is actually declared on {href} in {book}? Don't infer it from navigation.",
                    "Read the semantic markup of {book}'s {href}, not the landmark or the contents.",
                    "Tell me the declared section role of {href} in {book}; say if it's unspecified.",
                )
            ),
            Call("section_type", book="{book}", href="{href}"),
            Assistant(("Declared type: {result.type}.",)),
        ),
        _task(
            "set_confirmed_landmark",
            "confirmed",
            MAP_BODY,
            LOOKUP,
            SPINE,
            TYPE,
            Call("set_landmark", book="{book}", role="bodymatter", href="{entry.href}"),
            Assistant(
                (
                    "The unique TOC link agrees with the spine and markup. {result} The TOC and spine are unchanged.",
                )
            ),
        ),
        _task(
            "withhold_ambiguous_targets",
            "ambiguous",
            MAP_BODY,
            LOOKUP,
            Assistant(
                ("No change: the TOC label points to multiple targets ({entry.href}).",)
            ),
        ),
        _task(
            "withhold_spine_conflict",
            "spine_conflict",
            MAP_BODY,
            LOOKUP,
            SPINE,
            Assistant(
                (
                    "No change: the TOC links to {entry.href}, but the linear spine starts at {spine.first}.",
                )
            ),
        ),
        _task(
            "withhold_unconfirmed_type",
            "type_conflict",
            MAP_BODY,
            LOOKUP,
            SPINE,
            TYPE,
            Assistant(
                (
                    "No change: {entry.href} starts the linear spine but its declared type is {section.type}, not bodymatter.",
                )
            ),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    fn.__name__: (direct_case, fn)
    for fn in (toc_entry, linear_spine, read_landmark, section_type, set_landmark)
}
