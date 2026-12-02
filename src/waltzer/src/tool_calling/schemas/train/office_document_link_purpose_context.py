"""Derive link labels from one occurrence and confirmed local destination metadata."""

from functools import partial
from itertools import product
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


TITLES = {
    "access map": ("Access Map", "Arrival Map"),
    "meeting agenda": ("Meeting Agenda", "Meeting Plan"),
    "room directory": ("Room Directory", "Room Finder"),
    "event calendar": ("Event Calendar", "Events Diary"),
    "shift roster": ("Shift Roster", "Duty List"),
    "visitor guide": ("Visitor Guide", "Guest Guide"),
    "travel policy": ("Travel Policy", "Travel Rules"),
    "weather plan": ("Weather Plan", "Weather Protocol"),
    "service directory": ("Service Directory", "Service Index"),
    "application form": ("Application Form", "Application Sheet"),
    "training booklet": ("Training Booklet", "Training Guide"),
    "repair schedule": ("Repair Schedule", "Repair Timetable"),
    "parking rules": ("Parking Rules", "Parking Policy"),
    "safety handbook": ("Safety Handbook", "Safety Manual"),
    "opening hours": ("Opening Hours", "Office Hours"),
}
SITES = (
    "Brook",
    "Meadow",
    "Granite",
    "Lake",
    "Maple",
    "Cedar",
    "Birch",
    "Willow",
    "Heath",
    "Elm",
    "Valley",
    "Hill",
    "Oak",
    "Mill",
    "Bridge",
)
SECTIONS = dict(
    zip(
        SITES,
        (
            "Welcome",
            "Practicalities",
            "Contacts",
            "Overview",
            "Next steps",
            "Resources",
            "Orientation",
            "Getting there",
            "Policies",
            "In the building",
            "Preparation",
            "Working hours",
            "On the day",
            "After arrival",
            "Directories",
        ),
        strict=True,
    )
)


def _fixtures():
    rng = Random(23085)
    states = ("ready", "current", "context", "missing", "conflict")
    worlds = list(product(TITLES, SITES, states))
    rng.shuffle(worlds)
    slugs = rng.sample(range(0x1000, 0xFFFF), len(worlds))
    captures = Random("document link captures").sample(range(1 << 24), len(worlds))
    for number, (topic, site, state) in enumerate(worlds):
        link = f"H{number:04d}"
        url, nearby, second, third = (
            f"https://docs.test/{slugs[number]:04x}{suffix}"
            for suffix in rng.sample("abcdef", 4)
        )
        section = f"{SECTIONS[site]} · {topic}"
        verb = rng.choice(("Read", "View", "Open"))
        other_verb = rng.choice([v for v in ("Read", "View", "Open") if v != verb])
        destination_site, nearby_site = rng.sample(SITES, 2)
        title = f"{destination_site} {rng.choice(TITLES[topic])}"
        other_title = f"{nearby_site} {rng.choice(TITLES[topic])}"
        label = f"{verb} {title}"
        alternatives = (
            "Here",
            "Details",
            f"{verb} {topic}",
            f"{verb} {other_title}",
            f"{other_verb} {title}",
        )
        old = label if state == "current" else rng.choice(alternatives)
        if state in ("context", "missing", "conflict"):
            old = rng.choice((old, old, label))
        actions = [verb, other_verb] if state == "context" else [verb]
        rng.shuffle(actions)
        cards = [(nearby, other_title)]
        if state == "missing":
            cards.extend(((second, title), (third, other_title)))
        elif state == "conflict":
            cards.extend(((url, title), (url, other_title)))
        else:
            cards.extend(((url, title), (second, rng.choice((title, other_title)))))
        rng.shuffle(cards)
        peer1, peer2 = (f"H{n:04d}" for n in rng.sample(range(2000, 9000), 2))
        appearances = [
            (link, old, url),
            (peer1, old, nearby),
            (peer2, f"{other_verb} {topic}", url),
        ]
        rng.shuffle(appearances)
        actual_label, actual_url = rng.choice(
            ((label, url),) * 3 + ((old, url), (label, nearby), (old, nearby))
        )
        problems = []
        if actual_label != label:
            problems.append(f"label is {actual_label!r}, not {label!r}")
        if actual_url != url:
            problems.append(f"URL is {actual_url}, not {url}")
        proof = (
            f"Reader export mismatch: {'; '.join(problems)}."
            if problems
            else f"Reader export shows {label!r} and the original URL."
        )
        reason = {
            "context": "The local use doesn't identify one action. Which action should the label express?",
            "missing": "The destination catalog has no entry for the exact URL.",
            "conflict": "Two different titles are recorded for the exact URL. Which is approved?",
            "current": f"The label already reads {label!r}.",
        }.get(state, "")
        inventory = (
            f"{peer1} uses the same label ({old!r}) but goes to {nearby}; "
            f"{peer2} repeats {link}'s destination, {url}."
        )
        yield (
            link,
            {
                "key": (topic, site),
                "state": state,
                "url": url,
                "actions": actions,
                "old": old,
                "section": section,
                "capture": f"{captures[number]:06x}" if state == "ready" else None,
                "cards": cards,
                "label": label,
                "appearances": appearances,
                "inventory": inventory,
                "proof": proof,
                "reason": reason,
                "out": (actual_label, actual_url),
            },
        )


LINKS = dict(_fixtures())
DESTINATIONS = {record["url"]: record["cards"] for record in LINKS.values()}


def _local(link):
    record = LINKS[link]
    return {
        "section": record["section"],
        "text": record["old"],
        "url": record["url"],
        "local_actions": record["actions"],
    }


def _destination(url):
    return {"url_titles": DESTINATIONS[url]}


def _inventory(link):
    record = LINKS[link]
    return {"section": record["section"], "link_label_url": record["appearances"]}


def _label(link, text):
    record = LINKS[link]
    titles = {title for url, title in record["cards"] if url == record["url"]}
    actions = record["actions"]
    if (
        len(titles) != 1
        or len(actions) != 1
        or text != f"{actions[0]} {next(iter(titles))}"
        or text == record["old"]
    ):
        raise ValueError("Expected one supported replacement label")
    return {"capture": record["capture"]}


def _export(link, capture):
    record = LINKS[link]
    if record["capture"] is None or capture != record["capture"]:
        raise ValueError("Capture belongs to another link")
    text, url = record["out"]
    return {"text": text, "url": url}


def _cases(rng, count, *, states=None):
    pool = {}
    for link, record in LINKS.items():
        if states is None or record["state"] in states:
            pool.setdefault(record["key"], []).append(link)
    for key in rng.sample(tuple(pool), count):
        link = rng.choice(pool[key])
        record = LINKS[link]
        yield {
            name: record[name]
            for name in ("url", "label", "inventory", "reason", "proof")
        } | {"link": link}


LINK = Parameter(("link", "occurrence"))
URL = Parameter(("url", "href"))
LOCAL = Call("local", link="{link}", save_as="anchor")
DEST = Call("destination", url="{anchor.url}", save_as="catalog")
PREVIEW = User(
    (
        "Suggest a clearer label for {link} if a single local action and one title for the exact URL support a change. Don't edit.",
        "Read-only label proposal for {link}: combine the local action and verified destination title if both are clear and the label needs it.",
        "For {link}, show a possible label change only with one clear action and one confirmed title at its URL. Leave the document alone.",
    )
)
APPLY = User(
    (
        "Relabel {link} alone if one local action and one title for its exact URL support a change. Preserve the URL and verify both in export.",
        "Fix only {link}'s label if the local action and exact destination title are unambiguous and a change is needed. Check the exported text and URL.",
        "Apply a descriptive label to {link} if justified by a single action and title and it isn't already correct. Don't change its URL; verify in the reader.",
    )
)


def _task(id, steps, *states):
    return Task(id, (steps,), partial(_cases, states=states or None))


SCHEMA = Schema(
    "office_document_link_purpose_context",
    (
        Tool(
            "local",
            ("read_inline_link_context", "inspect_anchor_use"),
            (
                "Read the occurrence's label, URL and local action candidates.",
                "Get current link text and how it is used in place.",
            ),
            (LINK,),
        ),
        Tool(
            "destination",
            ("read_destination_titles", "inspect_local_destination_catalog"),
            (
                "Look up nearby URL/title catalog entries; compare exact URLs.",
                "Get local destination records around the supplied URL.",
            ),
            (URL,),
        ),
        Tool(
            "inventory",
            ("read_neighboring_links", "list_anchor_occurrences"),
            (
                "Read IDs, labels and URLs of the selected and nearby links.",
                "Get neighboring link occurrences for label and URL comparison.",
            ),
            (LINK,),
        ),
        Tool(
            "label",
            ("set_anchor_text", "write_link_label_only"),
            (
                "Change text on one link without changing its destination.",
                "Write a replacement label for the specified occurrence.",
            ),
            (LINK, Parameter(("text", "label"))),
        ),
        Tool(
            "export",
            ("read_link_capture", "inspect_exported_anchor"),
            (
                "Read text and URL from a reader edit capture.",
                "Inspect the exported label and URL for one link.",
            ),
            (LINK, Parameter(("capture", "snapshot"))),
        ),
    ),
    (
        _task(
            "inline-use",
            (
                User(
                    (
                        "What does the text around {link} say the link is for?",
                        "Inspect the current label, address and action at {link}.",
                        "Read {link}'s inline context, not the destination metadata.",
                    )
                ),
                LOCAL,
                Assistant(
                    (
                        "{anchor.text!r} points to {anchor.url}. Local actions: {anchor.local_actions}.",
                    )
                ),
            ),
        ),
        _task(
            "compare-link-occurrences",
            (
                User(
                    (
                        "Around {link}, which other link shares its label but has a different URL, and which repeats its destination?",
                        "Compare the neighboring links with {link}: find the same text at another URL and the repeated URL.",
                        "Find the two kinds of repeats around {link}: matching label/different URL and matching destination.",
                    )
                ),
                Call("inventory", link="{link}", save_as="near"),
                Assistant(("{inventory}",)),
            ),
        ),
        _task(
            "destination-metadata",
            (
                User(
                    (
                        "What title records are on file near {url}?",
                        "Read the destination catalog for {url}, including nearby entries.",
                        "Check the local catalog around {url}. I need the URL/title records.",
                    )
                ),
                Call("destination", url="{url}", save_as="catalog"),
                Assistant(("Catalog records: {catalog.url_titles}.",)),
            ),
        ),
        _task(
            "preview-new-label",
            (
                PREVIEW,
                LOCAL,
                DEST,
                Assistant(("I'd use {label!r} at the same URL. No edit.",)),
            ),
            "ready",
        ),
        _task(
            "preview-no-change",
            (PREVIEW, LOCAL, DEST, Assistant(("{reason} No edit.",))),
            "current",
        ),
        _task(
            "preview-ambiguous-use",
            (PREVIEW, LOCAL, DEST, Assistant(("{reason} No edit.",))),
            "context",
        ),
        _task(
            "preview-unconfirmed-destination",
            (PREVIEW, LOCAL, DEST, Assistant(("{reason} No edit.",))),
            "missing",
            "conflict",
        ),
        _task(
            "apply-new-label",
            (
                APPLY,
                LOCAL,
                DEST,
                Call("label", link="{link}", text="{label}", save_as="edit"),
                Call(
                    "export", link="{link}", capture="{edit.capture}", save_as="reader"
                ),
                Assistant(("{proof}",)),
            ),
            "ready",
        ),
        _task(
            "apply-no-supported-change",
            (APPLY, LOCAL, DEST, Assistant(("{reason} No edit.",))),
            "current",
            "context",
        ),
        _task(
            "apply-unconfirmed-destination",
            (APPLY, LOCAL, DEST, Assistant(("{reason} No edit.",))),
            "missing",
            "conflict",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "local": (direct_case, _local),
    "destination": (direct_case, _destination),
    "inventory": (direct_case, _inventory),
    "label": (direct_case, _label),
    "export": (direct_case, _export),
}
