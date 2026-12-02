"""Project evidenced manuscript substitutions without altering the diplomatic layer."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Line:
    food: str
    timing: str
    struck: str
    additions: tuple[str, str]
    links: tuple[str, ...]
    receipt: str

    def reading(self, duration):
        return f"rest the {self.food} for {duration} {self.timing}"

    @property
    def diplomatic(self):
        text = self.reading(f"⟦{self.struck}⟧")
        return f"{text} / above: {'; '.join(self.additions)}"


def _fixtures():
    rng = Random(83194)
    lines, editions = {}, {}
    foods = (
        "dough",
        "pastry",
        "batter",
        "paste",
        "meringue",
        "filling",
        "custard",
        "mixture",
    )
    timings = (
        "before stirring",
        "before baking",
        "on the shelf",
        "under a cloth",
        "off the heat",
    )
    for struck, food, timing in product(range(5, 45, 5), foods, timings):
        durations = [f"{n} min" for n in range(5, 65, 5) if n != struck]
        for state in ("verified", "reading-drift", "diplomatic-drift", "blocked"):
            locus, receipt = (f"{rng.getrandbits(48):012x}" for _ in range(2))
            additions = tuple(rng.sample(durations, 2))
            chosen, other = rng.sample(additions, 2)
            links = (chosen,)
            if state == "blocked":
                links = rng.choice(((), additions, (f"{struck} min",)))
            row = _Line(food, timing, f"{struck} min", additions, links, receipt)
            lines[locus] = row
            if state != "blocked":
                observed_reading, observed_diplomatic = (
                    row.reading(chosen),
                    row.diplomatic,
                )
                if state == "reading-drift":
                    observed_reading = row.reading(rng.choice((other, row.struck)))
                elif state == "diplomatic-drift":
                    observed_diplomatic = row.reading(row.struck)
                editions[receipt] = {
                    "locus": locus,
                    "reading": observed_reading,
                    "diplomatic": observed_diplomatic,
                }
    return lines, editions


_LINES, _EDITIONS = _fixtures()


def _read_diplomatic(locus):
    return {"text": _LINES[locus].diplomatic}


def _read_links(locus):
    row = _LINES[locus]
    return {"text": row.diplomatic, "links": "; ".join(row.links) or "none recorded"}


def _assess(locus):
    row = _LINES[locus]
    result = {"diplomatic": row.diplomatic}
    if not row.links:
        return result | {"finding": "No replacement pointer is recorded."}
    if len(row.links) != 1:
        return result | {
            "finding": "Both supralinear additions are linked to the strike; neither is singled out."
        }
    replacement = row.links[0]
    if replacement not in row.additions:
        return result | {
            "finding": "The pointer returns to the struck text, not to either addition."
        }
    return result | {
        "replacement": replacement,
        "reading": row.reading(replacement),
        "finding": f"The strike points only to “{replacement}”.",
    }


def _project(locus, replacement):
    if _assess(locus).get("replacement") != replacement:
        raise ValueError("Replacement is not uniquely documented")
    return {"receipt": _LINES[locus].receipt}


def _read_edition(receipt):
    return _EDITIONS[receipt]


def _cases(rng, count, intent):
    pool = {}
    entries = list(_LINES.items())
    rng.shuffle(entries)
    for locus, row in entries:
        evidence = _assess(locus)
        observed = _EDITIONS.get(row.receipt)
        if intent in ("diplomatic", "links", "assess"):
            case = {"locus": locus}
        elif intent == "receipt" and observed is not None:
            case = {"receipt": row.receipt}
        elif intent == "blocked" and "replacement" not in evidence:
            case = {"locus": locus}
        elif observed is not None:
            if observed["reading"] != evidence["reading"]:
                outcome = "reading-drift"
            elif observed["diplomatic"] != evidence["diplomatic"]:
                outcome = "diplomatic-drift"
            else:
                outcome = "verified"
            if intent != outcome:
                continue
            case = {"locus": locus}
        else:
            continue
        pool.setdefault((row.struck, row.food, row.timing), case)
    yield from rng.sample(tuple(pool.values()), count)


_REQUEST = User(
    (
        "For {locus}, project a replacement only in the reading edition and only if one link documents it. Verify both layers; leave the diplomatic text intact.",
        "If {locus} has a unique documented replacement, apply it to the reading layer only. Check that layer and the unchanged diplomatic line afterward.",
        "Check the strike at {locus}. Publish its reading only if the pointer resolves one replacement; verify the reading and preservation of the transcription.",
    )
)
_ASSESS = Call("assess", locus="{locus}", save_as="evidence")
_PROJECT = Call(
    "project", locus="{locus}", replacement="{evidence.replacement}", save_as="write"
)
_VERIFY = Call("receipt", receipt="{write.receipt}", save_as="edition")
_LOCUS = Parameter(("locus", "manuscript_run"))

SCHEMA = Schema(
    "recipe_manuscript_struck_text_reading_layers",
    (
        Tool(
            "diplomatic",
            ("read_diplomatic_line", "get_literal_transcription"),
            (
                "Read the literal line including strike notation and additions.",
                "Return diplomatic text without substituting above-line wording.",
            ),
            (_LOCUS,),
        ),
        Tool(
            "links",
            ("read_replacement_pointers", "get_strike_witnesses"),
            (
                "Read recorded endpoints for the strike without choosing a reading.",
                "List the documented links from the strike to other text.",
            ),
            (_LOCUS,),
        ),
        Tool(
            "assess",
            ("assess_reading_projection", "resolve_struck_passage"),
            (
                "Test for one documented replacement and preview both layers.",
                "Derive a reading only from a unique linked addition.",
            ),
            (_LOCUS,),
        ),
        Tool(
            "project",
            ("publish_reading_layer", "apply_edition_projection"),
            (
                "Project the supported replacement to the reading layer only.",
                "Write the reading edition, preserve diplomatic text, return a receipt.",
            ),
            (_LOCUS, Parameter(("replacement", "linked_addition"))),
        ),
        Tool(
            "receipt",
            ("read_projected_edition", "inspect_edition_receipt"),
            (
                "Read both actual edition layers independently by receipt.",
                "Get the observed reading and source projection from the edition register.",
            ),
            (Parameter(("receipt", "edition_ticket")),),
        ),
    ),
    (
        Task(
            "diplomatic-only",
            (
                (
                    User(
                        (
                            "Quote the diplomatic line at {locus}, with the strike and additions intact.",
                            "What is transcribed literally at {locus}? Keep the mark for the deletion and the above-line words.",
                            "Read the unprojected text at {locus}; I want the strike notation as filed.",
                        )
                    ),
                    Call("diplomatic", locus="{locus}"),
                    Assistant(("{result.text}",)),
                ),
            ),
            partial(_cases, intent="diplomatic"),
        ),
        Task(
            "read-pointers",
            (
                (
                    User(
                        (
                            "List the actual pointer endpoints at {locus}; don't choose one.",
                            "Where is the strike linked in the notes for {locus}? Just report the recorded links.",
                            "Read the replacement pointer record for {locus}, without projecting the reading.",
                        )
                    ),
                    Call("links", locus="{locus}"),
                    Assistant(("{result.text}. Recorded endpoints: {result.links}.",)),
                ),
            ),
            partial(_cases, intent="links"),
        ),
        Task(
            "assess-only",
            (
                (
                    User(
                        (
                            "Assess whether {locus} has a documented replacement. Read only.",
                            "Can the reading layer at {locus} use an addition? Explain the evidence without publishing.",
                            "Check whether the stroke at {locus} identifies one change; don't edit either layer.",
                        )
                    ),
                    _ASSESS,
                    Assistant(("{evidence.diplomatic}. {evidence.finding}",)),
                ),
            ),
            partial(_cases, intent="assess"),
        ),
        Task(
            "read-edition-receipt",
            (
                (
                    User(
                        (
                            "What are the actual reading and diplomatic layers under {receipt}?",
                            "Read edition receipt {receipt}. Quote both stored layers.",
                            "Look up {receipt} and show the diplomatic line beside the projected line.",
                        )
                    ),
                    Call("receipt", receipt="{receipt}"),
                    Assistant(
                        ("Diplomatic: {result.diplomatic}. Reading: {result.reading}.",)
                    ),
                ),
            ),
            partial(_cases, intent="receipt"),
        ),
        Task(
            "replacement-unresolved",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    Assistant(
                        (
                            "{evidence.diplomatic}. {evidence.finding} I left both layers unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="blocked"),
        ),
        Task(
            "projection-confirmed",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _PROJECT,
                    _VERIFY,
                    Assistant(
                        (
                            "Verified the reading “{edition.reading}” and confirmed the diplomatic line is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="verified"),
        ),
        Task(
            "reading-disagreement",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _PROJECT,
                    _VERIFY,
                    Assistant(
                        (
                            "The diplomatic text matches, but the reading doesn't: expected “{evidence.reading}”; observed “{edition.reading}”.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="reading-drift"),
        ),
        Task(
            "diplomatic-disagreement",
            (
                (
                    _REQUEST,
                    _ASSESS,
                    _PROJECT,
                    _VERIFY,
                    Assistant(
                        (
                            "The reading matches, but I couldn't confirm preservation. The register shows the diplomatic line as “{edition.diplomatic}”, without the strike notation or additions.",
                        )
                    ),
                ),
            ),
            partial(_cases, intent="diplomatic-drift"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "diplomatic": (direct_case, _read_diplomatic),
    "links": (direct_case, _read_links),
    "assess": (direct_case, _assess),
    "project": (direct_case, _project),
    "receipt": (direct_case, _read_edition),
}
