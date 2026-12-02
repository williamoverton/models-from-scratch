"""Map stanza and unnumbered-coda endpoints to exact edition lines."""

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


LINES = (
    "Moss drinks first",
    "We wait by water",
    "Twin lamps lean",
    "Evening shuts the gate",
    "The sand is blue",
    "No geese call",
    "Mist finds our coats",
    "Salt on the stair",
    "The harbor sleeps",
    "One window burns",
    "The rust goes red",
    "The oars stay dry",
)
LABELS = ("folio", "broadsheet", "galley", "quarto", "notebook", "chapbook")


def _fixtures():
    rng = Random(47019)
    issue_ids = rng.sample(range(1000, 10000), 360)
    artifact_ids = iter(rng.sample(range(10000, 90000), 720 + 480 * 3))
    omissions = [True] * 240 + [False] * 480
    rng.shuffle(omissions)
    editions, previews = {}, {}
    for number in issue_ids:
        issue = f"S{number}"
        base = rng.sample(LINES, 6)
        for index, edition in enumerate(rng.sample(LABELS, 2)):
            missing = omissions.pop()
            first_stanza = rng.choice((0, 1, 3))
            through = missing or bool(rng.randrange(2))
            lines = base.copy()
            if index:
                lines[rng.randrange(len(lines))] += rng.choice((".", "!", "?"))
            # Each edition has three numbered stanzas of 1, 1 and 2 lines; its coda is unnumbered.
            folio = f"F{next(artifact_ids)}"
            offset = rng.randrange(10, 37)
            stop_index = len(lines) if through else 4
            range_previews = {}
            if not missing:
                for first_index in range(3):
                    preview = f"X{next(artifact_ids)}"
                    rendered_end = stop_index
                    if rng.randrange(4) == 0:
                        # The compositor can overshoot an exclusive endpoint or clip an inclusive one.
                        rendered_end += -1 if through else 1
                    previews[preview] = {
                        "folio": folio,
                        "lines": " / ".join(lines[first_index:rendered_end]),
                    }
                    range_previews[
                        str(offset + first_index), str(offset + stop_index - 1)
                    ] = preview
            editions[issue, edition] = {
                "lines": lines,
                "folio": folio,
                "offset": offset,
                "first_stanza": first_stanza,
                "through": through,
                "missing": missing,
                "previews": range_previews,
            }
    return editions, previews


EDITIONS, PREVIEWS = _fixtures()


def _numbering(issue, edition):
    data = EDITIONS[issue, edition]
    return {
        "first_stanza": data["first_stanza"],
        "coda": "unnumbered",
        "endpoint": ("through coda" if data["through"] else "before coda"),
    }


def _bounds(issue, edition, start, endpoint):
    data = EDITIONS[issue, edition]
    result = {"folio": data["folio"]}
    index = int(start) - data["first_stanza"]
    if not 0 <= index <= 2 or endpoint not in ("through coda", "before coda"):
        return {**result, "status": "unknown boundary request"}
    if endpoint == "through coda" and data["missing"]:
        return {**result, "status": "coda leaf missing"}
    return {
        **result,
        "first": str(data["offset"] + index),
        "last": str(data["offset"] + (5 if endpoint == "through coda" else 3)),
    }


def _quote(issue, edition, first, last):
    data = EDITIONS[issue, edition]
    lo, hi = int(first) - data["offset"], int(last) - data["offset"]
    if not 0 <= lo <= hi < (4 if data["missing"] else len(data["lines"])):
        return {"status": "range not witnessed"}
    return {"folio": data["folio"], "lines": " / ".join(data["lines"][lo : hi + 1])}


def _stage(issue, edition, first, last):
    preview = EDITIONS[issue, edition]["previews"].get((first, last))
    if preview is None:
        return {"status": "no matching witnessed range"}
    return {"preview": preview}


def _proof(preview):
    return PREVIEWS[preview]


def _cases(rng, count, *, missing=None):
    eligible = [
        key
        for key, data in EDITIONS.items()
        if missing is None or data["missing"] == missing
    ]
    for issue, edition in rng.sample(eligible, count):
        data = EDITIONS[issue, edition]
        start = str(data["first_stanza"] + rng.choice((1, 2)))
        offset = data["offset"]
        first = str(offset + int(start) - data["first_stanza"])
        last = str(offset + rng.choice((2, 3)))
        bounds = _bounds(issue, edition, start, _numbering(issue, edition)["endpoint"])
        preview = data["previews"].get((bounds.get("first"), bounds.get("last")))
        agrees = False
        if preview is not None:
            agrees = _quote(issue, edition, bounds["first"], bounds["last"]) == _proof(
                preview
            )
        yield {
            "issue": issue,
            "edition": edition,
            "start": start,
            "first": first,
            "last": last,
            "preview": preview,
            "verdict": (
                "The proof matches the cited edition."
                if agrees
                else "The proof differs from the cited edition; don't approve it."
            ),
        }


MAP = User(
    (
        "In {issue} ({edition}), map stanza {start} to coda using that edition's endpoint rule. Quote the exact witness range.",
        "Find the lines from stanza {start} to the unnumbered coda in {issue}'s {edition}; apply its own endpoint rule and cite the witness.",
        "For {issue}, use {edition}'s counting and coda convention from stanza {start}. Return the exact witnessed excerpt; don't guess.",
    )
)
STAGE = User(
    (
        "Preview only in {issue}: excerpt {edition} from stanza {start} to coda using its endpoint rule. Stage only a witnessed range and verify the proof.",
        "Use {issue}'s {edition} to stage stanza {start} to coda, following that edition's convention. Don't stage if the evidence is missing. Check the preview.",
        "For {issue}, stage a preview excerpt of {edition}, stanza {start} to coda. Use that edition's rule, require exact witness lines, and compare the rendered proof.",
    )
)
NUMBERING = Call("numbering", save_as="rules", issue="{issue}", edition="{edition}")
BOUNDS = Call(
    "bounds",
    save_as="span",
    issue="{issue}",
    edition="{edition}",
    start="{start}",
    endpoint="{rules.endpoint}",
)
QUOTE = Call(
    "quote",
    save_as="witness",
    issue="{issue}",
    edition="{edition}",
    first="{span.first}",
    last="{span.last}",
)


def _excerpt_task(*, stage, missing):
    prompt = STAGE if stage else MAP
    if missing:
        answer = "{edition}, {span.folio}: {span.status}. The inclusive endpoint can't be established."
        tail = (Assistant((answer + (" Nothing staged." if stage else ""),)),)
    elif stage:
        tail = (
            QUOTE,
            Call(
                "stage",
                save_as="receipt",
                issue="{issue}",
                edition="{edition}",
                first="{span.first}",
                last="{span.last}",
            ),
            Call("proof", preview="{receipt.preview}"),
            Assistant(
                (
                    "Witness {edition} {witness.folio}:{span.first}–{span.last}; proof {result.folio}: {result.lines}. {verdict}",
                )
            ),
        )
    else:
        tail = (
            QUOTE,
            Assistant(
                (
                    "{rules.endpoint}: {edition}, {witness.folio}:{span.first}–{span.last}: {witness.lines}",
                )
            ),
        )
    task_id = ("stage" if stage else "map") + ("_missing" if missing else "_witnessed")
    return Task(
        task_id, ((prompt, NUMBERING, BOUNDS, *tail),), partial(_cases, missing=missing)
    )


ISSUE = Parameter(("issue", "anthology_job"))
EDITION = Parameter(("edition", "edition_label"))
FIRST = Parameter(("first", "first_line"))
LAST = Parameter(("last", "last_line"))
SCHEMA = Schema(
    "poetry_anthology_stanza_excerpt_boundaries",
    (
        Tool(
            "numbering",
            ("edition_stanza_rules", "read_coda_convention"),
            (
                "Read numbering and coda endpoint convention.",
                "Get an edition's stanza labels and coda inclusion rule.",
            ),
            (ISSUE, EDITION),
        ),
        Tool(
            "bounds",
            ("resolve_stanza_span", "map_stanza_coda_lines"),
            (
                "Map a stanza and coda endpoint mode to line bounds.",
                "Find inclusive line IDs for start stanza and coda rule.",
            ),
            (
                ISSUE,
                EDITION,
                Parameter(("start", "start_stanza")),
                Parameter(("endpoint", "coda_mode")),
            ),
        ),
        Tool(
            "quote",
            ("quote_witness_lines", "transcribe_edition_span"),
            (
                "Read exact edition lines between inclusive bounds.",
                "Transcribe an inclusive range from its edition witness.",
            ),
            (ISSUE, EDITION, FIRST, LAST),
        ),
        Tool(
            "stage",
            ("stage_excerpt_preview", "preview_witness_span"),
            (
                "Stage a line range in preview only.",
                "Build an edition-specific excerpt proof; no publication.",
            ),
            (ISSUE, EDITION, FIRST, LAST),
        ),
        Tool(
            "proof",
            ("read_excerpt_proof", "inspect_rendered_excerpt"),
            (
                "Read rendered excerpt lines and folio marker.",
                "Inspect the compositor's observed text and witness label.",
            ),
            (Parameter(("preview", "proof_key")),),
        ),
    ),
    (
        *(
            _excerpt_task(stage=stage, missing=missing)
            for stage in (False, True)
            for missing in (False, True)
        ),
        Task(
            "numbering",
            (
                (
                    User(
                        (
                            "How are stanzas numbered in {issue}'s {edition}, and what's the coda endpoint rule?",
                            "Look up {issue}, {edition}: first stanza number and whether its unnumbered coda is included.",
                            "Read the counting convention and coda rule for {edition} in {issue}; don't extract a range.",
                        )
                    ),
                    NUMBERING,
                    Assistant(
                        (
                            "Starts at {rules.first_stanza}; coda {rules.coda}; endpoint: {rules.endpoint}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "line_quote",
            (
                (
                    User(
                        (
                            "Transcribe lines {first} through {last} inclusive in {issue}'s {edition}; cite the folio.",
                            "Quote exact {edition} witness lines {first}–{last} in {issue}, both endpoints included.",
                            "For {issue} ({edition}), read the folio and the text from line {first} to {last} inclusive.",
                        )
                    ),
                    Call(
                        "quote",
                        issue="{issue}",
                        edition="{edition}",
                        first="{first}",
                        last="{last}",
                    ),
                    Assistant(("{result.folio}:{first}–{last}: {result.lines}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "proof",
            (
                (
                    User(
                        (
                            "Read what's actually rendered in excerpt proof {preview}, with its folio marker.",
                            "Inspect {preview} without changing it. What text and folio are visible?",
                            "Give the rendered words and witness label from excerpt preview {preview}.",
                        )
                    ),
                    Call("proof", preview="{preview}"),
                    Assistant(("{result.folio}: {result.lines}",)),
                ),
            ),
            partial(_cases, missing=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("numbering", _numbering),
        ("bounds", _bounds),
        ("quote", _quote),
        ("stage", _stage),
        ("proof", _proof),
    )
}
