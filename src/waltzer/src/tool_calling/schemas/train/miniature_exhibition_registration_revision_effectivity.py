"""Resolve effective registration fields independently at two September cutoffs."""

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


TITLES = (
    "Fern court",
    "Quiet tram",
    "Orchard gate",
    "Clay cottage",
    "Lily pond",
    "Winter kiosk",
)
SCALES = ("1:12", "1:24", "1:48", "1:72", "1:87", "1:144")


def _snapshot(original, changes, channel, day):
    """Apply each field only on or after its effective day for this channel."""
    out = original.copy()
    for field, value, dates in changes:
        effective = dates[channel]
        if effective is not None and effective <= day:
            out[field] = value
    return out


def _build():
    """Create an original registration, revision schedule and separately captured files."""
    rng = Random(67355)
    records, ledgers = {}, {}
    pools = {key: [] for key in ("apply", "hold", "match", "mismatch")}
    for number, ledger_number in zip(
        rng.sample(range(10000, 99999), 1500), rng.sample(range(10000, 99999), 1500)
    ):
        exhibit, ledger = f"E{number}", f"L{ledger_number}"
        title, edit_title = rng.sample(TITLES, 2)
        scale, edit_scale = rng.sample(SCALES, 2)
        original = {"title": title, "scale": scale}
        changes = [
            (
                field,
                value,
                tuple(
                    rng.choice((None, rng.randint(5, 14), rng.randint(5, 14)))
                    for _ in range(2)
                ),
            )
            for field, value in (("title", edit_title), ("scale", edit_scale))
        ]
        cat_day, label_day = (rng.randint(6, 16) for _ in range(2))
        cat = _snapshot(original, changes, 0, cat_day)
        label = _snapshot(original, changes, 1, label_day)
        # Local files are separate captures; a batch may have missed effective changes.
        lags = tuple(rng.choice((0, 0, 5, 10)) for _ in range(2))
        captures = tuple(
            {str(day): _snapshot(original, changes, channel, day - lags[channel])}
            for channel, day in enumerate((cat_day, label_day))
        )
        records[exhibit] = (ledger, original, changes, captures)
        ledgers[ledger] = changes
        case = {
            "exhibit": exhibit,
            "cat_day": cat_day,
            "label_day": label_day,
            "cat_title": cat["title"],
            "cat_scale": cat["scale"],
            "label_title": label["title"],
            "label_scale": label["scale"],
        }
        pools["apply" if label["scale"] != scale else "hold"].append(case)
        match = (captures[0][str(cat_day)], captures[1][str(label_day)]) == (cat, label)
        pools["match" if match else "mismatch"].append(case)
    return records, ledgers, pools, pools["apply"] + pools["hold"]


RECORDS, LEDGERS, POOLS, ALL = _build()


def _original(exhibit):
    """Read the first registration and its revision ledger reference."""
    ledger, original, _, _ = RECORDS[exhibit]
    return {"ledger": ledger, **original}


def _revisions(ledger):
    """Read the approved, inclusive effectivity days for each revised field."""
    return {
        field: f"{value}; catalogue {dates[0] or 'never'}, label {dates[1] or 'never'}"
        for field, value, dates in LEDGERS[ledger]
    }


def _stored(exhibit, day, *, channel):
    """Read an archived catalogue file or label proof, not a print record."""
    _, _, _, captures = RECORDS[exhibit]
    return captures[channel].get(day, {"status": "no archived file"})


def _draft(exhibit, day, scale):
    """Accept a local draft field only if the label scale revision applies."""
    _, original, changes, _ = RECORDS[exhibit]
    expected = _snapshot(original, changes, 1, int(day))["scale"]
    return {
        "status": "saved"
        if expected != original["scale"] and expected == scale
        else "not saved"
    }


def _cases(rng, count, *, outcome):
    """Sample overlapping registrations with different evidence outcomes."""
    return rng.sample(ALL if outcome is None else POOLS[outcome], count)


def _task(key, request, steps, reply, outcome=None):
    """Construct a trace for one outcome of a shared request."""
    return Task(
        key, ((request, *steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


EXHIBIT = Parameter(("exhibit", "registration_ref"))
LEDGER = Parameter(("ledger", "amendment_ref"))
DAY = Parameter(("day", "september_day"))
ORIGINAL = Call("original", exhibit="{exhibit}", save_as="original")
LOG = Call("revisions", ledger="{original.ledger}", save_as="revisions")
CATALOGUE = Call("catalogue", exhibit="{exhibit}", day="{cat_day}", save_as="catalogue")
LABEL = Call("label", exhibit="{exhibit}", day="{label_day}", save_as="proof")
DRAFT = Call(
    "draft",
    exhibit="{exhibit}",
    day="{label_day}",
    scale="{label_scale}",
    save_as="draft",
)
EXPECTED = "Effective catalogue: {cat_title}, {cat_scale}. Effective label: {label_title}, {label_scale}."
AUDIT = User(
    (
        "For {exhibit}, compare the stored catalogue on September {cat_day} and label proof on September {label_day} with the effective registration fields.",
        "Audit the archived files for {exhibit}: catalogue cutoff Sep {cat_day}, label cutoff Sep {label_day}. Do both match the applicable revisions?",
        "Do the stored catalogue and proof for {exhibit} reflect the effective fields on September {cat_day} and {label_day}, respectively? No edits.",
    )
)
PROPOSE = User(
    (
        "Save a label-scale draft for {exhibit} at September {label_day} only if the scale revision applies to the label by then.",
        "For {exhibit}'s label as of Sep {label_day}, apply the revised scale to a draft if it's effective. Otherwise keep the draft untouched.",
        "Check the revised label scale for {exhibit} on September {label_day}. Save it to a draft only if that revision applies then.",
    )
)

SCHEMA = Schema(
    "miniature_exhibition_registration_revision_effectivity",
    (
        Tool(
            "original",
            ("original_registration", "read_entry_baseline"),
            (
                "Read original title, scale and revision ledger link.",
                "Get the baseline fields and linked amendment record.",
            ),
            (EXHIBIT,),
        ),
        Tool(
            "revisions",
            ("field_revision_schedule", "read_effective_days"),
            (
                "Read inclusive September start days by field and channel.",
                "Get approved field changes and first effective September day per channel.",
            ),
            (LEDGER,),
        ),
        Tool(
            "catalogue",
            ("stored_catalogue_snapshot", "read_archive_entry"),
            (
                "Read a stored catalogue file for a September day.",
                "Get the archived catalogue fields, without replaying revisions.",
            ),
            (EXHIBIT, DAY),
        ),
        Tool(
            "label",
            ("stored_label_proof", "read_proof_snapshot"),
            (
                "Read a label proof for a September day, not evidence of printing.",
                "Get the archived proof fields for the requested day.",
            ),
            (EXHIBIT, DAY),
        ),
        Tool(
            "draft",
            ("save_label_scale_draft", "write_proof_scale"),
            (
                "Save an effective revised scale to a local draft only.",
                "Stage the revised label scale without printing.",
            ),
            (EXHIBIT, DAY, Parameter(("scale", "revised_scale"))),
        ),
    ),
    (
        _task(
            "catalogue",
            User(
                (
                    "Quote the stored catalogue fields for {exhibit} on September {cat_day}.",
                    "Read {exhibit}'s archived catalogue on Sep {cat_day}, not the revision timeline.",
                    "What title and scale are in the existing catalogue file for {exhibit} on September {cat_day}?",
                )
            ),
            (CATALOGUE,),
            "The archived catalogue lists {catalogue.title}, {catalogue.scale}.",
        ),
        _task(
            "label",
            User(
                (
                    "Quote the archived label proof for {exhibit} on September {label_day}.",
                    "What title and scale are on {exhibit}'s stored proof on Sep {label_day}?",
                    "Read the label proof snapshot on September {label_day} for {exhibit}, without recalculating it.",
                )
            ),
            (LABEL,),
            "The stored proof reads {proof.title}, {proof.scale}.",
        ),
        _task(
            "schedule",
            User(
                (
                    "When do the approved title and scale changes apply for {exhibit}, per channel?",
                    "Read the revision schedule behind {exhibit}'s registration.",
                    "For {exhibit}, report the effective dates in the approved amendment ledger, not the archived files.",
                )
            ),
            (ORIGINAL, LOG),
            "September schedule: title — {revisions.title}; scale — {revisions.scale}.",
        ),
        _task(
            "resolve",
            User(
                (
                    "Resolve the applicable fields for {exhibit}: catalogue at Sep {cat_day} and label at Sep {label_day}.",
                    "Using approved revisions, what should {exhibit}'s catalogue say on September {cat_day} and label on September {label_day}?",
                    "Give the effective catalogue and label snapshots for {exhibit} at September {cat_day} and {label_day} respectively, not the archived copies.",
                )
            ),
            (ORIGINAL, LOG),
            EXPECTED,
        ),
        _task(
            "agree",
            AUDIT,
            (ORIGINAL, LOG, CATALOGUE, LABEL),
            "Both files agree. "
            + EXPECTED
            + " Proof agreement does not establish printing.",
            "match",
        ),
        _task(
            "disagree",
            AUDIT,
            (ORIGINAL, LOG, CATALOGUE, LABEL),
            EXPECTED
            + " The stored files differ: catalogue {catalogue.title}, {catalogue.scale}; proof {proof.title}, {proof.scale}.",
            "mismatch",
        ),
        _task(
            "draft_applies",
            PROPOSE,
            (ORIGINAL, LOG, DRAFT),
            "Label scale draft {draft.status}: {label_scale}. No print action.",
            "apply",
        ),
        _task(
            "draft_held",
            PROPOSE,
            (ORIGINAL, LOG),
            "The revised scale does not apply to the label at that cutoff; the effective scale is {label_scale}. Nothing saved.",
            "hold",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "original": (direct_case, _original),
    "revisions": (direct_case, _revisions),
    "catalogue": (direct_case, partial(_stored, channel=0)),
    "label": (direct_case, partial(_stored, channel=1)),
    "draft": (direct_case, _draft),
}
