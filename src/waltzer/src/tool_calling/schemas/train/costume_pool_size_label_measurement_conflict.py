"""Assess anonymous costume fit using measurements and dated alteration evidence."""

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


def _inventory():
    rng = Random(975431)
    size = 240
    codes = iter(rng.sample(range(1000, 10000), 3 * size))
    items, notebooks, specs, seen = {}, {}, {}, set()
    while len(items) < size:
        i = len(items)
        label = rng.choice(("XS", "S", "M", "L", "XL"))
        waist, sleeve = rng.randint(62, 79), rng.randint(44, 56)
        day = rng.randint(6, 20)
        delta = rng.choice((-3, -1, 0, 1, 2, 4))
        alteration = rng.choice(("measured", "unmeasured", "planned"))
        new_waist, new_sleeve = waist + rng.randint(-4, 5), sleeve + rng.randint(-3, 3)
        center_waist, center_sleeve = (
            waist + rng.randint(-3, 4),
            sleeve + rng.randint(-4, 4),
        )
        if i < 45:
            # Ensure the same-day disagreement pool contains all fit classifications.
            delta, alteration = 0, "measured"
            center_waist, center_sleeve = waist, sleeve
            new_waist, new_sleeve = waist + 1, sleeve + 1
            if i < 15:
                center_waist += 4  # Neither measurement fits.
            elif i < 30:
                new_waist += 3  # Only one measurement fits; vary which source.
                if rng.choice((False, True)):
                    waist, new_waist = new_waist, waist
        edit = f"{day + delta}:{alteration}"
        if alteration == "measured":
            edit += f":{new_waist}/{new_sleeve}"
        limits = f"{center_waist - 2}-{center_waist + 2}/{center_sleeve - 1}-{center_sleeve + 2}"
        snapshot = f"{day}:{waist}/{sleeve}"
        evidence = (label, snapshot, edit, limits)
        if evidence in seen:
            continue
        seen.add(evidence)
        piece, notebook, spec = (f"{prefix}{next(codes)}" for prefix in "CJS")
        items[piece] = (label, snapshot, notebook, spec)
        notebooks[notebook] = edit
        specs[spec] = limits
    return items, notebooks, specs


ITEMS, NOTEBOOKS, SPECS = _inventory()


def _tag(piece):
    return {"label": ITEMS[piece][0]}


def _measure(piece):
    _, snapshot, notebook, _ = ITEMS[piece]
    return {"snapshot": snapshot, "alteration_log": notebook}


def _alterations(log):
    return {"entry": NOTEBOOKS[log]}


def _specification(spec):
    return {"limits": SPECS[spec]}


def _misses(values, limits):
    misses = []
    for name, value, bounds in zip(
        ("waist", "sleeve"), map(int, values.split("/")), limits.split("/")
    ):
        low, high = map(int, bounds.split("-"))
        if not low <= value <= high:
            misses.append(f"{name} outside {bounds}")
    return misses


def _fit(snapshot, entry, limits):
    day, values = snapshot.split(":")
    edit_day, status, *checked_values = entry.split(":")
    source = f"ruler check on day {day}"
    if int(edit_day) >= int(day) and status != "planned":
        if status == "unmeasured":
            timing = "same-day" if day == edit_day else "later"
            return {
                "finding": f"fit is unverified: a {timing} completed alteration has no measurements"
            }
        edited = checked_values[0]
        if day == edit_day:
            if values != edited:
                ruler_fits = not _misses(values, limits)
                alteration_fits = not _misses(edited, limits)
                if ruler_fits == alteration_fits:
                    finding = (
                        "both readings fit" if ruler_fits else "neither reading fits"
                    )
                else:
                    fitting_check = "ruler" if ruler_fits else "post-alteration"
                    finding = (
                        f"fit is unverified: only the {fitting_check} reading fits"
                    )
                return {
                    "finding": f"day {day} waist/sleeve readings disagree ({values} vs {edited} cm); "
                    f"precedence is unknown, but {finding}"
                }
            source = f"both checks on day {day}"
        else:
            values = edited
            source = f"post-alteration check on day {edit_day}"
    fits = ", ".join(_misses(values, limits)) or "both within limits"
    return {"finding": f"{source}: waist/sleeve {values} cm, {fits}"}


def _cases(rng, count):
    for piece in rng.sample(tuple(ITEMS), count):
        label, _, log, spec = ITEMS[piece]
        yield {
            "piece": piece,
            "label": label,
            "log": log,
            "spec": spec,
            "limits": SPECS[spec],
        }


PIECE = Parameter(("piece", "costume_code"))
LOG = Parameter(("log", "work_ticket"))
TAG = Call("tag", piece="{piece}")
MEASURE = Call("measure", piece="{piece}", save_as="ruler")

SCHEMA = Schema(
    id="costume_pool_size_label_measurement_conflict",
    offer_all_tools=True,
    tools=(
        Tool(
            "tag",
            ("read_costume_tag", "get_sewn_size"),
            (
                "Read a costume's sewn size label only.",
                "Look up the nominal tag, not the measured fit.",
            ),
            (PIECE,),
        ),
        Tool(
            "measure",
            ("read_ruler_check", "costume_tape_measure"),
            (
                "Read the day:waist/sleeve cm snapshot and linked alteration ticket.",
                "Retrieve measured waist and sleeve (day:waist/sleeve) and work log reference.",
            ),
            (PIECE,),
        ),
        Tool(
            "alterations",
            ("read_alteration_entry", "get_workroom_log"),
            (
                "Read latest work entry as day:status, plus waist/sleeve cm if measured.",
                "Look up alteration status, day and any post-work dimensions by ticket.",
            ),
            (LOG,),
        ),
        Tool(
            "spec",
            ("read_role_size_envelope", "costume_fit_limits"),
            (
                "Read inclusive waist-range/sleeve-range in cm for an anonymous spec.",
                "Fetch the role's numeric fit limits, waist then sleeve, in cm.",
            ),
            (Parameter(("spec", "envelope_id")),),
        ),
        Tool(
            "fit",
            ("evaluate_measured_fit", "check_costume_dimensions"),
            (
                "Assess dated ruler and alteration evidence against inclusive waist/sleeve ranges (cm).",
                "Check both numeric bounds, accounting for dated planned or completed alterations.",
            ),
            (
                Parameter(("snapshot", "ruler_record")),
                Parameter(("entry", "alteration_record")),
                Parameter(("limits", "waist_sleeve_bounds")),
            ),
        ),
    ),
    tasks=(
        Task(
            "fit",
            (
                (
                    User(
                        (
                            "The tag on {piece} says {label}. Is it within {limits} cm (waist range/sleeve range)? Check the last ruler reading and any later alterations. Don't assign it.",
                            "Ignore the {label} size label on {piece} for fit. Use ruler and workroom records against waist/sleeve limits {limits} cm, inclusive. No allocation.",
                            "Check whether {piece} actually fits {limits} cm, waist range then sleeve range. The tag is {label}; use measurements and applicable alteration dates instead. Read only.",
                        )
                    ),
                    MEASURE,
                    Call("alterations", log="{ruler.alteration_log}", save_as="work"),
                    Call(
                        "fit",
                        snapshot="{ruler.snapshot}",
                        entry="{work.entry}",
                        limits="{limits}",
                    ),
                    Assistant(
                        (
                            "{result.finding}. The {label} tag doesn't override that. Nothing assigned.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tag",
            (
                (
                    User(
                        (
                            "What's the sewn-in size on {piece}? I'm transcribing the tag only.",
                            "Read the printed size on costume {piece}; don't assess fit.",
                            "Give me the nominal label for {piece}, not the tape measurements.",
                        )
                    ),
                    TAG,
                    Assistant(("The sewn tag says {result.label}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "no_spec",
            (
                (
                    User(
                        (
                            "Check {piece}'s sewn tag and hold it if it fits. I don't have a fit range yet.",
                            "Can we set {piece} aside for the role? I only need the tag for now; the numeric fit limits aren't available.",
                            "Read the label on {piece}. If that's enough to establish fit, keep it aside; we don't have measurements for the role yet.",
                        )
                    ),
                    TAG,
                    Assistant(
                        (
                            "{piece} is tagged {result.label}. A tag alone can't establish fit; I need the role's anonymous waist and sleeve ranges. Nothing held.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "dimensions",
            (
                (
                    User(
                        (
                            "What was measured on the last ruler check of {piece}? Just the dated reading.",
                            "Read the tape record for {piece}, not the sewn label or workroom entries.",
                            "Show the date code and the physical waist and sleeve reading for {piece}.",
                        )
                    ),
                    MEASURE,
                    Assistant(
                        ("Last ruler record (day:waist/sleeve cm): {ruler.snapshot}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "alteration",
            (
                (
                    User(
                        (
                            "Read workroom ticket {log}. Is there a post-work measurement on the latest entry?",
                            "What's the latest status, day and any measured dimensions in {log}?",
                            "Look up alteration log {log} without making a fit recommendation.",
                        )
                    ),
                    Call("alterations", log="{log}"),
                    Assistant(
                        (
                            "Latest entry (day:status, followed by waist/sleeve cm if measured): {result.entry}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "limits",
            (
                (
                    User(
                        (
                            "Read the anonymous fit envelope {spec}; I just need the numeric limits.",
                            "What's allowed for waist and sleeve under role spec {spec} in cm?",
                            "Pull the inclusive dimensions from {spec}; don't try to allocate any costume.",
                        )
                    ),
                    Call("spec", spec="{spec}"),
                    Assistant(
                        (
                            "Inclusive bounds, waist range/sleeve range in cm: {result.limits}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "tag": (direct_case, _tag),
    "measure": (direct_case, _measure),
    "alterations": (direct_case, _alterations),
    "spec": (direct_case, _specification),
    "fit": (direct_case, _fit),
}
