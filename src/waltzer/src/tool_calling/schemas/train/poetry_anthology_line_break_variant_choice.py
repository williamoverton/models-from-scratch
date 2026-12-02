"""Choose lineation by edition evidence, separating hard breaks from wrapping."""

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


TEXTS = (
    "Under the bridge the little lantern waits alone",
    "The rain ties silver knots along the rail",
    "A moth carries dusk across the kitchen wall",
    "Beyond the hill we mend our paper sails",
    "My shadow crosses water before the first bell",
    "The road keeps one last ember under snow",
)
LABELS = (
    "vellum",
    "broadside",
    "galley",
    "typescript",
    "chapbook",
    "notebook",
    "folio",
)
MODES = ("supported", "conflict", "disputed")


def _fixtures():
    rng = Random(52089)
    refs = rng.sample(range(1000, 10000), 240 * len(MODES))
    preview_ids = rng.sample(range(10000, 90000), len(refs))
    modes = list(MODES) * 240
    rng.shuffle(modes)
    issues, previews = {}, {}
    for number, preview_number, mode in zip(refs, preview_ids, modes):
        pair = rng.sample(LABELS, 2)
        words = rng.choice(TEXTS)
        stops = range(1, len(words.split()))
        common, a, b = rng.sample(stops, 3)
        controls = {pair[0]: {common, a}, pair[1]: {common, b}}
        scans = {
            edition: hard
            | set(rng.sample(sorted(set(stops) - hard), rng.choice((0, 1, 2))))
            for edition, hard in controls.items()
        }
        winner = rng.choice(pair) if mode != "disputed" else None
        if mode == "conflict":
            scans[winner].remove(rng.choice(sorted(controls[winner])))
        preview = f"L{preview_number}"
        if mode == "supported":
            observed_edition = winner
            glitch = rng.randrange(8)
            if glitch == 0:
                observed_edition = next(
                    edition for edition in pair if edition != winner
                )
            hard = controls[observed_edition].copy()
            if glitch in (1, 2):
                hard.remove(rng.choice(sorted(hard)))
            previews[preview] = {"edition": observed_edition, "hard": _stops(hard)}
        issues[f"I{number}"] = {
            "mode": mode,
            "pair": pair,
            "words": words,
            "controls": controls,
            "scans": scans,
            "winner": winner,
            "preview": preview,
        }
    return issues, previews


def _stops(values):
    return ",".join(map(str, sorted(values))) or "none"


ISSUES, PREVIEWS = _fixtures()


def _scope(issue):
    data = ISSUES[issue]
    if data["winner"] is None:
        return {
            "scope": "disputed",
            "claimants": " vs ".join(data["pair"]),
            "approved": "none",
        }
    return {"scope": "settled", "approved": data["winner"]}


def _witness(issue, edition):
    data = ISSUES[issue]
    return {"words": data["words"], "scan_stops": _stops(data["scans"][edition])}


def _controls(issue, edition):
    return {
        "hard": _stops(ISSUES[issue]["controls"][edition]),
        "other_scan_stops": "width wraps",
    }


def _stage(issue, edition, hard):
    data = ISSUES[issue]
    if (
        edition != data["winner"]
        or hard != _stops(data["controls"][edition])
        or not data["controls"][edition] <= data["scans"][edition]
    ):
        return {"status": "selection not staged"}
    return {"preview": data["preview"], "staged_hard": hard}


def _preview(preview):
    return PREVIEWS[preview]


def _cases(rng, count, *, mode=None, rendered=False):
    keys = [
        issue
        for issue, data in ISSUES.items()
        if (mode is None or mode == data["mode"])
        and (not rendered or data["mode"] == "supported")
    ]
    for issue in rng.sample(keys, count):
        data = ISSUES[issue]
        left, right = data["pair"]
        a, b = data["controls"][left], data["controls"][right]
        winner = data["winner"]
        missing = (
            (data["controls"][winner] - data["scans"][winner]) if winner else set()
        )
        a_verified, b_verified = a & data["scans"][left], b & data["scans"][right]
        claim_gaps = []
        for edition in data["pair"]:
            gaps = data["controls"][edition] - data["scans"][edition]
            if gaps:
                claim_gaps.append(
                    f"{edition} lacks claimed break {_stops(gaps)} in the scan"
                )
        preview = data["preview"]
        yield {
            "issue": issue,
            "left": left,
            "right": right,
            "edition": rng.choice(data["pair"]),
            "left_only": _stops(a_verified - b),
            "right_only": _stops(b_verified - a),
            "shared": _stops(a_verified & b_verified),
            "missing": _stops(missing),
            "gaps": "; ".join(claim_gaps) + "."
            if claim_gaps
            else "The controls agree with both scans.",
            "preview": preview,
            "verdict": (
                "The render matches."
                if winner is not None
                and PREVIEWS.get(preview)
                == {"edition": winner, "hard": _stops(data["controls"][winner])}
                else "Do not approve: render differs."
            ),
        }


SELECT = User(
    (
        "In {issue}, preview the source-approved lineation only if the scan supports its hard breaks. Verify the preview; don't publish.",
        "For {issue}, stage the authorized edition's hard line breaks in preview only. Stop on disputed scope or scan conflict; check the render.",
        "Use {issue}'s approved lineation in preview, not publication. First confirm the scan has the controlled stops, and check what renders. If disputed, stop.",
    )
)
SCOPE = Call("scope", save_as="scope", issue="{issue}")


def _selection(mode):
    if mode == "disputed":
        steps = (
            Assistant(
                (
                    "Scope is disputed ({scope.claimants}); no edition is approved and I didn't stage a choice.",
                )
            ),
        )
    else:
        reads = (
            Call(
                "control",
                save_as="control",
                issue="{issue}",
                edition="{scope.approved}",
            ),
            Call(
                "witness", save_as="scan", issue="{issue}", edition="{scope.approved}"
            ),
        )
        if mode == "conflict":
            steps = (
                *reads,
                Assistant(
                    (
                        "{scope.approved} controls require a break after word {missing}, but the scan lacks it. Nothing staged.",
                    )
                ),
            )
        else:
            steps = (
                *reads,
                Call(
                    "stage",
                    save_as="receipt",
                    issue="{issue}",
                    edition="{scope.approved}",
                    hard="{control.hard}",
                ),
                Call("preview", preview="{receipt.preview}"),
                Assistant(
                    (
                        "{scope.approved}: staged after words {receipt.staged_hard}; rendered {result.edition} after {result.hard}. {verdict}",
                    )
                ),
            )
    return Task(
        f"select_{mode}", ((SELECT, SCOPE, *steps),), partial(_cases, mode=mode)
    )


ISSUE = Parameter(("issue", "anthology_job"))
EDITION = Parameter(("edition", "witness_label"))
PREVIEW = Parameter(("preview", "proof_key"))
SCHEMA = Schema(
    "poetry_anthology_line_break_variant_choice",
    (
        Tool(
            "scope",
            ("lineation_source_scope", "read_edition_authority"),
            (
                "Read approved edition or disputed scope.",
                "Find which witness is authorized for lineation.",
            ),
            (ISSUE,),
        ),
        Tool(
            "witness",
            ("scan_line_stops", "edition_line_witness"),
            (
                "Read words and observed stops as word indices.",
                "Read exact edition text and scanned line endings by word number.",
            ),
            (ISSUE, EDITION),
        ),
        Tool(
            "control",
            ("lineation_controls", "edition_hard_breaks"),
            (
                "Read controlled hard stops, excluding width wraps.",
                "List hard breaks as after-word indices.",
            ),
            (ISSUE, EDITION),
        ),
        Tool(
            "stage",
            ("stage_preview_lineation", "preview_edition_breaks"),
            (
                "Stage approved hard stops in preview only.",
                "Build a preview with the selected edition and hard stops.",
            ),
            (ISSUE, EDITION, Parameter(("hard", "after_words"))),
        ),
        Tool(
            "preview",
            ("rendered_hard_stops", "inspect_lineation_proof"),
            (
                "Read edition and rendered hard line stops.",
                "Inspect preview witness label and observed hard breaks.",
            ),
            (PREVIEW,),
        ),
    ),
    (
        *(_selection(mode) for mode in MODES),
        Task(
            "compare",
            (
                (
                    User(
                        (
                            "Compare hard breaks for {left} and {right} in {issue}. Use those exact editions; cross-check scan and controls.",
                            "For {issue}, what after-word hard stops differ between {left} and {right}? Check both scans and exclude wrapping.",
                            "Read the scans and controls for {left} versus {right} in {issue}; list shared and edition-only hard stops, flag conflicts.",
                        )
                    ),
                    Call(
                        "witness",
                        save_as="left_scan",
                        issue="{issue}",
                        edition="{left}",
                    ),
                    Call(
                        "witness",
                        save_as="right_scan",
                        issue="{issue}",
                        edition="{right}",
                    ),
                    Call(
                        "control",
                        save_as="left_control",
                        issue="{issue}",
                        edition="{left}",
                    ),
                    Call(
                        "control",
                        save_as="right_control",
                        issue="{issue}",
                        edition="{right}",
                    ),
                    Assistant(
                        (
                            "Same words. By after-word index: shared {shared}; {left} only {left_only}; {right} only {right_only}. {gaps}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "controls",
            (
                (
                    User(
                        (
                            "Read the hard-break settings for {edition} in {issue}; ignore wraps.",
                            "Where does {issue}'s {edition} force a line break, per the controls?",
                            "List the configured after-word hard stops for {edition}, {issue}. Don't stage anything.",
                        )
                    ),
                    Call("control", issue="{issue}", edition="{edition}"),
                    Assistant(
                        (
                            "Hard breaks after words {result.hard}; other scan stops are {result.other_scan_stops}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "preview",
            (
                (
                    User(
                        (
                            "Which hard line stops actually rendered in {preview}?",
                            "Read {preview}'s proof for its hard breaks by word number.",
                            "Inspect rendered after-word stops for {preview}, without restaging.",
                        )
                    ),
                    Call("preview", preview="{preview}"),
                    Assistant(
                        ("{result.edition}: hard breaks after words {result.hard}.",)
                    ),
                ),
            ),
            partial(_cases, rendered=True),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("scope", _scope),
        ("witness", _witness),
        ("control", _controls),
        ("stage", _stage),
        ("preview", _preview),
    )
}
