from functools import partial
from random import Random
from string import ascii_uppercase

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


_TITLES = (
    "Access maps",
    "Attendance sheets",
    "Budget notes",
    "Cost sheets",
    "Drainage maps",
    "Hearing minutes",
    "Inspection notes",
    "Land parcels",
    "Lighting plans",
    "Noise readings",
    "Public comments",
    "Route sketches",
    "Site photos",
    "Soil logs",
    "Survey tables",
    "Traffic counts",
    "Tree inventory",
    "Utility plans",
    "Water samples",
)
_SECTIONS = ("review", "findings", "background", "methods", "summary")


def _reference_evidence(rng, kind, original, alternatives):
    proposed = rng.sample(alternatives, rng.randint(1, len(alternatives)))
    has_worksheet = kind not in ("same", "conflict") or bool(rng.randrange(2))
    if not has_worksheet:
        candidates = [original]
    else:
        candidates = proposed.copy()
        if (
            kind == "same"
            or (kind == "ambiguous" and len(candidates) == 1)
            or rng.randrange(3) == 0
        ):
            candidates.append(original)
        rng.shuffle(candidates)

    title, *other_titles = rng.sample(_TITLES, len(candidates) + 1)
    headings = dict(zip(candidates, other_titles, strict=True))
    if kind == "moved":
        headings[rng.choice(proposed)] = title
    elif kind == "same":
        headings[original] = title
    elif kind == "ambiguous":
        for label in rng.sample(candidates, 2):
            headings[label] = title
    elif kind == "unseen":
        del headings[rng.choice(candidates)]
        if headings and rng.randrange(2):
            headings[rng.choice(list(headings))] = title
    elif kind == "untitled":
        title = None
    return title, tuple(candidates) if has_worksheet else (), headings


def _build_binders():
    rng = Random(8390)
    citations, crosswalks, scans = {}, {}, {}
    kinds = (
        "moved",
        "moved",
        "moved",
        "same",
        "ambiguous",
        "unseen",
        "conflict",
        "untitled",
    )
    for number in range(100, 700):
        report = f"RP-{number}"
        citations[report], crosswalks[report], scans[report] = {}, {}, {}
        # Allocate disjoint sets of labels so each report has one consistent binder.
        labels = rng.sample(ascii_uppercase, 4 * len(_SECTIONS))
        for index, (section, kind) in enumerate(
            zip(_SECTIONS, rng.sample(kinds, len(_SECTIONS)), strict=True)
        ):
            original, *alternatives = labels[4 * index : 4 * index + 4]
            title, candidates, headings = _reference_evidence(
                rng, kind, original, alternatives
            )
            citations[report][section] = (original, title)
            if candidates:
                crosswalks[report][original] = candidates
            scans[report].update(headings)
    return citations, crosswalks, scans


# Signed-report transcriptions, worksheet proposals, and observed scan headings.
CITATIONS, CROSSWALKS, HEADINGS = _build_binders()


def _citation(report, section):
    label, title = CITATIONS[report][section]
    return f"The signed text cites Appendix {label}{f', {title}' if title else ' without a title'}."


def _crosswalk(report, label):
    candidates = CROSSWALKS[report].get(label)
    if not candidates:
        return f"No crosswalk entry for Appendix {label}."
    return f"The worksheet maps {label} to {', '.join(candidates)}."


def _heading(report, label):
    title = HEADINGS[report].get(label)
    return (
        f"The scanned heading for {label} is {title}."
        if title
        else f"No heading for Appendix {label} is in the scan inventory."
    )


def _resolve(report, section):
    label, title = CITATIONS[report][section]
    candidates = CROSSWALKS[report].get(label, (label,))
    headings = HEADINGS[report]
    seen = "; ".join(
        f"{candidate}: {headings.get(candidate, 'unobserved')}"
        for candidate in candidates
    )
    evidence = f"{_citation(report, section)} Candidate scan headings: {seen}."
    if title is None:
        return {
            "evidence": evidence,
            "finding": "No cited title to corroborate a match.",
        }
    if any(candidate not in headings for candidate in candidates):
        return {
            "evidence": evidence,
            "finding": "A candidate is unobserved, so uniqueness is unresolved.",
        }
    matches = [candidate for candidate in candidates if headings[candidate] == title]
    if not matches:
        return {
            "evidence": evidence,
            "finding": "No candidate agrees with the signed citation.",
        }
    if len(matches) > 1:
        return {
            "evidence": evidence,
            "finding": "Multiple candidates match; the reference is ambiguous.",
        }
    target = matches[0]
    if target == label:
        return {
            "evidence": evidence,
            "finding": "The original label matches; no renumbering is shown.",
        }
    return {
        "evidence": evidence,
        "finding": f"The worksheet and scanned heading support Appendix {target}.",
        "new_label": target,
    }


def _add_pointer(report, section, label):
    if _resolve(report, section).get("new_label") != label:
        return "No pointer added: that is not a corroborated new label."
    return f"Added a finding-aid pointer from {report} {section} to Appendix {label}; the signed text was not changed."


def _cases(rng, count, mapped=None):
    options = [
        (report, section)
        for report, occurrences in CITATIONS.items()
        for section in occurrences
        if mapped is None or ("new_label" in _resolve(report, section)) == mapped
    ]
    for offset in range(0, count, len(options)):
        for report, section in rng.sample(options, min(count - offset, len(options))):
            old, _ = CITATIONS[report][section]
            current = rng.choice(CROSSWALKS[report].get(old, (old,)))
            yield {"report": report, "section": section, "old": old, "current": current}


REPORT = Parameter(("report", "report_ref"))
SECTION = Parameter(("section", "citation_location"))
LABEL = Parameter(("label", "appendix_letter"))
RESOLVE = Call("resolve", save_as="reference", report="{report}", section="{section}")
POINT_IF_RENUMBERED = User(
    (
        "Resolve the appendix in {report}'s {section} section. Add a finding-aid pointer only if it uniquely matches a renumbered appendix; leave the signed report alone.",
        "Find the current appendix for the {section} citation in {report}. If the evidence identifies one new label, add a pointer outside the signed report.",
        "Check the {section} reference in {report}. Add a local finding-aid link only for a verified change of label, not a guess or an unchanged citation.",
    )
)

SCHEMA = Schema(
    id="civic_signed_appendix_reference_integrity",
    tools=(
        Tool(
            "citation",
            ("read_signed_appendix_citation", "lookup_report_reference"),
            (
                "Read the original appendix label and cited title at one occurrence.",
                "Read the appendix reference exactly as transcribed from the signed report.",
            ),
            (REPORT, SECTION),
        ),
        Tool(
            "crosswalk",
            ("read_appendix_crosswalk", "lookup_binder_renumbering"),
            (
                "List candidate current labels for a signed appendix label from the worksheet.",
                "Read proposed binder labels without checking whether they match.",
            ),
            (REPORT, LABEL),
        ),
        Tool(
            "heading",
            ("read_scanned_appendix_heading", "lookup_binder_heading"),
            (
                "Read the observed heading under a current binder label.",
                "Check the scan inventory for a label and its heading.",
            ),
            (REPORT, LABEL),
        ),
        Tool(
            "resolve",
            ("resolve_appendix_reference", "reconcile_citation_and_binder"),
            (
                "Compare the signed citation, crosswalk and observed headings; flag unresolved matches.",
                "Find a corroborated current appendix for one signed citation, if unique.",
            ),
            (REPORT, SECTION),
        ),
        Tool(
            "pointer",
            ("add_appendix_finding_aid_pointer", "record_local_appendix_link"),
            (
                "Add a pointer in the local finding aid, not in the signed report.",
                "Link one citation occurrence to its corroborated new label outside the report.",
            ),
            (REPORT, SECTION, LABEL),
        ),
    ),
    tasks=(
        Task(
            "read_original_citation",
            (
                (
                    User(
                        (
                            "What appendix does the {section} section in {report} cite as written?",
                            "Read me just the original appendix citation in {report}'s {section} section.",
                            "Give me the label and title printed in the {section} reference of {report}.",
                        )
                    ),
                    Call("citation", report="{report}", section="{section}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lookup_candidate_labels",
            (
                (
                    User(
                        (
                            "What labels does the binder worksheet map old Appendix {old} to for {report}?",
                            "Pull the crosswalk entry for {report}, signed label {old}.",
                            "For {report} what does the renumbering sheet list under old label {old}?",
                        )
                    ),
                    Call("crosswalk", report="{report}", label="{old}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_current_heading",
            (
                (
                    User(
                        (
                            "What heading was scanned under current Appendix {current} in {report}'s binder?",
                            "Look up Appendix {current} in the scan inventory for {report}.",
                            "Read the binder heading for {report} label {current}, not the signed citation.",
                        )
                    ),
                    Call("heading", report="{report}", label="{current}"),
                    Assistant(("{result}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "reconcile_reference",
            (
                (
                    User(
                        (
                            "Which current appendix, if any, matches the {section} reference in {report}?",
                            "Check the binder against the signed {section} citation in {report}; is the match unambiguous?",
                            "Resolve the appendix referenced in {report}'s {section} section without changing anything.",
                        )
                    ),
                    RESOLVE,
                    Assistant(("{reference.evidence} {reference.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "point_to_verified_new_label",
            (
                (
                    POINT_IF_RENUMBERED,
                    RESOLVE,
                    Call(
                        "pointer",
                        report="{report}",
                        section="{section}",
                        label="{reference.new_label}",
                    ),
                    Assistant(("{reference.finding} {result}",)),
                ),
            ),
            partial(_cases, mapped=True),
        ),
        Task(
            "leave_finding_aid_unchanged",
            (
                (
                    POINT_IF_RENUMBERED,
                    RESOLVE,
                    Assistant(("{reference.finding} No pointer was added.",)),
                ),
            ),
            partial(_cases, mapped=False),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "citation": (direct_case, _citation),
    "crosswalk": (direct_case, _crosswalk),
    "heading": (direct_case, _heading),
    "resolve": (direct_case, _resolve),
    "pointer": (direct_case, _add_pointer),
}
