"""Require contiguous, independently corroborated coverage for a frame citation."""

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


def _fixtures():
    rng = Random(79013)
    issues, logs = {}, {}
    ids = iter(rng.sample(range(10000, 99999), 1880))
    for _ in range(940):
        issue, log = f"I{next(ids)}", f"L{next(ids)}"
        start = rng.randrange(25, 240)
        end = start + rng.randint(3, 6)
        first = start + rng.choice((-2, -1, 0, 1))
        last = end + rng.choice((-1, 0, 1, 2))
        middle = rng.randrange(start + 1, end)
        other = rng.choice([n for n in range(start, end + 1) if n != middle])
        index = {frame: "full" for frame in range(first, last + 1)}
        if middle in index:
            index[middle] = rng.choice(("full", "full", "full", "missing", "partial"))
        if other in index:
            index[other] = rng.choice(("full", "full", "full", "partial"))
        survey = {frame: "full" for frame in range(first, last + 1)}
        if middle in survey:
            survey[middle] = rng.choice(
                ("full", "full", "full", "other issue", "unreadable")
            )
        issues[issue] = (start, end, first, last, index, log)
        logs[log] = survey
    return issues, logs


ISSUES, LOGS = _fixtures()


def _frames(span):
    start, end = map(int, span.split("-"))
    return range(start, end + 1)


def _list(frames):
    return ", ".join(map(str, frames)) or "none"


def _scope(issue):
    _, _, first, last, _, _ = ISSUES[issue]
    return {"extent": f"{first}-{last}"}


def _entry(issue, frame):
    _, _, _, _, index, _ = ISSUES[issue]
    return {"status": index.get(int(frame), "out of scope")}


def _index(issue, span):
    _, _, first, last, index, log = ISSUES[issue]
    frames = _frames(span)
    return {
        "outside": _list(n for n in frames if not first <= n <= last),
        "gaps": _list(n for n in frames if index.get(n) == "missing"),
        "partial": _list(n for n in frames if index.get(n) == "partial"),
        "log": log,
    }


def _audit(log, span):
    survey = LOGS[log]
    frames = _frames(span)
    return {
        "other_issue": _list(n for n in frames if survey.get(n) == "other issue"),
        "unreadable": _list(
            n for n in frames if survey.get(n) not in ("full", "other issue")
        ),
    }


def _state(issue, span):
    index = _index(issue, span)
    for field, state in (
        ("outside", "out_of_scope"),
        ("gaps", "gap"),
        ("partial", "partial"),
    ):
        if index[field] != "none":
            return state
    audit = _audit(index["log"], span)
    if audit["other_issue"] != "none":
        return "contradicted"
    return "uncorroborated" if audit["unreadable"] != "none" else "verified"


def _certify(issue, span):
    accepted = bool(_frames(span)) and _state(issue, span) == "verified"
    return {"status": "certified" if accepted else "not certified"}


def _cases(rng, count, *, state=None):
    pool = []
    for issue, (start, end, _, _, _, log) in ISSUES.items():
        span = f"{start}-{end}"
        if state is None or _state(issue, span) == state:
            pool.append((issue, span, log))
    for issue, span, log in rng.choices(pool, k=count):
        yield {
            "issue": issue,
            "span": span,
            "log": log,
            "frame": str(rng.choice(_frames(span))),
        }


CITE = User(
    (
        "Check whether I can cite frames {span} as one continuous span of issue {issue}. Certify it only if the index and separate inspection both cover every frame.",
        "For issue {issue}, validate the full {span} citation, endpoints included. Write a certificate only if every frame is complete in both records.",
        "Can {span} be cited as a contiguous run of {issue}? Record it as certified only after the index and independent inspection agree throughout.",
    )
)


def _citation(state, answer):
    trace = (CITE, Call("index", issue="{issue}", span="{span}", save_as="entry"))
    if state in ("contradicted", "uncorroborated", "verified"):
        trace += (
            Call("audit", log="{entry.log}", span="{span}", save_as="inspection"),
        )
    if state == "verified":
        trace += (Call("certify", issue="{issue}", span="{span}"),)
    return Task(state, (trace + (Assistant((answer,)),),), partial(_cases, state=state))


def _read(name, variants, answer, **args):
    return Task(
        name, ((User(variants), Call(name, **args), Assistant((answer,))),), _cases
    )


ISSUE = Parameter(("issue", "issue_ref"))
SPAN = Parameter(("span", "frame_range"))
SCHEMA = Schema(
    "library_microfilm_index_citation_span_gap",
    (
        Tool(
            "index",
            ("span_index_audit", "index_frame_exceptions"),
            (
                "Check every frame against issue scope and index completeness; give the inspection log ID.",
                "List out-of-scope, missing and partial indexed frames in an inclusive span, with log reference.",
            ),
            (ISSUE, SPAN),
        ),
        Tool(
            "scope",
            ("issue_extent", "catalog_frame_limits"),
            (
                "Read the catalogued frame extent of an issue.",
                "Give the issue's first and last frames in scope.",
            ),
            (ISSUE,),
        ),
        Tool(
            "audit",
            ("inspect_span_log", "independent_frame_check"),
            (
                "Read the inspection's other-issue and unreadable frames; unlisted frames passed.",
                "Check which frames the independent log could not verify for its issue.",
            ),
            (Parameter(("log", "inspection_ref")), SPAN),
        ),
        Tool(
            "certify",
            ("certify_citation", "record_verified_span"),
            (
                "File a citation whose entire span is corroborated.",
                "Record verification for a continuous complete issue citation.",
            ),
            (ISSUE, SPAN),
        ),
        Tool(
            "entry",
            ("read_index_frame", "lookup_frame_record"),
            (
                "Read the catalog record status of a single frame, without inspection.",
                "Get one frame's index coverage under an issue.",
            ),
            (ISSUE, Parameter(("frame", "frame_no"))),
        ),
    ),
    (
        _citation(
            "out_of_scope",
            "Outside the issue's extent: {entry.outside}. I didn't certify the span.",
        ),
        _citation(
            "gap",
            "Missing indexed frames: {entry.gaps}; partial: {entry.partial}. I didn't certify the span.",
        ),
        _citation(
            "partial",
            "The index lists frames {entry.partial} only partially. I didn't certify the span.",
        ),
        _citation(
            "contradicted",
            "The index covers the span, but inspection assigns {inspection.other_issue} to another issue. I didn't certify it.",
        ),
        _citation(
            "uncorroborated",
            "The index covers the span, but inspection couldn't read {inspection.unreadable}. I didn't certify it.",
        ),
        _citation(
            "verified",
            "Both records cover every frame of {issue}, {span}. Citation: {result.status}.",
        ),
        _read(
            "scope",
            (
                "Where do the catalogued frames for issue {issue} start and end?",
                "Give me issue {issue}'s frame extent, without checking completeness.",
                "What's the catalogued frame range for {issue}?",
            ),
            "Catalogued extent: {result.extent}.",
            issue="{issue}",
        ),
        _read(
            "index",
            (
                "Report index exceptions in {issue}, frames {span}; don't use the inspection log.",
                "Scan the index only for omissions and partial frames in {issue} {span}. Include anything out of scope.",
                "Which frames in {span} are out of scope, missing or partial in the index for {issue}?",
            ),
            "Outside: {result.outside}; gaps: {result.gaps}; partial: {result.partial}.",
            issue="{issue}",
            span="{span}",
        ),
        _read(
            "audit",
            (
                "Read the independent inspection {log} for frames {span}; list anything it didn't verify.",
                "Across {span}, what did inspection log {log} mark unreadable or from the wrong issue?",
                "Give me the exceptions from inspection {log} over the inclusive span {span}, not the index.",
            ),
            "Other issue: {result.other_issue}; unreadable: {result.unreadable}.",
            log="{log}",
            span="{span}",
        ),
        _read(
            "entry",
            (
                "Read just the index status of frame {frame} under issue {issue}.",
                "What does the index say about {issue} frame {frame}? Check this one frame only.",
                "Is {frame} a full, partial, missing, or out-of-scope index record for {issue}?",
            ),
            "Frame {frame}: {result.status}.",
            issue="{issue}",
            frame="{frame}",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("index", _index),
        ("scope", _scope),
        ("audit", _audit),
        ("certify", _certify),
        ("entry", _entry),
    )
}
