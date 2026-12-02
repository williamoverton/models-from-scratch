"""Link same-title craft records only when the chart independently fits."""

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


def _catalog():
    rng = Random(84173)
    size = 768
    numbers = iter(rng.sample(range(0x10000, 0xFFFFF), size * 7))
    titles = (
        "Willow Steps",
        "Fern Border",
        "Night Garden",
        "Shell Path",
        "Bramble Fan",
    )
    designers = ("Mara Pell", "Lea Orme", "Ivy Sato", "Ruth Vale", "Nell Ives")
    for index in range(size):
        leaf, first, second, third, fourth, draft, receipt = (
            f"{next(numbers):x}" for _ in range(7)
        )
        title = rng.choice(titles)
        designer, other = rng.sample(designers, 2)
        edition, repeats = str(rng.randint(1, 6)), rng.randint(5, 18)
        mode = index % 4
        rows = [
            (first, designer, edition, repeats if mode != 3 else None),
            (second, other, edition, repeats),
            (third, designer, str(int(edition) + 1), repeats),
            (
                fourth,
                designer,
                edition,
                repeats if mode == 1 else repeats + rng.randint(1, 3),
            ),
        ]
        if mode == 2:
            rows[0] = (first, designer, edition, repeats - 1)
        rng.shuffle(rows)
        # An independent link index can contain a stale destination from an earlier import.
        filed = rng.choice((second, third, fourth)) if rng.randrange(4) == 0 else first
        yield (
            leaf,
            (title, designer, edition, repeats, tuple(rows), draft, receipt, filed),
        )


_LEAVES = dict(_catalog())
_CHARTS = {row[0]: row[3] for values in _LEAVES.values() for row in values[4]}


def _matches(leaf):
    _, designer, edition, repeats, rows, *_ = _LEAVES[leaf]
    return [
        chart
        for chart, by, issue, counted in rows
        if (by, issue, counted) == (designer, edition, repeats)
    ]


_DRAFTS = {row[5]: row[6] for leaf, row in _LEAVES.items() if len(_matches(leaf)) == 1}
_INDEX = {row[6]: (leaf, row[7]) for leaf, row in _LEAVES.items() if row[5] in _DRAFTS}


def _candidates(leaf):
    title, designer, edition, repeats, rows, *_ = _LEAVES[leaf]
    return {
        "instruction": f"{title}, {designer}, ed. {edition}, requires {repeats} repeats",
        "charts": "; ".join(
            f"{chart} / {by} / ed. {issue} / {counted if counted is not None else 'uncounted'}"
            for chart, by, issue, counted in rows
        ),
    }


def _count(chart):
    count = _CHARTS[chart]
    return {
        "finding": "No independent chart count is on file."
        if count is None
        else f"The chart tally found {count} repeats."
    }


def _preview(leaf):
    _, designer, edition, repeats, rows, draft, *_ = _LEAVES[leaf]
    matches = _matches(leaf)
    criteria = f"{designer}, ed. {edition}, {repeats} repeats"
    if len(matches) == 1:
        return {
            "draft": draft,
            "link": f"{leaf} > {matches[0]}",
            "finding": f"{matches[0]} alone matches {criteria} by chart tally.",
        }
    if matches:
        finding = f"Both {' and '.join(matches)} match {criteria}."
    else:
        relevant = ", ".join(
            f"{chart}: {count if count is not None else 'uncounted'}"
            for chart, by, issue, count in rows
            if (by, issue) == (designer, edition)
        )
        finding = f"No verified match for {criteria}; same-designer/edition tallies: {relevant}."
    return {"finding": finding}


def _save(draft):
    return {"receipt": _DRAFTS[draft]}


def _verify(receipt, expected):
    leaf, chart = _INDEX[receipt]
    observed = f"{leaf} > {chart}"
    return {
        "finding": f"Index confirms {observed}."
        if observed == expected
        else f"Index has {observed}, not {expected}."
    }


def _cases(rng, count, *, mode="all"):
    leaves = tuple(
        leaf
        for leaf in _LEAVES
        if mode == "all" or (len(_matches(leaf)) == 1) == (mode in ("write", "audit"))
    )
    for leaf in rng.sample(leaves, count):
        case = {"leaf": leaf, "chart": rng.choice(_LEAVES[leaf][4])[0]}
        if mode == "audit":
            case.update(receipt=_LEAVES[leaf][6], expected=_preview(leaf)["link"])
        yield case


_PAIR = User(
    (
        "For instruction {leaf}, link its chart only if designer, edition and the chart tally give one exact match. Verify the saved link.",
        "If there is a unique same-designer and same-edition chart whose tally fits {leaf}, register that pair and read it back.",
        "Pair {leaf} only with one chart that matches the designer, edition and independently counted repeats. Confirm the exact link afterward.",
    )
)
_LEAF = Parameter(("leaf", "instructions"))
_CHART = Parameter(("chart", "chart_ref"))
_DRAFT = Parameter(("draft", "pair_proposal"))
_RECEIPT = Parameter(("receipt", "link_ref"))
_EXPECTED = Parameter(("expected", "expected_link"))
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("candidates", _candidates),
        ("count", _count),
        ("preview", _preview),
        ("save", _save),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "pattern_catalog_instruction_chart_pairing",
    (
        Tool(
            "candidates",
            ("list_title_charts", "read_pair_candidates"),
            (
                "Read instructions and same-title chart metadata.",
                "List candidates with designer, edition and tally.",
            ),
            (_LEAF,),
        ),
        Tool(
            "count",
            ("read_chart_tally", "inspect_repeat_count"),
            (
                "Read the independent repeat tally for one chart.",
                "Check counted repeats, not the printed instruction count.",
            ),
            (_CHART,),
        ),
        Tool(
            "preview",
            ("preview_chart_pair", "qualify_pattern_link"),
            (
                "Draft a unique link after checking designer, edition and tallies.",
                "Check exact pairing evidence without saving.",
            ),
            (_LEAF,),
        ),
        Tool(
            "save",
            ("register_chart_link", "file_instruction_pair"),
            (
                "Save an authorized pairing draft and return its receipt.",
                "Register the proposed instruction-to-chart link.",
            ),
            (_DRAFT,),
        ),
        Tool(
            "verify",
            ("check_chart_link", "audit_pair_index"),
            (
                "Compare the indexed link to the expected ordered pair.",
                "Read back the exact instruction and chart IDs by receipt.",
            ),
            (_RECEIPT, _EXPECTED),
        ),
    ),
    (
        Task(
            "candidate_metadata",
            (
                (
                    User(
                        (
                            "Show the same-title charts and instruction metadata for {leaf}.",
                            "What designer, edition and tally are on each candidate for {leaf}? Just list them.",
                            "Read {leaf} and its candidate chart rows without linking.",
                        )
                    ),
                    Call("candidates", leaf="{leaf}"),
                    Assistant(
                        (
                            "Instruction: {result.instruction}. Charts (ID / designer / edition / tally): {result.charts}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "tally_read",
            (
                (
                    User(
                        (
                            "Read the independent repeat count for chart {chart}.",
                            "Was chart {chart} physically tallied, and how many repeats?",
                            "Tell me the marked chart tally for {chart}, not the instruction number.",
                        )
                    ),
                    Call("count", chart="{chart}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "pair_preview",
            (
                (
                    User(
                        (
                            "Can {leaf} be paired uniquely? Preview only.",
                            "Check pairing evidence for {leaf} and don't register a link.",
                            "Show me whether {leaf} and one chart fit exactly, without saving.",
                        )
                    ),
                    Call("preview", leaf="{leaf}"),
                    Assistant(("{result.finding} Nothing saved.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "register_pair",
            (
                (
                    _PAIR,
                    Call("preview", leaf="{leaf}", save_as="proposal"),
                    Call("save", draft="{proposal.draft}", save_as="saved"),
                    Call(
                        "verify", receipt="{saved.receipt}", expected="{proposal.link}"
                    ),
                    Assistant(("Receipt {saved.receipt}. {result.finding}",)),
                ),
            ),
            partial(_cases, mode="write"),
        ),
        Task(
            "decline_pair",
            (
                (
                    _PAIR,
                    Call("preview", leaf="{leaf}"),
                    Assistant(("{result.finding} No link registered.",)),
                ),
            ),
            partial(_cases, mode="hold"),
        ),
        Task(
            "link_readback",
            (
                (
                    User(
                        (
                            "Check receipt {receipt}; the exact link should be {expected}.",
                            "Verify the indexed pair at {receipt} against {expected}, without changes.",
                            "Does {receipt} point to {expected} in that direction?",
                        )
                    ),
                    Call("verify", receipt="{receipt}", expected="{expected}"),
                    Assistant(("{result.finding}",)),
                ),
            ),
            partial(_cases, mode="audit"),
        ),
    ),
    offer_all_tools=True,
)
