"""Correct semantic heading levels while leaving the printed paragraph alone."""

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
    rng = Random(14729)
    styles = ("Large bold", "Small caps", "Body", "Section title", "Indented bold")
    # Keep every decision/proof branch large enough to sample distinct blocks.
    cases = ["ambiguous", "correct", "confirmed", "unconfirmed"] * 256
    rng.shuffle(cases)
    numbers = rng.sample(range(1000, 9999), len(cases))
    for number, state in zip(numbers, cases, strict=True):
        level = rng.randint(1, 4)
        alternate = rng.choice([n for n in range(1, 5) if n != level])
        if state == "correct":
            current = level
        elif state == "ambiguous":
            current = rng.choice((0, level, alternate))
        else:
            current = rng.choice((0, alternate))
        author_level = alternate if state == "ambiguous" else level
        outline = {"level": current, "other_headings": f"{rng.getrandbits(20):05x}"}
        format_code = rng.getrandbits(20)
        style = {"style": rng.choice(styles), "format": f"{format_code:05x}"}
        plan = {"editor_level": level, "author_level": author_level}
        # Accessibility output is cached separately from the editable outline and formatting.
        cache = rng.choice(("outline", "format")) if state == "unconfirmed" else "fresh"
        proof_format = (
            format_code ^ rng.randrange(1, 1 << 20)
            if cache == "format"
            else format_code
        )
        proof = {
            "level": current if cache == "outline" else level,
            "format": f"{proof_format:05x}",
            "other_headings": outline["other_headings"],
        }
        yield f"B{number}", (outline, style, plan, proof)


BLOCKS = dict(_fixtures())
PROOFS = {f"A{i}": row[3] for i, row in enumerate(BLOCKS.values(), 1)}
TICKETS = dict(zip(BLOCKS, PROOFS, strict=True))


def _outline(block):
    return BLOCKS[block][0]


def _style(block):
    return BLOCKS[block][1]


def _plan(block):
    return BLOCKS[block][2]


def _set_level(block, level):
    outline, _, plan, _ = BLOCKS[block]
    if (
        plan["editor_level"] != plan["author_level"]
        or level != str(plan["editor_level"])
        or level == str(outline["level"])
    ):
        return {"status": "not applied"}
    return {"ticket": TICKETS[block]}


def _accessibility(ticket):
    return PROOFS[ticket]


def _cases(rng, count, branch=None):
    pool = []
    for block, (outline, style, plan, proof) in BLOCKS.items():
        intended = plan["editor_level"]
        if intended != plan["author_level"]:
            state = "ambiguous"
        elif outline["level"] == intended:
            state = "correct"
        else:
            valid = (
                proof["level"] == intended
                and proof["format"] == style["format"]
                and proof["other_headings"] == outline["other_headings"]
            )
            state = "confirmed" if valid else "unconfirmed"
        if branch is None or branch == state:
            pool.append(block)
    for block in rng.sample(pool, count):
        yield {"block": block}


BLOCK = Parameter(("block", "paragraph"))
OUTLINE = Call("outline", block="{block}", save_as="tree")
STYLE = Call("style", block="{block}", save_as="visual")
PLAN = Call("plan", block="{block}", save_as="plan_data")
REPAIR = User(
    (
        "Correct the outline level of {block} if the author and editor agree. Leave its appearance and siblings alone; verify accessibility output.",
        "For {block}, fix its semantic heading level only if both plans match. Preserve its look and other headings, then check the accessibility export.",
        "Check whether {block} needs a heading-level repair. Change only that level if both plans agree, keep the same formatting, and verify in the export.",
    )
)
VISUAL = User(
    (
        "What's the printed style of {block}? Don't change anything.",
        "Inspect {block}'s visual style, not its heading role.",
        "Read the formatting for {block}. I only need how it looks on the page.",
    )
)
SEMANTIC = User(
    (
        "How does {block} appear in the semantic outline? Read only.",
        "What heading level is {block} assigned? I don't mean its font.",
        "Read {block}'s outline level, with no fixes.",
    )
)
INTENT = User(
    (
        "Read the author and editor heading plans for {block}; don't change the outline.",
        "What level do the editor and author each propose for {block}? Inspect only.",
        "Compare the two intended heading levels for {block} without applying either.",
    )
)
CHANGE = (
    REPAIR,
    PLAN,
    OUTLINE,
    STYLE,
    Call(
        "set_level", block="{block}", level="{plan_data.editor_level}", save_as="edit"
    ),
    Call("accessibility", ticket="{edit.ticket}", save_as="proof"),
)

SCHEMA = Schema(
    "document_heading_outline_repair",
    (
        Tool(
            "outline",
            ("read_heading_role", "inspect_semantic_outline"),
            (
                "Read level (0 means not a heading) and a seal for other headings.",
                "Read semantic level, not appearance; 0 means no heading.",
            ),
            (BLOCK,),
        ),
        Tool(
            "style",
            ("read_print_style", "inspect_paragraph_format"),
            (
                "Read visible style and formatting checksum.",
                "Inspect the look of a paragraph without inferring heading semantics.",
            ),
            (BLOCK,),
        ),
        Tool(
            "plan",
            ("read_heading_plan", "compare_outline_intent"),
            (
                "Read separately recorded author and editor heading levels.",
                "Look up both proposed outline levels for a paragraph.",
            ),
            (BLOCK,),
        ),
        Tool(
            "set_level",
            ("set_outline_level", "assign_heading_role"),
            (
                "Set only the selected paragraph's semantic level; returns an export ticket.",
                "Update heading metadata without changing visual formatting.",
            ),
            (BLOCK, Parameter(("level", "depth"))),
        ),
        Tool(
            "accessibility",
            ("read_accessibility_export", "inspect_a11y_proof"),
            (
                "Read observed level and preservation seals from an independent export.",
                "Check rendered accessibility and formatting by export ticket.",
            ),
            (Parameter(("ticket", "export_key")),),
        ),
    ),
    (
        Task(
            "verified",
            (
                (
                    *CHANGE,
                    Assistant(
                        (
                            "The export confirms level {proof.level}; the formatting and other headings match the baseline.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="confirmed"),
        ),
        Task(
            "proof-disagrees",
            (
                (
                    *CHANGE,
                    Assistant(
                        (
                            "I can't verify the edit: the export shows level {proof.level} and format {proof.format}; I expected level {plan_data.editor_level} and format {visual.format}.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="unconfirmed"),
        ),
        Task(
            "ambiguous-heading",
            (
                (
                    REPAIR,
                    PLAN,
                    Assistant(
                        (
                            "I left it unchanged. The author proposes level {plan_data.author_level} and the editor proposes level {plan_data.editor_level}; which should I use?",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="ambiguous"),
        ),
        Task(
            "already-correct",
            (
                (
                    REPAIR,
                    PLAN,
                    OUTLINE,
                    Assistant(
                        (
                            "Both plans call for level {plan_data.editor_level}, which is already set. I made no changes.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch="correct"),
        ),
        Task(
            "visual-audit",
            (
                (
                    VISUAL,
                    STYLE,
                    Assistant(
                        (
                            "The printed style is {visual.style}. That does not establish a heading level.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "outline-audit",
            (
                (
                    SEMANTIC,
                    OUTLINE,
                    Assistant(
                        (
                            "The outline reports level {tree.level} (0 means not a heading).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "plan-audit",
            (
                (
                    INTENT,
                    PLAN,
                    Assistant(
                        (
                            "Author: level {plan_data.author_level}; editor: level {plan_data.editor_level}. Nothing changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "outline": (direct_case, _outline),
    "style": (direct_case, _style),
    "plan": (direct_case, _plan),
    "set_level": (direct_case, _set_level),
    "accessibility": (direct_case, _accessibility),
}
