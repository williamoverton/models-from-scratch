"""Typeset fictional recorded prize positions under their pinned display policy."""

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


PIECES = (
    "Ochre Rim",
    "Flint Cup",
    "Sparrow Jar",
    "Low Tide",
    "Lever Bowl",
    "Aster",
    "Cloud Foot",
    "Fen Vase",
    "Spoke",
    "Reed",
)
PRIZES = ("Thrown Form", "Small Vessels", "New Voices", "Surface", "Studio Work")
RANKS = (
    (1, 1, 3),
    (1, 2, 2, 4),
    (1, 1, 1, 4),
    (1, 2, 3, 3, 5),
    (1, 2, 3),
    (1, 1, 3, 3, 5),
)
TIES = ("Joint", "=")
GAPS = ("omit", "mark")


def _layout(places, tie, gap):
    groups = {}
    for rank, title in places:
        groups.setdefault(rank, []).append(title)
    rows = []
    for rank in range(1, max(groups) + 1):
        titles = groups.get(rank)
        if not titles:
            if gap == "mark":
                rows.append(f"{rank}: —")
        else:
            marker = {"Joint": "Joint ", "=": "="}[tie] if len(titles) > 1 else ""
            rows.append(f"{marker}{rank}: {' / '.join(titles)}")
    return "; ".join(rows)


def _build():
    rng = Random(57164)
    policies = {
        f"P{n}": {"tie": tie, "gap": gap}
        for n, (tie, gap) in zip(
            rng.sample(range(100, 999), 4),
            ((tie, gap) for tie in TIES for gap in GAPS),
            strict=True,
        )
    }
    sheets, show_prizes, proofs = {}, {}, {}
    show_nums = rng.sample(range(1000, 9999), 420)
    prize_nums = iter(rng.sample(range(1000, 9999), len(show_nums) * 2))
    for show_num in show_nums:
        show = f"S{show_num}"
        index = []
        for category in rng.sample(PRIZES, 2):
            prize = f"J{next(prize_nums)}"
            index.append(f"{prize} ({category})")
            policy = rng.choice(tuple(policies))
            ranks = rng.choice(RANKS)
            titles = rng.sample(PIECES, len(ranks))
            places = tuple(zip(ranks, titles, strict=True))
            sheets[prize] = {"prize": prize, "policy": policy, "places": places}
            # The saved board has its own typesetting choices and transcribed copy.
            saved_tie = rng.choice((policies[policy]["tie"],) * 3 + TIES)
            saved_gap = rng.choice((policies[policy]["gap"],) * 3 + GAPS)
            board_copy = list(places)
            if rng.randrange(8) == 0:
                i = rng.randrange(len(board_copy))
                rank, _ = board_copy[i]
                unused = [title for title in PIECES if title not in titles]
                board_copy[i] = (rank, rng.choice(unused))
            proofs[prize] = _layout(board_copy, saved_tie, saved_gap)
        show_prizes[show] = ", ".join(index)
    return policies, sheets, show_prizes, proofs


POLICIES, SHEETS, SHOW_PRIZES, PROOFS = _build()


def _sheet(prize):
    sheet = SHEETS[prize]
    return {
        "prize": prize,
        "policy": sheet["policy"],
        "recorded": "; ".join(f"{rank}: {title}" for rank, title in sheet["places"]),
    }


def _read_policy(policy):
    return {"policy": policy, **POLICIES[policy]}


def _saved(prize):
    return {"line": PROOFS[prize]}


def _index(show):
    return {"prizes": SHOW_PRIZES[show]}


def _render(prize, policy):
    sheet = SHEETS[prize]
    if sheet["policy"] != policy:
        return {"line": "Hold: policy does not match the recorded pin."}
    return {"line": _layout(sheet["places"], **POLICIES[policy])}


def _cases(rng, count):
    for prize in rng.sample(tuple(SHEETS), count):
        policy = SHEETS[prize]["policy"]
        comparison = (
            "matches"
            if PROOFS[prize] == _render(prize, policy)["line"]
            else "differs from"
        )
        yield {"prize": prize, "policy": policy, "comparison": comparison}


def _show_cases(rng, count):
    for show in rng.sample(tuple(SHOW_PRIZES), count):
        yield {"show": show}


def _task(task_id, prompts, calls, reply, *, cases=_cases):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), cases)


PRIZE = Parameter(("prize", "prize_id"))
POLICY = Parameter(("policy", "edition_id"))
READ = Call("sheet", save_as="ranks", prize="{prize}")
DIRECT = Call("policy", save_as="rules", policy="{policy}")
PINNED = Call("policy", save_as="rules", policy="{ranks.policy}")
SAVED = Call("saved", save_as="old", prize="{prize}")
INDEX = Call("index", save_as="index", show="{show}")
PREVIEW = Call(
    "render", save_as="proof", prize="{ranks.prize}", policy="{rules.policy}"
)

SCHEMA = Schema(
    "pottery_show_prize_tie_display_policy",
    (
        Tool(
            "sheet",
            ("read_recorded_prize_ranks", "judges_sheet_snapshot"),
            (
                "Read recorded ranks and their pinned display edition.",
                "Read the prize sheet as recorded, without formatting.",
            ),
            (PRIZE,),
        ),
        Tool(
            "policy",
            ("read_tie_display_policy", "lookup_rank_label_edition"),
            (
                "Read one edition's tie marker and skipped-position rule.",
                "Look up exact rules for tied rows and gaps.",
            ),
            (POLICY,),
        ),
        Tool(
            "saved",
            ("read_saved_rank_display", "archived_prize_board_line"),
            (
                "Read the previously typeset line.",
                "Show the archived display without rendering afresh.",
            ),
            (PRIZE,),
        ),
        Tool(
            "index",
            ("list_show_prize_ids", "show_results_index"),
            (
                "List prize categories and IDs, not results.",
                "Find which prize sheets belong to a show.",
            ),
            (Parameter(("show", "show_id")),),
        ),
        Tool(
            "render",
            ("preview_recorded_rank_display", "proof_tie_and_gap_labels"),
            (
                "Preview recorded ranks with their exact display edition; never rerank.",
                "Typeset original tied ranks and skipped positions under the pinned policy.",
            ),
            (PRIZE, POLICY),
        ),
    ),
    (
        _task(
            "recorded_places",
            (
                "Read the actual ranks on {prize} before typesetting. Preserve repeated positions.",
                "What places did the sheet for {prize} record? I don't want the board labels.",
                "Pull the recorded prize ranks for {prize} and its pinned display edition; no proof.",
            ),
            (READ,),
            "Sheet: {ranks.recorded}. Display pin: {ranks.policy}.",
        ),
        _task(
            "policy_rules",
            (
                "In edition {policy}, how do ties and skipped positions display? No prize rendering.",
                "Read the tie marker and gap rule for display edition {policy}.",
                "What is the formatting policy {policy} for equal places and empty ranks?",
            ),
            (DIRECT,),
            "Tie marker: {rules.tie}. Skipped positions: {rules.gap}.",
        ),
        _task(
            "saved_format",
            (
                "Show me the saved board line for {prize}, not a new proof.",
                "What was already typeset for {prize}? Don't apply any policy again.",
                "Read the archived display for {prize} as saved.",
            ),
            (SAVED,),
            "Saved: {old.line}.",
        ),
        _task(
            "unselected_prize",
            (
                "List prize IDs for {show}; I haven't picked a board row to proof yet.",
                "Which prize categories have sheets in {show}? No preview until I choose one.",
                "Find the prize index for {show}. Don't assume which entry I plan to typeset.",
            ),
            (INDEX,),
            "Prize choices: {index.prizes}. No display rendered.",
            cases=_show_cases,
        ),
        _task(
            "preview",
            (
                "Proof the board for {prize} using the sheet's pinned policy. Don't change the judges' ranks.",
                "Render {prize}'s recorded ties and gaps under its exact display edition, as a preview.",
                "Give me a fresh display for {prize}, applying the linked rules to the existing positions only.",
            ),
            (READ, PINNED, PREVIEW),
            "Preview: {proof.line}.",
        ),
        _task(
            "audit",
            (
                "Does the saved display for {prize} agree with a fresh proof under the sheet's pinned policy?",
                "Audit the board line for {prize} against its recorded ranks and exact formatting rule without editing it.",
                "Compare {prize}'s archived display to what its own display edition produces. No reranking.",
            ),
            (SAVED, READ, PINNED, PREVIEW),
            "The saved line {comparison} the fresh proof under {rules.policy}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("sheet", _sheet),
        ("policy", _read_policy),
        ("saved", _saved),
        ("index", _index),
        ("render", _render),
    )
}
