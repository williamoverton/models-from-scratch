"""Compress witnessed toy labels without implying unseen labels were present or absent."""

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


OUTCOMES = ("complete", "parity", "excluded", "partial", "hold", "proof_error")


def _csv(numbers):
    return ",".join(str(number) for number in sorted(numbers)) or "-"


def _run(first, last):
    return str(first) if first == last else f"{first}-{last}"


def _compress(labels, step):
    groups = []
    for label in sorted(labels):
        if groups and label == groups[-1][1] + step:
            groups[-1] = groups[-1][0], label
        else:
            groups.append((label, label))
    return ",".join(_run(*group) for group in groups) or "-"


def _entry(bounds, parity, excluded, seen, absent):
    low, high = bounds
    step = 1 if parity == "all" else 2
    start = low if step == 1 or low % 2 == (parity == "odd") else low + 1
    eligible = set(range(start, high + 1, step)) - excluded
    present = eligible & seen
    missing = eligible & absent
    unknown = eligible - present - missing
    runs = _compress(present, step)
    return f"{runs}|{_csv(missing)}|{_csv(unknown)}", bool(unknown)


def _fixtures():
    rng = Random(54061)
    rows, proofs = {}, {}
    pending = list(OUTCOMES) * 192
    rng.shuffle(pending)
    numbers = rng.sample(range(1000, 9000), len(pending))
    tickets = rng.sample(range(1000, 9000), len(pending))
    signatures = set()
    while pending:
        outcome = pending[-1]
        parity = rng.choice(("odd", "even")) if outcome == "parity" else "all"
        step = 1 if parity == "all" else 2
        lo = rng.randrange(5, 130)
        if step == 2 and lo % 2 != (parity == "odd"):
            lo += 1
        slots = list(range(lo, lo + step * rng.randrange(6, 9), step))
        hi = slots[-1]
        bounds = lo, hi
        left, right = sorted(rng.sample(range(1, len(slots) - 1), 2))
        excluded, missing, unseen = set(), set(), set()
        seen = set(slots)
        if outcome == "parity":
            seen.add(slots[left] + 1)  # A witnessed tag outside this strip's parity.
        elif outcome == "excluded":
            excluded.add(slots[left])  # Witnessed but barred from the directory.
        elif outcome == "complete" and rng.randrange(2):
            missing.add(slots[left])
        elif outcome in ("partial", "hold", "proof_error"):
            missing.add(slots[left])
            unseen.add(slots[right])
        seen -= missing | unseen
        if outcome in ("partial", "proof_error"):
            allow = True
        elif outcome == "hold":
            allow = False
        else:
            allow = rng.choice((True, False))
        signature = (
            outcome,
            bounds,
            parity,
            tuple(sorted(excluded)),
            tuple(sorted(seen)),
            tuple(sorted(missing)),
            allow,
        )
        if signature in signatures:
            continue
        signatures.add(signature)
        pending.pop()
        block, ticket = f"D{numbers.pop()}", f"Z{tickets.pop()}"
        rows[block] = outcome, bounds, parity, excluded, seen, missing, allow, ticket
        if outcome != "hold":
            # Typesetter's independently stored string uses its own run breaks.
            groups = [(lo, hi)]
            if outcome == "excluded" or (outcome == "complete" and missing):
                groups = [(lo, slots[left - 1]), (slots[left + 1], hi)]
            elif outcome == "partial":
                groups = [(lo, slots[left - 1]), (slots[right + 1], hi)]
                if left + 1 < right:
                    groups.insert(1, (slots[left + 1], slots[right - 1]))
            printed = ",".join(_run(*group) for group in groups)
            proofs[ticket] = {"line": f"{printed}|{_csv(missing)}|{_csv(unseen)}"}
    return rows, proofs


ROWS, PROOFS = _fixtures()


def _rule(block):
    _, (lo, hi), parity, excluded, _, _, allow, _ = ROWS[block]
    return {
        "window": f"{lo}-{hi}",
        "parity": parity,
        "exclude": _csv(excluded),
        "unknown": "allow" if allow else "bar",
    }


def _survey(block):
    _, _, _, _, seen, missing, _, _ = ROWS[block]
    return {"seen": _csv(seen), "absent": _csv(missing)}


def _save(block, line):
    _, bounds, parity, excluded, seen, missing, allow, ticket = ROWS[block]
    expected, unknown = _entry(bounds, parity, excluded, seen, missing)
    if line == expected and (allow or not unknown):
        return {"proof": ticket}
    return {"status": "not filed"}


def _proof(ticket):
    return PROOFS.get(ticket, {"status": "no proof"})


def _legend(block):
    parity = ROWS[block][2]
    stride = "by ones" if parity == "all" else f"by twos ({parity})"
    return f"Runs count {stride}; after the bars come confirmed missing and unobserved labels. Dash means empty."


def _cases(rng, count, *, outcome=None, printed_only=False):
    blocks = tuple(
        key
        for key, (tag, *_, ticket) in ROWS.items()
        if (outcome is None or tag == outcome)
        and (not printed_only or ticket in PROOFS)
    )
    for block in rng.sample(blocks, count):
        _, bounds, parity, excluded, seen, missing, _, ticket = ROWS[block]
        line, _ = _entry(bounds, parity, excluded, seen, missing)
        yield {"block": block, "ticket": ticket, "line": line}


FILE = User(
    (
        "File the compressed labels for miniature block {block} if policy permits. Use only surveyed labels for runs, separate missing from unseen, and check the display proof.",
        "Update {block}'s toy label line using its rule and survey. Don't bridge holes or treat unseen labels as missing; verify any filing.",
        "For {block}, compress observed labels by the exhibit's parity and exclusions. Keep absent and unobserved separate. File only if allowed and read back the print.",
    )
)
RULE = Call("rule", block="{block}", save_as="rule")
SURVEY = Call("survey", block="{block}", save_as="survey")


def _review(outcome):
    steps = (FILE, RULE, SURVEY)
    if outcome == "hold":
        reply = "Not filed: at least one eligible label in {rule.window} was neither seen nor confirmed absent, and unknowns are barred."
    else:
        steps += (
            Call("save", block="{block}", line="{line}", save_as="filing"),
            Call("proof", ticket="{filing.proof}", save_as="printed"),
        )
        reply = (
            "Filed {line}; the display reads {printed.line}. It bridges holes, so verification failed."
            if outcome == "proof_error"
            else "Filed and verified {printed.line} (runs | missing | unobserved)."
        )
    return Task(
        outcome, ((*steps, Assistant((reply,))),), partial(_cases, outcome=outcome)
    )


def _read(task, prompts, call, reply, *, printed_only=False):
    return Task(
        task,
        ((User(prompts), call, Assistant((reply,))),),
        partial(_cases, printed_only=printed_only),
    )


BLOCK = Parameter(("block", "model_block"))
SCHEMA = Schema(
    id="miniature_street_directory_address_range_compression",
    tools=(
        Tool(
            "rule",
            ("read_run_policy", "toy_numbering_rule"),
            (
                "Read inclusive window, exclusions, gap rule and parity: step 1 for all, 2 for odd/even.",
                "Get the allowed span, omissions and parity; count by 1 for all or 2 for odd/even.",
            ),
            (BLOCK,),
        ),
        Tool(
            "survey",
            ("read_label_census", "inspect_block_tags"),
            (
                "Read seen and confirmed absent labels; omissions are unobserved.",
                "Get witnessed and confirmed missing tags; other slots are unseen.",
            ),
            (BLOCK,),
        ),
        Tool(
            "save",
            ("file_range_line", "publish_label_runs"),
            (
                "File runs|missing|unobserved. Comma lists, inclusive runs, singles as numbers, - empty.",
                "Write runs|confirmed missing|unseen: comma lists, start-end runs or singles, - empty.",
            ),
            (BLOCK, Parameter(("line", "directory_line"))),
        ),
        Tool(
            "proof",
            ("read_range_proof", "inspect_printed_ranges"),
            (
                "Get the independently printed line by proof ticket.",
                "Read what the toy range display actually printed.",
            ),
            (Parameter(("ticket", "proof_code")),),
        ),
        Tool(
            "legend",
            ("read_range_legend", "explain_run_notation"),
            (
                "Explain the stride and separators for a block.",
                "Read the label-line syntax key, not its contents.",
            ),
            (BLOCK,),
        ),
    ),
    tasks=(
        *map(_review, OUTCOMES),
        _read(
            "numbering_policy",
            (
                "Read the range rules for {block}.",
                "What parity, exclusions and gap policy apply to {block}?",
                "Get {block}'s label window and constraints, not the survey.",
            ),
            RULE,
            "Window {rule.window}; parity {rule.parity}; excluded {rule.exclude}; unknowns {rule.unknown}.",
        ),
        _read(
            "label_census",
            (
                "What did the census actually see or confirm absent on {block}?",
                "Read {block}'s raw label tally; don't compress it.",
                "Give me the seen and confirmed absent toy labels at {block}.",
            ),
            SURVEY,
            "Seen: {survey.seen}. Confirmed absent: {survey.absent}.",
        ),
        _read(
            "printed_ranges",
            (
                "Read the range display for proof {ticket}.",
                "What exact line printed on ticket {ticket}?",
                "Show what proof {ticket} says without changing it.",
            ),
            Call("proof", ticket="{ticket}", save_as="printed"),
            "Printed: {printed.line}.",
            printed_only=True,
        ),
        _read(
            "range_notation",
            (
                "Explain the notation on {block}'s range line.",
                "What do the bars and dashes mean for {block}?",
                "Read the range legend for {block} without looking up labels.",
            ),
            Call("legend", block="{block}"),
            "{result}",
        ),
    ),
    offer_all_tools=True,
)


SIMULATIONS = {
    "rule": (direct_case, _rule),
    "survey": (direct_case, _survey),
    "save": (direct_case, _save),
    "proof": (direct_case, _proof),
    "legend": (direct_case, _legend),
}
