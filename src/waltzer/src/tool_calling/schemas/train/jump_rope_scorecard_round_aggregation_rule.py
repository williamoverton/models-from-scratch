"""Reconstruct archived totals from the applicable rule and recorded round rows."""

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


def _archive():
    rng = Random(47061)
    editions = [f"E{n}" for n in rng.sample(range(100, 999), 12)]
    dispositions = [
        (mode, status)
        for mode in ("sum", "best")
        for status in ("signed", "draft", "other edition")
    ] * 2
    rng.shuffle(dispositions)
    rules, cards, logs, postings, scans = {}, {}, {}, {}, {}
    for edition, (mode, status) in zip(editions, dispositions):
        matched = (
            edition
            if status != "other edition"
            else rng.choice([e for e in editions if e != edition])
        )
        rules[edition] = {
            "edition": matched,
            "status": "draft" if status == "draft" else "signed",
            "method": mode,
            "rounds": rng.choice((2, 3)),
        }
    refs = iter(rng.sample(range(1000, 99999), 4 * 36 * len(editions)))
    for edition in editions * 36:
        card, log, posting, scan = (f"{prefix}{next(refs)}" for prefix in "CLPS")
        rule = rules[edition]
        counts = [
            rng.choice((0, rng.randint(6, 35)))
            if rng.randrange(5) == 0
            else rng.randint(6, 35)
            for _ in range(5)
        ]
        held = [rng.random() >= 0.23 for _ in counts]
        rows = [
            "-" if not taken else "?" if rng.random() < 0.22 else count
            for taken, count in zip(held, counts)
        ]
        logs[log] = {"rows": rows}
        cards[card] = {"edition": edition, "log": log, "posting": posting}
        round_index = rng.randrange(len(counts))
        scans[scan] = {
            "round": round_index + 1,
            "reading": rng.choice((rows[round_index], rows[round_index], "?")),
        }
        # The posted copy is generated from underlying counts, not reconstructed log values.
        sample = [count for taken, count in zip(held, counts) if taken][
            -rule["rounds"] :
        ]
        printed_method = rng.choice((rule["method"], rule["method"], "sum", "best"))
        printed_total = (
            (sum(sample) if printed_method == "sum" else max(sample)) if sample else 0
        )
        postings[posting] = {"total": printed_total + rng.choice((0, 0, 0, 2, 5))}
    return rules, cards, logs, postings, scans


RULES, CARDS, LOGS, POSTINGS, SCANS = _archive()


def _card(card):
    return CARDS[card]


def _rule(edition):
    return RULES[edition]


def _rounds(log):
    return LOGS[log]


def _posting(posting):
    return POSTINGS[posting]


def _scan(scan):
    return SCANS[scan]


def _reconstruct(edition, rule, rows):
    if rule["edition"] != edition:
        return (
            None,
            f"Unresolved: the returned rule belongs to {rule['edition']}, not {edition}.",
        )
    if rule["status"] != "signed":
        return None, "Unresolved: the exact-edition rule is a draft."
    wanted = rule["rounds"]
    recorded = [(i, value) for i, value in enumerate(rows, 1) if value != "-"]
    if len(recorded) < wanted:
        return (
            None,
            f"Unresolved: only {len(recorded)} recorded rounds; the rule needs {wanted}.",
        )
    tail = recorded[-wanted:]
    missing = [str(i) for i, value in tail if value == "?"]
    if missing:
        return (
            None,
            f"Unresolved: selected round(s) {', '.join(missing)} have unreadable counts.",
        )
    counts = [value for _, value in tail]
    total = sum(counts) if rule["method"] == "sum" else max(counts)
    chosen = ", ".join(str(i) for i, _ in tail)
    return total, f"{total}: {rule['method']} of the counts from rounds {chosen}."


def _cases(rng, count):
    for card, scan in zip(
        rng.sample(tuple(CARDS), count), rng.sample(tuple(SCANS), count)
    ):
        entry = CARDS[card]
        rows = LOGS[entry["log"]]["rows"]
        total, finding = _reconstruct(entry["edition"], RULES[entry["edition"]], rows)
        posted = POSTINGS[entry["posting"]]["total"]
        verdict = (
            "No comparison is possible."
            if total is None
            else "The totals agree."
            if total == posted
            else "The totals disagree."
        )
        yield {
            "card": card,
            "scan": scan,
            **entry,
            "finding": finding,
            "audit": f"{finding} Posted total: {posted}. {verdict}",
            "chronology": ", ".join(f"{i}: {value}" for i, value in enumerate(rows, 1)),
        }


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


CARD = Call("card", card="{card}", save_as="index")
RULE = Call("rule", edition="{index.edition}", save_as="rule_read")
ROUNDS = Call("rounds", log="{index.log}", save_as="round_log")
SCHEMA = Schema(
    id="jump_rope_scorecard_round_aggregation_rule",
    offer_all_tools=True,
    tools=(
        Tool(
            "card",
            ("scorecard_sources", "read_card_links"),
            (
                "Get a card's edition, round log and posted total references.",
                "Find the evidence links for a scorecard.",
            ),
            (Parameter(("card", "card_ref")),),
        ),
        Tool(
            "rule",
            ("find_total_rule", "read_aggregation_key"),
            (
                "Read a printing's sum-or-best rule for its last N recorded rounds.",
                "Find the edition, sign-off and trailing round rule.",
            ),
            (Parameter(("edition", "printing")),),
        ),
        Tool(
            "rounds",
            ("read_round_log", "show_round_rows"),
            (
                "Read rounds in order from 1: '-' not held; '?' recorded but unreadable.",
                "Get chronological counts; '-' is unheld and '?' is an unreadable entry.",
            ),
            (Parameter(("log", "register_ref")),),
        ),
        Tool(
            "posting",
            ("read_posted_total", "archived_total_copy"),
            (
                "Read the total in the independent posting, without recalculating.",
                "Get the archived published total.",
            ),
            (Parameter(("posting", "notice_ref")),),
        ),
        Tool(
            "scan",
            ("read_round_scan", "inspect_round_image"),
            (
                "Read one archived round from its scan.",
                "Get a second reader's raw entry from a round image.",
            ),
            (Parameter(("scan", "image_ref")),),
        ),
    ),
    tasks=(
        _task(
            "reconstruct",
            (
                "Work out the official total for {card} from its valid rule and round log, not the posting.",
                "Recompute {card}'s archive total from the last rounds required by its signed edition rule.",
                "What total does the rule for {card} support? Use the archive round rows; don't fill any gaps.",
            ),
            CARD,
            RULE,
            ROUNDS,
            Assistant(("{finding}",)),
        ),
        _task(
            "audit_posting",
            (
                "Compare the posted total for {card} with what its edition rule and round rows support.",
                "Audit {card}'s posted total against a reconstruction from the round log and exact rule.",
                "Does {card}'s archived posting agree with the official calculation? Report both when possible.",
            ),
            CARD,
            RULE,
            ROUNDS,
            Call("posting", posting="{index.posting}", save_as="posted"),
            Assistant(("{audit}",)),
        ),
        _task(
            "read_rule",
            (
                "For edition {edition}, give me the trailing-round rule and whether it's signed for this edition.",
                "What method, window and sign-off does the total rule lookup for {edition} return?",
                "Pull the rule sheet entry for {edition}; include the edition it actually names.",
            ),
            Call("rule", edition="{edition}", save_as="rule_read"),
            Assistant(
                (
                    "{rule_read.edition}: {rule_read.status}, {rule_read.method} across the last {rule_read.rounds} recorded rounds.",
                )
            ),
        ),
        _task(
            "read_rounds",
            (
                "Transcribe the round entries in {log}. I don't want a total.",
                "List the rows chronologically from round register {log}, keeping the missing-entry marks.",
                "What does {log} say round by round? Leave the marks as stored.",
            ),
            Call("rounds", log="{log}", save_as="round_log"),
            Assistant(("{chronology}. '-' means not held; '?' means unreadable.",)),
        ),
        _task(
            "read_posting",
            (
                "Read the total printed in {posting}, without recomputing it.",
                "What number appears in the archived posting {posting}?",
                "Just tell me the total listed on notice {posting}.",
            ),
            Call("posting", posting="{posting}", save_as="posted"),
            Assistant(("The posted total is {posted.total}.",)),
        ),
        _task(
            "read_scan",
            (
                "What round and raw entry are shown in image {scan}?",
                "Read the literal entry from round scan {scan}; don't use the register.",
                "For scan {scan}, give me the round number and the reader's transcription.",
            ),
            Call("scan", scan="{scan}", save_as="paper"),
            Assistant(("Round {paper.round}: {paper.reading}.",)),
        ),
    ),
)
SIMULATIONS = {
    "card": (direct_case, _card),
    "rule": (direct_case, _rule),
    "rounds": (direct_case, _rounds),
    "posting": (direct_case, _posting),
    "scan": (direct_case, _scan),
}
