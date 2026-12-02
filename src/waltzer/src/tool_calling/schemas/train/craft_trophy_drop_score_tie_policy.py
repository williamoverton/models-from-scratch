"""Preview conditional drop-low scoring without inventing a tie-break or filling blanks."""

from fractions import Fraction
import random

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


def _records():
    rng = random.Random(3643)
    serials = rng.sample(range(10_000, 100_000), 320)
    packet_ids = rng.sample(range(10_000, 100_000), 320)
    for serial, packet_id in zip(serials, packet_ids):
        heat, packet = f"h{serial}", f"s{packet_id}"
        base = rng.randint(77, 91)
        offset = rng.randint(1, 4)
        left, right = rng.choice(
            (
                ((-4 * offset, offset, offset, offset), (0, 0, 0, 0)),
                ((-offset, 0, offset, offset), (-offset, 0, offset, offset)),
                ((0, 0, 0), (0, 0, 0, 0, 0)),
                ((-offset, 0, offset), (-offset, 0, offset, offset, offset)),
                ((-offset, 0, 0, offset, offset), (-offset, 0, 0, offset, offset)),
                ((0, 0, offset, offset), (0, 0, 0, 0, 0)),
            )
        )
        if rng.choice((True, False)):
            left, right = right, left
        marks = [
            [base + delta for delta in side] + ["-"] * (5 - len(side))
            for side in (left, right)
        ]
        if rng.randrange(5) == 0:
            row = rng.choice(marks)
            row[rng.randrange(len(row) - row.count("-"))] = "?"
        for row in marks:
            rng.shuffle(row)
        detail = (rng.randint(7, 9), rng.randint(7, 9))
        threshold, authorized = rng.choice((4, 5)), rng.choice((True, False))
        # An independent copied card may retain an old tie-break or ranking.
        desk = rng.choice(("A", "B", "A = B", "held"))
        yield heat, (packet, threshold, authorized, marks, detail, desk)


_HEATS = dict(_records())
_PACKETS = {record[0]: record[3] for record in _HEATS.values()}


def _policy(heat):
    packet, threshold, authorized, *_ = _HEATS[heat]
    return {
        "packet": packet,
        "threshold": threshold,
        "tie": "higher detail mark" if authorized else "shared place",
        "rule": "At threshold or above, drop one lowest recorded mark. - is excused. ? is expected but missing: scores stay provisional and ranking is held.",
    }


def _scores(packet):
    return {
        "marks": "; ".join(
            f"{entry}: {' '.join(map(str, row))}"
            for entry, row in zip("AB", _PACKETS[packet])
        )
    }


def _detail(heat):
    _, _, authorized, _, (left, right), _ = _HEATS[heat]
    return {"A": left, "B": right, "authorized": "yes" if authorized else "no"}


def _desk(heat):
    return {"lead": _HEATS[heat][-1]}


def _preview(heat, packet):
    expected, threshold, authorized, marks, detail, _ = _HEATS[heat]
    if packet != expected:
        return {"error": "score packet does not belong to this heat"}
    means, facts = {}, []
    for entry, row in zip("AB", marks):
        numeric = [mark for mark in row if isinstance(mark, int)]
        observed = " ".join(map(str, row))
        dropped = min(numeric) if len(numeric) >= threshold else None
        mean = (
            Fraction(sum(numeric) - dropped, len(numeric) - 1)
            if dropped is not None
            else Fraction(sum(numeric), len(numeric))
        )
        drop = dropped if dropped is not None else "none"
        if "?" in row:
            facts.append(
                f"{entry} [{observed}]: {len(numeric)} recorded, expected mark missing; provisional mean {mean} (drop {drop})"
            )
        else:
            means[entry] = mean
            facts.append(f"{entry} [{observed}]: {mean} (drop {drop})")
    if len(means) != 2:
        lead, why = "held", "Missing expected marks block comparison."
    elif means["A"] != means["B"]:
        lead, why = max(means, key=means.__getitem__), "The exact means differ."
    elif not authorized:
        lead, why = "A = B", "Equal means; no tie-break is authorized."
    else:
        left, right = detail
        lead = "A" if left > right else "B" if right > left else "A = B"
        why = f"Equal means; authorized detail marks A {left}, B {right}."
    return {"facts": "; ".join(facts), "lead": lead, "why": why}


def _cases(rng, count):
    for heat in rng.sample(sorted(_HEATS), count):
        packet = _HEATS[heat][0]
        yield {
            "heat": heat,
            "packet": packet,
            "comparison": "matches"
            if _desk(heat)["lead"] == _preview(heat, packet)["lead"]
            else "differs from",
        }


SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("policy", _policy),
        ("scores", _scores),
        ("detail", _detail),
        ("desk", _desk),
        ("preview", _preview),
    )
}
HEAT = Parameter(("heat", "judging_heat"))
PACKET = Parameter(("packet", "mark_sheet"))
POLICY = Call("policy", heat="{heat}", save_as="policy")
PREVIEW = Call("preview", heat="{heat}", packet="{policy.packet}", save_as="preview")

SCHEMA = Schema(
    id="craft_trophy_drop_score_tie_policy",
    tools=(
        Tool(
            "policy",
            ("drop_score_rule", "trim_policy"),
            (
                "Read threshold, missing policy and allowed tie rule.",
                "Find the heat's trim charter and packet reference.",
            ),
            (HEAT,),
        ),
        Tool(
            "scores",
            ("raw_heat_marks", "mark_sheet_rows"),
            (
                "Read raw judge marks and blank codes.",
                "Show untrimmed rows from a mark packet.",
            ),
            (PACKET,),
        ),
        Tool(
            "detail",
            ("detail_tie_register", "tie_criterion_marks"),
            (
                "Read detail marks and tie-use authorization.",
                "Look up tie criterion evidence without applying it.",
            ),
            (HEAT,),
        ),
        Tool(
            "desk",
            ("copied_heat_lead", "desk_lead_card"),
            (
                "Read an independent desk transcription of the lead.",
                "Fetch the copied heat leader or hold status.",
            ),
            (HEAT,),
        ),
        Tool(
            "preview",
            ("trimmed_lead_preview", "evaluate_heat_scores"),
            (
                "Apply the trim and authorized tie rule to a linked packet.",
                "Calculate exact means and the provisional lead or hold.",
            ),
            (HEAT, PACKET),
        ),
    ),
    tasks=(
        Task(
            "preview_lead",
            (
                (
                    User(
                        (
                            "Preview {heat}'s exact scores under its drop-low rule and authorized ties. Leave it unresolved if an expected mark is missing.",
                            "Who leads {heat} after applying the actual trim threshold? Respect blank marks and use only an authorized tie-break; no award.",
                            "For {heat}, show which scores drop and whether there's a leader, shared place or hold. Don't publish anything.",
                        )
                    ),
                    POLICY,
                    PREVIEW,
                    Assistant(
                        (
                            "{preview.facts}. Lead: {preview.lead}. {preview.why} Preview only.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_lead",
            (
                (
                    User(
                        (
                            "Verify the desk lead for {heat} against an independent calculation of the trim and ties. No changes.",
                            "Does {heat}'s copied lead or hold agree with its mark sheet under the current rules? Compare both sources.",
                            "Cross-check the desk's outcome for {heat}, including shared places and holds. Don't correct the card.",
                        )
                    ),
                    Call("desk", heat="{heat}", save_as="desk"),
                    POLICY,
                    PREVIEW,
                    Assistant(
                        (
                            "The desk lists {desk.lead}; the recomputed lead is {preview.lead}. The desk {comparison} the calculation. {preview.why} No changes made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rule",
            (
                (
                    User(
                        (
                            "What is the trim cutoff for {heat}, and how does its charter treat a blank or tie? Don't score it.",
                            "Read just the drop-low threshold, missing-mark rule and permitted tie rule for {heat}.",
                            "I'm writing the checklist for {heat}. When does the low mark drop, and what happens at a tie or missing mark?",
                        )
                    ),
                    POLICY,
                    Assistant(
                        (
                            "Threshold: {policy.threshold} recorded marks. {policy.rule} On equal means: {policy.tie}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "raw_marks",
            (
                (
                    User(
                        (
                            "Read raw marks in {packet}; leave missing and excused slots alone, and don't trim.",
                            "Show me the unprocessed rows of {packet}, not the mean or leader.",
                            "I only want the entered mark-sheet values and blanks from {packet}.",
                        )
                    ),
                    Call("scores", packet="{packet}", save_as="scores"),
                    Assistant(("Raw marks: {scores.marks}. No trim applied.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "tie_evidence",
            (
                (
                    User(
                        (
                            "For {heat}, show the detail marks and whether detail is authorized for breaking a tie. Don't rank anyone.",
                            "Look up the tie register for {heat}; do not assume the higher detail mark can be used.",
                            "Before anyone treats detail as decisive for {heat}, read its marks and tie authorization only.",
                        )
                    ),
                    Call("detail", heat="{heat}", save_as="detail"),
                    Assistant(
                        (
                            "Detail: A {detail.A}, B {detail.B}. Authorized for an exact-score tie: {detail.authorized}. No ranking made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
