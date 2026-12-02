"""Separate display slots from authorized tied-rank annotations in archived scorecards."""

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


NAMES = (
    "Ada",
    "Bea",
    "Cam",
    "Dee",
    "Eli",
    "Finn",
    "Gus",
    "Ira",
    "Jo",
    "Kai",
    "Lou",
    "Moe",
    "Noa",
    "Paz",
    "Ren",
    "Sol",
    "Tess",
    "Val",
)


def _ranks(scores, method):
    levels = sorted(set(scores.values()), reverse=True)
    if method == "dense":
        return {name: levels.index(score) + 1 for name, score in scores.items()}
    return {
        name: 1 + sum(other > score for other in scores.values())
        for name, score in scores.items()
    }


def _archive():
    rng = Random(47079)
    editions = [f"E{n}" for n in rng.sample(range(100, 999), 12)]
    dispositions = [
        (method, authority)
        for method in ("competition", "dense")
        for authority in ("signed", "signed", "display only", "other edition")
    ] + [
        (method, authority)
        for method in ("competition", "dense")
        for authority in ("display only", "other edition")
    ]
    rng.shuffle(dispositions)
    policies, panels, totals, displays = {}, {}, {}, {}
    pools = {False: [], True: []}
    for edition, (method, authority) in zip(editions, dispositions):
        actual = (
            edition
            if authority != "other edition"
            else rng.choice([other for other in editions if other != edition])
        )
        policies[edition] = {
            "edition": actual,
            "authority": "display only" if authority == "display only" else "signed",
            "method": method,
        }
    refs = iter(rng.sample(range(1000, 99999), 3 * 96 * len(editions)))
    for edition in editions:
        shapes = ["top tie", "lower tie", "two ties", "distinct"] * 24
        rng.shuffle(shapes)
        for shape in shapes:
            panel, tally, display = (f"{prefix}{next(refs)}" for prefix in "PTV")
            names = rng.sample(NAMES, 4)
            low, mid, upper, high = sorted(rng.sample(range(16, 64), 4))
            values = {
                "top tie": (low, mid, high, high),
                "lower tie": (low, low, upper, high),
                "two ties": (low, low, high, high),
                "distinct": (low, mid, upper, high),
            }[shape]
            focus = rng.choice(
                names[2:]
                if shape == "top tie"
                else names
                if shape == "distinct"
                else names[:2]
            )
            scores = dict(zip(names, values))
            panels[panel] = {"edition": edition, "tally": tally, "display": display}
            totals[tally] = {"totals": scores}
            policy = policies[edition]
            authorized = (
                policy["authority"] == "signed" and policy["edition"] == edition
            )
            pools[authorized and shape != "distinct"].append((panel, focus))
            rng.shuffle(names)
            visible = _ranks(
                scores,
                rng.choice(
                    (policy["method"], policy["method"], "dense", "competition")
                ),
            )
            labels = rng.choice(
                ([visible[name] for name in names], list(range(1, 5)), ["-"] * 4)
            )
            displays[display] = {"order": names, "labels": labels}
    return policies, panels, totals, displays, pools


POLICIES, PANELS, TOTALS, DISPLAYS, POOLS = _archive()


def _panel(panel):
    return PANELS[panel]


def _totals(tally):
    return TOTALS[tally]


def _policy(edition):
    return POLICIES[edition]


def _display(display):
    return DISPLAYS[display]


def _annotate(panel, names, rank):
    entry = PANELS.get(panel)
    if entry is None:
        return {"error": "Unknown scorecard panel."}
    edition = entry["edition"]
    policy = _policy(edition)
    if failure := _authority(edition, policy):
        return {"error": failure}
    ranks = _ranks(_totals(entry["tally"])["totals"], policy["method"])
    first_name = names.partition(", ")[0]
    tied, warranted_rank = _tie_for(ranks, first_name)
    if not tied or names != ", ".join(tied) or rank != warranted_rank:
        return {
            "error": "The tied entrants or shared rank do not match the official tally and policy."
        }
    return {"draft": f"{panel}: {names} share rank {rank}"}


def _authority(edition, policy):
    if policy["edition"] != edition:
        return f"The policy is for {policy['edition']}, not the panel's {edition}."
    if policy["authority"] != "signed":
        return "The policy governs display only; it doesn't authorize ranks."
    return None


def _tie_for(ranks, name):
    if name not in ranks:
        return (), ""
    rank = ranks[name]
    group = sorted(other for other, other_rank in ranks.items() if other_rank == rank)
    return (group, str(rank)) if len(group) > 1 else ((), "")


def _cases(rng, count, *, can_stage=None):
    population = (
        (*POOLS[True], *POOLS[False]) if can_stage is None else POOLS[can_stage]
    )
    for panel, focus in rng.sample(population, count):
        entry = PANELS[panel]
        policy = POLICIES[entry["edition"]]
        scores = TOTALS[entry["tally"]]["totals"]
        display = DISPLAYS[entry["display"]]
        order, labels = display["order"], display["labels"]
        failure = _authority(entry["edition"], policy)
        ranks = _ranks(scores, policy["method"])
        ordered_names = sorted(scores, key=lambda name: (ranks[name], name))
        tied, shared_rank = _tie_for(ranks, focus)
        expected = [ranks[name] for name in order]
        if failure:
            official = f"{failure} No official ranks established."
            verdict = official
        else:
            ranks_text = ", ".join(f"{name} {ranks[name]}" for name in ordered_names)
            official = f"Official {policy['method']} ranks: {ranks_text}."
            verdict = official + (
                " Labels agree."
                if labels == expected
                else " Labels don't match the official ranks."
            )
        yield {
            "panel": panel,
            **entry,
            "focus": focus,
            "names": ", ".join(tied),
            "shared_rank": shared_rank,
            "hold": failure or f"The official ranks show no tie for {focus}.",
            "official": official,
            "verdict": verdict,
            "policy_status": failure
            or "This is the signed policy for the requested edition.",
            "slots": ", ".join(
                f"{name} ({label})" for name, label in zip(order, labels)
            ),
            "counts": ", ".join(f"{name} {scores[name]}" for name in sorted(scores)),
        }


AUTHORIZE = User(
    (
        "Draft a shared-rank annotation for {focus} on {panel} only if its official policy and totals establish a tie.",
        "Stage a tie note for {focus} on {panel} if the authorized ranks support one. Don't use display positions as rank.",
        "On {panel}, draft a note for any tie involving {focus}, but only with a signed exact-edition policy.",
    )
)
PANEL = Call("panel", panel="{panel}", save_as="index")
POLICY = Call("policy", edition="{index.edition}", save_as="policy_read")
TALLY = Call("totals", tally="{index.tally}", save_as="scores")


def _draft(can_stage):
    if can_stage:
        tail = (
            Call(
                "annotate",
                panel="{panel}",
                names="{names}",
                rank="{shared_rank}",
                save_as="receipt",
            ),
            Assistant(("Staged draft annotation: {receipt.draft}.",)),
        )
    else:
        tail = (Assistant(("{hold} No annotation drafted.",)),)
    return Task(
        "draft_tie" if can_stage else "hold_annotation",
        ((AUTHORIZE, PANEL, POLICY, TALLY, *tail),),
        partial(_cases, can_stage=can_stage),
    )


def _task(task_id, prompts, *steps):
    return Task(task_id, ((User(prompts), *steps),), _cases)


SCHEMA = Schema(
    id="jump_rope_scorecard_display_rank_tie_annotation",
    offer_all_tools=True,
    tools=(
        Tool(
            "panel",
            ("read_panel_index", "rank_evidence_links"),
            (
                "Find a panel's edition, tally and display snapshot.",
                "Get the archive sources linked to a scorecard panel.",
            ),
            (Parameter(("panel", "panel_ref")),),
        ),
        Tool(
            "policy",
            ("read_display_policy", "lookup_rank_convention"),
            (
                "Read edition, authority and method for descending totals.",
                "Get the rank policy: dense or competition, signed or display only.",
            ),
            (Parameter(("edition", "printing")),),
        ),
        Tool(
            "totals",
            ("read_panel_totals", "archived_tally"),
            (
                "Read the recorded totals by entrant, without ordering them.",
                "Get scores from the panel's tally, not its display.",
            ),
            (Parameter(("tally", "tally_ref")),),
        ),
        Tool(
            "display",
            ("inspect_rank_display", "read_panel_snapshot"),
            (
                "Read visual order and aligned label text; '-' is blank.",
                "Read the captured slots and labels, not official ranks.",
            ),
            (Parameter(("display", "snapshot_ref")),),
        ),
        Tool(
            "annotate",
            ("draft_tie_annotation", "stage_shared_rank_note"),
            (
                "Stage a shared-rank note; give tied names alphabetically, comma-separated.",
                "Draft a tie note with rank and alphabetized comma-separated names.",
            ),
            (
                Parameter(("panel", "panel_ref")),
                Parameter(("names", "tied_entrants")),
                Parameter(("rank", "shared_rank")),
            ),
        ),
    ),
    tasks=(
        _draft(True),
        _draft(False),
        _task(
            "derive_ranks",
            (
                "What are the official ranks for {panel}, if supported? Use totals and authority, not the slots.",
                "Give me the shared or distinct official places for {panel} under its own ranking policy.",
                "Determine {panel}'s rank labels from the evidence; don't make an annotation.",
            ),
            PANEL,
            POLICY,
            TALLY,
            Assistant(("{official}",)),
        ),
        _task(
            "audit_display",
            (
                "Compare the visual rank labels on {panel} against ranks supported by its totals and policy. No edits.",
                "For {panel}, list the display in slot order and check whether its labels agree with the official ranks.",
                "Audit {panel}'s captured labels versus the ranks from its own policy and totals; don't assume slots are ranks.",
            ),
            PANEL,
            POLICY,
            TALLY,
            Call("display", display="{index.display}", save_as="view"),
            Assistant(("Visible slots and labels: {slots}. {verdict}",)),
        ),
        _task(
            "inspect_slots",
            (
                "Read the order and labels as displayed in snapshot {display}, without interpreting rank.",
                "What are the visible slots and adjacent labels on capture {display}?",
                "Transcribe {display} in its shown order. I'm checking the layout, not the official ranks.",
            ),
            Call("display", display="{display}", save_as="view"),
            Assistant(("In display order: {slots}.",)),
        ),
        _task(
            "inspect_totals",
            (
                "List the entrants and raw totals in tally {tally}; no ranking or annotations.",
                "Pull the archived scores from {tally} rather than its visual ranking.",
                "What totals does the tally {tally} list for each name?",
            ),
            Call("totals", tally="{tally}", save_as="scores"),
            Assistant(("Recorded totals: {counts}.",)),
        ),
        _task(
            "read_policy",
            (
                "Read the policy lookup for {edition}, including method, signature status and returned edition.",
                "What ranking convention does the archive return for {edition}, and is that policy authoritative?",
                "Pull the written policy for edition {edition}: tell me what it actually says, not how a panel is sorted.",
            ),
            Call("policy", edition="{edition}", save_as="policy_read"),
            Assistant(
                (
                    "Returned method: {policy_read.method} ({policy_read.authority}, {policy_read.edition}). {policy_status}",
                )
            ),
        ),
    ),
)
SIMULATIONS = {
    "panel": (direct_case, _panel),
    "policy": (direct_case, _policy),
    "totals": (direct_case, _totals),
    "display": (direct_case, _display),
    "annotate": (direct_case, _annotate),
}
