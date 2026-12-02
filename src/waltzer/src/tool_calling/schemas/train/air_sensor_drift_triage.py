from functools import partial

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


def cases(rng, count, *, condition):
    for _ in range(count):
        lot = rng.randrange(100, 1000)
        slot = rng.randrange(8, 16)
        base = rng.randrange(12, 38)
        if condition == "missing":
            missing = rng.sample(range(3), rng.choice((1, 2)))
            offsets = [None if i in missing else rng.randrange(-6, 7) for i in range(3)]
        elif condition == "offset":
            sign = rng.choice((-1, 1))
            offsets = [sign * rng.randrange(4, 9) for _ in range(3)]
        else:
            offsets = [rng.randrange(-8, 9), rng.randrange(-3, 4), rng.randrange(-8, 9)]
            rng.shuffle(offsets)
        pairs = ", ".join(
            f"{base + i + delta if delta is not None else '—'}/{base + i}"
            for i, delta in enumerate(offsets)
        )
        yield {
            "monitor": f"AQ-{lot}",
            "slot": f"{slot:02d}:00",
            "pairs": pairs,
            "housing": rng.choice(("roof pod", "sheltered wall", "courtyard mast")),
        }


def differences(pairs):
    for pair in pairs.split(", "):
        sensor, reference = pair.split("/")
        yield None if sensor == "—" else int(sensor) - int(reference)


def count_pairs(pairs):
    gaps = [str(i) for i, diff in enumerate(differences(pairs), 1) if diff is None]
    return {"matched": 3 - len(gaps), "gaps": ", ".join(gaps) or "none"}


def summarize_bias(pairs):
    diffs = [diff for diff in differences(pairs) if diff is not None]
    sustained = len(diffs) == 3 and (min(diffs) >= 4 or max(diffs) <= -4)
    return {
        "mean": round(sum(diffs) / len(diffs), 1),
        "pattern": "sustained offset" if sustained else "no sustained offset",
    }


def verification_log(monitor, slot):
    lot = monitor.split("-")[1]
    ticket = f"V-{lot}-{slot[:2]}"
    status = ("archived; review pending", "archived and reviewed")[int(lot) % 2]
    return {"ticket": ticket, "status": status, "check": "repeat paired bench run"}


def verification_readout(ticket):
    _, lot, hour = ticket.split("-")
    error = (int(lot) + int(hour)) % 7 - 3
    return {
        "max_abs_difference": abs(error),
        "target_max": 2,
        "result": "within bench tolerance"
        if abs(error) <= 2
        else "outside bench tolerance",
    }


def deployment(monitor):
    lot = int(monitor.split("-")[1])
    return {"reference": f"REF-{lot % 23 + 20}", "cadence_min": (5, 10, 15)[lot % 3]}


TRIAGE = User(
    (
        "For {monitor} at {slot}, samples in sensor/reference order are {pairs} (— means missing). Triage only: check coverage below three pairs, quantify drift for three same-direction differences of 4+ units, otherwise read the verification log. Don't change anything.",
        "Triage {monitor}, window {slot}: {pairs} are sensor/reference, with — for a gap. If any pair is incomplete, count coverage. If all three differ by at least 4 units in the same direction, summarize signed drift. Otherwise look up verification status. Read only.",
        "Use the lab triage rule on {monitor} at {slot}: {pairs} (sensor/reference; — missing). Gaps go to coverage, three offsets of 4+ in one direction go to bias, everything else goes to verification history. No changes.",
    )
)
COVERAGE = Assistant(
    (
        "There are {result.matched} of 3 complete pairs. Missing sensor samples: positions {result.gaps}. No drift conclusion from this window.",
    )
)
BIAS = Assistant(
    (
        "This window shows a {result.pattern}: the mean sensor minus reference is {result.mean:+g} units. I haven't changed calibration.",
    )
)
LOG = Assistant(
    (
        "Verification {result.ticket} is {result.status}. The recorded check was a {result.check}.",
    )
)


SCHEMA = Schema(
    id="air_sensor_drift_triage",
    offer_all_tools=True,
    tools=(
        Tool(
            "coverage",
            ("count_paired_samples", "inspect_pair_coverage"),
            (
                "Count complete readings and locate missing samples in sensor/reference pairs.",
                "Report gaps by position in a window of paired measurements.",
            ),
            (Parameter(("pairs", "paired_samples")),),
        ),
        Tool(
            "bias",
            ("summarize_paired_bias", "measure_reference_offset"),
            (
                "Calculate signed sensor-minus-reference bias from paired readings.",
                "Summarize the direction and size of a persistent measurement offset.",
            ),
            (Parameter(("pairs", "readings")),),
        ),
        Tool(
            "log",
            ("read_verification_log", "find_bench_check"),
            (
                "Look up the bench verification ticket and recorded status for a monitor and window start.",
                "Read a monitor's follow-up verification entry without changing calibration.",
            ),
            (Parameter(("monitor", "sensor_id")), Parameter(("slot", "window_start"))),
        ),
        Tool(
            "readout",
            ("read_bench_readout", "inspect_verification_replicate"),
            (
                "Read the archived bench repeat for an exact verification ticket.",
                "Retrieve replicate deviation and bench tolerance by verification ID.",
            ),
            (Parameter(("ticket", "verification_id")),),
        ),
        Tool(
            "deployment",
            ("read_monitor_pairing", "lookup_reference_assignment"),
            (
                "Look up the assigned reference and sample cadence for a monitor.",
                "Read asset pairing metadata rather than analyzing measurements.",
            ),
            (Parameter(("monitor", "asset_id")),),
        ),
    ),
    tasks=(
        Task(
            "window_a",
            ((TRIAGE, Call("coverage", pairs="{pairs}"), COVERAGE),),
            partial(cases, condition="missing"),
        ),
        Task(
            "window_b",
            ((TRIAGE, Call("bias", pairs="{pairs}"), BIAS),),
            partial(cases, condition="offset"),
        ),
        Task(
            "window_c",
            ((TRIAGE, Call("log", monitor="{monitor}", slot="{slot}"), LOG),),
            partial(cases, condition="complete"),
        ),
        Task(
            "archived_repeat",
            (
                (
                    User(
                        (
                            "For {monitor} at {slot}, read the verification log and open its archived repeat by ticket. How far off was it? Don't run a check.",
                            "Look up the bench ticket for {monitor}'s {slot} window and report its archived repeat deviation and tolerance.",
                            "I need the archived verification repeat for {monitor} at {slot}. Follow the ticket in the window log, read only.",
                        )
                    ),
                    Call("log", save_as="entry", monitor="{monitor}", slot="{slot}"),
                    Call("readout", ticket="{entry.ticket}"),
                    Assistant(
                        (
                            "The archived repeat under {entry.ticket} differed by up to {result.max_abs_difference} units; the tolerance is {result.target_max} units. It was {result.result}. No check was run.",
                        )
                    ),
                ),
            ),
            partial(cases, condition="complete"),
        ),
        Task(
            "paired_asset",
            (
                (
                    User(
                        (
                            "The {housing} monitor {monitor} is all I can identify. Look up its assigned reference and cadence; don't adjust calibration without paired evidence.",
                            "Read the reference assignment and sample interval for {monitor} on the {housing}. No calibration changes.",
                            "Before we collect data on {monitor} at the {housing}, get the reference ID and sampling cadence. Leave its settings alone.",
                        )
                    ),
                    Call("deployment", monitor="{monitor}"),
                    Assistant(
                        (
                            "Use reference {result.reference}. The configured cadence is every {result.cadence_min} minutes. No settings changed.",
                        )
                    ),
                ),
            ),
            partial(cases, condition="complete"),
        ),
    ),
)

SIMULATIONS = {
    "coverage": (direct_case, count_pairs),
    "bias": (direct_case, summarize_bias),
    "log": (direct_case, verification_log),
    "readout": (direct_case, verification_readout),
    "deployment": (direct_case, deployment),
}
