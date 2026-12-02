"""Convert played audio positions to wall-clock time and keep pauses separate."""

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

RATES = (100, 125, 150, 200)


def _fixtures():
    rng = Random(62031)
    files = {}
    for i in range(720):
        run, log = (f"{rng.getrandbits(44):011x}" for _ in range(2))
        first = rng.randrange(1, 19) * 30
        middle = first + rng.randrange(2, 9) * 30
        last = middle + rng.randrange(3, 9) * 30
        p, q = rng.sample(RATES, 2)
        start, stop = first + rng.randrange(2) * 30, last - rng.randrange(1, 3) * 30
        low, high = sorted((q, rng.choice(tuple(rate for rate in RATES if rate != q))))
        second = ((q, q), (low, high), (None, None))[i % 3]
        speeds = ((first, middle, p, p), (middle, last, *second))
        pauses = tuple(rng.randrange(5, 61, 5) for _ in range(rng.randrange(4)))
        # The stopwatch observes actual playback, not the rate log's reported bounds.
        first_clock = (middle - start) * 100 // p + rng.choice((0, 0, 0, 7))
        second_clock = (stop - middle) * 100 // q + rng.choice((0, 0, 0, -5))
        counter = first_clock + second_clock
        files[run] = (
            log,
            start,
            stop,
            speeds,
            pauses,
            counter,
            rng.choice(
                ("desk speaker", "commuter app", "bedside player", "car stereo")
            ),
        )
    return files


FILES = _fixtures()
LOGS = {row[0]: row for row in FILES.values()}


def _progress(run):
    log, start, stop, _, _, _, _ = FILES[run]
    return {"log": log, "played audio s": f"{start}–{stop}"}


def _rate(speed):
    return f"{speed / 100:g}×"


def _rates(log):
    speeds = LOGS[log][3]
    entries = []
    for start, stop, lo, hi in speeds:
        label = (
            "unknown"
            if lo is None
            else _rate(lo)
            if lo == hi
            else f"{_rate(lo)}–{_rate(hi)}"
        )
        entries.append(f"{start}–{stop}s {label}")
    return {"rates": "; ".join(entries)}


def _pauses(run):
    return {"breaks": ", ".join(map(str, FILES[run][4])) or "none"}


def _timer(run):
    return {"active s": FILES[run][5]}


def _device(run):
    return {"player": FILES[run][6]}


def _active_bounds(start, stop, speeds):
    low = high = 0
    incomplete = bounded = False
    for lo, hi, slow, fast in speeds:
        audio = max(0, min(stop, hi) - max(start, lo))
        if not audio:
            continue
        if slow is None:
            incomplete = True
            continue
        low += audio * 100 // fast
        high += audio * 100 // slow
        bounded |= slow != fast
    return low, high, incomplete, bounded


def _cases(rng, count):
    for run in rng.sample(tuple(FILES), count):
        log, start, stop, speeds, pauses, counter, _ = FILES[run]
        low, high, incomplete, bounded = _active_bounds(start, stop, speeds)
        rests = sum(pauses)
        if incomplete:
            active = (
                f"Known-speed playback took {low}s; the full active time is unknown."
            )
            elapsed = f"At least {low + rests}s including those breaks; no supported upper bound."
            check = f"Only {low}s is calculable; the missing rate prevents a full comparison."
        elif bounded:
            active = f"Active playback is {low}–{high}s."
            elapsed = f"Elapsed time including breaks is {low + rests}–{high + rests}s."
            relation = "falls within" if low <= counter <= high else "falls outside"
            check = f"The timer {relation} the {low}–{high}s calculated range; there is no exact total."
        else:
            active = f"Active playback took {low}s."
            elapsed = f"Elapsed time including breaks is {low + rests}s."
            relation = "agrees with" if counter == low else "disagrees with"
            check = f"The timer {relation} the calculated {low}s."
        yield {
            "run": run,
            "log": log,
            "rest": rests,
            "active": active,
            "elapsed": elapsed,
            "comparison": check,
        }


def _lookup(tool, prompts, reply, **arguments):
    return Task(
        tool, ((User(prompts), Call(tool, **arguments), Assistant((reply,))),), _cases
    )


RUN = Parameter(("run", "play_session"))
SCHEMA = Schema(
    id="audiobook_listening_speed_wall_time",
    offer_all_tools=True,
    tools=(
        Tool(
            "progress",
            ("played_audio_window", "read_session_position"),
            (
                "Get actual audio start and stop positions and speed log ID.",
                "Read played position bounds and the linked rate-log key.",
            ),
            (RUN,),
        ),
        Tool(
            "rates",
            ("playback_speed_segments", "read_rate_log"),
            (
                "Read configured rates by audio-position span.",
                "Fetch exact, bounded or missing speeds by position.",
            ),
            (Parameter(("log", "rate_log")),),
        ),
        Tool(
            "pauses",
            ("session_listening_breaks", "read_pause_log"),
            (
                "Read breaks in wall-clock seconds for a session.",
                "List recorded break durations, not playback.",
            ),
            (RUN,),
        ),
        Tool(
            "timer",
            ("player_active_stopwatch", "read_device_active_timer"),
            (
                "Read the player's independent active stopwatch (seconds).",
                "Fetch the measured active time, excluding breaks.",
            ),
            (RUN,),
        ),
        Tool(
            "device",
            ("session_playback_source", "read_player_device"),
            (
                "Identify the device that recorded the session.",
                "Read which player logged this run.",
            ),
            (RUN,),
        ),
    ),
    tasks=(
        Task(
            "elapsed",
            (
                (
                    User(
                        (
                            "How much wall time did {run} take? Use the audio actually played and separate breaks.",
                            "For {run}, convert played positions and speeds to active seconds, then add breaks explicitly.",
                            "Work out active and break-inclusive time for {run}; don't guess a missing speed.",
                        )
                    ),
                    Call("progress", save_as="window", run="{run}"),
                    Call("rates", save_as="speeds", log="{window.log}"),
                    Call("pauses", run="{run}"),
                    Assistant(("{active} Breaks: {rest}s. {elapsed}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_timer",
            (
                (
                    User(
                        (
                            "Does the active stopwatch for {run} match the time implied by its positions and rates? Ignore breaks.",
                            "Check the measured active time in {run} against the playback calculation, not elapsed time.",
                            "Compare {run}'s independent stopwatch with the time supported by its speed and progress logs.",
                        )
                    ),
                    Call("progress", save_as="window", run="{run}"),
                    Call("rates", save_as="speeds", log="{window.log}"),
                    Call("timer", run="{run}"),
                    Assistant(
                        ("Measured active time: {result.active s}s. {comparison}",)
                    ),
                ),
            ),
            _cases,
        ),
        _lookup(
            "rates",
            (
                "List the speed rows in {log} without calculating time.",
                "Read configured rate spans from {log}.",
                "Show exact, bounded and unknown speed segments in rate log {log}.",
            ),
            "Rates by audio position: {result.rates}.",
            log="{log}",
        ),
        _lookup(
            "pauses",
            (
                "What breaks did {run} record?",
                "List pause durations for {run}, not active time.",
                "Read the individual wall-clock breaks logged during {run}.",
            ),
            "Breaks (seconds): {result.breaks}. Total: {rest}s.",
            run="{run}",
        ),
        _lookup(
            "timer",
            (
                "What does the player stopwatch say for {run}?",
                "Read the measured active seconds for {run}.",
                "Just give the device's timer reading for {run}, not a duration estimate.",
            ),
            "Measured active time: {result.active s}s.",
            run="{run}",
        ),
        _lookup(
            "device",
            (
                "Which player logged session {run}?",
                "Read the recording device for run {run}.",
                "What playback source is named in {run}?",
            ),
            "Logged by the {result.player}.",
            run="{run}",
        ),
    ),
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in (
        ("progress", _progress),
        ("rates", _rates),
        ("pauses", _pauses),
        ("timer", _timer),
        ("device", _device),
    )
}
