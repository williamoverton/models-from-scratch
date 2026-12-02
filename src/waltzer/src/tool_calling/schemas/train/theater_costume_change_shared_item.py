"""Audit and conditionally log a shared garment handoff for one performance."""

from itertools import product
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


_ITEMS = ("cape", "shawl", "waistcoat", "bonnet", "sash", "overcoat", "veil", "gloves")
_SHOWS = (
    "Thu matinee",
    "Thu evening",
    "Fri matinee",
    "Fri evening",
    "Sat matinee",
    "Sat evening",
)
_OUTCOMES = ("clear", "handoff", "preset", "return", "unavailable")


def _fixtures():
    rng = Random("shared costume change sheets")
    outcomes = list(_OUTCOMES) * 220
    rng.shuffle(outcomes)
    scopes = list(product(_ITEMS, _SHOWS, range(1, 8)))
    baseline = {
        (item, show, scene, rng.randrange(16, 81)) for item, show, scene in scopes
    }
    remaining = [
        spec
        for spec in product(_ITEMS, _SHOWS, range(1, 8), range(16, 81))
        if spec not in baseline
    ]
    specs = sorted(baseline) + rng.sample(remaining, len(outcomes) - len(baseline))
    refs = iter(rng.sample(range(0x100000, 0xFFFFFF), 4 * len(outcomes)))
    packets, timing, stock, ledger = {}, {}, {}, {}
    for (item, show, scene, release), outcome in zip(specs, outcomes):
        packet, schedule, tag, receipt = (f"{next(refs):06X}" for _ in range(4))
        handoff = release + rng.randint(0, 4)
        if outcome == "handoff":
            handoff = release - rng.randint(1, 4)
        preset = handoff + rng.randint(1, 5)
        entry = preset + rng.randint(0, 4)
        if outcome == "preset":
            entry = preset - rng.randint(1, min(4, preset - handoff))
        returned = max(entry, preset) + rng.randint(3, 10)
        due = returned + rng.randint(0, 5)
        if outcome == "return":
            due = returned - rng.randint(1, 4)
        status = (
            rng.choice(("held for repair", "sent to laundry", "missing from rack"))
            if outcome == "unavailable"
            else "ready"
        )
        packets[packet] = {
            "show": show,
            "item": item,
            "from_scene": scene,
            "to_scene": scene + 1,
            "schedule": schedule,
            "tag": tag,
            "receipt": receipt,
        }
        timing[schedule] = {
            "release": release,
            "handoff": handoff,
            "preset": preset,
            "entry": entry,
            "returned": returned,
            "due": due,
        }
        stock[tag] = {
            "state": status,
            "station": rng.choice(
                ("wing L", "wing R", "crossover", "quick-change bay")
            ),
        }
        observed = handoff + (
            rng.choice((-2, -1, 1, 2)) if rng.randrange(4) == 0 else 0
        )
        ledger[receipt] = {"min": observed}
    return packets, timing, stock, ledger


_PACKETS, _TIMING, _STOCK, _LEDGER = _fixtures()


def _packet(sheet):
    return {key: value for key, value in _PACKETS[sheet].items() if key != "receipt"}


def _times(schedule):
    return _TIMING[schedule]


def _stock(tag):
    return _STOCK[tag]


def _finding(times, stock):
    release, handoff, preset, entry, returned, due = (
        times[key]
        for key in ("release", "handoff", "preset", "entry", "returned", "due")
    )
    problems = []
    if handoff < release:
        problems.append(f"handoff precedes release by {release - handoff} min")
    if preset > entry:
        problems.append(f"preset is {preset - entry} min after entry")
    if returned > due:
        problems.append(f"return is {returned - due} min late")
    if stock["state"] != "ready":
        problems.append(f"item is {stock['state']}")
    return "; ".join(problems)


def _log(sheet):
    row = _PACKETS[sheet]
    planned = _times(row["schedule"])
    if _finding(planned, _stock(row["tag"])):
        return {"status": "blocked"}
    return {"expected_min": planned["handoff"], "receipt": row["receipt"]}


def _receipt(receipt):
    return _LEDGER[receipt]


def _cases(view="scope"):
    def cases(rng, count):
        pool = {}
        for ref, row in _PACKETS.items():
            times, stock = _times(row["schedule"]), _stock(row["tag"])
            problem = _finding(times, stock)
            if (view == "clear" and problem) or (view == "blocked" and not problem):
                continue
            scope = (row["show"], row["item"], row["from_scene"])
            signature = (
                (*scope, *times.values())
                if view == "timing"
                else (
                    scope
                    if view == "scope"
                    else (*scope, *stock.values())
                    if view == "stock"
                    else (*scope, *times.values(), *stock.values())
                )
            )
            pool.setdefault(signature, []).append(ref)
        for signature in rng.sample(list(pool), count):
            ref = rng.choice(pool[signature])
            row = _PACKETS[ref]
            time = _times(row["schedule"])
            problem = _finding(time, _stock(row["tag"]))
            yield {
                "sheet": ref,
                "schedule": row["schedule"],
                "tag": row["tag"],
                "item": row["item"],
                "show": row["show"],
                "scene": row["from_scene"],
                "finding": problem or "the timings fit and the item is ready",
                "match": "matches"
                if time["handoff"] == _receipt(row["receipt"])["min"]
                else "does not match",
            }

    return cases


_SHEET = Parameter(("sheet", "change_sheet_ref"))
_SCHEDULE = Parameter(("schedule", "timing_ref"))
_TAG = Parameter(("tag", "wardrobe_tag"))
_PACKET = Call("packet", save_as="packet", sheet="{sheet}")
_TIMES = Call("times", save_as="times", schedule="{packet.schedule}")
_STOCK_READ = Call("stock", save_as="stock", tag="{packet.tag}")
_TIMING_LINE = "Show minutes: release {times.release}, handoff {times.handoff}, preset {times.preset}, entry {times.entry}, return {times.returned}, due {times.due}."
_REPORT = (
    "{packet.show}, {packet.item}, scenes {packet.from_scene} to {packet.to_scene}. "
    + _TIMING_LINE
    + " Stock: {stock.state}. Finding: {finding}."
)
_CONDITIONAL = User(
    (
        "At {sheet}, log the shared handoff only if the exact item is ready and release, preset and return all fit. Check the ledger if logged.",
        "Use {sheet}: record the handoff if stock is ready and the timing fits from release through return; verify any entry against the ledger.",
        "Check {sheet} for stock and the full change window. If both are clear, log the handoff and read the ledger back; otherwise leave it alone.",
    )
)

SCHEMA = Schema(
    id="theater_costume_change_shared_item",
    offer_all_tools=True,
    tools=(
        Tool(
            "packet",
            ("read_change_sheet", "locate_shared_handoff"),
            (
                "Read performance, exact shared item, scene pair and timing/stock refs.",
                "Look up the scope and linked records for a costume handoff.",
            ),
            (_SHEET,),
        ),
        Tool(
            "times",
            ("read_change_times", "inspect_handoff_window"),
            (
                "Get release, handoff, preset, entry, return and due in show minutes.",
                "Read movement and deadline times from the change schedule.",
            ),
            (_SCHEDULE,),
        ),
        Tool(
            "stock",
            ("read_costume_stock", "inspect_garment_tag"),
            (
                "Read readiness and station for one exact stock tag.",
                "Look up tagged garment condition and bench location.",
            ),
            (_TAG,),
        ),
        Tool(
            "log",
            ("log_costume_handoff", "file_change_handoff"),
            (
                "Log a ready, on-time handoff from an exact change sheet; return ledger ref.",
                "Record a cleared handoff and issue a receipt for readback.",
            ),
            (_SHEET,),
        ),
        Tool(
            "receipt",
            ("read_handoff_ledger", "verify_change_entry"),
            (
                "Read the recorded minute from the independent ledger by receipt.",
                "Look up the handoff minute actually visible on the dresser ledger.",
            ),
            (Parameter(("receipt", "ledger_ref")),),
        ),
    ),
    tasks=(
        Task(
            "scope",
            (
                (
                    User(
                        (
                            "Identify the performance, item and scene pair on {sheet}.",
                            "Which change is {sheet} for? I need the show, garment and scenes.",
                            "Read the scope of change sheet {sheet}, not its timing.",
                        )
                    ),
                    _PACKET,
                    Assistant(
                        (
                            "{packet.show}: {packet.item}, scene {packet.from_scene} to scene {packet.to_scene}.",
                        )
                    ),
                ),
            ),
            _cases(),
        ),
        Task(
            "timing",
            (
                (
                    User(
                        (
                            "Give me all six show-minute marks from schedule {schedule} for the {item}, {show} scene {scene}.",
                            "Read {schedule}, the release to return schedule for the {item} on {show} scene {scene}.",
                            "For the {item} on {show} scene {scene}, what times are on {schedule}, including both deadlines?",
                        )
                    ),
                    Call("times", save_as="times", schedule="{schedule}"),
                    Assistant((_TIMING_LINE,)),
                ),
            ),
            _cases("timing"),
        ),
        Task(
            "stock",
            (
                (
                    User(
                        (
                            "Is the {item} tagged {tag} ready for {show}, scene {scene}? Where is it listed?",
                            "Give me condition and station for {tag} ({item}, {show} scene {scene}).",
                            "Check stock tag {tag} for the {item} on {show} scene {scene}; don't look up timing.",
                        )
                    ),
                    Call("stock", tag="{tag}"),
                    Assistant(("Stock: {result.state}. Station: {result.station}.",)),
                ),
            ),
            _cases("stock"),
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Check the shared item at {sheet} for timing conflicts or stock holds. Don't log it.",
                            "Read {sheet}: compare release, handoff, preset, entry and return. Is the exact item available?",
                            "Audit the full change window and readiness on {sheet}; this is just a check.",
                        )
                    ),
                    _PACKET,
                    _TIMES,
                    _STOCK_READ,
                    Assistant((_REPORT,)),
                ),
            ),
            _cases("audit"),
        ),
        Task(
            "conditional_blocked",
            (
                (
                    _CONDITIONAL,
                    _PACKET,
                    _TIMES,
                    _STOCK_READ,
                    Assistant((_REPORT + " No handoff logged.",)),
                ),
            ),
            _cases("blocked"),
        ),
        Task(
            "conditional_clear",
            (
                (
                    _CONDITIONAL,
                    _PACKET,
                    _TIMES,
                    _STOCK_READ,
                    Call("log", save_as="entry", sheet="{sheet}"),
                    Call("receipt", receipt="{entry.receipt}"),
                    Assistant(
                        (
                            _REPORT
                            + " Log expected minute {entry.expected_min}; the ledger shows {result.min} and {match}.",
                        )
                    ),
                ),
            ),
            _cases("clear"),
        ),
    ),
)

SIMULATIONS = {
    "packet": (direct_case, _packet),
    "times": (direct_case, _times),
    "stock": (direct_case, _stock),
    "log": (direct_case, _log),
    "receipt": (direct_case, _receipt),
}
