"""Bind untitled installments by source evidence, never by adjacency."""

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
    rng = Random(81909)
    refs = iter(rng.sample(range(10000, 100000), 7800))
    for _ in range(2600):
        slot, reel, packet = (str(next(refs)) for _ in range(3))
        installment = rng.randint(19, 88)
        printed_date = rng.choice(("Jul 4", "Jul 11", "Jul 18", "undated"))
        frame = str(rng.randint(6, 84))
        mark = f"run {installment}"
        gap = rng.choice((2, 3, 4))
        arrangement = dict(
            order=f"{installment - 1}, blank, {installment + gap}",
            gap="at least one installment omitted",
            date=printed_date,
        )
        slip = dict(source_mark=mark, reel=reel, frame=frame, date=printed_date)
        if rng.choice((True, False)):
            slip = dict(source_mark="missing", packet=packet, date=printed_date)
        visible_mark = rng.choice((mark, mark, f"run {installment + 1}", "illegible"))
        reading = dict(margin_mark=visible_mark, date=printed_date)
        binding = dict(
            series=rng.choice(
                ("Penny and Pip", "The Tin Shed", "Catboat Club", "Rose Street")
            ),
            title="untitled",
            source="unbound",
        )
        yield slot, reel, frame, packet, slip, reading, arrangement, binding


_SLIPS, _FRAMES, _ORDER, _BINDINGS = {}, {}, {}, {}
for _slot, _reel, _frame, _packet, _slip, _reading, _order, _binding in _fixtures():
    _SLIPS[_slot], _BINDINGS[_slot] = _slip, _binding
    _FRAMES[_reel, _frame], _ORDER[_packet] = _reading, _order


def _slip(slot):
    return _SLIPS[slot]


def _frame(reel, frame):
    return _FRAMES[reel, frame]


def _order(packet):
    return _ORDER[packet]


def _binding(slot):
    return _BINDINGS[slot]


def _bind(slot, reel, frame, mark):
    slip = _SLIPS[slot]
    if (reel, frame, mark) != (
        slip.get("reel"),
        slip.get("frame"),
        slip["source_mark"],
    ):
        return {"status": "not bound: no matching source citation"}
    if _FRAMES[reel, frame]["margin_mark"] != mark:
        return {"status": "not bound: print mark not corroborated"}
    return {"status": "source bound; title left untitled"}


def _cases(rng, count, *, outcome=None):
    candidates = []
    for slot, reel, frame, packet, slip, reading, _, _ in _fixtures():
        branch = (
            "missing"
            if slip["source_mark"] == "missing"
            else (
                "matching"
                if slip["source_mark"] == reading["margin_mark"]
                else "different"
            )
        )
        if outcome is None or outcome == branch:
            candidates.append(dict(slot=slot, reel=reel, frame=frame, packet=packet))
    return rng.sample(candidates, count)


SLOT = Parameter(("slot", "index_slot"))
REEL = Parameter(("reel", "film_ref"))
FRAME = Parameter(("frame", "frame_number"))
PACKET = Parameter(("packet", "gathering_ref"))
CHANGE = User(
    (
        "For untitled slot {slot}, bind it only to an exact original frame confirmed by its printed mark. Don't infer the installment from its neighbors.",
        "Fill in the original source for {slot} if the slip and film agree. Leave it untitled and don't rely on a repeated date or apparent sequence.",
        "Resolve {slot} in the untitled reprint index: record the source only when you can match the exact installment on the film itself.",
    )
)
SLIP = Call("slip", slot="{slot}", save_as="slip")
FRAME_READ = Call("frame", reel="{slip.reel}", frame="{slip.frame}", save_as="image")
SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("slip", _slip),
        ("frame", _frame),
        ("order", _order),
        ("binding", _binding),
        ("bind", _bind),
    )
}
SCHEMA = Schema(
    id="comic_reprint_untitled_installment_binding",
    tools=(
        Tool(
            "slip",
            ("read_installment_slip", "get_source_locator"),
            (
                "Read metadata and any exact source citation on a slot slip",
                "Find the compiler's installment mark and film pointer",
            ),
            (SLOT,),
        ),
        Tool(
            "frame",
            ("inspect_source_frame", "read_film_margin"),
            (
                "Read the original print mark and date independently from a film frame",
                "Inspect the printed margin at a reel and frame",
            ),
            (REEL, FRAME),
        ),
        Tool(
            "order",
            ("read_packet_sequence", "find_gathering_gaps"),
            (
                "Read reprint neighbors and notices of skipped installments",
                "Report the packet order and any omission markers",
            ),
            (PACKET,),
        ),
        Tool(
            "binding",
            ("read_current_binding", "get_untitled_entry"),
            (
                "Read the current title and source binding",
                "Show the stored untitled index entry without resolving it",
            ),
            (SLOT,),
        ),
        Tool(
            "bind",
            ("bind_original_frame", "file_installment_source"),
            (
                "Bind a corroborated film frame and mark to the slot",
                "File the exact original source without changing the title",
            ),
            (SLOT, REEL, FRAME, Parameter(("mark", "printed_installment"))),
        ),
    ),
    tasks=(
        Task(
            "bind_exact_source",
            (
                (
                    CHANGE,
                    SLIP,
                    FRAME_READ,
                    Call(
                        "bind",
                        slot="{slot}",
                        reel="{slip.reel}",
                        frame="{slip.frame}",
                        mark="{image.margin_mark}",
                    ),
                    Assistant(
                        (
                            "{result.status}: {image.margin_mark}, reel {slip.reel} frame {slip.frame}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="matching"),
        ),
        Task(
            "withhold_on_margin_disagreement",
            (
                (
                    CHANGE,
                    SLIP,
                    FRAME_READ,
                    Assistant(
                        (
                            "The slip says {slip.source_mark}; the film margin reads {image.margin_mark}. I left {slot} unbound.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="different"),
        ),
        Task(
            "ignore_apparent_adjacency",
            (
                (
                    CHANGE,
                    SLIP,
                    Call("order", packet="{slip.packet}"),
                    Assistant(
                        (
                            "No exact mark on the slip. Packet order is {result.order}, with {result.gap}; the date ({result.date}) doesn't resolve it. No binding.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="missing"),
        ),
        Task(
            "transcribe_film_margin",
            (
                (
                    User(
                        (
                            "Read the installment mark and date on reel {reel}, frame {frame}; no binding.",
                            "What is actually printed at the margin of film {reel}, frame {frame}?",
                            "Inspect frame {frame} on reel {reel}. I need the original print date and run mark, not the slip's metadata.",
                        )
                    ),
                    Call("frame", reel="{reel}", frame="{frame}"),
                    Assistant(
                        ("Film margin: {result.margin_mark}; date: {result.date}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_reprint_order",
            (
                (
                    User(
                        (
                            "Show the reprint order and gaps in packet {packet}; don't match it to the original.",
                            "Which slots surround the blank in gathering {packet}, and does the packet mark an omission?",
                            "Check the sequence note for {packet}; I need its gap and neighboring labels, not a source binding.",
                        )
                    ),
                    Call("order", packet="{packet}"),
                    Assistant(("Order: {result.order}; {result.gap}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_stored_binding",
            (
                (
                    User(
                        (
                            "What title and source are already stored on slot {slot}?",
                            "Read the public-domain index card for {slot} as it stands; don't resolve the source.",
                            "Retrieve current series, title, and binding for {slot}, without checking film.",
                        )
                    ),
                    Call("binding", slot="{slot}"),
                    Assistant(
                        (
                            "{result.series}; title: {result.title}; source: {result.source}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)
