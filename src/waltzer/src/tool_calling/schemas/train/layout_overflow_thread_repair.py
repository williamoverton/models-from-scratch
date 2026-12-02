"""Choose a permitted resize or thread repair from local composition evidence."""

from functools import partial
from itertools import batched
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
    rng = Random(9047)
    # Keep every decision/proof branch large enough to sample distinct frames.
    cases = [
        ("resize", False),
        ("resize", True),
        ("link", False),
        ("link", True),
        ("blocked-resize", False),
        ("blocked-link", False),
    ] * 256
    rng.shuffle(cases)
    frames = rng.sample(range(1000, 9999), 3 * len(cases))
    for (action, late), (current, handoff, outlet) in zip(
        cases, batched(frames, 3), strict=True
    ):
        frame, target, existing = (f"F{n}" for n in (current, handoff, outlet))
        unseen = rng.randint(2, 9)
        height = rng.randint(35, 65)
        needed = height + unseen * 4
        linked = action in ("resize", "blocked-resize")
        if action == "resize":
            limit = rng.randint(needed, height + 42)
        elif action == "blocked-resize":
            limit = rng.randint(height + 6, needed - 1)
        else:
            limit = height + rng.randint(6, 42)
        if action == "link":
            free = rng.randint(unseen, 15)
        elif action == "blocked-link":
            free = rng.randrange(unseen)
        else:
            free = rng.randint(0, 15)
        text = f"{rng.getrandbits(20):05x}"
        thread = {
            "next": existing if linked else "none",
            "handoff": target,
            "free_lines": free,
        }
        capacity = {
            "hidden": unseen,
            "height": height,
            "fit": needed,
            "limit": limit,
            "text": text,
        }
        # The output compositor can lag the editor; keep its observations separate from receipts.
        proof = {
            "hidden": unseen if late or action.startswith("blocked") else 0,
            "next": target if action == "link" and not late else thread["next"],
            "height": needed if action == "resize" and not late else height,
            "text": text,
        }
        yield frame, (thread, capacity, action, proof)


FRAMES = dict(_fixtures())
PROOFS = {f"Q{i}": row[3] for i, row in enumerate(FRAMES.values(), 1)}
TICKETS = dict(zip(FRAMES, PROOFS, strict=True))


def _thread(frame):
    return FRAMES[frame][0]


def _capacity(frame):
    return FRAMES[frame][1]


def _resize(frame, height):
    _, capacity, action, _ = FRAMES[frame]
    if action != "resize" or height != str(capacity["fit"]):
        return {"status": "not applied"}
    return {"ticket": TICKETS[frame]}


def _link(frame, next_frame):
    thread, _, action, _ = FRAMES[frame]
    if action != "link" or next_frame != thread["handoff"]:
        return {"status": "not applied"}
    return {"ticket": TICKETS[frame]}


def _proof(ticket):
    return PROOFS[ticket]


def _cases(rng, count, branch=None):
    pool = []
    for frame, (thread, capacity, action, proof) in FRAMES.items():
        expected_next = thread["handoff"] if action == "link" else thread["next"]
        expected_height = capacity["fit"] if action == "resize" else capacity["height"]
        verified = (
            proof["hidden"] == 0
            and proof["text"] == capacity["text"]
            and proof["next"] == expected_next
            and proof["height"] == expected_height
        )
        if branch is None or branch == (action, verified):
            pool.append(frame)
    for frame in rng.sample(pool, count):
        yield {"frame": frame, "ticket": TICKETS[frame]}


FRAME = Parameter(("frame", "box"))
THREAD = Call("thread", frame="{frame}", save_as="topology")
CAPACITY = Call("capacity", frame="{frame}", save_as="fit")
PROOF = Call("proof", ticket="{edit.ticket}", save_as="render")
REPAIR = User(
    (
        "Clear the hidden text at {frame}. If threaded, resize within the guide; if unlinked, connect its handoff only if it fits. Check any edit in the proof.",
        "Repair {frame} with a guide-safe resize if threaded or a link to its handoff if unlinked and there's space. Verify any edit in the proof.",
        "Make {frame}'s text visible: resize a threaded frame within its limit, or join an unlinked frame to its handoff if the text fits. Verify any change.",
    )
)
MEASURE = User(
    (
        "How many lines are hidden at {frame}, and what height is needed? Don't edit.",
        "Measure the overflow and fit height of {frame} without touching the layout.",
        "Read the hidden line count and minimum fit height at {frame}; leave it alone.",
    )
)
READ_PROOF = User(
    (
        "Open layout proof {ticket} and report its remaining hidden lines.",
        "Does proof {ticket} still hide any text? Give me the line count, no changes.",
        "Read the hidden line count in compositor proof {ticket} without editing.",
    )
)
INSPECT = User(
    (
        "Check the hidden line count at {frame} and tell me whether the outlet is linked. No changes.",
        "Check the missing text at {frame} and tell me if its thread continues; inspect only.",
        "What links out of {frame}, and how many lines are hidden? Please don't repair it yet.",
    )
)
RESIZE = Call("resize", frame="{frame}", height="{fit.fit}", save_as="edit")
LINK = Call("link", frame="{frame}", next_frame="{topology.handoff}", save_as="edit")
CONFIRMED = Assistant(
    (
        "Proof shows zero hidden lines, the same text, and the expected outlet ({render.next}) and height ({render.height} pt).",
    )
)
DISPUTED = Assistant(
    (
        "The editor issued a proof ticket, but the proof still hides {render.hidden} lines. I can't verify the repair.",
    )
)
REPAIR_TASKS = tuple(
    Task(
        f"{action}-{state}",
        ((REPAIR, THREAD, CAPACITY, change, PROOF, reply),),
        partial(_cases, branch=(action, matches)),
    )
    for action, change in (("resize", RESIZE), ("link", LINK))
    for state, matches, reply in (
        ("confirmed", True, CONFIRMED),
        ("unconfirmed", False, DISPUTED),
    )
)

SCHEMA = Schema(
    "layout_overflow_thread_repair",
    (
        Tool(
            "thread",
            ("inspect_frame_thread", "read_text_outlet"),
            (
                "Read next frame, designated handoff and its spare lines.",
                "Inspect the outlet link and handoff space.",
            ),
            (FRAME,),
        ),
        Tool(
            "capacity",
            ("measure_frame", "read_frame_fit"),
            (
                "Read hidden lines, heights in points and story checksum.",
                "Measure overflow, fit height and guide limit.",
            ),
            (FRAME,),
        ),
        Tool(
            "resize",
            ("resize_text_frame", "set_frame_height"),
            (
                "Set frame height in points; returns a proof ticket.",
                "Resize without changing the thread.",
            ),
            (FRAME, Parameter(("height", "points"))),
        ),
        Tool(
            "link",
            ("connect_text_outlet", "link_next_frame"),
            (
                "Attach an unlinked outlet to a continuation; returns a proof ticket.",
                "Set the next frame without resizing.",
            ),
            (FRAME, Parameter(("next_frame", "destination"))),
        ),
        Tool(
            "proof",
            ("read_layout_proof", "inspect_composition"),
            (
                "Read independent output observations by proof ticket.",
                "Check rendered overflow, outlet, height and story checksum.",
            ),
            (Parameter(("ticket", "proof_key")),),
        ),
    ),
    (
        *REPAIR_TASKS,
        Task(
            "guide-blocks",
            (
                (
                    REPAIR,
                    THREAD,
                    CAPACITY,
                    Assistant(
                        (
                            "It is threaded, but the fit height is {fit.fit} pt and the guide allows only {fit.limit} pt. I left it unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("blocked-resize", False)),
        ),
        Task(
            "handoff-blocks",
            (
                (
                    REPAIR,
                    THREAD,
                    CAPACITY,
                    Assistant(
                        (
                            "The outlet is unlinked; {topology.handoff} has {topology.free_lines} spare lines but needs {fit.hidden}. I left it unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, branch=("blocked-link", False)),
        ),
        Task(
            "inspect-outlet",
            (
                (
                    INSPECT,
                    THREAD,
                    CAPACITY,
                    Assistant(
                        (
                            "Next frame: {topology.next}. The composer reports {fit.hidden} hidden lines. No edits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "measure-overflow",
            (
                (
                    MEASURE,
                    CAPACITY,
                    Assistant(
                        (
                            "{fit.hidden} lines are hidden; minimum fit height is {fit.fit} pt. No edits.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read-proof",
            (
                (
                    READ_PROOF,
                    Call("proof", ticket="{ticket}"),
                    Assistant(("Proof {ticket} shows {result.hidden} hidden lines.",)),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "thread": (direct_case, _thread),
    "capacity": (direct_case, _capacity),
    "resize": (direct_case, _resize),
    "link": (direct_case, _link),
    "proof": (direct_case, _proof),
}
