"""Advance a garden waitlist only after vacancy, offer, and priority checks."""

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


def _ref(rng):
    return f"{rng.getrandbits(32):08x}"


def vacancy(plot):
    rng = Random(f"vacancy:{plot}")
    return {"state": rng.choice(("vacant", "vacant", "occupied"))}


def offer(plot):
    rng = Random(f"offer:{plot}")
    status = rng.choice(("active", "expired", "declined", "withdrawn", "none"))
    record = {"status": status}
    if status != "none":
        record.update(id=_ref(rng), applicant=_ref(rng))
    return record


def queue(plot):
    rng = Random(f"queue:{plot}")
    prior = offer(plot).get("applicant")
    applicants = rng.sample(range(2**32), 3)
    entries = [f"{value:08x}" for value in applicants]
    if prior is not None and prior not in entries:
        entries[rng.randrange(len(entries))] = prior
    reasons = [
        rng.choice(("eligible", "eligible", "hold", "outside zone")) for _ in entries
    ]
    reasons = [
        "previous offer" if applicant == prior else reason
        for applicant, reason in zip(entries, reasons)
    ]
    first = next(
        (
            applicant
            for applicant, reason in zip(entries, reasons)
            if reason == "eligible"
        ),
        "none",
    )
    return {
        "ordered": [
            f"{applicant}: {reason}" for applicant, reason in zip(entries, reasons)
        ],
        "first_eligible": first,
    }


def issue(plot, applicant):
    if (
        vacancy(plot)["state"] != "vacant"
        or offer(plot)["status"] == "active"
        or applicant == "none"
        or applicant != queue(plot)["first_eligible"]
    ):
        return {"status": "refused"}
    return {"status": "created", "id": _ref(Random(f"new-offer:{plot}:{applicant}"))}


def dispatch(offer_id):
    rng = Random(f"dispatch:{offer_id}")
    return {"delivery": rng.choice(("delivered", "pending", "bounced"))}


_BLOCKED_PREVIEWS = ("active", "occupied", "empty")


def _cases(branch):
    def cases(rng, count):
        seen = set()
        while len(seen) < count:
            plot = _ref(rng)
            if plot in seen:
                continue
            latest = offer(plot)
            state, current = vacancy(plot)["state"], latest["status"]
            first = queue(plot)["first_eligible"]
            outcome = (
                "occupied"
                if state == "occupied"
                else "active"
                if current == "active"
                else "empty"
                if first == "none"
                else "ready"
            )
            if branch in ("ready", "occupied", "active", "empty") and outcome != branch:
                continue
            if branch in ("delivered", "bounced") and (
                current != "active" or dispatch(offer(plot)["id"])["delivery"] != branch
            ):
                continue
            fields = {"plot": plot}
            if branch == "preview_ready" and outcome != "ready":
                continue
            if branch == "preview_blocked":
                if outcome != _BLOCKED_PREVIEWS[len(seen) % len(_BLOCKED_PREVIEWS)]:
                    continue
                if outcome == "occupied":
                    if current == "active" or first == "none":
                        continue
                    fields["preview_result"] = (
                        "The plot is occupied, so it can't be offered."
                    )
                elif outcome == "active":
                    fields["preview_result"] = (
                        f"Offer {latest['id']} is still active for {latest['applicant']}. The queue can't advance yet."
                    )
                else:
                    fields["preview_result"] = (
                        "No one on the current waitlist is eligible."
                    )
            seen.add(plot)
            yield fields

    return cases


_ADVANCE = User(
    (
        "For plot {plot}, issue the next waitlist offer if it is vacant and nobody has a live offer. Follow queue eligibility and order.",
        "Go ahead and offer {plot} to the first eligible applicant, but only if the plot is free and no offer is active.",
        "If {plot} is vacant and not already on offer, make an offer to the next eligible applicant in queue order.",
    )
)
_PREVIEW = User(
    (
        "Who would be next for {plot} if I advanced the waitlist? Preview only.",
        "Check whether we can offer {plot}, and tell me the next eligible ID. Don't issue it.",
        "Dry run the next offer for {plot}: check the plot, offer and queue without changing them.",
    )
)
_DELIVERY = User(
    (
        "For {plot}, check whether the active offer actually reached its applicant.",
        "Did the current offer for plot {plot} go through? Check delivery, not just the offer register.",
        "Confirm delivery of the live offer on {plot} from the dispatch log.",
    )
)
_PLOT = Call("vacancy", save_as="bed", plot="{plot}")
_OFFER = Call("offer", save_as="current", plot="{plot}")
_QUEUE = Call("queue", save_as="line", plot="{plot}")


def _task(name, prompt, steps, *answers):
    return Task(name, ((prompt, *steps, Assistant(answers)),), _cases(name))


SCHEMA = Schema(
    "garden_plot_waitlist_offer_expiry",
    (
        Tool(
            "vacancy",
            ("plot_vacancy", "read_plot_occupancy"),
            (
                "Read the plot's occupancy status.",
                "Check whether this plot is physically vacant.",
            ),
            (Parameter(("plot", "plot_id")),),
        ),
        Tool(
            "offer",
            ("latest_plot_offer", "get_offer_status"),
            (
                "Get the latest offer and exact status for a plot.",
                "Read the current or most recent waitlist offer.",
            ),
            (Parameter(("plot", "plot_code")),),
        ),
        Tool(
            "queue",
            ("plot_waitlist", "read_eligible_queue"),
            (
                "List applicants in order and identify the first eligible ID.",
                "Read queue priority and eligibility; no names returned.",
            ),
            (Parameter(("plot", "plot_id")),),
        ),
        Tool(
            "issue",
            ("issue_waitlist_offer", "make_plot_offer"),
            (
                "Create an offer for the eligible applicant on a vacant unoffered plot.",
                "Send the next eligible applicant a new plot offer.",
            ),
            (Parameter(("plot", "plot_id")), Parameter(("applicant", "applicant_id"))),
        ),
        Tool(
            "dispatch",
            ("read_offer_dispatch", "offer_delivery_status"),
            (
                "Check delivery in the dispatch log by offer ID.",
                "Read delivery separately from the offer register.",
            ),
            (Parameter(("offer_id", "offer_ref")),),
        ),
    ),
    (
        _task(
            "ready",
            _ADVANCE,
            (
                _PLOT,
                _OFFER,
                _QUEUE,
                Call(
                    "issue",
                    save_as="receipt",
                    plot="{plot}",
                    applicant="{line.first_eligible}",
                ),
            ),
            "Created offer {receipt.id} for {line.first_eligible}.",
            "The next eligible applicant, {line.first_eligible}, now has offer {receipt.id}.",
        ),
        _task(
            "occupied",
            _ADVANCE,
            (_PLOT,),
            "The plot is occupied; I didn't issue an offer.",
        ),
        _task(
            "active",
            _ADVANCE,
            (_PLOT, _OFFER),
            "Offer {current.id} is still active for {current.applicant}. No new offer was issued.",
        ),
        _task(
            "empty",
            _ADVANCE,
            (_PLOT, _OFFER, _QUEUE),
            "No one on the current waitlist is eligible, so I didn't issue an offer.",
        ),
        _task(
            "preview_ready",
            _PREVIEW,
            (_PLOT, _OFFER, _QUEUE),
            "{line.first_eligible} is next: the plot is vacant and the latest offer status is {current.status}. Nothing was issued.",
        ),
        _task(
            "preview_blocked",
            _PREVIEW,
            (_PLOT, _OFFER, _QUEUE),
            "{preview_result} Nothing was issued.",
        ),
        _task(
            "delivered",
            _DELIVERY,
            (_OFFER, Call("dispatch", save_as="log", offer_id="{current.id}")),
            "The register shows {current.id} active and the dispatch log confirms delivery.",
        ),
        _task(
            "bounced",
            _DELIVERY,
            (_OFFER, Call("dispatch", save_as="log", offer_id="{current.id}")),
            "Offer {current.id} is active in the register, but dispatch shows {log.delivery}. I haven't replaced it.",
        ),
        _task(
            "order",
            User(
                (
                    "Show me the order and eligibility of the waitlist for {plot}.",
                    "Which IDs are queued for {plot}, and in what order?",
                    "Pull the queue for {plot}; I only need applicant IDs and eligibility.",
                )
            ),
            (_QUEUE,),
            "In priority order: {line.ordered}.",
        ),
        _task(
            "unclear_advance",
            User(
                (
                    "Can you help with the next offer on {plot}? I haven't decided whether to send one.",
                    "I'm thinking about moving the waitlist along for {plot}. What's the offer status?",
                    "We may want a new offer for {plot}. Check the last offer before I decide.",
                )
            ),
            (_OFFER,),
            "The latest offer status is {current.status}. I haven't issued anything; let me know if you want me to check whether it can advance.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "vacancy": (direct_case, vacancy),
    "offer": (direct_case, offer),
    "queue": (direct_case, queue),
    "issue": (direct_case, issue),
    "dispatch": (direct_case, dispatch),
}
