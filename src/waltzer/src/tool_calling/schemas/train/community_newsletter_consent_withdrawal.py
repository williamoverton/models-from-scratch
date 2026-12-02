"""Withdraw queued copies of one issue without claiming to recall deliveries."""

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


CHANNELS = ("email", "mail", "text")


def _queue(dispatch):
    rng = Random(f"newsletter/queue/{dispatch}")
    pending = ",".join(channel for channel in CHANNELS if rng.randrange(3) == 0)
    return {"pending": pending or "none", "version": f"{rng.randrange(100, 999)}"}


def _cancel(dispatch, channels, version):
    current = _queue(dispatch)
    if (
        channels != current["pending"]
        or version != current["version"]
        or channels == "none"
    ):
        return {
            "status": "not canceled; pending selection or version no longer matches"
        }
    return {"status": "canceled", "channels": channels}


def _deliveries(dispatch):
    rng = Random(f"newsletter/deliveries/{dispatch}")
    pending = _queue(dispatch)["pending"].split(",")
    sent = ",".join(
        channel
        for channel in CHANNELS
        if channel not in pending and rng.randrange(3) != 0
    )
    return {"delivered": sent or "none"}


def _check_queue(dispatch, expected):
    replica = Random(f"newsletter/replica/{dispatch}")
    pending = (
        ",".join(channel for channel in CHANNELS if replica.randrange(4) == 0) or "none"
    )
    return {
        "pending": pending,
        "check": "matches" if pending == expected else "differs",
    }


def _consent(dispatch):
    rng = Random(f"newsletter/enqueue-consent/{dispatch}")
    pending = _queue(dispatch)["pending"].split(",")
    allowed = ",".join(
        channel for channel in CHANNELS if channel in pending or rng.randrange(2)
    )
    return {"allowed_at_enqueue": allowed or "none"}


def _cases(rng, count, *, pending=None):
    while count:
        dispatch = f"{rng.getrandbits(36):09x}"
        if pending is not None and (_queue(dispatch)["pending"] != "none") != pending:
            continue
        expected = (
            ",".join(channel for channel in CHANNELS if rng.randrange(4) == 0) or "none"
        )
        yield {"dispatch": dispatch, "expected": expected}
        count -= 1


DISPATCH = Parameter(("dispatch", "delivery_record"))

WITHDRAW = User(
    (
        "Consent for dispatch {dispatch} was withdrawn. Cancel every copy of this issue still queued; don't touch past sends.",
        "Stop only the unsent copies under {dispatch}. The subscriber withdrew permission for this issue.",
        "For {dispatch}, cancel any pending channels now. Withdrawal is for this issue only, not a recall request.",
    )
)
PENDING = User(
    (
        "A subscriber mentioned withdrawing from {dispatch}, but I haven't received instructions. Which copies are still queued?",
        "Check what could still be stopped for {dispatch}. Leave the queue alone for now.",
        "Before we act on dispatch {dispatch}, tell me what's still waiting. This is a status check only.",
    )
)
DELIVERED = User(
    (
        "Which channels actually delivered dispatch {dispatch}, not just queued it?",
        "Pull the delivered-copy record for {dispatch}. Don't change anything.",
        "For dispatch {dispatch}, I need the channels with proof of delivery, not the remaining queue.",
    )
)
VERIFY = User(
    (
        "The desk recorded pending channels as {expected} for {dispatch}. Compare that with the worker's queue view.",
        "For {dispatch}, the desk's expected pending set is {expected}. Does the worker's view agree?",
        "Independently check the dispatch {dispatch} queue against this desk note: pending = {expected}.",
    )
)
CONSENT = User(
    (
        "Which channels did the subscriber allow when {dispatch} was queued? I don't need send status.",
        "Show me the consent snapshot captured at enqueue for dispatch {dispatch}.",
        "Before discussing withdrawal, tell me what permissions the enqueue log captured for {dispatch}. Don't change them.",
    )
)

SCHEMA = Schema(
    id="community_newsletter_consent_withdrawal",
    tools=(
        Tool(
            "queue",
            ("read_newsletter_queue", "get_pending_dispatch"),
            (
                "Read cancelable channels and queue version.",
                "Get pending copies and their current cancellation guard.",
            ),
            (DISPATCH,),
        ),
        Tool(
            "cancel",
            ("cancel_queued_copies", "withdraw_pending_dispatch"),
            (
                "Cancel pending channels at their queue version; never recall sends.",
                "Stop the exact pending set if the version still matches.",
            ),
            (
                DISPATCH,
                Parameter(("channels", "pending_channels")),
                Parameter(("version", "queue_version")),
            ),
        ),
        Tool(
            "deliveries",
            ("read_delivery_log", "get_delivered_copies"),
            (
                "Read channels with confirmed delivery.",
                "Look up completed deliveries, not queued copies.",
            ),
            (DISPATCH,),
        ),
        Tool(
            "verify",
            ("compare_worker_queue", "verify_dispatch_queue"),
            (
                "Compare the worker's observed pending set to a desk expectation.",
                "Check expected pending channels against the worker replica.",
            ),
            (DISPATCH, Parameter(("expected", "expected_pending"))),
        ),
        Tool(
            "consent",
            ("read_enqueue_consent", "get_dispatch_permission_snapshot"),
            (
                "Read channel permissions recorded at enqueue.",
                "Look up historical consent rather than delivery or queue status.",
            ),
            (DISPATCH,),
        ),
    ),
    tasks=(
        Task(
            "withdraw_pending",
            (
                (
                    WITHDRAW,
                    Call("queue", save_as="queue", dispatch="{dispatch}"),
                    Call(
                        "cancel",
                        dispatch="{dispatch}",
                        channels="{queue.pending}",
                        version="{queue.version}",
                    ),
                    Assistant(
                        (
                            "Canceled queued copies on {result.channels}. This does not recall anything already sent.",
                        )
                    ),
                ),
            ),
            partial(_cases, pending=True),
        ),
        Task(
            "withdraw_nothing_pending",
            (
                (
                    WITHDRAW,
                    Call("queue", dispatch="{dispatch}"),
                    Assistant(
                        (
                            "Nothing is pending, so there was nothing to cancel. Already-sent copies cannot be recalled here.",
                        )
                    ),
                ),
            ),
            partial(_cases, pending=False),
        ),
        Task(
            "check_without_authorization",
            (
                (
                    PENDING,
                    Call("queue", dispatch="{dispatch}"),
                    Assistant(
                        (
                            "Cancelable channels: {result.pending}. I haven't changed the queue.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_delivery_evidence",
            (
                (
                    DELIVERED,
                    Call("deliveries", dispatch="{dispatch}"),
                    Assistant(("Confirmed deliveries: {result.delivered}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "compare_worker_observation",
            (
                (
                    VERIFY,
                    Call("verify", dispatch="{dispatch}", expected="{expected}"),
                    Assistant(
                        (
                            "The worker reports {result.pending}; that {result.check} against the desk note.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_original_consent",
            (
                (
                    CONSENT,
                    Call("consent", dispatch="{dispatch}"),
                    Assistant(
                        ("Channels allowed at enqueue: {result.allowed_at_enqueue}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "queue": (direct_case, _queue),
    "cancel": (direct_case, _cancel),
    "deliveries": (direct_case, _deliveries),
    "verify": (direct_case, _check_queue),
    "consent": (direct_case, _consent),
}
