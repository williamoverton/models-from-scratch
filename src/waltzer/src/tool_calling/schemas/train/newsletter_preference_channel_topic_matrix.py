"""Keep fictional newsletter channel permission separate from topic permission."""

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

CHANNELS = ("email", "text", "inbox")
TOPICS = ("gardens", "books", "trails", "music")
STATES = ("yes", "yes", "no", "unknown")


def _profile(profile):
    rng = Random(f"preference matrix:{profile}")
    channels = dict(zip(CHANNELS, (rng.choice(STATES) for _ in CHANNELS)))
    topics = dict(zip(TOPICS, (rng.choice(STATES) for _ in TOPICS)))
    return channels, topics


def channel_preferences(profile):
    return _profile(profile)[0]


def topic_preferences(profile):
    return _profile(profile)[1]


def evaluate(profile, channel, topic):
    channels, topics = _profile(profile)
    channel_state = channels.get(channel, "unknown")
    topic_state = topics.get(topic, "unknown")
    pair = (channel_state, topic_state)
    status = (
        "blocked" if "no" in pair else "unknown" if "unknown" in pair else "allowed"
    )
    result = {"channel": channel_state, "topic": topic_state, "status": status}
    if status == "allowed":
        result["receipt"] = _receipt_key(profile, channel, topic)
    return result


def _receipt_key(profile, channel, topic):
    rng = Random(f"consent receipt key:{profile}:{channel}:{topic}")
    return f"r{rng.randrange(16**7):07x}"


def consent_receipt(profile, channel, topic, receipt):
    if receipt != _receipt_key(profile, channel, topic):
        return {"status": "missing"}
    rng = Random(f"independent signed receipt:{receipt}")
    return {
        "status": rng.choice(("allowed", "allowed", "allowed", "revoked", "missing"))
    }


def preview(profile, channel, topic, receipt):
    if (
        evaluate(profile, channel, topic)["status"] != "allowed"
        or consent_receipt(profile, channel, topic, receipt)["status"] != "allowed"
    ):
        return {"status": "not prepared"}
    rng = Random(f"fictional endpoint:{profile}:{channel}")
    return {"endpoint": f"{channel}-slot-{rng.randrange(100, 999)}", "status": "unsent"}


def cases(rng, count, branch=None):
    for _ in range(count):
        while True:
            profile = f"p{rng.randrange(16**7):07x}"
            channel, topic = rng.choice(CHANNELS), rng.choice(TOPICS)
            verdict = evaluate(profile, channel, topic)
            outcome = verdict["status"]
            if outcome == "allowed":
                outcome = (
                    "ready"
                    if consent_receipt(profile, channel, topic, verdict["receipt"])[
                        "status"
                    ]
                    == "allowed"
                    else "unverified"
                )
            if branch is None or branch == outcome:
                yield {
                    "profile": profile,
                    "channel": channel,
                    "topic": topic,
                    "receipt": _receipt_key(profile, channel, topic),
                }
                break


PROFILE = Parameter(("profile", "subscriber_ref"))
CHANNEL = Parameter(("channel", "medium"))
TOPIC = Parameter(("topic", "subject"))
RECEIPT = Parameter(("receipt", "record_key"))
PAIR = {"profile": "{profile}", "channel": "{channel}", "topic": "{topic}"}
EVALUATE = Call("evaluate", **PAIR, save_as="matrix")
RECEIPT_ARGS = {**PAIR, "receipt": "{matrix.receipt}"}
VERIFY = Call("receipt", **RECEIPT_ARGS, save_as="signed")
PREVIEW = User(
    (
        "Preview {topic} by {channel} for {profile} only if both permissions and the signed receipt agree. Don't send.",
        "Make an unsent {channel} preview for {profile} on {topic} only after both permissions and the receipt confirm it.",
        "For {profile}, draft a local {topic} preview on {channel} if the matrix allows both and the receipt agrees. No contact.",
    )
)


def branch(name, answer, *steps):
    return Task(
        name,
        ((PREVIEW, EVALUATE, *steps, Assistant((answer,))),),
        partial(cases, branch=name),
    )


SCHEMA = Schema(
    id="newsletter_preference_channel_topic_matrix",
    tools=(
        Tool(
            "channels",
            ("channel_permissions", "read_media_choices"),
            ("Read channel permissions.", "List the profile's medium choices."),
            (PROFILE,),
        ),
        Tool(
            "topics",
            ("topic_permissions", "read_subject_choices"),
            ("Read topic permissions.", "List the profile's subject choices."),
            (PROFILE,),
        ),
        Tool(
            "evaluate",
            ("check_permission_pair", "read_matrix_cell"),
            (
                "Evaluate channel and topic; locate the receipt if allowed.",
                "Read combined eligibility and receipt key.",
            ),
            (PROFILE, CHANNEL, TOPIC),
        ),
        Tool(
            "receipt",
            ("read_consent_receipt", "check_signed_copy"),
            (
                "Read the separate signed consent record.",
                "Look up the independent receipt for this pair.",
            ),
            (PROFILE, CHANNEL, TOPIC, RECEIPT),
        ),
        Tool(
            "preview",
            ("draft_newsletter_preview", "render_unsent_mockup"),
            (
                "Prepare a local preview after consent checks; never send.",
                "Render an unsent preview for a verified pair.",
            ),
            (PROFILE, CHANNEL, TOPIC, RECEIPT),
        ),
    ),
    tasks=(
        Task(
            "list_channels",
            (
                (
                    User(
                        (
                            "Which channels has {profile} approved or declined? Include unknowns.",
                            "Read {profile}'s contact-medium settings, not topics.",
                            "Show channel permissions for {profile}.",
                        )
                    ),
                    Call("channels", profile="{profile}"),
                    Assistant(
                        (
                            "Email: {result.email}; text: {result.text}; inbox: {result.inbox}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "list_topics",
            (
                (
                    User(
                        (
                            "What are {profile}'s newsletter topic permissions?",
                            "List {profile}'s subject choices without checking channels.",
                            "Show the allowed, declined and unknown topics for {profile}.",
                        )
                    ),
                    Call("topics", profile="{profile}"),
                    Assistant(
                        (
                            "Gardens: {result.gardens}; books: {result.books}; trails: {result.trails}; music: {result.music}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "assess_pair",
            (
                (
                    User(
                        (
                            "What's {profile}'s matrix status for {topic} on {channel}? No preview.",
                            "Check both permissions for {profile}: {channel} and {topic}. Just report them.",
                            "Does the matrix allow {topic} via {channel} for {profile}? Read only.",
                        )
                    ),
                    EVALUATE,
                    Assistant(
                        (
                            "Channel: {matrix.channel}; topic: {matrix.topic}. Matrix: {matrix.status}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "inspect_receipt",
            (
                (
                    User(
                        (
                            "Read signed receipt {receipt} for {profile}, {channel}, {topic}. No draft.",
                            "What does the separate record {receipt} say about {profile}'s {channel} permission for {topic}?",
                            "Look up {receipt} for the {topic}/{channel} pair on {profile}; report only the signed status.",
                        )
                    ),
                    Call("receipt", **PAIR, receipt="{receipt}"),
                    Assistant(("Signed receipt {receipt}: {result.status}.",)),
                ),
            ),
            cases,
        ),
        branch(
            "blocked",
            "Channel: {matrix.channel}; topic: {matrix.topic}. A denial blocks the preview.",
        ),
        branch(
            "unknown",
            "Channel: {matrix.channel}; topic: {matrix.topic}. Permission is incomplete; no preview.",
        ),
        branch(
            "unverified",
            "The matrix permits both, but the signed receipt is {signed.status}. No preview.",
            VERIFY,
        ),
        branch(
            "ready",
            "Unsent preview prepared for fictional endpoint {result.endpoint}.",
            VERIFY,
            Call("preview", **RECEIPT_ARGS),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "channels": (direct_case, channel_preferences),
    "topics": (direct_case, topic_preferences),
    "evaluate": (direct_case, evaluate),
    "receipt": (direct_case, consent_receipt),
    "preview": (direct_case, preview),
}
