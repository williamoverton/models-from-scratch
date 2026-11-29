from ...schema_types import (
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    direct_case,
    Assistant,
    Call,
    User,
)


CHANNELS = (
    "intranet",
    "help center",
    "partner portal",
    "public website",
    "email digest",
)
AUDIENCES = ("employees", "customers", "partners", "everyone", "subscribers")


def cases(rng, count):
    for _ in range(count):
        channels = rng.sample(CHANNELS, len(CHANNELS))
        rule = "; ".join(
            f"{audience}={channel}" for audience, channel in zip(AUDIENCES, channels)
        )
        yield {"audience": rng.choice(AUDIENCES), "rule": rule}


def prepare(*, task_id, case):
    mapping = dict(entry.strip().split("=", 1) for entry in case["rule"].split(";"))
    return Decision(fields=case, arguments={"channel": mapping[case["audience"]]})


def resolve(channel):
    return f"Selected channel: {channel}"


CHANNEL_FORMATS = dict(zip(CHANNELS, ("HTML", "Markdown", "PDF", "HTML", "plain text")))

AUDIENCE_PROFILES = {
    "employees": "Staff with an active internal account",
    "customers": "People using a purchased product",
    "partners": "Organizations with a distribution agreement",
    "everyone": "Readers with no account requirement",
    "subscribers": "Readers who opted in to the bulletin",
}

DIGEST_EXCERPTS = {
    "D-501": ("Garden Notes", "Planting signups open on Monday."),
    "D-502": ("Workshop News", "Spare materials are in the supply cupboard."),
    "D-503": ("Library Update", "Weekend hours start next month."),
}


def channel_format_cases(rng, count):
    for _ in range(count):
        audience = rng.choice(AUDIENCES)
        channel = rng.choice(CHANNELS)
        yield {"audience": audience, "channel": channel}


def prepare_channel_format(*, task_id, case):
    return Decision(fields=case, arguments={"channel": case["channel"]})


def rule_count_cases(rng, count):
    for _ in range(count):
        audiences = rng.sample(AUDIENCES, rng.randrange(1, len(AUDIENCES) + 1))
        channels = rng.sample(CHANNELS, len(audiences))
        yield {
            "rule": "; ".join(
                f"{audience}={channel}"
                for audience, channel in zip(audiences, channels)
            )
        }


def digest_cases(rng, count):
    for _ in range(count):
        yield {"document_id": rng.choice(tuple(DIGEST_EXCERPTS))}


def segment_cases(rng, count):
    for _ in range(count):
        yield {"audience": rng.choice(AUDIENCES)}


def resolve_lookup_channel_format(channel):
    return CHANNEL_FORMATS[channel]


def resolve_preview_digest_excerpt(document_id):
    title, excerpt = DIGEST_EXCERPTS[document_id]
    return f"{title} — {excerpt}"


def resolve_count_rule_audiences(rule):
    return str(len({entry.split("=", 1)[0].strip() for entry in rule.split(";")}))


def resolve_describe_audience_segment(audience):
    return AUDIENCE_PROFILES[audience]


SCHEMA = Schema(
    id="docs_publication_channel_by_audience",
    tools=(
        Tool(
            id="docs_publication_channel_by_audience",
            names=(
                "acknowledge_selected_publication_channel",
                "report_publication_channel",
                "return_selected_channel",
                "acknowledge_publication_channel",
                "show_selected_publication_channel",
                "report_channel_selection",
                "echo_publication_channel",
                "confirm_selected_channel",
                "return_publication_selection",
                "report_chosen_channel",
            ),
            descriptions=(
                "Report the selected publication channel.",
                "Return the channel selected for publication.",
                "Acknowledge the supplied channel as the publication selection.",
                "Show the provided channel with a selection label.",
                "Echo the selected publication channel.",
                "Return a selection message for the supplied publication channel.",
                "Present the given channel as the selected publication channel.",
                "Confirm the provided channel in a selection report.",
                "Output the selected channel supplied by the caller.",
                "Report the given channel as the publication selection.",
            ),
            parameters=(
                Parameter(names=("channel", "publication_channel", "selected_channel")),
            ),
        ),
        Tool(
            id="lookup_channel_format",
            names=("lookup_channel_format",),
            descriptions=("Get the required file format for a channel.",),
            parameters=(Parameter(("channel",)),),
        ),
        Tool(
            id="preview_digest_excerpt",
            names=("preview_digest_excerpt",),
            descriptions=("Preview a document excerpt in a digest layout.",),
            parameters=(Parameter(("document_id",)),),
        ),
        Tool(
            id="count_rule_audiences",
            names=("count_rule_audiences",),
            descriptions=("Count the audience keys in a publication rule.",),
            parameters=(Parameter(("rule",)),),
        ),
        Tool(
            id="describe_audience_segment",
            names=("describe_audience_segment",),
            descriptions=("Retrieve the audience segment profile.",),
            parameters=(Parameter(("audience",)),),
        ),
    ),
    tasks=(
        Task(
            id="channel",
            traces=(
                (
                    User(
                        (
                            "Choose a publication channel for audience {audience}. Use this exact audience=channel rule: {rule}.",
                            "Given the mapping {rule}, select the publication channel for a document for {audience}.",
                            "For audience {audience}, report the publication channel dictated by this exact mapping: {rule}.",
                            "Using {rule} as the audience=channel mapping, select the channel for {audience}.",
                            "A document targets {audience}; determine its channel from the exact rule {rule}.",
                            "Apply {rule} to audience {audience} and report the chosen publication channel.",
                            "Which publication channel corresponds to {audience} under this exact mapping: {rule}?",
                            "Match the audience {audience} to its publication channel according to {rule}.",
                            "The audience is {audience}; use the audience=channel rule {rule} to choose where to publish.",
                            "Find the channel assigned to {audience} in this mapping: {rule}.",
                            "Select a document publication channel for {audience}, following {rule} exactly.",
                            "Consult the audience=channel rule {rule}: what channel should be selected for {audience}?",
                        )
                    ),
                    Call("docs_publication_channel_by_audience"),
                    Assistant(("{result}.", "The selection is {result}.")),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="channel_format",
            traces=(
                (
                    User(
                        (
                            "Our rule routes {audience} to the {channel}. Which file format does that outlet require?",
                            "For the {audience} release going out through the {channel}, tell me the required file format.",
                        )
                    ),
                    Call("lookup_channel_format"),
                    Assistant(("The required format is {result}.",)),
                ),
            ),
            cases=channel_format_cases,
        ),
        Task(
            id="digest_preview",
            traces=(
                (
                    User(
                        (
                            "What will the newsletter excerpt for sample document {document_id} look like?",
                            "Show me the digest-ready snippet from sample document {document_id}.",
                        )
                    ),
                    Call("preview_digest_excerpt"),
                    Assistant(("Digest preview: {result}",)),
                ),
            ),
            cases=digest_cases,
        ),
        Task(
            id="rule_count",
            traces=(
                (
                    User(
                        (
                            "How many audiences have entries in this routing rule: {rule}?",
                            "In {rule}, count the audience keys, not the publication destinations.",
                        )
                    ),
                    Call("count_rule_audiences"),
                    Assistant(("There are {result} audience keys.",)),
                ),
            ),
            cases=rule_count_cases,
        ),
        Task(
            id="segment_profile",
            traces=(
                (
                    User(
                        (
                            "Who is included in the {audience} segment of the sample audience directory?",
                            "What readers belong to the {audience} category in our sample publication directory?",
                        )
                    ),
                    Call("describe_audience_segment"),
                    Assistant(("{result}.",)),
                ),
            ),
            cases=segment_cases,
        ),
    ),
)


SIMULATIONS = {
    "docs_publication_channel_by_audience": (prepare, resolve),
    "lookup_channel_format": (prepare_channel_format, resolve_lookup_channel_format),
    "preview_digest_excerpt": (direct_case, resolve_preview_digest_excerpt),
    "count_rule_audiences": (direct_case, resolve_count_rule_audiences),
    "describe_audience_segment": (direct_case, resolve_describe_audience_segment),
}
