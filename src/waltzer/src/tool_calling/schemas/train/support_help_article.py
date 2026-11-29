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


ARTICLES = {
    "password reset": "Resetting your password",
    "billing": "Understanding your bill",
    "two-factor authentication": "Setting up two-factor authentication",
    "account closure": "Closing your account",
    "notifications": "Managing notifications",
    "data export": "Exporting your data",
    "invoices": "Downloading invoices",
    "profile": "Updating your profile",
}


def cases(rng, count):
    for _ in range(count):
        yield {"topic": rng.choice(tuple(ARTICLES))}


def prepare(*, task_id, case):
    return Decision(fields=case, arguments=case)


def resolve(topic):
    return f"{topic}: {ARTICLES[topic]}"


_SUPPORT_FORMS = {
    "password reset": "Account access request",
    "billing": "Billing question form",
    "two-factor authentication": "Sign-in verification help",
    "account closure": "Close my account request",
    "notifications": "Notification delivery report",
    "data export": "Data access request",
    "invoices": "Invoice support request",
    "profile": "Profile correction request",
}
_COLLECTIONS = {
    "Studio": ("First projects", "Editing", "Publishing"),
    "Ledger": ("Payments", "Invoices"),
    "Relay": ("Integrations", "Messaging", "Delivery reports"),
}
_ARTICLE_METADATA = {
    "H-101": ("2026-04-15", ("en", "fr")),
    "H-206": ("2025-11-22", ("en", "es", "ja")),
    "H-348": ("2026-07-09", ("en",)),
    "H-409": ("2026-02-03", ("en", "fr", "es")),
}


def help_collection_cases(rng, count):
    for _ in range(count):
        yield {"product": rng.choice(tuple(_COLLECTIONS))}


def article_revision_cases(rng, count):
    for _ in range(count):
        yield {"article_id": rng.choice(tuple(_ARTICLE_METADATA))}


def article_locale_cases(rng, count):
    for _ in range(count):
        yield {
            "article_id": rng.choice(tuple(_ARTICLE_METADATA)),
            "locale": rng.choice(("en", "fr", "es", "ja")),
        }


def resolve_support_form(topic):
    return _SUPPORT_FORMS[topic]


def resolve_help_collections(product):
    return ", ".join(_COLLECTIONS[product])


def resolve_article_revision(article_id):
    return _ARTICLE_METADATA[article_id][0]


def resolve_article_locale(article_id, locale):
    if locale in _ARTICLE_METADATA[article_id][1]:
        return f"yes, {article_id} is available in {locale}"
    return f"no, {article_id} is not available in {locale}"


SCHEMA = Schema(
    id="support_help_article_by_topic",
    tools=(
        Tool(
            id="support_help_article_by_topic",
            names=(
                "find_help_article",
                "lookup_help_topic",
                "get_help_article_by_topic",
                "find_article_for_topic",
                "lookup_article_by_topic",
                "retrieve_help_article_title",
                "get_help_topic_article",
                "search_sample_help_catalog",
                "find_sample_article_title",
                "lookup_help_catalog_topic",
            ),
            descriptions=(
                "Find the sample help article title for an exact topic.",
                "Look up a topic in the sample help-center catalog.",
                "Retrieve the sample article title for a given topic.",
                "Find the help-center title matching an exact topic.",
                "Look up an exact topic in the sample article catalog.",
                "Get the sample help article associated with a topic.",
                "Return the catalog article title for the supplied topic.",
                "Find a sample help-center article by topic.",
                "Retrieve the help title for an exact catalog topic.",
                "Identify the sample article listed for a topic.",
            ),
            parameters=(Parameter(names=("topic", "help_topic", "subject")),),
        ),
        Tool(
            id="get_help_collection",
            names=("get_help_collection",),
            descriptions=(
                "List the names of help-center collections under a product.",
            ),
            parameters=(Parameter(("product",)),),
        ),
        Tool(
            id="read_article_revision_date",
            names=("read_article_revision_date",),
            descriptions=("Return the last revision date of an article by its ID.",),
            parameters=(Parameter(("article_id",)),),
        ),
        Tool(
            id="find_support_form",
            names=("find_support_form",),
            descriptions=(
                "Locate a contact form for a help topic rather than a knowledge article.",
            ),
            parameters=(Parameter(("topic",)),),
        ),
        Tool(
            id="lookup_article_locale",
            names=("lookup_article_locale",),
            descriptions=(
                "Check whether an existing article has a translation in the specified locale.",
            ),
            parameters=(Parameter(("article_id",)), Parameter(("locale",))),
        ),
    ),
    tasks=(
        Task(
            id="article",
            traces=(
                (
                    User(
                        (
                            "Which help article covers {topic}?",
                            "Find the help-center article for the topic {topic}.",
                            "Look up the help article about {topic}.",
                            "What help-center article addresses {topic}?",
                            "Locate the catalog article for {topic}.",
                            "I'd like the help article covering {topic}.",
                            "Find the support article related to {topic}.",
                            "Which article in the help catalog is for {topic}?",
                            "Please identify the help-center article on {topic}.",
                            "What article should I consult for {topic}?",
                            "Retrieve the help article for the topic {topic}.",
                            "Can you find the help-center entry that covers {topic}?",
                        )
                    ),
                    Call("support_help_article_by_topic"),
                    Assistant(
                        ("The article is {result}.", "The help catalog lists {result}.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="find_support_form",
            traces=(
                (
                    User(
                        (
                            "Where can I contact support about {topic}? Give me the sample form title, not a help article.",
                            "Which contact form should I use for {topic} in the sample help center?",
                        )
                    ),
                    Call("find_support_form"),
                    Assistant(
                        ("Contact form: {result}.", "Use the form titled “{result}”.")
                    ),
                ),
            ),
            cases=cases,
        ),
        Task(
            id="get_help_collection",
            traces=(
                (
                    User(
                        (
                            "What help-center collections are available for the sample product {product}?",
                            "List the collection names under {product} in the sample help center.",
                        )
                    ),
                    Call("get_help_collection"),
                    Assistant(
                        (
                            "Collections: {result}.",
                            "The product has these collections: {result}.",
                        )
                    ),
                ),
            ),
            cases=help_collection_cases,
        ),
        Task(
            id="read_article_revision_date",
            traces=(
                (
                    User(
                        (
                            "When was sample help article {article_id} most recently revised?",
                            "Read the latest revision date recorded on article {article_id}.",
                        )
                    ),
                    Call("read_article_revision_date"),
                    Assistant(
                        (
                            "Last revised: {result}.",
                            "The latest revision date is {result}.",
                        )
                    ),
                ),
            ),
            cases=article_revision_cases,
        ),
        Task(
            id="lookup_article_locale",
            traces=(
                (
                    User(
                        (
                            "Does sample article {article_id} have a version for locale {locale}?",
                            "Check whether locale {locale} is available for help article {article_id}.",
                        )
                    ),
                    Call("lookup_article_locale"),
                    Assistant(("{result}.", "Translation check: {result}.")),
                ),
            ),
            cases=article_locale_cases,
        ),
    ),
)


SIMULATIONS = {
    "support_help_article_by_topic": (prepare, resolve),
    "find_support_form": (direct_case, resolve_support_form),
    "get_help_collection": (direct_case, resolve_help_collections),
    "read_article_revision_date": (direct_case, resolve_article_revision),
    "lookup_article_locale": (direct_case, resolve_article_locale),
}
