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


PROJECTS = {
    "Canal Guide": ("visitor information", ("fr-CA", "es-MX")),
    "Bus Notices": ("transit", ("fr-CA", "pt-BR")),
    "Library Signs": ("public signage", ("es-MX", "fr-CA")),
    "Garden Map": ("visitor information", ("pt-BR", "es-MX")),
    "Gallery Labels": ("museum interpretation", ("fr-CA", "pt-BR")),
    "Ferry Timetable": ("transit", ("es-MX", "pt-BR")),
}
GLOSSARIES = {
    ("Canal Guide", "fr-CA"): "CG-FR v3",
    ("Canal Guide", "es-MX"): "CG-MX v2",
    ("Bus Notices", "fr-CA"): "BN-FR v4",
    ("Library Signs", "es-MX"): "LS-MX v2",
    ("Library Signs", "fr-CA"): "LS-FR v1",
    ("Garden Map", "pt-BR"): "GM-BR v1",
    ("Garden Map", "es-MX"): "GM-MX v3",
    ("Gallery Labels", "fr-CA"): "GL-FR v2",
    ("Ferry Timetable", "es-MX"): "FT-MX v3",
    ("Ferry Timetable", "pt-BR"): "FT-BR v2",
}
REVIEWERS = {
    ("visitor information", "fr-CA"): "Amélie",
    ("visitor information", "es-MX"): "Inés",
    ("visitor information", "pt-BR"): "Rui",
    ("transit", "fr-CA"): "Luc",
    ("transit", "es-MX"): "Daniela",
    ("transit", "pt-BR"): "Bia",
    ("public signage", "fr-CA"): "Luc",
    ("public signage", "es-MX"): "Inés",
    ("museum interpretation", "fr-CA"): "Amélie",
    ("museum interpretation", "pt-BR"): "Bia",
}
HANDOFFS = {
    ("Library Signs", "es-MX"): "Inés",
    ("Ferry Timetable", "pt-BR"): "Bia",
}


def cases(rng, count):
    """Sample the same project and locale distribution for reads and handoffs."""
    for _ in range(count):
        project = rng.choice(tuple(PROJECTS))
        subject, targets = PROJECTS[project]
        locale = rng.choice(targets)
        reviewer = REVIEWERS[subject, locale]
        if rng.randrange(4) == 0:
            reviewer = REVIEWERS[
                subject, next(target for target in targets if target != locale)
            ]
        yield {"project": project, "locale": locale, "reviewer": reviewer}


def target_locales(project):
    """List the exact regional variants included in the translation brief."""
    return ", ".join(PROJECTS[project][1])


def glossary(project, locale):
    """Read the approved glossary reference for one project and locale."""
    return GLOSSARIES.get((project, locale), "no approved glossary")


def qualified_reviewer(project, locale):
    """Match a reviewer certified for both the exact locale and subject."""
    subject, _ = PROJECTS[project]
    return {"reviewer": REVIEWERS[subject, locale], "subject": subject}


def delivery_status(project, locale):
    """Read the existing review delivery record, if any."""
    recipient = HANDOFFS.get((project, locale))
    return f"already with {recipient} for review" if recipient else "not handed off"


def handoff(project, locale, reviewer):
    """Transfer one localized package only after its handoff checks pass."""
    subject, targets = PROJECTS[project]
    if locale not in targets:
        return "No handoff: that locale is outside the project brief."
    if REVIEWERS[subject, locale] != reviewer:
        return f"No handoff: {reviewer} is not qualified for {locale} {subject}."
    glossary_ref = GLOSSARIES.get((project, locale))
    if glossary_ref is None:
        return f"No handoff: {project} has no approved {locale} glossary."
    if (project, locale) in HANDOFFS:
        return f"{project} ({locale}) is already with {reviewer}; no duplicate handoff."
    return (
        f"Handed off {project} ({locale}) to {reviewer} for review with {glossary_ref}."
    )


PROJECT = Parameter(("project", "job_name", "translation_job"))
LOCALE = Parameter(("locale", "target_code", "regional_variant"))
REVIEWER = Parameter(("reviewer", "recipient", "linguist"))

SCHEMA = Schema(
    id="translation_project_handoff",
    tools=(
        Tool(
            "targets",
            ("list_translation_targets", "read_target_locales", "get_brief_languages"),
            (
                "List regional target locales in a translation brief.",
                "Read which language variants the project covers.",
            ),
            (PROJECT,),
        ),
        Tool(
            "glossary",
            (
                "find_approved_glossary",
                "lookup_term_sheet",
                "read_terminology_reference",
            ),
            (
                "Find the approved glossary revision for a project and locale.",
                "Read the localized term sheet reference, if approved.",
            ),
            (PROJECT, LOCALE),
        ),
        Tool(
            "reviewer",
            (
                "match_locale_reviewer",
                "find_qualified_linguist",
                "lookup_review_specialist",
            ),
            (
                "Find a reviewer with locale and subject qualifications.",
                "Match the project's subject and regional variant to a qualified reviewer.",
            ),
            (PROJECT, LOCALE),
        ),
        Tool(
            "handoff",
            (
                "handoff_translation_package",
                "send_locale_for_review",
                "transfer_localized_copy",
            ),
            (
                "Send one localized package and its approved glossary to a named reviewer.",
                "Transfer the specified locale to its qualified reviewer after checking the glossary.",
            ),
            (PROJECT, LOCALE, REVIEWER),
        ),
        Tool(
            "delivery",
            (
                "read_review_delivery",
                "lookup_handoff_receipt",
                "get_locale_transfer_status",
            ),
            (
                "Read the existing review delivery record without sending anything.",
                "Check if the locale package has already reached its reviewer.",
            ),
            (PROJECT, LOCALE),
        ),
    ),
    tasks=(
        Task(
            "regional_variants",
            (
                (
                    User(
                        (
                            "Which locales are in the translation brief for {project}?",
                            "For {project}, what regional language versions are we actually making?",
                            "I need the target locale codes from the {project} brief.",
                        )
                    ),
                    Call("targets", project="{project}"),
                    Assistant(("{project} targets {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "approved_terms",
            (
                (
                    User(
                        (
                            "Which glossary should the {locale} team use for {project}?",
                            "For {project} in {locale}, is there an approved term sheet? Give me its reference if so.",
                            "I need the current terminology reference for {project} ({locale}), not a reviewer.",
                        )
                    ),
                    Call("glossary", project="{project}", locale="{locale}"),
                    Assistant(
                        ("Approved terminology for {project} ({locale}): {result}.",)
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "reviewer_lookup",
            (
                (
                    User(
                        (
                            "Who can review the {locale} version of {project}? Just give me the name.",
                            "For {project} in {locale}, find someone qualified in both the locale and subject. Don't send the work.",
                            "I need a review contact for the {locale} edition of {project}; no transfer yet.",
                        )
                    ),
                    Call("reviewer", project="{project}", locale="{locale}"),
                    Assistant(
                        (
                            "{result.reviewer} is qualified for {locale} and {result.subject}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "handoff_to_named_reviewer",
            (
                (
                    User(
                        (
                            "Please send {project} ({locale}) to {reviewer} for review.",
                            "Hand the {locale} package for {project} over to {reviewer} if it clears the handoff checks.",
                            "Go ahead and route the {locale} edition of {project} to {reviewer}, not to another reviewer.",
                        )
                    ),
                    Call(
                        "handoff",
                        project="{project}",
                        locale="{locale}",
                        reviewer="{reviewer}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "delivery_check",
            (
                (
                    User(
                        (
                            "Has the {locale} version of {project} gone to its reviewer yet? Don't send it again.",
                            "For {project} in {locale}, check whether the package already changed hands.",
                            "I need the existing delivery status for {project} ({locale}), not a new transfer.",
                        )
                    ),
                    Call("delivery", project="{project}", locale="{locale}"),
                    Assistant(("{project} ({locale}): {result}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "handoff_after_confirmation",
            (
                (
                    User(
                        (
                            "Who would be qualified to review {project} in {locale}?",
                            "Find me a reviewer for the {locale} package of {project}, but hold off sending it.",
                            "Before I authorize anything, tell me who can review {project} ({locale}).",
                        )
                    ),
                    Call(
                        "reviewer",
                        save_as="match",
                        project="{project}",
                        locale="{locale}",
                    ),
                    Assistant(
                        (
                            "{match.reviewer} is qualified for {locale} {match.subject}. I haven't sent it.",
                        )
                    ),
                    User(
                        (
                            "Thanks. Please send that package to them now.",
                            "Go ahead with that reviewer for the version we just discussed.",
                            "Yes, hand that edition over to the person you found.",
                        )
                    ),
                    Call(
                        "handoff",
                        project="{project}",
                        locale="{locale}",
                        reviewer="{match.reviewer}",
                    ),
                    Assistant(("{result}",)),
                ),
            ),
            cases,
        ),
        Task(
            "missing_handoff_locale",
            (
                (
                    User(
                        (
                            "Please get the localized package for {project} over to a reviewer.",
                            "Can you send the translated edition of {project} for review? I haven't specified the locale.",
                            "Hand off a translated version of {project} for review, but don't guess which edition.",
                        )
                    ),
                    Call("targets", project="{project}"),
                    Assistant(
                        (
                            "{project} has two editions: {result}. Which one should I hand off? Nothing was sent.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
)

SIMULATIONS = {
    "targets": (direct_case, target_locales),
    "glossary": (direct_case, glossary),
    "reviewer": (direct_case, qualified_reviewer),
    "handoff": (direct_case, handoff),
    "delivery": (direct_case, delivery_status),
}
