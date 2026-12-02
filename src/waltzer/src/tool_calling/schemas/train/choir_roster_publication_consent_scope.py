"""Draft a fictional concert programme from explicit, unwithdrawn print consent."""

from datetime import date, timedelta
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

OUTCOMES = (
    "one_name",
    "two_names",
    "not_explicit",
    "other_event",
    "other_medium",
    "withdrawn",
)
SINGERS = (
    "Cori Vellin",
    "Ava Dresk",
    "Bryn Ellor",
    "Fenn Arven",
    "Paz Nerren",
    "Rumi Kellen",
    "Oli Ferlow",
    "Eli Yaren",
    "Tal Merrow",
    "Wynn Keven",
    "Sam Belnor",
    "Quin Dalen",
    "Joss Arrel",
    "Emi Varrel",
)
TITLES = (
    "Lantern Voices",
    "Moss and Moon",
    "Harbour Echoes",
    "Choral Almanac",
    "Paper Stars",
    "Cedar Refrain",
    "Chimes at Dusk",
    "Blue Orchard",
    "Songs for Rain",
    "Glass and Reed",
)
PRINT = "print"


def _catalog():
    rng = Random(70531)
    outcomes = list(OUTCOMES) * 196
    rng.shuffle(outcomes)
    events, casts, grants, withdrawals = {}, {}, {}, {}
    ids = rng.sample(range(10000, 99999), len(outcomes) * 5)
    days = rng.sample(range(2200), len(outcomes))
    for i, outcome in enumerate(outcomes):
        event, other_event, cast_ref, forms_ref, withdrawal_ref = (
            f"P{n}" for n in ids[5 * i : 5 * i + 5]
        )
        first, second, third, outsider = rng.sample(SINGERS, 4)
        names = [first, second, third]
        rng.shuffle(names)
        title = rng.choice(TITLES)
        day = date(2027, 1, 1) + timedelta(days=days[i])
        events[event] = (title, day, cast_ref, forms_ref, withdrawal_ref)
        casts[cast_ref] = names
        near = [
            (other_event, PRINT),
            (event, rng.choice(("web", "social"))),
            ("all events", PRINT),
        ]
        forms = []
        revoked = []
        if outcome == "one_name":
            forms.append((first, event, PRINT))
            if rng.choice((True, False)):
                forms.append((second, event, PRINT))
                revoked.append(second)
            else:
                forms.append((second, *rng.choice(near)))
        elif outcome == "two_names":
            forms.extend(((first, event, PRINT), (second, event, PRINT)))
        elif outcome == "withdrawn":
            forms.append((first, event, PRINT))
            revoked.append(first)
            if rng.choice((True, False)):
                forms.append((second, event, PRINT))
                revoked.append(second)
        elif outcome == "other_event":
            forms.append((first, other_event, PRINT))
        elif outcome == "other_medium":
            forms.append((first, event, rng.choice(("web", "social"))))
        if outcome not in ("other_medium", "not_explicit"):
            forms.append(
                (third, "all events", PRINT)
                if outcome == "other_event"
                else (third, *rng.choice(near))
            )
        elif rng.choice((True, False)):
            forms.append((third, "all events", PRINT))
        if rng.choice((True, False)):
            forms.append((outsider, event, PRINT))
        rng.shuffle(forms)
        rng.shuffle(revoked)
        grants[forms_ref] = forms
        withdrawals[withdrawal_ref] = revoked
    return events, casts, grants, withdrawals


EVENTS, CASTS, GRANTS, WITHDRAWALS = _catalog()


def _event(event):
    title, day, cast, forms, withdrawals = EVENTS[event]
    return {
        "title": title,
        "day": str(day),
        "cast": cast,
        "forms": forms,
        "withdrawals": withdrawals,
    }


def _cast(cast):
    return {"internal_cast": "; ".join(CASTS[cast])}


def _grants(forms):
    return {
        "signed_scopes": "; ".join(
            f"{name}: {scope}, {medium}" for name, scope, medium in GRANTS[forms]
        )
        or "none"
    }


def _withdrawals(withdrawals):
    return {"print_withdrawals": "; ".join(WITHDRAWALS[withdrawals]) or "none"}


def _candidates(event):
    _, _, cast, forms, _ = EVENTS[event]
    return {
        name
        for name, scope, medium in GRANTS[forms]
        if name in CASTS[cast] and scope == event and medium == PRINT
    }


def _approved(event):
    withdrawal_ref = EVENTS[event][4]
    return sorted(_candidates(event).difference(WITHDRAWALS[withdrawal_ref]))


def _draft(event, names):
    approved = _approved(event)
    if not approved or names != "; ".join(approved):
        return {"status": "blocked"}
    return {"status": "print draft only", "listing": names}


def _outcome(event):
    approved = _approved(event)
    if approved:
        return "one_name" if len(approved) == 1 else "two_names"
    if _candidates(event):
        return "withdrawn"
    _, _, cast, forms, _ = EVENTS[event]
    signed = [
        (scope, medium) for name, scope, medium in GRANTS[forms] if name in CASTS[cast]
    ]
    if any(scope == event and medium != PRINT for scope, medium in signed):
        return "other_medium"
    if any(
        scope not in (event, "all events") and medium == PRINT
        for scope, medium in signed
    ):
        return "other_event"
    return "not_explicit"


def _cases(rng, count, *, outcome=None):
    pool = [event for event in EVENTS if outcome is None or _outcome(event) == outcome]
    for event in rng.sample(pool, count):
        title, day, cast, forms, withdrawals = EVENTS[event]
        yield {
            "event": event,
            "title": title,
            "day": str(day),
            "cast": cast,
            "forms": forms,
            "withdrawals": withdrawals,
            "names": "; ".join(_approved(event)),
        }


PUBLISH = User(
    (
        "Draft the public print programme for {title} ({event}) if any cast members have unwithdrawn permission naming this event and print. Use only those names, alphabetically. Don't publish.",
        "For {event}, {title}, prepare a print listing only of cast members explicitly opted in for this event and medium whose consent still stands. Sort the names; if none qualify don't draft. No publishing.",
        "Can you make a draft print line-up for {title}, {event}? Alphabetize only cast members with current explicit consent for this event in print. Leave publication to me and don't draft an empty list.",
    )
)
EVENT = Call("event", event="{event}", save_as="detail")
CAST = Call("cast", cast="{detail.cast}", save_as="cast_read")
GRANT = Call("grants", forms="{detail.forms}", save_as="grant_read")
CHECK = Call(
    "withdrawals", withdrawals="{detail.withdrawals}", save_as="withdrawal_read"
)
DRAFT = Call("draft", event="{event}", names="{names}")
DRAFTED = Assistant(
    ("{title} — {result.status}: {result.listing}. Nothing was published.",)
)
ENDINGS = {
    "one_name": (CHECK, DRAFT, DRAFTED),
    "two_names": (CHECK, DRAFT, DRAFTED),
    "not_explicit": (
        Assistant(
            (
                "No cast member gave explicit print permission for this concert. Internal participation and general permission don't count. No draft made.",
            )
        ),
    ),
    "other_event": (
        Assistant(
            (
                "The named print consent is for another event. I need print consent for {title} itself; no draft made.",
            )
        ),
    ),
    "other_medium": (
        Assistant(
            (
                "The event's cast consents are for a different medium, not print. I didn't draft a listing.",
            )
        ),
    ),
    "withdrawn": (
        CHECK,
        Assistant(
            (
                "Every cast member who opted in to print for this concert withdrew consent. No one was listed and no draft was made.",
            )
        ),
    ),
}
EVENT_ID = Parameter(("event", "concert_ref"))
CAST_ID = Parameter(("cast", "internal_roster_ref"))
FORMS_ID = Parameter(("forms", "consent_log_ref"))
WITHDRAWAL_ID = Parameter(("withdrawals", "opt_out_ref"))
NAMES = Parameter(("names", "listing_names"))

SCHEMA = Schema(
    id="choir_roster_publication_consent_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "event",
            ("read_concert_publication_brief", "lookup_programme_event"),
            (
                "Read event identity and consent source refs.",
                "Find the concert and linked publication records.",
            ),
            (EVENT_ID,),
        ),
        Tool(
            "cast",
            ("read_internal_concert_cast", "inspect_participation_list"),
            (
                "Read participants, not publication consent.",
                "List the names on the internal cast sheet only.",
            ),
            (CAST_ID,),
        ),
        Tool(
            "grants",
            ("read_signed_publication_scopes", "inspect_print_consent_forms"),
            (
                "Read form grants by event and medium.",
                "List each affirmative consent and its scope.",
            ),
            (FORMS_ID,),
        ),
        Tool(
            "withdrawals",
            ("read_print_withdrawals", "check_programme_opt_outs"),
            (
                "Read current print consent withdrawals for this event.",
                "Inspect the separate event print opt-out log.",
            ),
            (WITHDRAWAL_ID,),
        ),
        Tool(
            "draft",
            ("draft_print_programme_names", "preview_concert_listing"),
            (
                "Draft sorted names separated by semicolons; never publish.",
                "Preview the semicolon-separated opted-in cast names for print only.",
            ),
            (EVENT_ID, NAMES),
        ),
    ),
    tasks=(
        *(
            Task(
                f"print_{outcome}",
                ((PUBLISH, EVENT, CAST, GRANT, *ENDINGS[outcome]),),
                partial(_cases, outcome=outcome),
            )
            for outcome in OUTCOMES
        ),
        Task(
            "read_internal_cast",
            (
                (
                    User(
                        (
                            "Read the {day} internal cast from {cast} for rehearsal planning, not public use.",
                            "Who's on {title}'s internal cast sheet {cast} for {day}? Don't draft a programme.",
                            "List the participants on {cast} for {day} as an internal record only.",
                        )
                    ),
                    Call("cast", cast="{cast}"),
                    Assistant(("Internal cast only: {result.internal_cast}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_signed_scopes",
            (
                (
                    User(
                        (
                            "Show what's signed in consent log {forms} for the {day} concert; private audit only.",
                            "For the internal {day} audit, what event and medium does each form in {forms} name?",
                            "Read affirmative scopes in {forms}, filed with {title} for {day}. Don't draft from them.",
                        )
                    ),
                    Call("grants", forms="{forms}"),
                    Assistant(("Private form audit: {result.signed_scopes}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_withdrawal_log",
            (
                (
                    User(
                        (
                            "Read print opt-outs in {withdrawals} for the {day} concert. Don't publish or draft any list.",
                            "What withdrawals are logged in {withdrawals} for {title} on {day}? Internal verification only.",
                            "Show {withdrawals} for {day} as filed; the print opt-out log, not an approved cast list.",
                        )
                    ),
                    Call("withdrawals", withdrawals="{withdrawals}"),
                    Assistant(
                        ("Internal print withdrawals: {result.print_withdrawals}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "event": (direct_case, _event),
    "cast": (direct_case, _cast),
    "grants": (direct_case, _grants),
    "withdrawals": (direct_case, _withdrawals),
    "draft": (direct_case, _draft),
}
