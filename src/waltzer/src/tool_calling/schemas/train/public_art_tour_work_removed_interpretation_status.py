"""Retire outdated display directions without erasing historical interpretation."""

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


_PROFILES = ("ready", "temporary", "present", "unobserved", "different_work", "closed")
_PLACES = (
    "canal bend",
    "market steps",
    "west arcade",
    "ferry landing",
    "mill courtyard",
    "library terrace",
)
_TITLES = (
    "Low Water",
    "Held Light",
    "Open Lintel",
    "Blue Measure",
    "After the Bell",
    "Wind Line",
)
_HISTORY = (
    "The fins trace the rise and fall of the old lock gates.",
    "The exposed seams echo the nearby shipyard sheds.",
    "The guide connects the gaps to lanes erased by the market extension.",
    "The polished edge follows the shadow cast by the station clock.",
    "The angle of the panel repeats the roofline of the old ticket office.",
)


def _records():
    rng = Random(81137)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * len(profiles)))
    for profile in profiles:
        stop, work, inspection, note, other = (f"{next(refs):05X}" for _ in range(5))
        place = rng.choice(_PLACES)
        notice = {
            "work": work,
            "survey": inspection,
            "directions": "closed" if profile == "closed" else "active",
        }
        inventory = {
            "status": "out on loan" if profile == "temporary" else "permanently removed"
        }
        survey = {
            "work": other if profile == "different_work" else work,
            "site": place,
            "finding": {"present": "present", "unobserved": "access blocked"}.get(
                profile, "absent"
            ),
        }
        history = {
            "title": rng.choice(_TITLES),
            "former_site": place,
            "interpretation": rng.choice(_HISTORY),
        }
        yield stop, (notice, inventory, survey, note, history)


_STOPS = dict(_records())
_REGISTER = {notice["work"]: inventory for notice, inventory, *_ in _STOPS.values()}
_SURVEYS = {notice["survey"]: survey for notice, _, survey, _, _ in _STOPS.values()}
_HISTORY_NOTES = {note: history for _, _, _, note, history in _STOPS.values()}


def _notice(stop):
    return _STOPS[stop][0]


def _registry(work):
    return _REGISTER[work]


def _inspect(survey):
    return _SURVEYS[survey]


def _historical(note):
    return _HISTORY_NOTES[note]


def _outcome(notice, inventory, survey):
    if notice["directions"] != "active":
        return "closed"
    if inventory["status"] != "permanently removed":
        return "temporary"
    if notice["work"] != survey["work"]:
        return "different_work"
    return {"absent": "ready", "present": "present", "access blocked": "unobserved"}[
        survey["finding"]
    ]


def _retire(stop, survey):
    notice = _notice(stop)
    if (
        survey != notice["survey"]
        or _outcome(notice, _registry(notice["work"]), _inspect(survey)) != "ready"
    ):
        return {"status": "refused"}
    return {"status": "directions retired"}


def _cases(rng, count, *, branch=None):
    eligible = [
        {"stop": stop, "work": notice["work"], "survey": notice["survey"], "note": note}
        for stop, (notice, inventory, survey, note, _) in _STOPS.items()
        if branch is None or _outcome(notice, inventory, survey) == branch
    ]
    return rng.sample(eligible, count)


STOP = Parameter(("stop", "tour_stop"))
WORK = Parameter(("work", "artwork"))
SURVEY = Parameter(("survey", "field_report"))
NOTE = Parameter(("note", "archive_entry"))
NOTICE_CALL = Call("notice", stop="{stop}", save_as="notice")
REVIEW = User(
    (
        "Retire the active directions for {stop} only if the installation register says permanently removed and its linked site survey finds that same work absent. Keep the historical interpretation.",
        "For {stop}, close any active display directions only when the register records permanent removal and the linked field report confirms that work isn't there. Don't edit the archive.",
        "On stop {stop}, turn off active directions if the work was permanently removed per the register and the linked survey confirms its absence for that work. Leave the historical text as it is.",
    )
)
_REPLIES = {
    "closed": "The directions on {stop} were already closed. I changed nothing.",
    "temporary": "Left the directions alone. The register says {register.status}, not permanently removed.",
    "different_work": "No change. The survey covers {inspection.work}, not {notice.work}.",
    "present": "No change. The register says removed, but the survey found the work still at {inspection.site}.",
    "unobserved": "No change. Access to {inspection.site} was blocked, so the survey couldn't confirm absence.",
    "ready": "Retired the directions for {stop}. The register and the survey at {inspection.site} support removal. The historical interpretation was left intact.",
}


def _review(branch):
    steps = (REVIEW, NOTICE_CALL)
    if branch != "closed":
        steps += (Call("registry", work="{notice.work}", save_as="register"),)
    if branch not in ("closed", "temporary"):
        steps += (Call("inspect", survey="{notice.survey}", save_as="inspection"),)
    if branch == "ready":
        steps += (Call("retire", stop="{stop}", survey="{notice.survey}"),)
    return (*steps, Assistant((_REPLIES[branch],)))


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("notice", _notice),
        ("registry", _registry),
        ("inspect", _inspect),
        ("historical", _historical),
        ("retire", _retire),
    )
}
SCHEMA = Schema(
    id="public_art_tour_work_removed_interpretation_status",
    offer_all_tools=True,
    tools=(
        Tool(
            "notice",
            ("read_display_notice", "tour_stop_directions"),
            (
                "Read the directions flag, work and survey links for a stop.",
                "Show current tour directions metadata.",
            ),
            (STOP,),
        ),
        Tool(
            "registry",
            ("installation_register", "read_installation_status"),
            (
                "Read an artwork's formal installation disposition.",
                "Check the installation register, not a site observation.",
            ),
            (WORK,),
        ),
        Tool(
            "inspect",
            ("read_site_survey", "field_observation"),
            (
                "Read the finding in the named field report.",
                "Get the site, observed work and recorded presence or absence.",
            ),
            (SURVEY,),
        ),
        Tool(
            "historical",
            ("read_historical_interpretation", "archived_stop_commentary"),
            (
                "Read an archived interpretation and its former site.",
                "Retrieve the tour's historical commentary, not current directions.",
            ),
            (NOTE,),
        ),
        Tool(
            "retire",
            ("retire_display_directions", "close_stop_directions"),
            (
                "Close only the live directions, citing the linked confirming survey.",
                "Retire active directions without editing past interpretations.",
            ),
            (STOP, SURVEY),
        ),
    ),
    tasks=(
        *(
            Task(branch, (_review(branch),), partial(_cases, branch=branch))
            for branch in _PROFILES
        ),
        Task(
            "read_directions",
            (
                (
                    User(
                        (
                            "Is the visitor directions notice for stop {stop} active? Just check the notice.",
                            "Look up the directions flag on {stop}. Don't change it or read the archive.",
                            "For {stop}, tell me whether the tour copy still has active directions.",
                        )
                    ),
                    NOTICE_CALL,
                    Assistant(("Directions for {stop}: {notice.directions}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_register",
            (
                (
                    User(
                        (
                            "What disposition is recorded for artwork {work} in the installation register?",
                            "Get the register status on {work}, not the guide's commentary or a site observation.",
                            "Does the installation office list {work} as a loan or permanent removal? Report the register only.",
                        )
                    ),
                    Call("registry", work="{work}"),
                    Assistant(("Installation register for {work}: {result.status}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_observation",
            (
                (
                    User(
                        (
                            "What did the site team actually find in survey {survey}?",
                            "Give me the field finding in {survey}, with the work and place it covers.",
                            "Pull {survey}: I need what was observed there, not the installation register's decision.",
                        )
                    ),
                    Call("inspect", survey="{survey}"),
                    Assistant(
                        (
                            "Site survey at {result.site}, work {result.work}: {result.finding}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_past_interpretation",
            (
                (
                    User(
                        (
                            "Pull the historical tour text {note}. I'm not asking whether the work is still there.",
                            "What does archive entry {note} say about the work at its former site?",
                            "For {note}, give me the saved interpretation, title and former location, not live directions.",
                        )
                    ),
                    Call("historical", note="{note}"),
                    Assistant(
                        (
                            "Historical note: {result.title}, formerly at {result.former_site}. {result.interpretation}",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
