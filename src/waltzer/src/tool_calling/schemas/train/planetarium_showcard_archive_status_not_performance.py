"""Separate paper archive status from corroborated past performance status."""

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


TITLES = ("Dark Skies", "Lunar Drift", "Winter Lights", "Meteor Watch", "Solar Winds")
STATES = ("performed", "cancelled")


def _archive():
    rng = Random(733412)
    cards, log, witnesses = {}, {}, {}
    numbers = iter(rng.sample(range(1000, 9999), 1600))
    for _ in range(400):
        card, session, witness, other = (
            f"C{next(numbers)}",
            f"S{next(numbers)}",
            f"W{next(numbers)}",
            f"S{next(numbers)}",
        )
        archive_status = rng.choice(("withdrawn", "withdrawn", "retained"))
        reason = rng.choice(
            ("duplicate copy", "ink transfer", "mount failure")
            if archive_status == "withdrawn"
            else ("reference copy", "display specimen", "intact original")
        )
        month, day = rng.randrange(1, 13), rng.randrange(1, 25)
        show_line = f"{rng.choice(TITLES)}, {month:02d}-{day:02d}, {rng.choice(('14:30', '18:00', '20:15'))}"
        primary, alternative = rng.sample(STATES, 2)
        defect = rng.choice(("none", "none", "conflict", "missing", "other session"))
        cards[card] = {
            "status": archive_status,
            "filed": f"{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}",
            "session": session,
            "reason": reason,
            "print": show_line,
        }
        log[session] = {"outcome": primary, "observer_ref": witness}
        witnesses[witness] = {
            "session": other if defect == "other session" else session,
            "outcome": {"conflict": alternative, "missing": "not logged"}.get(
                defect, primary
            ),
        }
    return cards, log, witnesses


CARDS, LOG, WITNESSES = _archive()


def _read_status(card):
    return {key: CARDS[card][key] for key in ("status", "filed", "session")}


def _read_log(session):
    return LOG[session]


def _read_observer(note):
    return WITNESSES[note]


def _read_reason(card):
    return CARDS[card]["reason"]


def _read_print(card):
    return CARDS[card]["print"]


def _assessment(card):
    session = CARDS[card]["session"]
    primary = LOG[session]
    observer = WITNESSES[primary["observer_ref"]]
    if observer["session"] != session:
        return "other session"
    if observer["outcome"] == "not logged":
        return "missing"
    if primary["outcome"] != observer["outcome"]:
        return "conflict"
    return primary["outcome"]


def _cases(rng, count, assessment=None):
    pool = tuple(
        card for card in CARDS if assessment is None or _assessment(card) == assessment
    )
    for _ in range(count):
        card = rng.choice(pool)
        session = CARDS[card]["session"]
        yield {"card": card, "session": session, "note": LOG[session]["observer_ref"]}


CARD = Parameter(("card", "accession"))
ASSESS = (
    User(
        (
            "For {card}, report the paper archive status and whether the show ran or was cancelled, but rely on both historical show records.",
            "Separate {card}'s shelf status from what happened at the show. Only confirm the outcome if the operator and observer agree for that session.",
            "Was {card} withdrawn, and what happened to the show? Use both past performance records, not the paper status, to decide.",
        )
    ),
    Call("archive", card="{card}", save_as="paper"),
    Call("log", session="{paper.session}", save_as="operator"),
    Call("observer", note="{operator.observer_ref}", save_as="witness"),
)

SCHEMA = Schema(
    id="planetarium_showcard_archive_status_not_performance",
    offer_all_tools=True,
    tools=(
        Tool(
            "archive",
            ("read_card_status", "open_paper_register"),
            (
                "Read the paper archive status and historical session reference.",
                "Look up the disposition of a paper showcard.",
            ),
            (CARD,),
        ),
        Tool(
            "log",
            ("open_operator_log", "read_dome_log"),
            (
                "Read a historical operator entry by session.",
                "Look up a past dome operator report and observer reference.",
            ),
            (Parameter(("session", "show_ref")),),
        ),
        Tool(
            "observer",
            ("read_observer_note", "open_usher_report"),
            (
                "Read the independent historical observer note by reference.",
                "Look up an usher's recorded session and outcome.",
            ),
            (Parameter(("note", "observer_ref")),),
        ),
        Tool(
            "reason",
            ("read_archive_reason", "open_disposition_note"),
            (
                "Read the paper handling reason.",
                "Look up why a card was retained or withdrawn.",
            ),
            (CARD,),
        ),
        Tool(
            "print",
            ("read_printed_program", "transcribe_program_line"),
            (
                "Transcribe the card's printed show line, not an outcome.",
                "Read the advertised program on a paper card.",
            ),
            (CARD,),
        ),
    ),
    tasks=(
        Task(
            "paper_status_only",
            (
                (
                    User(
                        (
                            "What is the paper archive status of {card}? No show history needed.",
                            "Is {card} marked retained or withdrawn in the paper register?",
                            "Read the shelf status and filing date of {card} only.",
                        )
                    ),
                    Call("archive", card="{card}"),
                    Assistant(
                        ("Paper status: {result.status}; filed {result.filed}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "operator_entry_only",
            (
                (
                    User(
                        (
                            "What did the operator log say for historical session {session}?",
                            "Read the dome operator entry for {session}; no archive lookup.",
                            "Give me the outcome as written in the operator log for {session}.",
                        )
                    ),
                    Call("log", session="{session}"),
                    Assistant(("Operator log: {result.outcome}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "observer_entry_only",
            (
                (
                    User(
                        (
                            "Read the independent observer report {note} as filed.",
                            "What session and outcome appear on usher note {note}?",
                            "Copy the session and its status from past observer note {note}.",
                        )
                    ),
                    Call("observer", note="{note}"),
                    Assistant(("Observer note: {result.session}, {result.outcome}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "paper_reason_only",
            (
                (
                    User(
                        (
                            "Why was {card} kept or pulled from the paper archive?",
                            "Look up the archival handling reason for {card}, not the show.",
                            "What reason does the disposition note give for card {card}?",
                        )
                    ),
                    Call("reason", card="{card}"),
                    Assistant(("The paper handling note says: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_line_only",
            (
                (
                    User(
                        (
                            "Copy the advertised program line from {card}; don't infer what happened.",
                            "What title and date or time did {card} advertise?",
                            "Transcribe the show line printed on {card}, not the log.",
                        )
                    ),
                    Call("print", card="{card}"),
                    Assistant(("Printed program: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "show_performed",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "The card is {paper.status}. Both historical records say the show took place.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="performed"),
        ),
        Task(
            "show_cancelled",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "The card is {paper.status}. Both historical records mark the show cancelled.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="cancelled"),
        ),
        Task(
            "show_record_conflict",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "The card is {paper.status}. The operator says {operator.outcome}; the observer says {witness.outcome}. The show outcome is unconfirmed.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="conflict"),
        ),
        Task(
            "show_observation_missing",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "The card is {paper.status}. The operator says {operator.outcome}, but there's no observer outcome to confirm it.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="missing"),
        ),
        Task(
            "show_session_mismatch",
            (
                ASSESS
                + (
                    Assistant(
                        (
                            "The card is {paper.status}. The observer covers {witness.session}, not {paper.session}, so the show outcome is unconfirmed.",
                        )
                    ),
                ),
            ),
            partial(_cases, assessment="other session"),
        ),
    ),
)

SIMULATIONS = {
    "archive": (direct_case, _read_status),
    "log": (direct_case, _read_log),
    "observer": (direct_case, _read_observer),
    "reason": (direct_case, _read_reason),
    "print": (direct_case, _read_print),
}
