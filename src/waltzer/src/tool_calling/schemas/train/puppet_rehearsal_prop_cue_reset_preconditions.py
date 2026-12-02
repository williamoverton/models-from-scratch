"""Replay paper-prop cue branches and gate a simulated clerical reset."""

from functools import partial
from itertools import product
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
    rng = Random(47201)
    outcomes = (
        list(
            product(
                ("alternate", "standard", "unresolved"),
                ("signed", "declined", "missing"),
            )
        )
        * 110
    )
    rng.shuffle(outcomes)
    refs = iter(rng.sample(range(1100, 9900), 3 * len(outcomes)))
    runs, notes, closeouts = {}, {}, {}
    for branch, status in outcomes:
        run, note, close = (str(next(refs)) for _ in range(3))
        prop = rng.choice(("paper moon", "paper crown", "paper letter", "paper cloud"))
        projected = {
            "alternate": "held",
            "standard": "baseline",
            "unresolved": "unknown",
        }[branch]
        runs[run] = {
            "prop": prop,
            "branch": branch,
            "replay": projected,
            "note": note,
            "closeout": close,
            "prior": rng.choice(("no filing", "withdrawn filing", "superseded filing")),
            "revision": rng.choice(("blue", "gold", "violet")),
        }
        notes[note] = {
            "gate": status,
            "detail": {
                "signed": "release signed",
                "declined": "release refused",
                "missing": "no release on file",
            }[status],
        }
        closeouts[close] = {"logged": rng.choice(("held", "baseline", "not entered"))}
    return runs, notes, closeouts


_RUNS, _NOTES, _CLOSEOUTS = _fixtures()


def _replay(run):
    row = _RUNS[run]
    return {key: row[key] for key in ("prop", "branch", "replay", "note", "closeout")}


def _release(note):
    return _NOTES[note]


def _file(run, note):
    row = _RUNS[run]
    if (
        row["note"] != note
        or _NOTES[note]["gate"] != "signed"
        or row["branch"] == "unresolved"
    ):
        return {"status": "not filed"}
    return {"status": "filed", "record": "baseline"}


def _closeout(closeout):
    return _CLOSEOUTS[closeout]


def _history(run):
    return {key: _RUNS[run][key] for key in ("prior", "revision")}


def _cases(rng, count, *, eligible=None):
    rows = []
    for run, row in _RUNS.items():
        projected = row["replay"]
        logged = _CLOSEOUTS[row["closeout"]]["logged"]
        gate = _NOTES[row["note"]]["gate"]
        ready = gate == "signed" and row["branch"] != "unresolved"
        if eligible is not None and eligible != ready:
            continue
        rows.append(
            {
                "run": run,
                "note": row["note"],
                "comparison": "Not verifiable"
                if projected == "unknown" or logged == "not entered"
                else "Match"
                if projected == logged
                else "Mismatch",
            }
        )
    return rng.sample(rows, count)


RUN = Parameter(("run", "rehearsal_ref"))
NOTE = Parameter(("note", "release_ref"))
CLOSE = Parameter(("closeout", "desk_entry"))
REPLAY = Call("replay", run="{run}", save_as="cue")
RELEASE = Call("release", note="{cue.note}", save_as="release")
RESET = User(
    (
        "For rehearsal {run}, file the paper cue reset only if the branch is resolved and its desk release is signed.",
        "Please record a reset for run {run}, but leave it alone unless the replay has a known branch and the release is signed.",
        "Run {run}: if the cue branch is settled and the clerk signed the release, file the reset. Otherwise report why not.",
    )
)

SIMULATIONS = {
    "replay": (direct_case, _replay),
    "release": (direct_case, _release),
    "file": (direct_case, _file),
    "closeout": (direct_case, _closeout),
    "history": (direct_case, _history),
}

SCHEMA = Schema(
    id="puppet_rehearsal_prop_cue_reset_preconditions",
    offer_all_tools=True,
    tools=(
        Tool(
            "replay",
            ("read_cue_replay", "replay_paper_cue"),
            (
                "Read a run's documented cue branch and linked refs.",
                "Read branch replay and its reset and closeout links.",
            ),
            (RUN,),
        ),
        Tool(
            "release",
            ("read_reset_release", "lookup_desk_signoff"),
            (
                "Read a release note for reset signoff.",
                "Look up the clerk's decision by release ref.",
            ),
            (NOTE,),
        ),
        Tool(
            "file",
            ("file_cue_reset", "enter_reset_record"),
            (
                "File a clerical baseline reset with its signed release.",
                "Record a baseline reset against an approved run and release.",
            ),
            (RUN, NOTE),
        ),
        Tool(
            "closeout",
            ("read_closeout_log", "lookup_desk_snapshot"),
            (
                "Read the desk's separately logged closeout state.",
                "Retrieve the independent closeout entry.",
            ),
            (CLOSE,),
        ),
        Tool(
            "history",
            ("list_reset_history", "read_prior_filing"),
            (
                "Read the run's prior reset filing and revision.",
                "Look up the earlier clerical filing status.",
            ),
            (RUN,),
        ),
    ),
    tasks=(
        Task(
            "file_if_ready",
            (
                (
                    RESET,
                    REPLAY,
                    RELEASE,
                    Call("file", run="{run}", note="{cue.note}"),
                    Assistant(
                        (
                            "Reset {result.status}: {cue.prop} is recorded as {result.record} for {run}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=True),
        ),
        Task(
            "leave_blocked_reset_alone",
            (
                (
                    RESET,
                    REPLAY,
                    RELEASE,
                    Assistant(
                        (
                            "No reset filed for {run}. Replay branch: {cue.branch}; desk release: {release.detail}.",
                        )
                    ),
                ),
            ),
            partial(_cases, eligible=False),
        ),
        Task(
            "verify_replay_against_desk",
            (
                (
                    User(
                        (
                            "Does the desk's closeout for {run} agree with cue replay? Don't change anything.",
                            "Compare the replay for run {run} with its separately logged closeout.",
                            "Check the closeout against replay for {run}; flag mismatches or missing evidence.",
                        )
                    ),
                    REPLAY,
                    Call("closeout", closeout="{cue.closeout}"),
                    Assistant(
                        (
                            "{comparison}: cue replay shows {cue.replay}; the desk logged {result.logged}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_branch",
            (
                (
                    User(
                        (
                            "Which branch does paper cue replay show for rehearsal {run}?",
                            "For run {run}, give me the documented branch, not a reset.",
                            "Read the recorded cue branch for {run}, including if it's unresolved.",
                        )
                    ),
                    REPLAY,
                    Assistant(
                        ("{cue.prop}: {cue.branch} branch; replay state {cue.replay}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_signoff",
            (
                (
                    User(
                        (
                            "Has the clerk signed reset release {note}?",
                            "Read signoff on paper cue release {note} only.",
                            "What's the release decision on note {note}? Don't file a reset.",
                        )
                    ),
                    Call("release", note="{note}"),
                    Assistant(("Release {note}: {result.detail}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "inspect_prior_filing",
            (
                (
                    User(
                        (
                            "What earlier reset filing is on record for run {run}?",
                            "Check the old reset entry for {run}, not today's cue state.",
                            "Read the previous filing and revision for rehearsal {run}.",
                        )
                    ),
                    Call("history", run="{run}"),
                    Assistant(
                        (
                            "Prior record for {run}: {result.prior} ({result.revision} revision).",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)
