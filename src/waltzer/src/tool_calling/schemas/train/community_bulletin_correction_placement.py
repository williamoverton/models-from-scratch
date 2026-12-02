"""Replace an unsent correction draft; append notices to published bulletins."""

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


LINES = (
    "Use the east gate on Saturday.",
    "The seed swap ends at noon.",
    "The repair cafe is in Room 3.",
    "Bring returns to the side desk.",
    "The garden tour starts at 11.",
)


def _placement(bulletin):
    rng = Random(f"bulletin/placement/{bulletin}")
    return {
        "state": rng.choice(("unsent", "published")),
        "version": f"{rng.randrange(100, 999)}",
    }


def _replace(bulletin, line, version):
    current = _placement(bulletin)
    if current != {"state": "unsent", "version": version}:
        return {"status": "not replaced; an unsent draft at that version is required"}
    return {"status": "draft replaced; not sent", "saved": line}


def _append(bulletin, line, version):
    current = _placement(bulletin)
    if current != {"state": "published", "version": version}:
        return {"status": "not appended; published version did not match"}
    rng = Random(f"bulletin/notice/{bulletin}/{line}/{version}")
    return {
        "status": "notice appended; prior editions unchanged",
        "entry": f"{rng.getrandbits(24):06x}",
    }


def _history(bulletin):
    rng = Random(f"bulletin/archive/{bulletin}")
    if _placement(bulletin)["state"] == "unsent":
        return {"last_entry": "not published"}
    entry = (
        f"Published original; {rng.choice(LINES)}"
        if rng.randrange(3) == 0
        else rng.choice(LINES)
    )
    return {"last_entry": entry}


def _reader_view(bulletin, expected):
    rng = Random(f"bulletin/public-reader/{bulletin}")
    visible = rng.choice((*LINES, "no correction visible"))
    return {
        "visible": visible,
        "check": "matches" if visible == expected else "differs",
    }


def _cases(rng, count, *, state=None):
    while count:
        bulletin = f"{rng.getrandbits(36):09x}"
        if state is not None and _placement(bulletin)["state"] != state:
            continue
        yield {"bulletin": bulletin, "line": rng.choice(LINES)}
        count -= 1


BULLETIN = Parameter(("bulletin", "edition_id"))
LINE = Parameter(("line", "correction_text"))
VERSION = Parameter(("version", "placement_version"))

PLACE = User(
    (
        'Approved correction for {bulletin}: "{line}" Replace the unsent correction draft, or append a notice if the bulletin is already public.',
        'Put "{line}" in bulletin {bulletin}. Update the correction draft if unsent; if published, add a separate notice and preserve the original.',
        'You can apply this to {bulletin}: "{line}" Use its correction draft if still unsent. Otherwise append a public correction only.',
    )
)
PREVIEW = User(
    (
        "We may need to correct {bulletin}. Check if it is still unsent, but don't apply anything.",
        "Could a correction still go into the unsent draft for {bulletin}? Check placement only.",
        "Look up {bulletin} so I know whether it has gone public. No correction is approved yet.",
    )
)
HISTORY = User(
    (
        "What is the latest entry in bulletin {bulletin}'s publication history?",
        "Look in the edition archive for {bulletin}; tell me its last entry, not the current draft.",
        "For {bulletin}, show the most recent archived publication entry. Don't edit it.",
    )
)
VERIFY = User(
    (
        'The desk expects readers of {bulletin} to see "{line}" Does the public view show that exact notice?',
        'Check the reader-facing correction for {bulletin} against this line: "{line}"',
        'Desk copy for {bulletin} is "{line}" Compare that with what the public page actually displays.',
    )
)

SCHEMA = Schema(
    id="community_bulletin_correction_placement",
    tools=(
        Tool(
            "placement",
            ("read_bulletin_placement", "get_edition_state"),
            (
                "Read unsent versus published status and its version.",
                "Get the correction placement state and edit guard.",
            ),
            (BULLETIN,),
        ),
        Tool(
            "replace",
            ("replace_correction_draft", "edit_unsent_notice"),
            (
                "Replace correction text in an unsent draft only.",
                "Save a new unsent correction at the matching version.",
            ),
            (BULLETIN, LINE, VERSION),
        ),
        Tool(
            "append",
            ("append_public_correction", "add_bulletin_erratum"),
            (
                "Publish a new correction entry without overwriting history.",
                "Append a notice to the matching published edition.",
            ),
            (BULLETIN, LINE, VERSION),
        ),
        Tool(
            "history",
            ("read_publication_archive", "get_latest_archive_entry"),
            (
                "Read the most recent archived entry for an edition.",
                "Look up the append-only publication history.",
            ),
            (BULLETIN,),
        ),
        Tool(
            "verify",
            ("compare_reader_notice", "verify_public_correction"),
            (
                "Compare actual public correction text with an expected line.",
                "Check a desk expectation against the reader-facing edition.",
            ),
            (BULLETIN, Parameter(("expected", "expected_notice"))),
        ),
    ),
    tasks=(
        Task(
            "replace_unsent",
            (
                (
                    PLACE,
                    Call("placement", save_as="state", bulletin="{bulletin}"),
                    Call(
                        "replace",
                        bulletin="{bulletin}",
                        line="{line}",
                        version="{state.version}",
                    ),
                    Assistant(("{result.status}. Nothing was published.",)),
                ),
            ),
            partial(_cases, state="unsent"),
        ),
        Task(
            "append_published",
            (
                (
                    PLACE,
                    Call("placement", save_as="state", bulletin="{bulletin}"),
                    Call(
                        "append",
                        bulletin="{bulletin}",
                        line="{line}",
                        version="{state.version}",
                    ),
                    Assistant(("Correction entry {result.entry}: {result.status}.",)),
                ),
            ),
            partial(_cases, state="published"),
        ),
        Task(
            "check_placement_only",
            (
                (
                    PREVIEW,
                    Call("placement", bulletin="{bulletin}"),
                    Assistant(
                        ("The bulletin is {result.state}. I haven't changed anything.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_archive",
            (
                (
                    HISTORY,
                    Call("history", bulletin="{bulletin}"),
                    Assistant(("Latest archive entry: {result.last_entry}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_public_notice",
            (
                (
                    VERIFY,
                    Call("verify", bulletin="{bulletin}", expected="{line}"),
                    Assistant(
                        (
                            "Reader view: '{result.visible}' — {result.check} against the desk text.",
                        )
                    ),
                ),
            ),
            partial(_cases, state="published"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "placement": (direct_case, _placement),
    "replace": (direct_case, _replace),
    "append": (direct_case, _append),
    "history": (direct_case, _history),
    "verify": (direct_case, _reader_view),
}
