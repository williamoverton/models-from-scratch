"""Connect a printed correction to an original claim without changing the scan."""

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


OUTCOMES = ("verified", "wrong_article", "wrong_proof_article", "different_wording")
CASES_PER_OUTCOME = 200


def _catalog():
    rng = Random(73189)
    refs = iter(rng.sample(range(1000, 99999), 5 * len(OUTCOMES) * CASES_PER_OUTCOME))
    issues, notices, logs, mastheads = {}, {}, {}, {}
    for outcome in OUTCOMES * CASES_PER_OUTCOME:
        issue, notice, log, article, neighbor = (f"{p}-{next(refs)}" for p in "INLAA")
        printed_on = date(
            rng.randint(1870, 1940), rng.randint(1, 12), rng.randint(1, 28)
        )
        corrected_on = printed_on + timedelta(days=rng.choice((1, 2, 7, 14)))
        subject, values = rng.choice(
            (
                ("Bridge opened", ("on Tuesday", "on Thursday", "on Sunday")),
                ("Relief fund collected", ("£21", "£27", "£29")),
                ("Market starts", ("at nine", "at ten", "at eleven")),
                ("School enrolled", ("23 pupils", "32 pupils", "38 pupils")),
                ("Ferry leaves", ("at dawn", "at noon", "at dusk")),
                ("Polling closes", ("at six", "at seven", "at eight")),
                ("Water main serves", ("14 homes", "18 homes", "24 homes")),
                (
                    "Council meets",
                    ("in the town hall", "in the library", "in the schoolroom"),
                ),
                ("Post office reopens", ("on Monday", "on Wednesday", "on Friday")),
                ("Station platform measures", ("80 feet", "95 feet", "110 feet")),
            )
        )
        old, corrected, variant = (
            f"{subject} {value}" for value in rng.sample(values, 3)
        )
        target = neighbor if outcome == "wrong_article" else article
        if outcome == "wrong_article":
            proof_target, checked = rng.choice(
                ((article, corrected), (article, variant), (neighbor, corrected))
            )
        else:
            proof_target = neighbor if outcome == "wrong_proof_article" else article
            checked = variant if outcome == "different_wording" else corrected
        page = str(rng.randint(2, 8))
        issues[issue] = {
            "date": str(printed_on),
            "page": page,
            "article": article,
            "claim": old,
            "notice": notice,
            "log": log,
        }
        mastheads[issue] = {
            "paper": rng.choice(
                (
                    "The Northwick Courier",
                    "The Vale Gazette",
                    "The Dockside Times",
                    "The Milltown Herald",
                )
            ),
            "edition": rng.choice(("morning", "evening", "county")),
            "date": str(printed_on),
        }
        notices[notice] = {
            "date": str(corrected_on),
            "target": target,
            "claim": corrected,
        }
        logs[log] = {"target": proof_target, "claim": checked}
    return issues, notices, logs, mastheads


ISSUES, NOTICES, LOGS, MASTHEADS = _catalog()


def _issue(issue):
    return ISSUES[issue]


def _notice(notice):
    return NOTICES[notice]


def _log(log):
    return LOGS[log]


def _masthead(issue):
    return MASTHEADS[issue]


def _outcome(issue):
    original = ISSUES[issue]
    notice = NOTICES[original["notice"]]
    log = LOGS[original["log"]]
    if notice["target"] != original["article"]:
        return "wrong_article"
    if log["target"] != original["article"]:
        return "wrong_proof_article"
    return "verified" if notice["claim"] == log["claim"] else "different_wording"


def _annotate(issue, notice, log):
    original = ISSUES[issue]
    if (notice, log) != (original["notice"], original["log"]) or _outcome(
        issue
    ) != "verified":
        return {"status": "no note filed"}
    return {"status": "note filed; scan unchanged"}


def _cases(rng, count, *, outcome=None):
    pool = tuple(
        issue for issue in ISSUES if outcome is None or _outcome(issue) == outcome
    )
    for issue in rng.sample(pool, k=count):
        original = ISSUES[issue]
        yield {"issue": issue, "notice": original["notice"], "log": original["log"]}


ISSUE = Parameter(("issue", "scan_ref"))
NOTICE = Parameter(("notice", "erratum_ref"))
LOG = Parameter(("log", "desk_ref"))
READ = Call("issue", issue="{issue}", save_as="original")
FILE = User(
    (
        "On {issue}, add a separate correction note only if the printed notice and proof log agree on the original article and replacement claim. Keep the scan intact.",
        "Please annotate {issue} without touching its scan. The printed correction and proof log must both match the article and agree on the corrected wording.",
        "For {issue}, keep the issue as printed. File a correction note only with the same article and corrected claim confirmed by the notice and proof log.",
    )
)


def _file_task(outcome):
    trace = (FILE, READ, Call("notice", notice="{original.notice}", save_as="erratum"))
    if outcome == "wrong_article":
        trace += (
            Assistant(
                (
                    "The notice names {erratum.target}, not this article ({original.article}). I left the scan and notes unchanged.",
                )
            ),
        )
    else:
        trace += (Call("log", log="{original.log}", save_as="proof"),)
        if outcome == "verified":
            trace += (
                Call(
                    "annotate",
                    issue="{issue}",
                    notice="{original.notice}",
                    log="{original.log}",
                ),
                Assistant(
                    (
                        "{original.date}, p. {original.page}, printed ‘{original.claim}’. Notice {original.notice} ({erratum.date}) gives ‘{erratum.claim}’, confirmed by log {original.log}. Archive: {result.status}.",
                    )
                ),
            )
        elif outcome == "wrong_proof_article":
            trace += (
                Assistant(
                    (
                        "Both sources use the same wording, but the notice names {original.article} and the proof log names {proof.target}. No note filed; the scan is unchanged.",
                    )
                ),
            )
        else:
            trace += (
                Assistant(
                    (
                        "The notice says ‘{erratum.claim}’; the proof log says ‘{proof.claim}’. No correction note filed; the scan is unchanged.",
                    )
                ),
            )
    return Task(f"file_{outcome}", (trace,), partial(_cases, outcome=outcome))


SCHEMA = Schema(
    id="local_history_newspaper_issue_correction_chain",
    offer_all_tools=True,
    tools=(
        Tool(
            "issue",
            ("read_original_issue", "inspect_issue_scan"),
            (
                "Read the original claim and linked source refs.",
                "Show issue date, article, text and correction references.",
            ),
            (ISSUE,),
        ),
        Tool(
            "notice",
            ("read_printed_correction", "inspect_erratum"),
            (
                "Read the printed notice's target and wording.",
                "Get the published correction, date and cited article.",
            ),
            (NOTICE,),
        ),
        Tool(
            "log",
            ("read_proof_log", "get_desk_correction"),
            (
                "Read the desk's independently logged correction.",
                "Get the article and replacement recorded in the proof log.",
            ),
            (LOG,),
        ),
        Tool(
            "masthead",
            ("read_issue_masthead", "get_paper_edition"),
            (
                "Read the newspaper title and edition as printed.",
                "Get the issue's masthead and publication date.",
            ),
            (ISSUE,),
        ),
        Tool(
            "annotate",
            ("file_correction_note", "attach_erratum_link"),
            (
                "File a separate note from an agreed notice and log; preserve the scan.",
                "Attach the corroborated correction to the index, not the issue image.",
            ),
            (ISSUE, NOTICE, LOG),
        ),
    ),
    tasks=(
        *(_file_task(outcome) for outcome in OUTCOMES),
        Task(
            "as_printed",
            (
                (
                    User(
                        (
                            "What claim was originally printed on {issue}, before any corrections?",
                            "Read the original scan of {issue}; I need its own wording, not an erratum.",
                            "For {issue}, quote the claim as published and give the date and page.",
                        )
                    ),
                    READ,
                    Assistant(
                        (
                            "{original.date}, p. {original.page}: ‘{original.claim}’ as printed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_notice",
            (
                (
                    User(
                        (
                            "What does printed notice {notice} actually say? Don't attach it anywhere.",
                            "Read erratum {notice} and tell me which article it names and what wording it gives.",
                            "I need the date, article and wording of {notice} itself, without checking the proof log.",
                        )
                    ),
                    Call("notice", notice="{notice}"),
                    Assistant(
                        (
                            "Notice {notice} ({result.date}) names {result.target} and says ‘{result.claim}’.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "desk_record",
            (
                (
                    User(
                        (
                            "Read proof log {log} for the article and replacement claim.",
                            "What correction did the desk itself record in {log}?",
                            "I only need the proof log's target and wording from {log}, not the printed notice.",
                        )
                    ),
                    Call("log", log="{log}"),
                    Assistant(
                        (
                            "The proof log names {result.target} and records ‘{result.claim}’.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "edition_identity",
            (
                (
                    User(
                        (
                            "Which paper and edition is {issue}? No correction work yet.",
                            "Check the title on the masthead for {issue}, along with the edition and date.",
                            "I haven't decided which issue to annotate. For {issue}, read the printed paper name, date and edition.",
                        )
                    ),
                    Call("masthead", issue="{issue}"),
                    Assistant(
                        ("{result.paper}, {result.edition} edition, {result.date}.",)
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "issue": (direct_case, _issue),
    "notice": (direct_case, _notice),
    "log": (direct_case, _log),
    "masthead": (direct_case, _masthead),
    "annotate": (direct_case, _annotate),
}
