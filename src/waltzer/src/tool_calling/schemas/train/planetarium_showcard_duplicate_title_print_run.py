"""Deduplicate same-title showcards only with print-job evidence."""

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


TITLES = (
    "Winter Sky",
    "Moon Paths",
    "Sky at Sea",
    "Stardust",
    "Night Watch",
    "Red Planet",
)
OUTCOMES = ("match", "separate", "crossref", "unresolved", "conflict")


def _archive():
    rng = Random(307761)
    cards, dockets = {}, {}
    refs = iter(rng.sample(range(1000, 9999), 1600))
    jobs = iter(rng.sample(range(100, 999), 800))
    for _ in range(400):
        left, right, other, packet = (
            f"C{next(refs)}",
            f"C{next(refs)}",
            f"C{next(refs)}",
            f"D{next(refs)}",
        )
        outcome = rng.choice(OUTCOMES)
        job, different = f"J{next(jobs)}", f"J{next(jobs)}"
        title = rng.choice(TITLES)
        first_print, right_print = job, job
        if outcome == "separate":
            right_print = different
        elif outcome == "crossref":
            first_print, right_print = rng.choice(
                (("blank", job), (job, "blank"), ("blank", "blank"))
            )
        elif outcome == "unresolved":
            right_print = "blank"
        right_file = different if outcome in ("separate", "conflict") else job
        indexed_right = other if outcome == "unresolved" else right
        cards[left, right] = {
            "title": title,
            "first_job": first_print,
            "second_job": right_print,
            "docket": packet,
            "art": rng.choice(
                (
                    "matching crescent",
                    "matching star field",
                    "different horizon art",
                    "different border",
                )
            ),
            "stock": rng.choice(
                ("both cream", "both gray", "cream / ivory", "white / blue")
            ),
        }
        dockets[packet] = {
            "first_card": left,
            "first_job": job,
            "second_card": indexed_right,
            "second_job": right_file,
        }
    return cards, dockets


CARDS, DOCKETS = _archive()


def _read_pair(first, second):
    pair = CARDS[first, second]
    return {key: pair[key] for key in ("title", "first_job", "second_job", "docket")}


def _read_docket(docket):
    return DOCKETS[docket]


def _read_art(first, second):
    return CARDS[first, second]["art"]


def _read_stock(first, second):
    return CARDS[first, second]["stock"]


def _classification(first, second):
    pair = CARDS[first, second]
    ledger = DOCKETS[pair["docket"]]
    if (ledger["first_card"], ledger["second_card"]) != (first, second):
        return "unresolved"
    if pair["first_job"] not in ("blank", ledger["first_job"]) or pair[
        "second_job"
    ] not in ("blank", ledger["second_job"]):
        return "conflict"
    if ledger["first_job"] != ledger["second_job"]:
        return "separate"
    return "crossref" if "blank" in (pair["first_job"], pair["second_job"]) else "match"


def _link(first, second, job):
    pair = CARDS[first, second]
    if job != DOCKETS[pair["docket"]]["first_job"] or _classification(
        first, second
    ) not in ("match", "crossref"):
        return "Not linked; the jobs are not corroborated."
    return f"Linked both cards to print job {job} in the paper index."


def _cases(rng, count, outcome=None):
    pool = tuple(
        pair for pair in CARDS if outcome is None or _classification(*pair) == outcome
    )
    for _ in range(count):
        first, second = rng.choice(pool)
        yield {
            "first": first,
            "second": second,
            "docket": CARDS[first, second]["docket"],
        }


PAIR = (Parameter(("first", "left_card")), Parameter(("second", "right_card")))
PAIR_CALL = Call("pair", first="{first}", second="{second}")
COMPARE = (
    User(
        (
            "Check {first} and {second} against the job docket. Link them in the paper index only if it verifies one run; a blank needs an exact card reference.",
            "Deduplicate {first} and {second} only if their print job is corroborated. For a missing number the docket must name that exact card.",
            "Use the printed jobs and docket for {first} / {second}. Link one run only if verified, requiring an exact docket cross-reference for any blank.",
        )
    ),
    Call("pair", first="{first}", second="{second}", save_as="print"),
    Call("docket", docket="{print.docket}", save_as="file"),
)
LINK = Call("link", first="{first}", second="{second}", job="{file.first_job}")

SCHEMA = Schema(
    id="planetarium_showcard_duplicate_title_print_run",
    offer_all_tools=True,
    tools=(
        Tool(
            "pair",
            ("read_job_imprints", "compare_card_imprints"),
            (
                "Read two cards' printed jobs and docket reference.",
                "Transcribe job numbers on a card pair.",
            ),
            PAIR,
        ),
        Tool(
            "docket",
            ("open_press_docket", "read_job_register"),
            (
                "Read independent card-to-job entries in a docket.",
                "Look up exact card references in a press file.",
            ),
            (Parameter(("docket", "file_ref")),),
        ),
        Tool(
            "art",
            ("compare_cover_art", "read_art_survey"),
            (
                "Compare front artwork on two cards.",
                "Read the side-by-side illustration survey.",
            ),
            PAIR,
        ),
        Tool(
            "stock",
            ("compare_paper_stock", "read_stock_survey"),
            (
                "Compare the stock of two cards.",
                "Read the pair's recorded paper colors.",
            ),
            PAIR,
        ),
        Tool(
            "link",
            ("link_print_run", "file_run_equivalence"),
            (
                "Link two cards to a verified print job in the paper index.",
                "File a shared run only after corroboration.",
            ),
            PAIR + (Parameter(("job", "run_number")),),
        ),
    ),
    tasks=(
        Task(
            "raw_job_numbers",
            (
                (
                    User(
                        (
                            "Transcribe the job numbers on {first} and {second}; don't group them.",
                            "What do {first} and {second} print for job number?",
                            "Read the job imprints on {first} / {second}; leave any blank as blank.",
                        )
                    ),
                    PAIR_CALL,
                    Assistant(
                        (
                            "Printed jobs: {first} {result.first_job}; {second} {result.second_job}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "docket_transcription",
            (
                (
                    User(
                        (
                            "Copy the card-to-job entries in docket {docket}.",
                            "Which accessions and jobs does {docket} actually list?",
                            "Read docket {docket} as written; don't link anything.",
                        )
                    ),
                    Call("docket", docket="{docket}"),
                    Assistant(
                        (
                            "{result.first_card}: {result.first_job}; {result.second_card}: {result.second_job}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "cover_comparison",
            (
                (
                    User(
                        (
                            "Compare just the artwork on {first} and {second}.",
                            "What differences in the cover art of {first} and {second} were noted?",
                            "Give me the side-by-side art survey for {first} / {second}, not a job match.",
                        )
                    ),
                    Call("art", first="{first}", second="{second}"),
                    Assistant(("Artwork: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "stock_comparison",
            (
                (
                    User(
                        (
                            "Compare the paper stock of {first} and {second} only.",
                            "What paper colors were recorded on {first} and {second}?",
                            "Read the stock survey for {first} / {second}; don't merge the run records.",
                        )
                    ),
                    Call("stock", first="{first}", second="{second}"),
                    Assistant(("Paper stock: {result}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "printed_match",
            (
                COMPARE
                + (LINK, Assistant(("The imprints and docket match. {result}",))),
            ),
            partial(_cases, outcome="match"),
        ),
        Task(
            "different_runs",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "The docket confirms separate jobs: {file.first_job} and {file.second_job}. No link filed.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="separate"),
        ),
        Task(
            "exact_cross_reference",
            (
                COMPARE
                + (
                    LINK,
                    Assistant(
                        (
                            "The docket names both cards exactly and establishes the missing job data. {result}",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="crossref"),
        ),
        Task(
            "missing_exact_reference",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "No link filed. {second}'s number is blank and the docket cites {file.second_card}, not {second}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="unresolved"),
        ),
        Task(
            "docket_conflict",
            (
                COMPARE
                + (
                    Assistant(
                        (
                            "No link filed: {second} prints {print.second_job}, but the docket says {file.second_job}.",
                        )
                    ),
                ),
            ),
            partial(_cases, outcome="conflict"),
        ),
    ),
)

SIMULATIONS = {
    "pair": (direct_case, _read_pair),
    "docket": (direct_case, _read_docket),
    "art": (direct_case, _read_art),
    "stock": (direct_case, _read_stock),
    "link": (direct_case, _link),
}
