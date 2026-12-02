"""Limit decorative print edition notices to documented original lot copies."""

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


def _archive():
    rng = Random(5093)
    base = date(1968, 1, 1)
    states = [
        (state, base + timedelta(days=offset))
        for state in ("original", "later", "other_lot", "undocumented")
        for offset in rng.sample(range(730), 190)
    ]
    rng.shuffle(states)
    ids = iter(rng.sample(range(1000, 9999), len(states) * 6))
    notices, receipts, rosters, labels, rows = {}, {}, {}, {}, []
    for state, issued in states:
        notice, lot, other_lot, copy, peer_a, peer_b = (
            f"N{next(ids)}" for _ in range(6)
        )
        wording = rng.choice(
            (
                "corrected border caption",
                "second ink setting",
                "hand-trimmed issue",
                "trial tint issue",
                "revised motif label",
            )
        )
        notices[notice] = {"lot": lot, "wording": wording, "issued": issued.isoformat()}
        received = issued - timedelta(days=rng.randint(4, 45))
        originals = [peer_a] if rng.randrange(2) else [peer_a, peer_b]
        if state == "original":
            originals.append(copy)
        rosters[lot] = originals
        for original in originals:
            receipts[original] = {
                "lot": lot,
                "entry": "original intake",
                "date": received.isoformat(),
            }
        if state == "later":
            if rng.randrange(2):
                added = received + timedelta(
                    days=rng.randint(1, (issued - received).days - 1)
                )
            else:
                added = issued + timedelta(days=rng.randint(2, 50))
            receipts[copy] = {
                "lot": lot,
                "entry": "later addition",
                "date": added.isoformat(),
            }
        elif state == "other_lot":
            other_received = received + timedelta(days=rng.randint(-15, 15))
            receipts[copy] = {
                "lot": other_lot,
                "entry": "original intake",
                "date": other_received.isoformat(),
            }
            rosters[other_lot] = [copy]
        labels[copy] = {
            "label": rng.choice(
                ("decorative issue", "edition unstated", "workshop impression")
            )
        }
        rows.append(dict(notice=notice, copy=copy, lot=lot))
    return notices, receipts, rosters, labels, rows


_NOTICES, _RECEIPTS, _ROSTERS, _LABELS, _ROWS = _archive()


def _notice(notice):
    return _NOTICES[notice]


def _receipt(copy):
    return _RECEIPTS.get(copy, {"lot": "not recorded", "entry": "no intake record"})


def _roster(lot):
    return {"originals": ", ".join(_ROSTERS[lot])}


def _label(copy):
    return _LABELS[copy]


def _apply(notice, copy):
    receipt = _receipt(copy)
    if (
        receipt["entry"] != "original intake"
        or receipt["lot"] != _notice(notice)["lot"]
    ):
        raise ValueError("copy must be documented in the notice lot's original intake")
    return {"status": "notice filed"}


def _route(row):
    receipt = _receipt(row["copy"])
    if receipt["entry"] == "no intake record":
        return "undocumented"
    if receipt["lot"] != _notice(row["notice"])["lot"]:
        return "other_lot"
    return "original" if receipt["entry"] == "original intake" else "later"


def _cases(rng, count, *, route=None):
    return rng.sample(
        [row for row in _ROWS if route is None or _route(row) == route], count
    )


APPLY_IF_COVERED = User(
    (
        "Apply edition notice {notice} to decorative paper copy {copy} only if the intake record shows it was an original copy of the notice's lot. Leave later additions alone.",
        "Check {notice} against the intake record for {copy}. File the notice on this copy only if it came in with that lot originally; otherwise tell me why not.",
        "Does {notice} cover {copy}? Apply it only with documented original membership in the notice lot, not just later storage with it. No other copies should change.",
    )
)
NOTICE = Call("notice", notice="{notice}", save_as="edition")
RECEIPT = Call("receipt", copy="{copy}", save_as="intake")


def _coverage(route, reply):
    writes = (
        (Call("apply", notice="{notice}", copy="{copy}"),)
        if route == "original"
        else ()
    )
    return Task(
        route,
        ((APPLY_IF_COVERED, NOTICE, RECEIPT, *writes, Assistant((reply,))),),
        partial(_cases, route=route),
    )


NOTICE_ID = Parameter(("notice", "edition_notice"))
COPY = Parameter(("copy", "paper_print"))
SIMULATIONS = {
    "notice": (direct_case, _notice),
    "receipt": (direct_case, _receipt),
    "roster": (direct_case, _roster),
    "label": (direct_case, _label),
    "apply": (direct_case, _apply),
}
SCHEMA = Schema(
    id="museum_badge_archive_edition_notice_copy_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "notice",
            ("read_edition_notice", "notice_lot_details"),
            (
                "Read an edition notice's wording and exact lot.",
                "Get the lot named by the notice and its edition wording.",
            ),
            (NOTICE_ID,),
        ),
        Tool(
            "receipt",
            ("read_copy_intake", "copy_lot_receipt"),
            (
                "Read a copy's intake lot and whether it was added later.",
                "Get exact copy accession evidence, or report it missing.",
            ),
            (COPY,),
        ),
        Tool(
            "roster",
            ("list_original_lot_copies", "read_intake_roster"),
            (
                "List copy IDs from a lot's original intake.",
                "Get documented initial lot members, excluding later additions.",
            ),
            (Parameter(("lot", "print_lot")),),
        ),
        Tool(
            "label",
            ("read_current_edition_label", "copy_catalog_label"),
            (
                "Read a copy's existing edition label.",
                "Show filed catalog wording without checking intake.",
            ),
            (COPY,),
        ),
        Tool(
            "apply",
            ("file_copy_edition_notice", "apply_notice_to_copy"),
            (
                "Apply a notice to one verified original copy of its lot.",
                "File the exact notice on one documented original lot member.",
            ),
            (NOTICE_ID, COPY),
        ),
    ),
    tasks=(
        _coverage(
            "original",
            "{result.status} on {copy} only: its {intake.date} original intake matches lot {edition.lot}.",
        ),
        _coverage(
            "later",
            "{copy} was added to {edition.lot} on {intake.date}, not at original intake. No notice filed.",
        ),
        _coverage(
            "other_lot",
            "{copy} was received in {intake.lot} on {intake.date}; the notice covers {edition.lot}. No notice filed.",
        ),
        _coverage(
            "undocumented",
            "No intake record for {copy}, so coverage under the {edition.issued} notice for {edition.lot} is unresolved. No notice filed.",
        ),
        Task(
            "notice_text",
            (
                (
                    User(
                        (
                            "What lot and edition wording does notice {notice} specify? Don't apply it anywhere.",
                            "Read the wording and named lot on {notice} for me.",
                            "Show the archival notice {notice} itself, not its application to copies.",
                        )
                    ),
                    NOTICE,
                    Assistant(
                        (
                            "Notice {notice}, issued {edition.issued}, names lot {edition.lot}: {edition.wording}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "copy_intake_only",
            (
                (
                    User(
                        (
                            "Read the original intake evidence for {copy}, including whether it was added later. No label change.",
                            "Which lot is documented for {copy}, and what kind of intake entry is it?",
                            "Get the lot and entry type from {copy}'s accession record; report any missing record.",
                        )
                    ),
                    RECEIPT,
                    Assistant(("Copy {copy}: {intake.entry}; lot {intake.lot}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "lot_roster",
            (
                (
                    User(
                        (
                            "List the original copy IDs recorded for print lot {lot}; omit later additions.",
                            "What copies appear on {lot}'s initial intake roster? Don't file any notices.",
                            "Read just the documented original members of {lot}, not everything stored in its sleeve.",
                        )
                    ),
                    Call("roster", lot="{lot}"),
                    Assistant(("Documented original copies: {result.originals}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "existing_label_only",
            (
                (
                    User(
                        (
                            "What label is currently filed on {copy}? I don't have the edition notice reference yet, so leave it alone.",
                            "Read {copy}'s existing label. Don't infer a new one from its sleeve.",
                            "Show me the filed edition wording for {copy}; I'm not asking for an update.",
                        )
                    ),
                    Call("label", copy="{copy}"),
                    Assistant(("Filed label: {result.label}. No changes made.",)),
                ),
            ),
            _cases,
        ),
    ),
)
