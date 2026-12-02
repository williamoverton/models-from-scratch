"""Choose informational appliance documents by exact effectivity, not recency alone."""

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


MODELS = (
    "Alder-2",
    "Alder-3",
    "Cairn-7",
    "Cairn-8",
    "Flint-5",
    "Flint-6",
    "Nacre-2",
    "Nacre-3",
)
MARKETS = ("CA", "GB", "IE", "NZ")


def _pick(rows, model, market, serial):
    return max(
        (
            row
            for row in rows
            if row[1:3] == (model, market) and row[3] <= serial <= row[4]
        ),
        key=lambda row: row[5],
        default=None,
    )


def _fixtures():
    rng = Random(70931)
    registry, vault, receipts, cases = {}, {}, {}, []
    combinations = list(product(MODELS, MARKETS, range(8)))
    codes = iter(rng.sample(range(10000, 99999), len(combinations) * 7))
    for model, market, _ in combinations:
        account = f"M{next(codes)}"
        receipt = f"{next(codes)}"
        old, current, late, other, correction = (f"D{next(codes)}" for _ in range(5))
        sibling = MODELS[MODELS.index(model) ^ 1]
        foreign = MARKETS[(MARKETS.index(market) + 1) % len(MARKETS)]
        start = rng.randrange(1200, 8000)
        split = start + rng.randrange(12, 29)
        end = split + rng.randrange(5, 23)
        serial = rng.choice((start - 1, start, split - 1, split, end, end + 1))
        edition = rng.randrange(2, 9)
        rows = [
            (old, model, market, start, split - 1, edition - 1),
            (current, model, market, split, end, edition),
            (
                late,
                sibling if rng.getrandbits(1) else model,
                market,
                end + 1,
                end + 15,
                edition + 1,
            ),
            (other, model, foreign, start, end + 15, edition + 2),
        ]
        if rng.getrandbits(1):
            rows.append((correction, model, market, split + 1, end, edition + 3))
        rng.shuffle(rows)
        registry[account] = (model, market, serial, tuple(rows), receipt)
        receipts[receipt] = (account, _pick(rows, model, market, serial))
        # Archived cover metadata is cataloged independently of the searchable index.
        copies = {}
        for ref, badge, region, lo, hi, version in rows:
            observation = rng.choice(
                ("match", "match", "region", "model", "edition", "range", "missing")
            )
            if observation != "missing":
                copies[ref] = (
                    sibling if observation == "model" and badge == model else badge,
                    foreign if observation == "region" and region == market else region,
                    lo - 1 if observation == "range" else lo,
                    hi,
                    version - 1 if observation == "edition" else version,
                )
        vault[account] = copies
        ref, *_, read_revision = rng.choice(rows)
        cases.append(
            {
                "index": account,
                "model": model,
                "market": market,
                "serial": str(serial),
                "edition": str(read_revision),
                "document": ref,
            }
        )
    return registry, vault, receipts, cases


REGISTRY, VAULT, RECEIPTS, FIXTURES = _fixtures()


def _select(index, model, market, serial):
    badge, region, plate, rows, receipt = REGISTRY[index]
    row = _pick(rows, model, market, int(serial))
    return {
        "choice": f"{row[0]} r{row[5]} ({row[3]}–{row[4]})"
        if row
        else "no applicable revision",
        "receipt": receipt
        if (model, market, int(serial)) == (badge, region, plate)
        else "not issued",
    }


def _archive(receipt):
    if receipt not in RECEIPTS:
        return {"check": "No scoped selection receipt; archive scope is unconfirmed."}
    index, row = RECEIPTS[receipt]
    model, market, serial, _, _ = REGISTRY[index]
    copies = VAULT[index]
    if row is None:
        match = _pick(
            ((ref, *cover) for ref, cover in copies.items()), model, market, serial
        )
        return {
            "check": (
                f"Archive lists {match[0]} r{match[5]} for this serial despite the index gap."
                if match
                else "Archive metadata also shows no applicable copy."
            )
        }
    ref, *expected = row
    deposited = copies.get(ref)
    if deposited == tuple(expected):
        return {
            "check": "Archive cover agrees on model, market, serial range and revision."
        }
    if deposited is None:
        return {"check": "No deposited copy; the selection is unconfirmed."}
    badge, region, lo, hi, edition = deposited
    return {
        "check": f"Archive cover: {badge}/{region}/r{edition}, {lo}–{hi}; it does not confirm the selection."
    }


def _description(index, document, edition):
    row = next(
        (
            row
            for row in REGISTRY[index][3]
            if row[0] == document and row[5] == int(edition)
        ),
        None,
    )
    if row is None:
        return {"scope": "That edition is not indexed."}
    return {"scope": f"{row[1]}/{row[2]}, serials {row[3]}–{row[4]} inclusive."}


def _identity(index):
    model, market, serial, _, _ = REGISTRY[index]
    return {"plate": f"{model}/{market}/{serial}"}


def _history(index, model, market):
    versions = sorted(
        (row[5], row[3], row[4])
        for row in REGISTRY[index][3]
        if row[1:3] == (model, market)
    )
    return {
        "history": "; ".join(f"r{rev}: {lo}–{hi}" for rev, lo, hi in versions) or "none"
    }


def _cases(rng, count):
    return rng.sample(FIXTURES, count)


def _task(task_id, prompts, reply, *calls):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


INDEX = Parameter(("index", "manual_index"))
MODEL = Parameter(("model", "model_code"))
MARKET = Parameter(("market", "sales_region"))
SERIAL = Parameter(("serial", "plate_number"))
CHOICE = Call(
    "select", index="{index}", model="{model}", market="{market}", serial="{serial}"
)

SCHEMA = Schema(
    id="appliance_manual_revision_serial_effectivity",
    tools=(
        Tool(
            "select",
            ("preview_manual_choice", "select_applicable_edition"),
            (
                "Preview the indexed edition by exact model, sales market and serial.",
                "Find the highest applicable revision in the specified manual index.",
            ),
            (INDEX, MODEL, MARKET, SERIAL),
        ),
        Tool(
            "archive",
            ("check_deposited_copy", "verify_manual_deposit"),
            (
                "Compare the selected index entry with the actual archive deposit by receipt.",
                "Verify archive copy identity using the receipt from edition selection.",
            ),
            (Parameter(("receipt", "selection_token")),),
        ),
        Tool(
            "description",
            ("read_edition_scope", "lookup_revision_effectivity"),
            (
                "Read the applicability label on a named document edition.",
                "Inspect the model, market and serial band recorded for one exact revision.",
            ),
            (
                INDEX,
                Parameter(("document", "document_ref")),
                Parameter(("edition", "revision")),
            ),
        ),
        Tool(
            "identity",
            ("read_appliance_plate", "lookup_unit_identity"),
            (
                "Read the saved appliance plate transcription for this index dossier.",
                "Recover recorded model, sales market and serial without selecting a manual.",
            ),
            (INDEX,),
        ),
        Tool(
            "history",
            ("list_manual_editions", "read_revision_timeline"),
            (
                "List edition history for one model and sales market, without selecting by serial.",
                "Read all indexed revision bands for the requested model and market.",
            ),
            (INDEX, MODEL, MARKET),
        ),
    ),
    tasks=(
        _task(
            "preview",
            (
                "Preview only: which edition in {index} applies to {model}, {market}, serial {serial}?",
                "Find the indexed manual for serial {serial}, model {model} sold in {market}, in {index}; no archive check.",
                "Using {index}, suggest an edition for {model}/{market}/{serial}. I only want the index choice.",
            ),
            "Index choice: {result.choice}. This is not an archive check.",
            CHOICE,
        ),
        _task(
            "confirm",
            (
                "Choose and verify the archived edition for {model}/{market}/{serial} in {index}.",
                "For {index}, model {model}, market {market}, serial {serial}, cross-check the indexed choice against the deposit.",
                "Which edition matches {model}, serial {serial}, {market} in {index}, and does the actual copy agree?",
            ),
            "Index choice: {result.choice}. {deposit.check}",
            CHOICE,
            Call("archive", save_as="deposit", receipt="{result.receipt}"),
        ),
        _task(
            "edition_scope",
            (
                "Read scope for {document} revision {edition} in {index}.",
                "Which market, model and serial band are on {index}'s {document} r{edition}?",
                "Show the applicability label for r{edition} of {document}, index {index}.",
            ),
            "{result.scope}",
            Call(
                "description",
                index="{index}",
                document="{document}",
                edition="{edition}",
            ),
        ),
        _task(
            "identity",
            (
                "I'm missing the plate details for {index}. Pull just the saved transcription.",
                "Don't choose a manual yet; what unit identity was recorded in {index}?",
                "Read {index}'s saved model, region and serial so I can identify the unit first.",
            ),
            "Saved plate (model/market/serial): {result.plate}. No edition selected.",
            Call("identity", index="{index}"),
        ),
        _task(
            "history",
            (
                "List revision bands for {model} in {market} from {index}; I don't have a serial.",
                "Give me the revision timeline for {index}, market {market}, model {model}, not a current choice.",
                "What editions and serial ranges exist for {model}/{market} in {index}?",
            ),
            "Indexed bands: {result.history}.",
            Call("history", index="{index}", model="{model}", market="{market}"),
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "select": (direct_case, _select),
    "archive": (direct_case, _archive),
    "description": (direct_case, _description),
    "identity": (direct_case, _identity),
    "history": (direct_case, _history),
}
