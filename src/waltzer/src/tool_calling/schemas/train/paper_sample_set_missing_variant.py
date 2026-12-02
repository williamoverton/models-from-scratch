"""Distinguish a sample set's specified variants from stock and supplier exclusions."""

from dataclasses import dataclass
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


def _coordinate(weight, color, finish):
    return f"{weight} gsm / {color} / {finish}"


@dataclass(frozen=True)
class SupplierNotice:
    variant: str
    status: str


@dataclass(frozen=True)
class SampleSet:
    target: str
    matrix: dict[str, str]
    stock: dict[str, int]
    notice: str
    receipt: str
    duplicate: bool


def _records():
    rng = Random(53897)
    routes = [
        route
        for route in (
            "ready",
            "duplicate",
            "stocked",
            "excluded",
            "conflict",
            "outside",
            "preview_exclusion",
        )
        for _ in range(240)
    ]
    rng.shuffle(routes)
    ids = iter(rng.sample(range(0x10000, 0x100000), 3 * len(routes)))
    weights = (90, 105, 120, 135, 160, 200, 250, 300)
    colors = ("Ivory", "Fog", "Sand", "Clay", "Moss", "Ocean")
    finishes = ("Smooth", "Linen", "Matte", "Vellum", "Felt")
    for route in routes:
        sample_set, notice, receipt = (f"{next(ids):05X}" for _ in range(3))
        weight, other_weight = rng.sample(weights, 2)
        color, other_color = rng.sample(colors, 2)
        finish, other_finish = rng.sample(finishes, 2)
        target = _coordinate(weight, color, finish)
        neighbors = (
            _coordinate(other_weight, color, finish),
            _coordinate(weight, other_color, finish),
            _coordinate(weight, color, other_finish),
        )
        matrix = dict.fromkeys(neighbors, "required")
        stock = {variant: rng.randint(1, 12) for variant in neighbors}
        if route != "outside":
            matrix[target] = (
                "supplier exclusion indexed"
                if route in ("excluded", "conflict")
                else "required"
            )
            stock[target] = rng.randint(1, 12) if route == "stocked" else 0
        else:
            stock[target] = rng.randrange(4)
        notice_variant = (
            target
            if route in ("excluded", "conflict", "preview_exclusion")
            else rng.choice(neighbors)
        )
        notice_status = (
            "reinstated"
            if route == "conflict"
            else rng.choice(
                ("discontinued", "not manufactured", "region restricted"),
            )
        )
        if notice_variant != target:
            matrix[notice_variant] = "supplier exclusion indexed"
            stock[notice_variant] = 0
        yield (
            sample_set,
            SampleSet(target, matrix, stock, notice, receipt, route == "duplicate"),
            SupplierNotice(notice_variant, notice_status),
        )


_SETS = {}
_NOTICES = {}
for _sample_set, _record, _bulletin in _records():
    _SETS[_sample_set] = _record
    _NOTICES[_record.notice] = _bulletin
_RECEIPTS = {
    record.receipt: (sample_set, record) for sample_set, record in _SETS.items()
}


def _matrix(sample_set, variant):
    record = _SETS[sample_set]
    status = record.matrix.get(variant, "not specified")
    result = {"status": status}
    if status == "supplier exclusion indexed":
        result["notice"] = record.notice
    return result


def _stock(sample_set, variant):
    return {"quantity": _SETS[sample_set].stock.get(variant, 0)}


def _notice(notice):
    bulletin = _NOTICES[notice]
    return {"variant": bulletin.variant, "status": bulletin.status}


def _preview(sample_set, variant):
    record = _SETS[sample_set]
    bulletin = _NOTICES[record.notice]
    if bulletin.variant == variant and bulletin.status != "reinstated":
        return {"status": "active supplier exclusion", "notice": record.notice}
    if (
        variant != record.target
        or record.matrix.get(variant) != "required"
        or record.stock.get(variant) != 0
    ):
        return {"status": "not a required missing sample"}
    if record.duplicate:
        return {"status": "request already open"}
    return {"status": "ready", "receipt": record.receipt}


def _request(receipt):
    sample_set, record = _RECEIPTS[receipt]
    if _preview(sample_set, record.target)["status"] != "ready":
        return {"status": "refused"}
    return {"status": "requested", "variant": record.target}


def _route(record):
    status = record.matrix.get(record.target)
    if status is None:
        return "outside"
    if status == "supplier exclusion indexed":
        return (
            "conflict" if _NOTICES[record.notice].status == "reinstated" else "excluded"
        )
    if record.stock[record.target]:
        return "stocked"
    bulletin = _NOTICES[record.notice]
    if bulletin.variant == record.target and bulletin.status != "reinstated":
        return "preview_exclusion"
    return "duplicate" if record.duplicate else "ready"


def _cases(rng, count, *, route=None):
    eligible = [
        {"sample_set": sample_set, "variant": record.target, "notice": record.notice}
        for sample_set, record in _SETS.items()
        if route is None or _route(record) == route
    ]
    return rng.sample(eligible, count)


_SET = Parameter(("sample_set", "set_ref"))
_VARIANT = Parameter(("variant", "matrix_coordinate"))
_NOTICE = Parameter(("notice", "supplier_bulletin"))
_MATRIX = Call(
    "matrix", sample_set="{sample_set}", variant="{variant}", save_as="matrix"
)
_STOCK = Call("stock", sample_set="{sample_set}", variant="{variant}", save_as="stock")
_REVIEW = User(
    (
        "Check {variant} in set {sample_set}. Request it only if the exact variant is required, out of stock, not excluded, and the preview is ready.",
        "For {sample_set}, reconcile the matrix and stock for {variant}. If there's a supplier exclusion, check its bulletin. Submit only for required missing stock with a ready preview.",
        "Is {variant} just missing from {sample_set}, or off the spec or excluded? Request a replacement only for required zero stock with no exclusion and an eligible preview.",
    )
)


def _review(route):
    steps = (_REVIEW, _MATRIX, _STOCK)
    if route == "outside":
        return (
            *steps,
            Assistant(
                (
                    "The exact variant isn't specified for this set. Stock count: {stock.quantity}. No request.",
                )
            ),
        )
    if route in ("excluded", "conflict"):
        step = Call("notice", notice="{matrix.notice}", save_as="notice_read")
        if route == "conflict":
            return (
                *steps,
                step,
                Assistant(
                    (
                        "Stock is zero. The matrix indexes an exclusion but the supplier bulletin says reinstated. No request until they agree.",
                    )
                ),
            )
        return (
            *steps,
            step,
            Assistant(
                (
                    "Stock is zero, and the supplier bulletin confirms the exclusion ({notice_read.status}). No request.",
                )
            ),
        )
    if route == "stocked":
        return (
            *steps,
            Assistant(
                (
                    "The exact required variant is present: {stock.quantity} in stock. No request.",
                )
            ),
        )
    steps += (
        Call(
            "preview", sample_set="{sample_set}", variant="{variant}", save_as="preview"
        ),
    )
    if route == "preview_exclusion":
        return (
            *steps,
            Call("notice", notice="{preview.notice}", save_as="notice_read"),
            Assistant(
                (
                    "The matrix requires it and stock is zero, but bulletin {preview.notice} marks the exact variant {notice_read.status}. No request.",
                )
            ),
        )
    if route == "duplicate":
        return (
            *steps,
            Assistant(
                (
                    "The required variant is missing, but the preview found an open request. I didn't submit another.",
                )
            ),
        )
    return (
        *steps,
        Call("request", receipt="{preview.receipt}"),
        Assistant(
            (
                "Requested {result.variant}: required in the matrix and absent from stock, with no supplier exclusion.",
            )
        ),
    )


SIMULATIONS = {
    name: (direct_case, resolver)
    for name, resolver in (
        ("matrix", _matrix),
        ("stock", _stock),
        ("notice", _notice),
        ("preview", _preview),
        ("request", _request),
    )
}

SCHEMA = Schema(
    id="paper_sample_set_missing_variant",
    offer_all_tools=True,
    tools=(
        Tool(
            "matrix",
            ("read_set_matrix_cell", "variant_spec_status"),
            (
                "Read the spec for one exact weight/color/finish tuple.",
                "Look up a set's exact variant requirement and any linked exclusion notice.",
            ),
            (_SET, _VARIANT),
        ),
        Tool(
            "stock",
            ("count_set_variant", "read_sample_quantity"),
            (
                "Read physical quantity for an exact variant in the set.",
                "Count matching swatches without consulting supplier availability.",
            ),
            (_SET, _VARIANT),
        ),
        Tool(
            "notice",
            ("read_supplier_bulletin", "variant_exclusion_notice"),
            (
                "Read an independent supplier bulletin's variant and status.",
                "Look up the current supplier disposition in the indexed bulletin.",
            ),
            (_NOTICE,),
        ),
        Tool(
            "preview",
            ("preview_sample_request", "check_replenishment"),
            (
                "Check exact supplier exclusions and duplicate requests without submitting.",
                "Preview eligibility against stock, supplier notices and open requests.",
            ),
            (_SET, _VARIANT),
        ),
        Tool(
            "request",
            ("submit_sample_request", "apply_replenishment_preview"),
            (
                "Submit an eligible preview by receipt.",
                "Open the missing-sample request from a validated preview.",
            ),
            (Parameter(("receipt", "preview_ref")),),
        ),
    ),
    tasks=(
        *(
            Task(route, (_review(route),), partial(_cases, route=route))
            for route in (
                "ready",
                "duplicate",
                "stocked",
                "excluded",
                "conflict",
                "outside",
                "preview_exclusion",
            )
        ),
        Task(
            "matrix_only",
            (
                (
                    User(
                        (
                            "What's the matrix status of {variant} for {sample_set}? Don't check inventory.",
                            "Look up the specification cell for {variant} in {sample_set}.",
                            "Read just the matrix entry, not stock, for {variant} in set {sample_set}.",
                        )
                    ),
                    _MATRIX,
                    Assistant(
                        ("Matrix status for the exact variant: {matrix.status}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "count_only",
            (
                (
                    User(
                        (
                            "How many {variant} swatches are on hand in {sample_set}?",
                            "Give me only the stock count for {variant} in set {sample_set}.",
                            "Count the exact {variant} samples in {sample_set}; don't read the matrix.",
                        )
                    ),
                    _STOCK,
                    Assistant(("Stock count: {stock.quantity}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "bulletin_only",
            (
                (
                    User(
                        (
                            "What variant and status are recorded in supplier bulletin {notice}?",
                            "Read bulletin {notice}. What does the supplier say?",
                            "Pull supplier notice {notice} alone, including its weight, color and finish.",
                        )
                    ),
                    Call("notice", notice="{notice}"),
                    Assistant(("Bulletin: {result.variant} is {result.status}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
