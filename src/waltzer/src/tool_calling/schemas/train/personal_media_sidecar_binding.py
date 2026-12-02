"""Compare sidecar evidence and stage one explicitly selected local association."""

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


def _records():
    rng = Random(78144)
    ids = iter(rng.sample(range(10000, 99999), 9000))
    for _ in range(1800):
        sidecar, left, right, other, ticket = (str(next(ids)) for _ in range(5))
        stem = rng.choice(("porch", "harbor", "lantern", "pines", "trail")) + str(
            rng.randrange(10, 100)
        )
        sec = rng.randrange(8, 49)
        assets = [
            (
                left,
                stem + rng.choice((".jpg", ".heic")),
                sec + rng.choice((-3, -2, -1, 0, 1)),
            ),
            (
                right,
                stem + rng.choice((".png", ".dng")),
                sec + rng.choice((-2, 1, 2, 3, 4)),
            ),
            (other, stem + "a.jpg", sec + rng.choice((-1, 0, 1))),
        ]
        ref = rng.choice(
            ("", "", "", left, right, other, str(rng.randrange(100000, 110000)))
        )
        rng.shuffle(assets)
        selected = rng.choice((left, right, other))
        applied = rng.choice((selected, selected, rng.choice((left, right, other)), ""))
        yield sidecar, (stem, sec, ref, assets, selected, ticket, applied)


_SIDECARS = dict(_records())
_ASSETS = {
    asset: (name, sec) for row in _SIDECARS.values() for asset, name, sec in row[3]
}
_AUDIT = {row[5]: row[6] for row in _SIDECARS.values()}


def _header(sidecar):
    stem, sec, ref, *_ = _SIDECARS[sidecar]
    return {
        "file": f"{stem}.xmp",
        "capture_second": sec,
        "embedded_asset": ref or "none",
    }


def _asset(asset):
    name, sec = _ASSETS[asset]
    return {"file": name, "capture_second": sec}


def _eligible(row):
    stem, sec, ref, assets, *_ = row
    if ref:
        return [asset for asset, _, _ in assets if asset == ref]
    return [
        asset
        for asset, name, captured in assets
        if name.rsplit(".", 1)[0] == stem and abs(sec - captured) <= 2
    ]


def _compare(sidecar):
    row = _SIDECARS[sidecar]
    return {**_header(sidecar), "nearby [asset,file,second]": row[3]}


def _stage(sidecar, asset):
    return (
        "Link staged; originals untouched."
        if _eligible(_SIDECARS[sidecar]) == [asset]
        else "Link refused."
    )


def _audit(ticket):
    return {"observed_asset": _AUDIT[ticket] or "none"}


def _explain(row):
    _, _, ref, _, selected, *_ = row
    eligible = _eligible(row)
    if ref:
        reason = (
            f"Embedded reference selects {ref}, overriding filename and time."
            if eligible
            else f"Embedded reference {ref} is absent from the candidates; fallback is not allowed."
        )
    elif len(eligible) > 1:
        reason = f"{', '.join(eligible)} both meet the stem and time rule; neither is uniquely supported."
    else:
        reason = (
            f"{eligible[0]} alone matches both stem and time."
            if eligible
            else "No candidate meets both stem and time."
        )
    return reason, reason if eligible == [
        selected
    ] else reason + " I didn't stage the selected link."


def _cases(mode):
    def generate(rng, count):
        pool = [
            (key, row)
            for key, row in _SIDECARS.items()
            if mode not in ("stage", "hold")
            or (_eligible(row) == [row[4]]) == (mode == "stage")
        ]
        for key, row in rng.sample(pool, count):
            reason, disposition = _explain(row)
            selected, ticket, applied = row[4:]
            verdict = (
                "The independent receipt matches the expected asset."
                if selected == applied
                else f"The receipt names {applied}, not {selected}."
                if applied
                else "The receipt records no link; the expected link is not verified."
            )
            yield {
                "sidecar": key,
                "asset": selected,
                "ticket": ticket,
                "reason": reason,
                "disposition": disposition,
                "verdict": verdict,
            }

    return generate


_RULE = "An embedded asset reference wins and must exist; only without one, require a unique exact stem within two seconds."
_COMPARE = Call("compare", sidecar="{sidecar}")
_STAGE_REQUEST = User(
    (
        "Stage only the link from sidecar {sidecar} to my selected asset {asset}, and only if the evidence singles it out. "
        + _RULE,
        "My pick is asset {asset} for {sidecar}. Check it, then stage that link alone if uniquely supported. "
        + _RULE,
        "For {sidecar}, you may stage a single link to {asset} if confirmed, nothing else. "
        + _RULE,
    )
)
SIMULATIONS = {
    key: (direct_case, resolver)
    for key, resolver in (
        ("header", _header),
        ("asset", _asset),
        ("compare", _compare),
        ("stage", _stage),
        ("audit", _audit),
    )
}


SCHEMA = Schema(
    id="personal_media_sidecar_binding",
    offer_all_tools=True,
    tools=(
        Tool(
            "header",
            ("read_sidecar_header", "inspect_xmp"),
            (
                "Read embedded reference and capture metadata.",
                "Show the sidecar header alone.",
            ),
            (Parameter(("sidecar", "xmp_id")),),
        ),
        Tool(
            "asset",
            ("read_asset_metadata", "inspect_media_file"),
            (
                "Get filename and capture time for one asset.",
                "Look up the media asset's own metadata.",
            ),
            (Parameter(("asset", "media_id")),),
        ),
        Tool(
            "compare",
            ("list_binding_evidence", "scan_nearby_assets"),
            (
                "Compare nearby filenames and capture seconds on a shared timeline.",
                "Read the header and candidate evidence; capture seconds share the same origin.",
            ),
            (Parameter(("sidecar", "xmp_id")),),
        ),
        Tool(
            "stage",
            ("stage_sidecar_link", "queue_metadata_binding"),
            (
                "Stage exactly one selected sidecar-to-asset link.",
                "Queue one link without touching original files.",
            ),
            (Parameter(("sidecar", "xmp_id")), Parameter(("asset", "media_id"))),
        ),
        Tool(
            "audit",
            ("read_binding_receipt", "inspect_link_journal"),
            (
                "Read the independently observed asset for a journal ticket.",
                "Look up what link was observed, if any.",
            ),
            (Parameter(("ticket", "receipt_id")),),
        ),
    ),
    tasks=(
        Task(
            "header",
            (
                (
                    User(
                        (
                            "What's embedded in sidecar {sidecar}? Header only.",
                            "Read the raw header of {sidecar}; don't guess a match.",
                            "Does {sidecar} name an asset, and what's its capture second?",
                        )
                    ),
                    Call("header", sidecar="{sidecar}"),
                    Assistant(
                        (
                            "{result.file}: embedded asset {result.embedded_asset}; capture second {result.capture_second}.",
                        )
                    ),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "asset",
            (
                (
                    User(
                        (
                            "What filename and capture second does asset {asset} itself report?",
                            "Inspect the media metadata on asset {asset}, not the sidecar.",
                            "Read asset {asset}'s own file name and second.",
                        )
                    ),
                    Call("asset", asset="{asset}"),
                    Assistant(
                        ("{result.file}, capture second {result.capture_second}.",)
                    ),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "recommend",
            (
                (
                    User(
                        (
                            "Assess sidecar {sidecar}; don't queue anything. " + _RULE,
                            "Which asset, if any, is supported for {sidecar}? Read only. "
                            + _RULE,
                            "Compare possible links for {sidecar} without staging. "
                            + _RULE,
                        )
                    ),
                    _COMPARE,
                    Assistant(("{reason} No changes made.",)),
                ),
            ),
            _cases("read"),
        ),
        Task(
            "stage_selected",
            (
                (
                    _STAGE_REQUEST,
                    _COMPARE,
                    Call(
                        "stage", save_as="receipt", sidecar="{sidecar}", asset="{asset}"
                    ),
                    Assistant(("{reason} {receipt}",)),
                ),
            ),
            _cases("stage"),
        ),
        Task(
            "hold_selected",
            ((_STAGE_REQUEST, _COMPARE, Assistant(("{disposition}",))),),
            _cases("hold"),
        ),
        Task(
            "audit",
            (
                (
                    User(
                        (
                            "Verify receipt {ticket} independently; I expected it to name asset {asset}.",
                            "I intended {asset}. What does the separate journal say for {ticket}?",
                            "Check observed versus expected for {ticket}: expected asset {asset}.",
                        )
                    ),
                    Call("audit", ticket="{ticket}"),
                    Assistant(("{verdict}",)),
                ),
            ),
            _cases("read"),
        ),
    ),
)
