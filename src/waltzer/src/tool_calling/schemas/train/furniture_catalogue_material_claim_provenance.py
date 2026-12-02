"""Attribute exact-component material claims without flattening their provenance."""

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


_MATERIALS = {
    "top": ("solid oak", "oak veneer", "ash veneer", "laminate"),
    "legs": ("solid ash", "solid beech", "painted steel", "cast aluminum"),
    "seat cover": ("wool", "linen", "polyester", "leather"),
}


def _fixtures():
    rng = Random(307)
    refs = iter(rng.sample(range(10000, 99999), 960))
    for _ in range(480):
        item, sample = (str(next(refs)) for _ in range(2))
        component = rng.choice(tuple(_MATERIALS))
        common, different, third = rng.sample(_MATERIALS[component], 3)
        seller = rng.choice((common, common, common, different, None))
        maker = rng.choice((common, common, common, different, None))
        origin = rng.choice(("intake", "intake", "intake", "seller copy", "none"))
        if origin == "intake":
            archive = rng.choice((common, common, different, third))
        elif origin == "seller copy" and seller is not None:
            archive = seller
        else:
            archive, origin = None, "none"
        sample_claim = rng.choice((common, common, different, third, None))
        yield item, (component, seller, maker, archive, origin, sample), sample_claim


_ITEMS, _SAMPLES = {}, {}
for _item, _record, _sample_claim in _fixtures():
    _ITEMS[_item] = _record
    _SAMPLES[_record[-1]] = _sample_claim


def _seller(item, component):
    part, seller, _, _, _, _ = _ITEMS[item]
    return (seller if component == part else None) or "no component claim"


def _maker(item, component):
    part, _, maker, _, _, _ = _ITEMS[item]
    return (maker if component == part else None) or "no component claim"


def _archive(item, component):
    part, _, _, archive, origin, _ = _ITEMS[item]
    if component != part or archive is None:
        return "no component claim"
    return f"{archive} ({'independent intake' if origin == 'intake' else 'copied from seller'})"


def _ledger(item, component):
    part, seller, maker, archive, origin, sample = _ITEMS[item]
    if part != component:
        return {
            "claims": "no exact-component entries",
            "finding": "unsubstantiated",
            "sample": "unavailable",
        }
    independent = tuple(
        c for c in (seller, maker, archive if origin == "intake" else None) if c
    )
    if len(set(independent)) > 1:
        finding = "claims conflict; no definitive material"
    elif len(independent) >= 2:
        finding = f"{independent[0]} corroborated"
    else:
        finding = "no independent corroboration"
    return {
        "claims": f"seller: {seller or 'unstated'}; maker: {maker or 'unstated'}; archive: {_archive(item, component)}",
        "finding": finding,
        "sample": sample,
    }


def _check(sample, claims):
    if sample == "unavailable":
        return "no sample was recorded for this component"
    observed = _SAMPLES[sample]
    if observed is None:
        return "independent sample was inconclusive"
    matches, conflicts = [], []
    for entry in claims.split("; "):
        source, _, statement = entry.partition(": ")
        material = statement.split(" (")[0]
        if material not in ("unstated", "no component claim"):
            (matches if material == observed else conflicts).append(source)
    findings = [f"matches {', '.join(matches)}"] if matches else []
    if conflicts:
        findings.append(f"differs from {', '.join(conflicts)}")
    return f"sample identified {observed}; " + (
        "; ".join(findings) or "no source claim to compare"
    )


def _cases(rng, count):
    for item in rng.sample(tuple(_ITEMS), count):
        yield {"item": item, "component": _ITEMS[item][0]}


def _task(task_id, prompts, calls, reply):
    return Task(task_id, ((User(prompts), *calls, Assistant((reply,))),), _cases)


_ITEM_COMPONENT = (
    Parameter(("item", "catalogue_ref")),
    Parameter(("component", "part")),
)
_LEDGER = Call("ledger", item="{item}", component="{component}", save_as="ledger")
_ATTRIBUTION = "{component}: {ledger.claims}. Paperwork: {ledger.finding}."

SCHEMA = Schema(
    "furniture_catalogue_material_claim_provenance",
    (
        Tool(
            "ledger",
            ("reconcile_material_claims", "read_material_provenance"),
            (
                "Attribute component claims to seller, maker and archive; qualify corroboration.",
                "Separate original component claims from copies and flag missing or conflicting support.",
            ),
            _ITEM_COMPONENT,
        ),
        Tool(
            "seller",
            ("read_seller_material", "listing_component_claim"),
            (
                "Read only what the seller says about the component material.",
                "Get the component's material wording from the seller listing alone.",
            ),
            _ITEM_COMPONENT,
        ),
        Tool(
            "maker",
            ("read_maker_material", "maker_component_claim"),
            (
                "Look up a component's material in the maker's card only.",
                "Check whether the maker names a material for this exact part.",
            ),
            _ITEM_COMPONENT,
        ),
        Tool(
            "archive",
            ("read_archive_material", "archive_component_claim"),
            (
                "Read the archived component claim and where that wording came from.",
                "Distinguish an archive intake observation from a copied seller statement.",
            ),
            _ITEM_COMPONENT,
        ),
        Tool(
            "check",
            ("check_material_sample", "verify_component_sample"),
            (
                "Compare claim wording with the separate sample record referenced in the ledger.",
                "Check exact-component claims against an independent sample; report discrepancies.",
            ),
            (
                Parameter(("sample", "sample_ref")),
                Parameter(("claims", "attributed_claims")),
            ),
        ),
    ),
    (
        _task(
            "reconcile_sources",
            (
                "Who says what about the {component} of item {item}, and is any of it corroborated?",
                "For {item}, separate seller, maker and archive claims about the {component}; flag gaps and conflicts.",
                "Give me a sourced material note on the {component} of {item}. A copied claim isn't a second source.",
            ),
            (_LEDGER,),
            _ATTRIBUTION,
        ),
        _task(
            "compare_independent_sample",
            (
                "Pull attributed claims for the {component} of {item}, then compare them with the independent sample.",
                "For the {component} on {item}, I need the paperwork and an independent material check. Flag any mismatch.",
                "List what each source says about item {item}'s {component}, then tell me what the separate sample supports.",
            ),
            (
                _LEDGER,
                Call("check", sample="{ledger.sample}", claims="{ledger.claims}"),
            ),
            _ATTRIBUTION + " Separate observation: {result}.",
        ),
        _task(
            "quote_seller_only",
            (
                "What did the seller call the {component} material on item {item}? I need the listing alone.",
                "Quote the seller's material field for {item}'s {component}; don't resolve it against other records.",
                "For {item}, just give me the seller's claim about the {component}.",
            ),
            (Call("seller", item="{item}", component="{component}"),),
            "Seller, {component}: {result}.",
        ),
        _task(
            "read_maker_before_accepting",
            (
                "Don't relabel {item} based on the listing. Does the maker specify the {component} material?",
                "Before any label decision, check only the maker's card for the {component} of {item}.",
                "Is there a maker's material entry for item {item}'s {component}? Leave the catalogue unchanged.",
            ),
            (Call("maker", item="{item}", component="{component}"),),
            "Maker, {component}: {result}. No label changed.",
        ),
        _task(
            "identify_archive_origin",
            (
                "What's in the archive about the {component} of {item}, and is it intake wording or copied from the seller?",
                "Look up archive material wording for {item}'s {component} and identify its origin.",
                "I need the archive's {component} claim for {item}, with attribution if it's a copy.",
            ),
            (Call("archive", item="{item}", component="{component}"),),
            "Archive, {component}: {result}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    tool: (direct_case, resolver)
    for tool, resolver in (
        ("ledger", _ledger),
        ("seller", _seller),
        ("maker", _maker),
        ("archive", _archive),
        ("check", _check),
    )
}
