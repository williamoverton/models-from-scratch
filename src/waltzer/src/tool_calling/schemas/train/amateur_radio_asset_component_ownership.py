"""Keep club asset component ownership separate from carrying cases and loans."""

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


_PROFILES = ("ready", "container", "offered", "disagree", "use_only")
_ITEMS = (
    "handset clip",
    "desk cradle",
    "spare cable",
    "mounting plate",
    "padded insert",
    "battery tray",
)
_PARTIES = (
    "radio club",
    "hall trust",
    "college society",
    "local museum",
    "outreach group",
    "loan pool",
)


def _records():
    rng = Random(83761)
    profiles = list(_PROFILES) * 192
    rng.shuffle(profiles)
    refs = iter(rng.sample(range(0x10000, 0x100000), 6 * len(profiles)))
    for profile in profiles:
        component, container, form, register, custody, other = (
            f"{next(refs):05X}" for _ in range(6)
        )
        holder, keeper, user, owner = rng.sample(_PARTIES, 4)
        asset = {
            "label": rng.choice(_ITEMS),
            "container": container,
            "owner": "unrecorded",
            "form": form,
            "register": register,
        }
        transfer = {
            "item": component,
            "interest": "ownership",
            "to": owner,
            "decision": "accepted",
        }
        ledger = dict(transfer)
        if profile == "container":
            transfer["item"] = ledger["item"] = container
            transfer["to"] = ledger["to"] = holder
        elif profile == "offered":
            transfer["decision"] = ledger["decision"] = rng.choice(
                ("offered", "awaiting acceptance")
            )
        elif profile == "disagree":
            if rng.choice((True, False)):
                ledger["to"] = rng.choice((holder, keeper, user))
            else:
                ledger["item"] = other
        elif profile == "use_only":
            transfer["interest"] = ledger["interest"] = rng.choice(
                ("custody", "right of use")
            )
            transfer["to"] = ledger["to"] = (
                keeper if transfer["interest"] == "custody" else user
            )
        holding = {
            "container": container,
            "container_owner": holder,
            "custodian": keeper,
            "user": user,
        }
        yield component, (asset, transfer, ledger, custody, holding)


_ASSETS = dict(_records())
_FORMS = {asset["form"]: form for asset, form, *_ in _ASSETS.values()}
_REGISTER = {asset["register"]: ledger for asset, _, ledger, *_ in _ASSETS.values()}
_HOLDINGS = {ref: holding for _, _, _, ref, holding in _ASSETS.values()}


def _branch(component, form, entry):
    if form != entry:
        return "disagree"
    if form["item"] != component:
        return "container"
    if form["decision"] != "accepted":
        return "offered"
    if form["interest"] != "ownership":
        return "use_only"
    return "ready"


def _record(component, owner):
    _, form, ledger, *_ = _ASSETS[component]
    if _branch(component, form, ledger) != "ready" or owner != form["to"]:
        return {"status": "refused"}
    return {"component_owner": owner}


def _cases(rng, count, *, branch=None):
    eligible = [
        {
            "component": component,
            "form_ref": asset["form"],
            "register": asset["register"],
            "custody": custody,
        }
        for component, (asset, form, ledger, custody, _) in _ASSETS.items()
        if branch is None or _branch(component, form, ledger) == branch
    ]
    return rng.sample(eligible, count)


_UPDATE = User(
    (
        "Record the owner of component {component} only if its transfer form and acceptance register agree on an accepted ownership transfer for the component itself. Leave case, custody and use entries alone.",
        "For {component}, fill only component ownership when both linked records show accepted ownership for that exact item and recipient. A container transfer, loan or custody isn't enough.",
        "Check the linked form and independent register for {component}. If both confirm the same accepted component ownership, record it; don't change the container owner or who keeps or uses it.",
    )
)
_ASSET = Call("asset", component="{component}", save_as="asset")
_REPLIES = {
    "ready": "Recorded {result.component_owner} as owner of component {component}. The container, custody and use records were left alone.",
    "container": "No change. The accepted transfer is for container {form.item}, not component {component}.",
    "offered": "No change. Both records list the transfer as {form.decision}, not accepted.",
    "disagree": "No change. The form names {form.to} for {form.item}; the register names {entry.to} for {entry.item}.",
    "use_only": "No change. The records establish {form.interest} for {form.to}, not ownership.",
}


def _update(branch):
    steps = (
        _UPDATE,
        _ASSET,
        Call("form", form="{asset.form}", save_as="form"),
        Call("register", entry="{asset.register}", save_as="entry"),
    )
    if branch == "ready":
        steps += (Call("record", component="{component}", owner="{form.to}"),)
    return Task(
        branch,
        ((*steps, Assistant((_REPLIES[branch],))),),
        partial(_cases, branch=branch),
    )


def _lookup(tool, prompts, call, reply):
    return Task(f"read_{tool}", ((User(prompts), call, Assistant((reply,))),), _cases)


SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("asset", lambda component: _ASSETS[component][0]),
        ("form", lambda form: _FORMS[form]),
        ("register", lambda entry: _REGISTER[entry]),
        ("holding", lambda holding: _HOLDINGS[holding]),
        ("record", _record),
    )
}
SCHEMA = Schema(
    id="amateur_radio_asset_component_ownership",
    offer_all_tools=True,
    tools=(
        Tool(
            "asset",
            ("read_component_asset", "component_record"),
            (
                "Read component owner, container and transfer links.",
                "Inspect the asset line and its ownership evidence references.",
            ),
            (Parameter(("component", "component_ref")),),
        ),
        Tool(
            "form",
            ("read_transfer_form", "asset_transfer_instrument"),
            (
                "Read item, interest, recipient and decision on a transfer form.",
                "Inspect the transfer document without recording ownership.",
            ),
            (Parameter(("form", "transfer_ref")),),
        ),
        Tool(
            "register",
            ("read_acceptance_register", "independent_asset_decision"),
            (
                "Read the independent register's transfer decision and scope.",
                "Get the registered item, interest, recipient and decision.",
            ),
            (Parameter(("entry", "acceptance_ref")),),
        ),
        Tool(
            "holding",
            ("read_holding_sheet", "asset_stewardship_record"),
            (
                "Read container owner, custodian and permitted user.",
                "Inspect storage and use records, not component ownership.",
            ),
            (Parameter(("holding", "stewardship_ref")),),
        ),
        Tool(
            "record",
            ("set_component_owner", "record_component_title"),
            (
                "Record only the verified owner of a component.",
                "Write an owner on the component, not its container or loan.",
            ),
            (
                Parameter(("component", "component_ref")),
                Parameter(("owner", "accepted_owner")),
            ),
        ),
    ),
    tasks=(
        *(_update(branch) for branch in _PROFILES),
        _lookup(
            "asset",
            (
                "What owner and container are currently listed for component {component}?",
                "Read the asset line for {component}; don't infer who owns it from use records.",
                "What is already on file for component {component}, including its case?",
            ),
            _ASSET,
            "{asset.label}: ownership {asset.owner}; container {asset.container}.",
        ),
        _lookup(
            "form",
            (
                "Which item, interest and recipient are on form {form_ref}? Include the decision.",
                "Read transfer form {form_ref} as filed; don't apply it.",
                "What transfer and disposition does document {form_ref} itself show?",
            ),
            Call("form", form="{form_ref}"),
            "Form: {result.decision}, {result.interest} in {result.item} to {result.to}.",
        ),
        _lookup(
            "register",
            (
                "What disposition and scope does acceptance register entry {register} give?",
                "Get the transfer particulars independently filed in {register}.",
                "Read only the recorded item, interest, recipient and decision for {register}.",
            ),
            Call("register", entry="{register}"),
            "Register: {result.decision}, {result.interest} in {result.item} to {result.to}.",
        ),
        _lookup(
            "holding",
            (
                "Who owns the container and who keeps and may use the item on sheet {custody}?",
                "Give me the separate case owner, custodian and permitted user from holding sheet {custody}.",
                "Read storage and use entry {custody}; don't use it as proof of component ownership.",
            ),
            Call("holding", holding="{custody}"),
            "Case {result.container}: {result.container_owner} owns it; custodian {result.custodian}; permitted user {result.user}.",
        ),
    ),
)
