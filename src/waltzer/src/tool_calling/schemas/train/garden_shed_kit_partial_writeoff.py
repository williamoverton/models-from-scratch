"""Write off a confirmed missing component without writing off its kit."""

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


PARTS = {
    "drip repair": ("hole punch", "barb joiner", "end plug", "emitter key"),
    "grafting": ("graft knife", "tape roll", "wax tin", "graft clip"),
    "seed spacing": ("spacing board", "dibber", "depth stop", "row marker"),
    "soil sampling": ("sampling tube", "depth collar", "sample scoop", "core sleeve"),
    "hose repair": ("washer pick", "hose clamp", "coupler", "thread brush"),
    "tree staking": ("stake driver", "tension clip", "webbing loop", "stake cap"),
}
SHEDS = ("Maple", "Birch", "Hazel", "Rowan", "Cedar", "Alder")
ZONES = (
    "north beds",
    "south beds",
    "training beds",
    "west plots",
    "east plots",
    "trial rows",
)
OUTCOMES = ("posted", "not_reflected", "complete", "multiple", "partial_count")


def _fixtures():
    rng = Random(21062)
    combinations = tuple(product(PARTS, SHEDS, ZONES))
    keys = iter(rng.sample(range(1 << 40), len(combinations) * len(OUTCOMES) * 2))
    kits, journal, pools = {}, {}, {outcome: [] for outcome in OUTCOMES}
    for outcome in OUTCOMES:
        for kind, shed, zone in combinations:
            kit, receipt = (f"{next(keys):010x}" for _ in range(2))
            required = rng.sample(PARTS[kind], 3)
            absent_count = {"complete": 0, "multiple": 2}.get(outcome, 1)
            absent = rng.sample(required, absent_count)
            counted = [part for part in required if part not in absent]
            rng.shuffle(counted)
            signed = outcome != "partial_count"
            inventory = {
                "kits_in_stock": 1,
                "state": rng.choice(("on shelf", "repair hold", "in reserve")),
            }
            kits[kit] = (required, counted, signed, inventory, receipt)
            if outcome in ("posted", "not_reflected"):
                journal[receipt] = {
                    "written_off": absent[0] if outcome == "posted" else "none",
                    "kits_in_stock": 1,
                    "completeness": "incomplete",
                }
            pools[outcome].append(
                {
                    "kit": kit,
                    "context": f"{kind} / {shed} shed / {zone}",
                    "component": absent[0] if absent else "",
                }
            )
    return kits, journal, pools


KITS, JOURNAL, POOLS = _fixtures()


def _parts_list(kit):
    required, *_ = KITS[kit]
    return {"required": ", ".join(required)}


def _count(kit):
    _, counted, signed, _, _ = KITS[kit]
    return {
        "seen": ", ".join(counted),
        "scope": "signed full count" if signed else "partial count",
    }


def _kit_stock(kit):
    return KITS[kit][3]


def _writeoff(kit, component):
    required, counted, signed, _, receipt = KITS[kit]
    if not signed or set(required).difference(counted) != {component}:
        return {"status": "refused"}
    return {"receipt": receipt}


def _journal(receipt):
    return JOURNAL[receipt]


def _cases(rng, count, *, outcomes):
    if len(outcomes) == 1:
        return rng.sample(POOLS[outcomes[0]], count)
    per_outcome, remainder = divmod(count, len(outcomes))
    cases = [
        case
        for index, outcome in enumerate(outcomes)
        for case in rng.sample(POOLS[outcome], per_outcome + (index < remainder))
    ]
    rng.shuffle(cases)
    return cases


REVIEW = User(
    (
        "{context}: For kit {kit}, only write off a part if a signed full count confirms exactly one required part missing. Keep the kit in stock and verify the posting.",
        "Compare the required list with a signed full count for {kit} ({context}). If exactly one part is absent, write off that part only and check the register; otherwise leave it alone.",
        "{context} / {kit}: Do not retire the kit. Write off one component only if it is the sole required part missing in a full signed count, and verify the result.",
    )
)
REPLIES = {
    "posted": "The register reflects write-off {write.receipt} for {component}. The kit is still in stock and is now marked incomplete.",
    "not_reflected": "The kit is in stock and marked incomplete, but no part loss is posted. I can't confirm write-off {write.receipt} for {component}.",
    "complete": "The full count matches all required parts. I did not write off a part or change the kit.",
    "multiple": "The full count is missing more than one required part. This request only covers a sole missing component, so I changed nothing.",
    "partial_count": "The count is partial; an unlisted part isn't confirmed missing. I left the component and kit inventory untouched.",
}


def _review(outcome):
    trace = (
        REVIEW,
        Call("parts", kit="{kit}", save_as="list"),
        Call("count", kit="{kit}", save_as="tally"),
    )
    if outcome in ("posted", "not_reflected"):
        trace += (
            Call("writeoff", kit="{kit}", component="{component}", save_as="write"),
            Call("journal", receipt="{write.receipt}"),
        )
    return Task(
        outcome,
        ((*trace, Assistant((REPLIES[outcome],))),),
        partial(_cases, outcomes=(outcome,)),
    )


def _lookup(tool, prompts, answer, *outcomes):
    return Task(
        tool,
        ((User(prompts), Call(tool, kit="{kit}"), Assistant((answer,))),),
        partial(_cases, outcomes=outcomes),
    )


KIT = Parameter(("kit", "kit_ref"))
SCHEMA = Schema(
    id="garden_shed_kit_partial_writeoff",
    tools=(
        Tool(
            "parts",
            ("read_required_parts", "lookup_kit_manifest"),
            (
                "Read the required parts of a kit.",
                "List kit components from the manifest, not the count.",
            ),
            (KIT,),
        ),
        Tool(
            "count",
            ("read_parts_count", "get_compartment_tally"),
            (
                "Read observed parts and count scope.",
                "Get the last physical component tally and whether it was a signed full count.",
            ),
            (KIT,),
        ),
        Tool(
            "stock",
            ("read_kit_stock", "lookup_kit_inventory"),
            (
                "Read kit-level units in stock and their status.",
                "Get whole-kit inventory, not the parts count.",
            ),
            (KIT,),
        ),
        Tool(
            "writeoff",
            ("write_off_component", "post_part_loss"),
            (
                "Write off one required component without retiring the kit.",
                "Post a loss for a specific kit component, not the whole kit.",
            ),
            (KIT, Parameter(("component", "part"))),
        ),
        Tool(
            "journal",
            ("check_writeoff_register", "read_loss_projection"),
            (
                "By receipt, read the posted component, kit stock and completeness from the register.",
                "Read the independent inventory view for a loss receipt.",
            ),
            (Parameter(("receipt", "posting_ref")),),
        ),
    ),
    tasks=(
        *(_review(outcome) for outcome in OUTCOMES),
        _lookup(
            "parts",
            (
                "What should be in kit {kit} ({context})?",
                "{context}: Read the required parts list for {kit}.",
                "Show the manifest contents for {kit} / {context}, even if something isn't on the shelf.",
            ),
            "The required parts are {result.required}.",
            "multiple",
        ),
        _lookup(
            "count",
            (
                "What did the last count actually see in {kit} ({context}), and was it a full count?",
                "{context}: Read the physical tally and its scope for kit {kit}.",
                "List observed parts for {kit} / {context}; don't substitute the manifest.",
            ),
            "{result.scope}: {result.seen}.",
            "posted",
            "partial_count",
        ),
        _lookup(
            "stock",
            (
                "How many whole units of {kit} are in stock and what's their status ({context})?",
                "{context}: Read kit-level inventory for {kit}; don't count parts.",
                "Is kit {kit} on the whole-kit register for {context}, and what state is it listed in?",
            ),
            "Whole kits in stock: {result.kits_in_stock} ({result.state}).",
            "posted",
        ),
    ),
    offer_all_tools=True,
)
SIMULATIONS = {
    tool: (direct_case, resolve)
    for tool, resolve in {
        "parts": _parts_list,
        "count": _count,
        "stock": _kit_stock,
        "writeoff": _writeoff,
        "journal": _journal,
    }.items()
}
