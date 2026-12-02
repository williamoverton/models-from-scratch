"""Use craft substitutes only when the kit specification and teacher record support them."""

from functools import partial
from hashlib import blake2s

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


COMPONENTS = (
    ("collage tile", "cardstock", "30 mm"),
    ("mosaic square", "craft foam", "20 mm"),
    ("weaving strip", "construction paper", "15 mm"),
    ("felt marker", "craft felt", "25 mm"),
)
PHYSICAL_BLOCKERS = (
    "the staged material or width does not match the requirement",
    "the staged lot does not cover the missing quantity",
)
APPROVAL_BLOCKER = "the teacher has not signed off on this lot for this kit"


def _draw(key):
    return blake2s(key.encode()).digest()


def _spec(kit):
    item, qty, *code = _draw(f"kit:{kit}")
    component, material, width = COMPONENTS[item % len(COMPONENTS)]
    return {
        "component": component,
        "material": material,
        "width": width,
        "missing": 3 + qty % 8,
        "trial_lot": f"L-{bytes(code[:3]).hex()}",
    }


def _shelf(kit, lot):
    spec = _spec(kit)
    if lot != spec["trial_lot"]:
        return {"status": "lot not staged for this kit"}
    observed, count = _draw(f"shelf:{kit}:{lot}")[:2]
    _, material, width = COMPONENTS[observed % len(COMPONENTS)]
    return {"material": material, "width": width, "pieces": count % 16}


def _approval(kit, lot):
    mark, *ref = _draw(f"teacher:{kit}:{lot}")
    if mark % 4 == 0:
        return {"decision": "no signed approval", "record": "none"}
    return {
        "decision": "signed approval" if mark % 4 != 1 else "declined",
        "record": f"T-{bytes(ref[:3]).hex()}",
    }


def _physical_problem(kit, lot):
    spec = _spec(kit)
    shelf = _shelf(kit, lot)
    if shelf.get("material") != spec["material"] or shelf.get("width") != spec["width"]:
        return PHYSICAL_BLOCKERS[0]
    if shelf["pieces"] < spec["missing"]:
        return PHYSICAL_BLOCKERS[1]
    return None


def _blocker(kit, lot):
    if problem := _physical_problem(kit, lot):
        return problem
    if _approval(kit, lot)["decision"] != "signed approval":
        return APPROVAL_BLOCKER
    return None


def _swap(kit, lot):
    if _blocker(kit, lot):
        return {"status": "not recorded"}
    return {
        "pieces": _spec(kit)["missing"],
        "lot": lot,
        "status": "substitution recorded",
    }


def _incomplete(kit):
    spec = _spec(kit)
    reason = _blocker(kit, spec["trial_lot"])
    if reason is None:
        return {"status": "eligible substitute available"}
    return {"status": "incomplete", "missing": spec["missing"], "reason": reason}


def _cases(rng, count, *, blocked=None, physical_only=False):
    blockers = (
        PHYSICAL_BLOCKERS if physical_only else (*PHYSICAL_BLOCKERS, APPROVAL_BLOCKER)
    )
    reason = _physical_problem if physical_only else _blocker
    for _ in range(count):
        target = rng.choice(blockers) if blocked else None
        while True:
            kit = f"K-{rng.getrandbits(30):08x}"
            lot = _spec(kit)["trial_lot"]
            if blocked is None or reason(kit, lot) == target:
                yield {"kit": kit, "lot": lot}
                break


KIT = Parameter(("kit", "kit_ref"))
LOT = Parameter(("lot", "staged_batch"))
SPEC = Call("spec", kit="{kit}", save_as="specification")
SHELF = Call(
    "shelf", kit="{kit}", lot="{specification.trial_lot}", save_as="shelf_check"
)
APPROVAL = Call(
    "approval", kit="{kit}", lot="{specification.trial_lot}", save_as="teacher"
)
FINISH = User(
    (
        "For {kit}, use the staged lot only if its material, width and quantity meet the shortage and the teacher signed off on that lot. Record the swap if it passes; otherwise mark the kit incomplete.",
        "Finish {kit}: compare the staged craft lot to the spec and check the teacher record. Log it as the substitute only with a full match, sufficient pieces and signed approval; if not, log the kit as incomplete.",
        "Either record the staged substitution for {kit}, if it matches the spec, covers all missing pieces and has signed teacher approval, or record the kit as incomplete.",
    )
)

CHECK_FIT = User(
    (
        "Does the staged craft lot for {kit} physically meet the spec and cover the shortage? Just check fit and quantity, not teacher approval.",
        "Compare the staged lot against {kit}'s material, width and missing count. Don't record a swap or look up approval.",
        "For {kit}, verify only whether the staged pieces match and there are enough. I'm deciding whether to ask the teacher.",
    )
)

SCHEMA = Schema(
    id="education_teaching_kit_component_substitution",
    offer_all_tools=True,
    tools=(
        Tool(
            "spec",
            ("read_kit_spec", "get_missing_component"),
            (
                "Read the missing craft component, required material and width, quantity, and staged lot.",
                "Look up the craft kit shortage and its staged substitute lot.",
            ),
            (KIT,),
        ),
        Tool(
            "shelf",
            ("inspect_staged_lot", "read_craft_shelf_tally"),
            (
                "Read the shelf inspection for a kit's staged lot: actual material, width and piece count.",
                "Get the independently counted and measured craft stock staged for this kit.",
            ),
            (KIT, LOT),
        ),
        Tool(
            "approval",
            ("read_teacher_signoff", "find_substitute_decision"),
            (
                "Check for documented teacher approval for this exact kit and lot.",
                "Read the teacher's signed decision or its absence for the staged substitution.",
            ),
            (KIT, LOT),
        ),
        Tool(
            "swap",
            ("record_kit_substitution", "log_craft_swap"),
            (
                "Record the staged lot as the replacement for the missing craft pieces.",
                "Save the approved, equivalent full-quantity substitution in the kit record.",
            ),
            (KIT, LOT),
        ),
        Tool(
            "incomplete",
            ("mark_kit_incomplete", "log_unfilled_kit"),
            (
                "Mark the kit incomplete when the staged substitute does not qualify.",
                "Record the unresolved kit shortage without substituting any materials.",
            ),
            (KIT,),
        ),
    ),
    tasks=(
        Task(
            "record_substitution",
            (
                (
                    FINISH,
                    SPEC,
                    SHELF,
                    APPROVAL,
                    Call("swap", kit="{kit}", lot="{specification.trial_lot}"),
                    Assistant(
                        (
                            "Recorded {result.pieces} pieces from {result.lot} as the substitute. The shelf check matched the spec and teacher approval is on record ({teacher.record}).",
                        )
                    ),
                ),
            ),
            partial(_cases, blocked=False),
        ),
        Task(
            "record_incomplete",
            (
                (
                    FINISH,
                    SPEC,
                    SHELF,
                    APPROVAL,
                    Call("incomplete", kit="{kit}"),
                    Assistant(
                        (
                            "Marked {kit} incomplete: {result.reason}. It still needs {result.missing} pieces; no substitution was recorded.",
                        )
                    ),
                ),
            ),
            partial(_cases, blocked=True),
        ),
        Task(
            "spec_before_deciding",
            (
                (
                    User(
                        (
                            "What does {kit} still need? I'm not ready to choose or record a substitute.",
                            "Read the shortage spec for {kit}; I'll decide about replacements later.",
                            "Look up the missing component and its requirements for {kit}. This isn't approval to change the kit.",
                        )
                    ),
                    SPEC,
                    Assistant(
                        (
                            "{kit} needs {specification.missing} pieces of {specification.component}: {specification.material}, {specification.width}. The staged lot is {specification.trial_lot}; nothing was changed.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "physical_match",
            (
                (
                    CHECK_FIT,
                    SPEC,
                    SHELF,
                    Assistant(
                        (
                            "The shelf check matches {specification.material} at {specification.width}, and {shelf_check.pieces} pieces cover the {specification.missing} missing. Approval was not checked and nothing was changed.",
                        )
                    ),
                ),
            ),
            partial(_cases, blocked=False, physical_only=True),
        ),
        Task(
            "physical_shortfall",
            (
                (
                    CHECK_FIT,
                    SPEC,
                    SHELF,
                    Assistant(
                        (
                            "The lot does not cover the requirement as staged. Required: {specification.missing} pieces of {specification.material}, {specification.width}. Observed: {shelf_check.pieces} of {shelf_check.material}, {shelf_check.width}. No change made.",
                        )
                    ),
                ),
            ),
            partial(_cases, blocked=True, physical_only=True),
        ),
        Task(
            "inspect_lot",
            (
                (
                    User(
                        (
                            "Read the shelf measurements and count for lot {lot} staged for {kit}.",
                            "For {kit}, what material and width did the shelf check record for {lot}, and how many pieces are there?",
                            "Give me the physical stock details for {kit}'s lot {lot}, not whether it was approved.",
                        )
                    ),
                    Call("shelf", kit="{kit}", lot="{lot}"),
                    Assistant(
                        (
                            "The shelf inspection counted {result.pieces} pieces of {result.material}, {result.width} wide.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_signoff",
            (
                (
                    User(
                        (
                            "Has the teacher signed off on lot {lot} for {kit}? Just read the record.",
                            "Look up the teacher's decision on using {lot} in {kit}, without applying a swap.",
                            "Check documented approval for {kit} and {lot}; I don't need the shelf count.",
                        )
                    ),
                    Call("approval", kit="{kit}", lot="{lot}"),
                    Assistant(
                        (
                            "Teacher decision: {result.decision}. Record: {result.record}. No change made.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "spec": (direct_case, _spec),
    "shelf": (direct_case, _shelf),
    "approval": (direct_case, _approval),
    "swap": (direct_case, _swap),
    "incomplete": (direct_case, _incomplete),
}
