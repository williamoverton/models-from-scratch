"""Split or shorten a held drawing only at an evidenced frame boundary."""

from contextvars import ContextVar

from ...schema_types import (
    Assistant,
    Call,
    Decision,
    Parameter,
    Schema,
    Task,
    Tool,
    User,
)


_active = ContextVar("exposure_case")


def _prepare(*, task_id, case):
    _active.set(case)
    return Decision(case, {"shot": case["shot"]})


def _read(field):
    def resolve(shot):
        case = _active.get()
        return case[field] if shot == case["shot"] else "No record for this shot."

    return resolve


_sheet = _read("hold")
_cue = _read("request")
_print = _read("printed")


def _apply(shot, drawing, boundary, kind):
    case = _active.get()
    if shot != case["shot"]:
        return "No record for this shot."
    hold, cue = case["hold"], case["request"]
    if (
        kind != cue["edit"]
        or drawing != hold["drawing"]
        or drawing != cue["drawing"]
        or str(cue["from"]) != boundary
        or not hold["first"] < int(boundary) <= hold["last"]
    ):
        return "Edit refused."
    return {"held_through": int(boundary) - 1}


def _split(shot, drawing, boundary, replacement):
    cue = _cue(shot)
    if isinstance(cue, str):
        return cue
    if replacement == drawing or replacement != cue.get("replacement"):
        return "Replacement refused."
    receipt = _apply(shot, drawing, boundary, "split")
    if isinstance(receipt, str):
        return receipt
    return {
        **receipt,
        "tail_drawing": replacement,
        "tail_through": _sheet(shot)["last"],
    }


def _shorten(shot, drawing, boundary):
    receipt = _apply(shot, drawing, boundary, "shorten")
    if isinstance(receipt, str):
        return receipt
    return {**receipt, "blank_through": _sheet(shot)["last"]}


def _cases(branch):
    def cases(rng, count):
        for ref in rng.sample(range(2**24), count):
            drawing, alternate, replacement = (
                f"{n:05x}" for n in rng.sample(range(2**20), 3)
            )
            first = rng.randint(2, 190)
            last = first + rng.randint(3, 18)
            kind = (
                branch
                if branch in ("split", "shorten")
                else "split"
                if branch == "same_drawing"
                else rng.choice(("split", "shorten"))
            )
            boundary = rng.randint(first + 1, last)
            if branch == "outside":
                boundary = rng.choice((first - 1, first, last + 1, last + 2))
            hold = {"drawing": drawing, "first": first, "last": last}
            request = {
                "edit": kind,
                "drawing": alternate if branch == "wrong_drawing" else drawing,
                "from": boundary,
            }
            if kind == "split":
                request["replacement"] = (
                    drawing if branch == "same_drawing" else replacement
                )
            else:
                request["replacement"] = "none"
            printed = hold.copy()
            if branch == "print_drift":
                field, value = rng.choice(
                    (("drawing", alternate), ("first", first + 1), ("last", last - 1))
                )
                printed[field] = value
            yield {
                "shot": f"{ref:06x}",
                "hold": hold,
                "request": request,
                "printed": printed,
            }

    return cases


_EDIT = User(
    (
        "Apply the timing cue for {shot} if it names the held drawing and starts inside the hold, after its first frame. A split must introduce a different drawing; shortening leaves the removed frames blank.",
        "For {shot}, check the exposure and execute its timing cue only if the drawing matches and the cut leaves frames on both sides. Swap the tail drawing for a split; leave it blank for a shortening. No split to the same drawing.",
        "Work from the recorded cue on {shot}: keep the original through the frame before the cut. Split to a different drawing or shorten to a blank tail as requested. Leave it alone if the drawing or cut does not fit the hold.",
    )
)
_AUDIT = User(
    (
        "Compare the printed hold for {shot} with the live exposure sheet. Don't edit.",
        "Does the print for {shot} agree with the sheet on drawing and both endpoints?",
        "Audit the drawing and held frame range in the preview print of {shot} against the sheet.",
    )
)
_READ_SHEET = User(
    (
        "What drawing and frames are held in the exposure sheet for {shot}?",
        "Read the current hold on {shot} from the sheet.",
        "Give me the sheet's drawing and both hold endpoints for {shot}.",
    )
)
_READ_CUE = User(
    (
        "Read the timing cue for {shot}, without applying it.",
        "What edit does the cue request on {shot}? Don't change it.",
        "Just look up the timing instruction for {shot}.",
    )
)
_SHEET = Call("sheet", save_as="sheet")
_CUE = Call("cue", save_as="cue", shot="{shot}")
_PRINT = Call("printed", save_as="printout")
_SPLIT = Call(
    "split",
    save_as="edit",
    shot="{shot}",
    drawing="{sheet.drawing}",
    boundary="{cue.from}",
    replacement="{cue.replacement}",
)
_SHORTEN = Call(
    "shorten",
    save_as="edit",
    shot="{shot}",
    drawing="{sheet.drawing}",
    boundary="{cue.from}",
)


def _task(branch, prompt, calls, answer):
    return Task(branch, ((prompt, *calls, Assistant((answer,))),), _cases(branch))


_SHOT = Parameter(("shot", "shot_ref"))
_DRAWING = Parameter(("drawing", "held_cel"))
_BOUNDARY = Parameter(("boundary", "tail_start"))
SCHEMA = Schema(
    id="animation_shot_exposure_hold_break",
    offer_all_tools=True,
    tools=(
        Tool(
            "sheet",
            ("read_exposure_hold", "get_sheet_run"),
            (
                "Read drawing and inclusive bounds on the live sheet.",
                "Look up the current held exposure.",
            ),
            (_SHOT,),
        ),
        Tool(
            "cue",
            ("read_timing_cue", "get_edit_cue"),
            (
                "Read the requested timing change.",
                "Look up the editor's cue without applying it.",
            ),
            (_SHOT,),
        ),
        Tool(
            "printed",
            ("read_exposure_print", "get_printed_hold"),
            (
                "Read the held exposure from the preview print.",
                "Inspect the separate rendered timing proof.",
            ),
            (_SHOT,),
        ),
        Tool(
            "split",
            ("split_hold", "replace_hold_tail"),
            (
                "Start a different drawing at the boundary.",
                "Break the hold into two distinct drawings.",
            ),
            (_SHOT, _DRAWING, _BOUNDARY, Parameter(("replacement", "tail_cel"))),
        ),
        Tool(
            "shorten",
            ("shorten_hold", "clear_hold_tail"),
            (
                "Clear the hold from the boundary onward.",
                "End the drawing before the specified frame.",
            ),
            (_SHOT, _DRAWING, _BOUNDARY),
        ),
    ),
    tasks=(
        _task(
            "split",
            _EDIT,
            (_SHEET, _CUE, _SPLIT),
            "Held {sheet.drawing} through {edit.held_through}; {edit.tail_drawing} runs from {cue.from} through {edit.tail_through}.",
        ),
        _task(
            "shorten",
            _EDIT,
            (_SHEET, _CUE, _SHORTEN),
            "The drawing now holds through {edit.held_through}. Frames {cue.from}–{edit.blank_through} are blank.",
        ),
        _task(
            "wrong_drawing",
            _EDIT,
            (_SHEET, _CUE),
            "No change: the cue names {cue.drawing}, but the held drawing is {sheet.drawing}.",
        ),
        _task(
            "outside",
            _EDIT,
            (_SHEET, _CUE),
            "No change: starting the tail at {cue.from} does not leave frames on both sides within {sheet.first}–{sheet.last}.",
        ),
        _task(
            "same_drawing",
            _EDIT,
            (_SHEET, _CUE),
            "No change: a split needs a different tail drawing, but the cue repeats {sheet.drawing}.",
        ),
        _task(
            "sheet",
            _READ_SHEET,
            (_SHEET,),
            "{sheet.drawing} holds from {sheet.first} through {sheet.last}.",
        ),
        _task(
            "cue",
            _READ_CUE,
            (Call("cue", save_as="cue"),),
            "The cue requests a {cue.edit} of {cue.drawing} from frame {cue.from}. Replacement cel: {cue.replacement}. Nothing was edited.",
        ),
        _task(
            "print_match",
            _AUDIT,
            (_PRINT, Call("sheet", save_as="sheet", shot="{shot}")),
            "The print agrees with the sheet: {sheet.drawing} across {sheet.first}–{sheet.last}.",
        ),
        _task(
            "print_drift",
            _AUDIT,
            (_PRINT, Call("sheet", save_as="sheet", shot="{shot}")),
            "The print shows {printout.drawing} at {printout.first}–{printout.last}, but the sheet has {sheet.drawing} at {sheet.first}–{sheet.last}. Nothing was edited.",
        ),
    ),
)

SIMULATIONS = {
    "sheet": (_prepare, _sheet),
    "cue": (_prepare, _cue),
    "printed": (_prepare, _print),
    "split": (_prepare, _split),
    "shorten": (_prepare, _shorten),
}
