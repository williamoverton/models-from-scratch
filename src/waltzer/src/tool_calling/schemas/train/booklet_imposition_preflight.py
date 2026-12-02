"""Plan saddle-stitch imposition without rewriting a reader-order PDF."""

from collections import deque
from functools import partial
from hashlib import sha256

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


def _job(job):
    layout, pages, allowance, edge, failure, blanks = sha256(job.encode()).digest()[:6]
    order = "reader" if layout % 3 else "imposed"
    page_count = 12 + pages % 37
    if order == "imposed":
        page_count += -page_count % 4
    return {
        "pdf": f"BKF-{job[3:]}",
        "order": order,
        "pages": page_count,
        "binding": ("left", "right")[edge % 2],
        "blank_limit": allowance % 4,
        "blanks_at": ("end", "before back cover")[blanks % 2],
        "fault": failure % 5,
    }


def _inspect(job):
    data = _job(job)
    return {
        "pdf": data["pdf"],
        "order": data["order"],
        "pages": data["pages"],
        "binding": data["binding"],
        "blank_limit": data["blank_limit"],
        "blanks_at": data["blanks_at"],
        "blanks_needed": -data["pages"] % 4,
    }


def _binding_spec(job):
    data = _job(job)
    return {
        "method": "saddle stitch",
        "pages_per_sheet": 4,
        "edge": data["binding"],
        "max_added_blanks": data["blank_limit"],
        "blank_placement": data["blanks_at"],
    }


def _reference_job(reference, *kinds):
    kind, _, suffix = reference.partition("-")
    if (
        kind not in kinds
        or len(suffix) != 6
        or not suffix.isascii()
        or not suffix.isdecimal()
    ):
        return None
    return _job(f"BK-{suffix}")


def _preview_blanks(data):
    blanks = -data["pages"] % 4
    return (
        blanks if data["order"] == "reader" and blanks <= data["blank_limit"] else None
    )


def _layout(pdf, binding, added_blanks, placement):
    data = _reference_job(pdf, "BKF")
    if data is None:
        return {"status": "invalid reader PDF reference"}
    blanks = _preview_blanks(data)
    if blanks is None or int(added_blanks) != blanks:
        return {"status": "cannot plan with those page slots"}
    if binding != data["binding"] or placement != data["blanks_at"]:
        return {"status": "binding spec mismatch"}
    _, sheets = _rendered_layout(data, blanks)
    front, _ = sheets[0]
    return {
        "preview": f"BKP-{pdf[4:]}",
        "sheets": len(sheets),
        "blanks": blanks,
        "outer_front": f"{front[0]} | {front[1]}",
    }


def _verify(layout, binding):
    data = _reference_job(layout, "BKF", "BKP")
    if data is None:
        return {"layout": layout, "finding": "invalid layout reference"}
    existing = layout.startswith("BKF-")
    if existing and data["order"] == "reader":
        return {"layout": layout, "finding": "reader pages, not imposed sheets"}

    blanks = 0 if existing else _preview_blanks(data)
    if blanks is None:
        return {"layout": layout, "finding": "preview does not exist for this job"}

    actual_edge, observed = _rendered_layout(data, blanks)
    pages = _reader_slots(data["pages"], blanks, data["blanks_at"])

    if binding != actual_edge:
        finding = "fold direction does not match the binding edge"
    elif observed != _sheets(pages, binding):
        finding = "inside sheet pairs do not nest in reader order"
    else:
        finding = "sheet pairs and fold direction pass"
    return {"layout": layout, "finding": finding}


def _rendered_layout(data, blanks):
    """Simulate the asset's rendered sides, independently of the expected slot map."""
    edge = data["binding"]
    if data["fault"] == 1:
        edge = "right" if edge == "left" else "left"

    slots = deque(range(1, data["pages"] + 1))
    if blanks:
        cover = slots.pop() if data["blanks_at"] == "before back cover" else None
        slots.extend(["blank"] * blanks)
        if cover is not None:
            slots.append(cover)

    sheets = []
    while slots:
        front = (slots.pop(), slots.popleft())
        back = (slots.popleft(), slots.pop())
        sheets.append((front[::-1], back[::-1]) if edge == "right" else (front, back))
    if data["fault"] == 2:
        front, back = sheets[-1]
        sheets[-1] = back, front
    return edge, sheets


def _reader_slots(page_count, blanks, placement):
    pages = list(range(1, page_count + 1))
    at = page_count if placement == "end" else page_count - 1
    pages[at:at] = ["blank"] * blanks
    return pages


def _pairs(slots, sheet, binding):
    offset = 2 * (sheet - 1)
    front = (slots - offset, 1 + offset)
    back = (2 + offset, slots - 1 - offset)
    return (front[::-1], back[::-1]) if binding == "right" else (front, back)


def _sheets(pages, binding):
    return [
        tuple(
            (pages[left - 1], pages[right - 1])
            for left, right in _pairs(len(pages), sheet, binding)
        )
        for sheet in range(1, len(pages) // 4 + 1)
    ]


def _sheet_map(total_slots, sheet, binding):
    front, back = _pairs(int(total_slots), int(sheet), binding)
    return {"front": f"{front[0]} | {front[1]}", "back": f"{back[0]} | {back[1]}"}


def _cases(rng, count, *, route=None):
    for case_index in range(count):
        while True:
            job = f"BK-{rng.randrange(100000, 999999)}"
            data = _job(job)
            branch = (
                0
                if data["order"] == "imposed"
                else 1
                if _preview_blanks(data) is not None
                else 2
            )
            if route is not None and route != branch:
                continue
            if route == 1 and count >= 3:
                # Keep passing previews and both rendering faults in the training batch.
                finding = data["fault"] if data["fault"] in (1, 2) else 0
                if finding != case_index % 3:
                    continue
            slots = data["pages"] + -data["pages"] % 4
            yield {
                "job": job,
                "file": data["pdf"],
                "edge": data["binding"],
                "slots": str(slots),
                "sheet": str(rng.randint(1, slots // 4)),
            }
            break


JOB = Parameter(("job", "booklet_job"))
BINDING = Parameter(("binding", "bound_edge"))

PREFLIGHT = User(
    (
        "Preflight the saddle-stitched booklet {job}. Verify an existing imposition as-is. For reader order, plan and verify a preview with the fewest approved blanks, or stop if the allowance is too low. Don't change the PDF.",
        "Can you check binding on {job}? If it already has sheet spreads, verify those. If it's reader pages, verify a preview after padding to the next multiple of four within the job's allowance; otherwise report the blocker.",
        "For {job}, verify the existing sheets if imposed. If not, use only permitted blank slots to plan and verify a saddle-stitch preview. If that isn't enough, leave it alone and tell me why.",
    )
)
INSPECT = Call("inspect", job="{job}", save_as="file_info")

SCHEMA = Schema(
    id="booklet_imposition_preflight",
    offer_all_tools=True,
    tools=(
        Tool(
            "inspect",
            ("inspect_booklet_pdf", "read_booklet_order"),
            (
                "Identify reader versus imposed order, page slots, and approved padding and binding for the current file.",
                "Read the current booklet file reference, page order, slot count and job imposition settings.",
            ),
            (JOB,),
        ),
        Tool(
            "spec",
            ("read_binding_spec", "get_booklet_job_ticket"),
            (
                "Read planned binding method, edge and blank rules; doesn't inspect a PDF.",
                "Pull binding and permitted padding from the job ticket only.",
            ),
            (JOB,),
        ),
        Tool(
            "layout",
            ("plan_saddle_stitch", "build_sheet_preview"),
            (
                "Preview reader pages as sheets with the specified blank count and placement, without editing the PDF.",
                "Build a temporary saddle-stitch layout for the chosen binding edge and blank slots; keep reader pages intact.",
            ),
            (
                Parameter(("pdf", "reader_file")),
                BINDING,
                Parameter(("added_blanks", "blank_count")),
                Parameter(("placement", "blank_position")),
            ),
        ),
        Tool(
            "verify",
            ("verify_imposed_layout", "check_fold_sequence"),
            (
                "Check sheet nesting and fold direction on an existing imposed PDF or preview for the expected edge.",
                "Verify an imposed asset's sheet pairing and binding orientation; does not impose pages.",
            ),
            (Parameter(("layout", "layout_ref")), BINDING),
        ),
        Tool(
            "map",
            ("get_expected_sheet_pairs", "map_saddle_stitch_sheet"),
            (
                "Compute front/back slot numbers left to right for a sheet (1 is outermost); no file is needed.",
                "Calculate one expected sheet with a total slot count multiple of four and the specified binding edge.",
            ),
            (
                Parameter(("total_slots", "slot_count")),
                Parameter(("sheet", "sheet_index")),
                BINDING,
            ),
        ),
    ),
    tasks=(
        Task(
            "preflight_01",
            (
                (
                    PREFLIGHT,
                    INSPECT,
                    Call(
                        "verify",
                        layout="{file_info.pdf}",
                        binding="{file_info.binding}",
                    ),
                    Assistant(
                        (
                            "Checked existing imposed PDF {result.layout} for {file_info.binding} binding: {result.finding}. I did not reimpose it.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=0),
        ),
        Task(
            "preflight_02",
            (
                (
                    PREFLIGHT,
                    INSPECT,
                    Call(
                        "layout",
                        pdf="{file_info.pdf}",
                        binding="{file_info.binding}",
                        added_blanks="{file_info.blanks_needed}",
                        placement="{file_info.blanks_at}",
                        save_as="plan",
                    ),
                    Call(
                        "verify", layout="{plan.preview}", binding="{file_info.binding}"
                    ),
                    Assistant(
                        (
                            "Preview {result.layout}: {plan.sheets} sheets and {plan.blanks} added blank slots. For {file_info.binding} binding, {result.finding}. The source is unchanged.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=1),
        ),
        Task(
            "preflight_03",
            (
                (
                    PREFLIGHT,
                    INSPECT,
                    Assistant(
                        (
                            "The {file_info.pages} reader pages need {file_info.blanks_needed} blank slots, but the job permits {file_info.blank_limit}. I didn't build a preview or change the PDF.",
                        )
                    ),
                ),
            ),
            partial(_cases, route=2),
        ),
        Task(
            "ticket_readout",
            (
                (
                    User(
                        (
                            "Check the binding ticket for {job}: what method and edge are specified, and what are the blank-page rules?",
                            "Before I export {job}, read me the binding and padding settings from the job ticket, not the PDF.",
                            "I don't need an imposition yet. What binding edge and blank allowance and placement are we working with for {job}?",
                        )
                    ),
                    Call("spec", job="{job}"),
                    Assistant(
                        (
                            "{result.method}, {result.edge} edge, {result.pages_per_sheet} slots per sheet. At most {result.max_added_blanks} added blanks, placed {result.blank_placement}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "sheet_math",
            (
                (
                    User(
                        (
                            "No file to inspect: for {slots} saddle-stitch slots and {edge} binding, which slots are on each side of sheet {sheet}, counting from the outside?",
                            "What are the left-to-right front and back slot pairs on sheet {sheet} (outside is 1) for {slots} total slots bound on the {edge}?",
                            "Calculate the expected pairs for sheet {sheet}, outer sheet first, for a {slots}-slot saddle stitch bound on the {edge}.",
                        )
                    ),
                    Call(
                        "map", total_slots="{slots}", sheet="{sheet}", binding="{edge}"
                    ),
                    Assistant(
                        ("Left to right: front {result.front}; back {result.back}.",)
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_supplied",
            (
                (
                    User(
                        (
                            "Is the imposed file {file} nested correctly for {edge} binding? Just verify it.",
                            "Verify the folds and sheet pairing on {file} for a {edge} binding edge. Don't generate a new set of spreads.",
                            "Can you check {file} as supplied against {edge}-edge binding? I want the verification finding, not a new imposition.",
                        )
                    ),
                    Call("verify", layout="{file}", binding="{edge}"),
                    Assistant(
                        ("{result.layout}: {result.finding}. No new layout made.",)
                    ),
                ),
            ),
            partial(_cases, route=0),
        ),
    ),
)

SIMULATIONS = {
    "inspect": (direct_case, _inspect),
    "spec": (direct_case, _binding_spec),
    "layout": (direct_case, _layout),
    "verify": (direct_case, _verify),
    "map": (direct_case, _sheet_map),
}
