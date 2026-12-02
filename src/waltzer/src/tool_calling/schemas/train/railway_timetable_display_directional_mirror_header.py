"""Compare hobby display mounting records with independent face observations."""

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


TITLES = ("Birch", "Lime", "Oak", "Cedar", "Ivy", "Fern", "Reed", "Ash", "Wren", "Pine")
DIRECTIONS = {"→": "left to right", "←": "right to left"}


def _opposite(arrow):
    return "←" if arrow == "→" else "→"


def _fixtures():
    rng = Random(41014)
    panels, scans = {}, {}
    for _ in range(780):
        panel = f"p{rng.getrandbits(40):010x}"
        scan = f"f{rng.getrandbits(40):010x}"
        print_arrow, nominal_face = (
            rng.choice(tuple(DIRECTIONS)),
            rng.choice(("direct", "mirrored")),
        )
        recorded_print = print_arrow if rng.random() < 0.89 else "not recorded"
        recorded_face = nominal_face if rng.random() < 0.89 else "not recorded"
        visible = _opposite(print_arrow) if nominal_face == "mirrored" else print_arrow
        left, right = rng.sample(TITLES, 2)
        # A distinct observer reads the placed headers and arrow, which can diverge independently.
        header_arrow = rng.choices(
            (visible, _opposite(visible), "unclear"), weights=(6, 2, 2)
        )[0]
        arrow = rng.choices(
            (visible, _opposite(visible), "blurred", "absent", "opposed pair"),
            weights=(5, 2, 1, 1, 1),
        )[0]
        if header_arrow == "→":
            roles = ("start", "end")
        elif header_arrow == "←":
            roles = ("end", "start")
        else:
            roles = rng.choice(
                (
                    ("unclear", "end"),
                    ("start", "unclear"),
                    ("start", "start"),
                    ("end", "end"),
                )
            )
        scans[scan] = (left, right, roles, arrow)
        caption = f"{rng.choice(('Foldout', 'Pocket print', 'Desk copy', 'Miniature insert'))}: {rng.choice(TITLES)} study"
        placement = (
            rng.choice(("upper", "lower", "center")),
            rng.choice(("glass", "acrylic", "bare")),
        )
        scope = rng.choice(
            (
                "face to amend not authorized",
                "replacement orientation unspecified",
                "reference copy only; no edit authority",
            )
        )
        panels[panel] = (recorded_print, recorded_face, scan, caption, placement, scope)
    return panels, scans


PANELS, SCANS = _fixtures()


def _mount(panel):
    print_arrow, face, scan, *_ = PANELS[panel]
    return {"print_reading": print_arrow, "mount": face, "scan": scan}


def _face(scan):
    left, right, roles, arrow = SCANS[scan]
    return {
        "left": f"{left}/{roles[0]}",
        "right": f"{right}/{roles[1]}",
        "viewer_arrow": arrow,
    }


def _caption(panel):
    return {"catalog_caption": PANELS[panel][3]}


def _placement(panel):
    bay, cover = PANELS[panel][4]
    return {"bay": bay, "cover": cover}


def _scope(panel):
    return {"scope": PANELS[panel][-1]}


def _compare(expected, face):
    left, right, roles, arrow = face
    checks = []
    if roles == ("start", "end"):
        headers = "→"
    elif roles == ("end", "start"):
        headers = "←"
    else:
        headers = None
        checks.append(
            "The header roles conflict."
            if roles[0] == roles[1]
            else "A header role is unclear."
        )
    if arrow not in DIRECTIONS:
        checks.append(
            f"The face arrow is {arrow}; it gives no single reading direction."
        )
    elif headers and headers != arrow:
        checks.append("The header roles and face arrow conflict.")
    if expected:
        start, end = (left, right) if expected == "→" else (right, left)
        if headers == arrow == expected:
            return f"The scan corroborates {start} to {end}."
        checks.insert(
            0, f"In the documented direction the visible titles run {start} to {end}."
        )
        if headers and headers != expected:
            checks.append("The visible start/end roles contradict the mount record.")
        if arrow in DIRECTIONS and arrow != expected:
            checks.append("The arrow points against the record.")
    else:
        if headers:
            start, end = (left, right) if headers == "→" else (right, left)
            source = (
                "The scanned headers and arrow"
                if headers == arrow
                else "The scanned headers"
            )
            checks.insert(0, f"{source} read {DIRECTIONS[headers]} ({start} to {end}).")
        if arrow in DIRECTIONS and arrow != headers:
            checks.append(f"The scanned arrow points {DIRECTIONS[arrow]}.")
        checks.append("Agreement with the mount record is unresolved.")
    return " ".join(checks)


def _cases(rng, count):
    for panel in rng.sample(tuple(PANELS), count):
        print_arrow, mount, scan, *_ = PANELS[panel]
        expected = None
        if print_arrow not in DIRECTIONS or mount == "not recorded":
            missing = (
                "print direction and mount"
                if print_arrow not in DIRECTIONS and mount == "not recorded"
                else "print direction"
                if print_arrow not in DIRECTIONS
                else "mount"
            )
            finding = f"Documented direction is unresolved: {missing} not recorded."
        else:
            expected = _opposite(print_arrow) if mount == "mirrored" else print_arrow
            finding = (
                f"Documented viewer reading is {DIRECTIONS[expected]} ({mount} mount)."
            )
        yield {
            "panel": panel,
            "scan": scan,
            "finding": finding,
            "comparison": _compare(expected, SCANS[scan]),
        }


def _task(name, prompts, steps, reply):
    return Task(name, ((User(prompts), *steps, Assistant((reply,))),), _cases)


PANEL = Parameter(("panel", "display_ref"))
READ_MOUNT = Call("mount", panel="{panel}", save_as="mount")
SCHEMA = Schema(
    id="railway_timetable_display_directional_mirror_header",
    offer_all_tools=True,
    tools=(
        Tool(
            "mount",
            ("read_mount_record", "documented_panel_orientation"),
            (
                "Read print-space reading arrow, mirror state, and linked viewer-side scan.",
                "Get documented print direction and face transform; mirrored flips left and right.",
            ),
            (PANEL,),
        ),
        Tool(
            "face",
            ("read_face_headers", "scan_viewer_header"),
            (
                "Read observed viewer-side left/right headers and arrow from a scan.",
                "Read physical face observations by scan reference, not the mounting record.",
            ),
            (Parameter(("scan", "face_ref")),),
        ),
        Tool(
            "caption",
            ("read_display_caption", "catalog_label"),
            (
                "Read the catalog caption as filed, not the printed headers.",
                "Get the panel's inventory label.",
            ),
            (PANEL,),
        ),
        Tool(
            "placement",
            ("read_case_placement", "display_housing_record"),
            (
                "Read the physical case bay and cover material.",
                "Look up the exhibit housing; no orientation interpretation.",
            ),
            (PANEL,),
        ),
        Tool(
            "scope",
            ("read_orientation_edit_scope", "face_correction_status"),
            (
                "Read approval and target scope for a display metadata correction.",
                "Inspect the archived orientation edit authority.",
            ),
            (PANEL,),
        ),
    ),
    tasks=(
        _task(
            "direction",
            (
                "From the mount record alone, which way should a viewer read {panel}?",
                "Translate {panel}'s documented print direction into viewer coordinates. No edits.",
                "Read the documented direction for {panel}, reflecting it only if the mount says to.",
            ),
            (READ_MOUNT,),
            "{finding}",
        ),
        _task(
            "verify",
            (
                "Work out the documented viewer direction for {panel}, then check the linked face headers and arrow.",
                "Does the physical header scan for {panel} agree with its mounting record? Flag unclear arrows.",
                "For {panel}, reconstruct the reading direction from the record and compare it to the face.",
            ),
            (READ_MOUNT, Call("face", scan="{mount.scan}", save_as="face")),
            "{finding} {comparison}",
        ),
        _task(
            "raw_face",
            (
                "Copy left header, right header and the observed arrow from scan {scan}.",
                "What does the face scan {scan} actually show? Don't correct it.",
                "Read {scan} as viewed; I only want the physical headers and arrow.",
            ),
            (Call("face", scan="{scan}"),),
            "Left: {result.left}; right: {result.right}; arrow: {result.viewer_arrow}.",
        ),
        _task(
            "caption",
            (
                "What catalog caption was filed for {panel}?",
                "Read the inventory label for {panel}, not its arrows.",
                "Copy the catalog title of hobby display {panel}.",
            ),
            (Call("caption", panel="{panel}"),),
            "{result.catalog_caption}.",
        ),
        _task(
            "placement",
            (
                "Which case bay and cover are assigned to {panel}?",
                "Check how {panel} is housed, not its print direction.",
                "Read the exhibit housing entry for {panel}.",
            ),
            (Call("placement", panel="{panel}"),),
            "{result.bay} bay; {result.cover} cover.",
        ),
        _task(
            "scope",
            (
                "Someone said to flip {panel}, but I have no approved target. Check what correction scope is recorded.",
                "Before altering {panel}'s orientation metadata, see if there's authority; make no change.",
                "Is any orientation correction on {panel} scoped and approved? I wasn't given a direction.",
            ),
            (Call("scope", panel="{panel}"),),
            "{result.scope}. No orientation metadata changed.",
        ),
    ),
)
SIMULATIONS = {
    "mount": (direct_case, _mount),
    "face": (direct_case, _face),
    "caption": (direct_case, _caption),
    "placement": (direct_case, _placement),
    "scope": (direct_case, _scope),
}
