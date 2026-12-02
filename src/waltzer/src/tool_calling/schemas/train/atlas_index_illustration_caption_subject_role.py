"""Assign atlas caption places to their documented roles, not their order."""

from collections import defaultdict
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

_PLACES = (
    "Green Cut",
    "Larch Ness",
    "Croft End",
    "Little Fell",
    "Reed Bank",
    "West Carr",
    "Fern Moor",
    "Fox Holme",
)
_FEATURES = (
    "quay",
    "viaduct",
    "bell tower",
    "lock gates",
    "lime kiln",
    "mill",
    "footbridge",
    "market hall",
)
_CREATORS = ("H. Bell", "N. Crewe", "A. Moss", "R. Ward", "M. Fell")
_MODES = ("reversed_fields", "correct_fields", "unattributed", "conflicting_sources")


def _fixtures():
    rng = Random(49226)
    modes = list(_MODES) * 180
    rng.shuffle(modes)
    codes = iter(rng.sample(range(0x1000, 0xFFFF), 2 * len(modes)))
    for mode in modes:
        entry, docket = (f"{next(codes):04X}" for _ in range(2))
        depicted, studio = rng.sample(_PLACES, 2)
        feature, creator = rng.choice(_FEATURES), rng.choice(_CREATORS)
        # Either attribution can come first, independently of the current index fields.
        phrases = [f"{feature} at {depicted}", f"engraved by {creator} in {studio}"]
        rng.shuffle(phrases)
        caption = "; ".join(phrases)
        caption_roles = (depicted, studio)
        if mode == "unattributed":
            places = rng.sample((depicted, studio), 2)
            caption = f"{feature}, {creator}; {places[0]} / {places[1]}"
            caption_roles = None
            note = {
                "note": "Two place names copied without role labels; no attribution survives."
            }
        elif mode == "conflicting_sources":
            note = {"scene": studio, "workroom": depicted}
        else:
            note = {"scene": depicted, "workroom": studio}
        if mode == "reversed_fields" or (
            mode in ("unattributed", "conflicting_sources") and rng.getrandbits(1)
        ):
            index = {"subject": studio, "creator_place": depicted}
        else:
            index = {"subject": depicted, "creator_place": studio}
        yield entry, (docket, caption, creator, note, index, caption_roles, mode)


_ENTRIES = dict(_fixtures())
_DOCKETS = {docket: note for docket, _, _, note, _, _, _ in _ENTRIES.values()}
_BY_MODE = defaultdict(list)
for _entry, (_docket, _, _, _, _, _, _mode) in _ENTRIES.items():
    _BY_MODE[_mode].append({"entry": _entry, "docket": _docket})


def _caption(entry):
    docket, caption, *_ = _ENTRIES[entry]
    return {"text": caption, "docket": docket}


def _docket(docket):
    return _DOCKETS[docket]


def _current(entry):
    return _ENTRIES[entry][4]


def _credit(entry):
    return {"engraver": _ENTRIES[entry][2]}


def _assign(entry, subject, creator_place):
    docket, _, _, _, current, caption_roles, _ = _ENTRIES[entry]
    printer = _DOCKETS[docket]
    proposed = (subject, creator_place)
    if (
        not subject
        or not creator_place
        or subject == creator_place
        or proposed != caption_roles
        or proposed != (printer.get("scene"), printer.get("workroom"))
        or (current["subject"], current["creator_place"]) != (creator_place, subject)
    ):
        return {"status": "refused"}
    return {"status": "corrected"}


def _cases(rng, count, *, mode=None):
    pool = (
        _BY_MODE[mode]
        if mode
        else [case for group in _BY_MODE.values() for case in group]
    )
    return rng.sample(pool, count)


def _attributed_cases(rng, count):
    return rng.sample(
        [
            case
            for mode, group in _BY_MODE.items()
            if mode != "unattributed"
            for case in group
        ],
        count,
    )


ENTRY = Parameter(("entry", "illustration_id"))
DOCKET = Parameter(("docket", "printer_ticket"))
CAPTION = Call("caption", entry="{entry}", save_as="caption")
CURRENT = Call("current", entry="{entry}", save_as="index")
REVIEW = User(
    (
        "Check illustration {entry}. Correct any reversed place fields only if the caption and printer's docket independently agree on what was depicted and where it was engraved.",
        "For {entry}, fix swapped subject and creator locations if both the caption and the original printer's docket assign the same roles. Leave unclear or conflicting records alone.",
        "Audit the two place fields on {entry}; put them in the right roles only if the caption and printer's docket agree. Don't overwrite uncertainty.",
    )
)


def _review_trace(mode):
    steps = (
        REVIEW,
        CAPTION,
        Call("docket", docket="{caption.docket}", save_as="proof"),
    )
    if mode == "unattributed":
        return (
            *steps,
            Assistant(
                (
                    "Left the index unchanged. The surviving wording does not identify which place was depicted and which was the engraver's workplace.",
                )
            ),
        )
    if mode == "conflicting_sources":
        return (
            *steps,
            Assistant(
                (
                    "No correction. The docket puts the scene at {proof.scene} and the workroom at {proof.workroom}, the reverse of the caption's attributions.",
                )
            ),
        )
    steps += (CURRENT,)
    if mode == "correct_fields":
        return (
            *steps,
            Assistant(
                (
                    "The two sources agree, and the index already lists {index.subject} as depicted and {index.creator_place} as the engraving location.",
                )
            ),
        )
    return (
        *steps,
        Call(
            "assign",
            entry="{entry}",
            subject="{proof.scene}",
            creator_place="{proof.workroom}",
        ),
        Assistant(
            (
                "Index {result.status}: {proof.scene} is depicted; {proof.workroom} is where it was engraved.",
            )
        ),
    )


SIMULATIONS = {
    "caption": (direct_case, _caption),
    "docket": (direct_case, _docket),
    "current": (direct_case, _current),
    "credit": (direct_case, _credit),
    "assign": (direct_case, _assign),
}

SCHEMA = Schema(
    id="atlas_index_illustration_caption_subject_role",
    offer_all_tools=True,
    tools=(
        Tool(
            "caption",
            ("read_printed_caption", "transcribe_atlas_legend"),
            (
                "Read the original caption and its associated docket ID.",
                "Get printed illustration wording and the printer docket reference.",
            ),
            (ENTRY,),
        ),
        Tool(
            "docket",
            ("read_printer_docket", "lookup_print_worksheet"),
            (
                "Read the printer's independently recorded scene and workroom attributions.",
                "Fetch the original printer's notes on the two place roles.",
            ),
            (DOCKET,),
        ),
        Tool(
            "current",
            ("read_atlas_place_fields", "get_index_place_roles"),
            (
                "Read the currently indexed subject and creator places.",
                "Get the two place fields as cataloged, without checking them.",
            ),
            (ENTRY,),
        ),
        Tool(
            "credit",
            ("get_engraver_credit", "read_maker_register"),
            (
                "Read the engraver's name as recorded in the credits register.",
                "Look up the credited engraver, not either place role.",
            ),
            (ENTRY,),
        ),
        Tool(
            "assign",
            ("correct_illustration_places", "set_index_place_roles"),
            (
                "Write the depicted place and engraving place to their separate fields.",
                "Replace both atlas index place fields with the specified assignments.",
            ),
            (
                ENTRY,
                Parameter(("subject", "depicted_place")),
                Parameter(("creator_place", "engraving_place")),
            ),
        ),
    ),
    tasks=(
        *(
            Task(mode, (_review_trace(mode),), partial(_cases, mode=mode))
            for mode in _MODES
        ),
        Task(
            "quote_caption",
            (
                (
                    User(
                        (
                            "Quote the printed caption for {entry} and give its docket ID. No edits.",
                            "What exactly does the legend on {entry} say, and which printer docket goes with it?",
                            "Open the caption transcription for {entry}, with its docket reference.",
                        )
                    ),
                    CAPTION,
                    Assistant(("“{caption.text}”. Printer docket {caption.docket}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_docket",
            (
                (
                    User(
                        (
                            "What scene and workroom does printer docket {docket} document? Just read the docket.",
                            "Pull the location attributions from {docket}, the printer's worksheet.",
                            "Check only original docket {docket} for its scene and engraving-location notes.",
                        )
                    ),
                    Call("docket", docket="{docket}"),
                    Assistant(
                        (
                            "Printer docket: scene at {result.scene}, workroom at {result.workroom}.",
                        )
                    ),
                ),
            ),
            _attributed_cases,
        ),
        Task(
            "read_index",
            (
                (
                    User(
                        (
                            "What two place values are presently indexed on {entry}? Don't verify or update them.",
                            "Show the subject and creator places exactly as cataloged for {entry}.",
                            "Read the current place fields for {entry}, not the original caption.",
                        )
                    ),
                    CURRENT,
                    Assistant(
                        (
                            "Currently indexed: subject {index.subject}; creator place {index.creator_place}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "read_credit",
            (
                (
                    User(
                        (
                            "Who is named as the engraver for {entry} in the credits register?",
                            "Give me only the credited engraver for {entry} from the maker register.",
                            "Look up {entry}'s engraver credit, not the place where they worked.",
                        )
                    ),
                    Call("credit", entry="{entry}"),
                    Assistant(("The credits register names {result.engraver}.",)),
                ),
            ),
            _cases,
        ),
    ),
)
