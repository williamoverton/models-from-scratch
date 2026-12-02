"""Keep pair-level inventory notes distinct from corroborated piece conditions."""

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

MARKS = (
    "edge thinning",
    "pale flecks",
    "creased corner",
    "fringe gap",
    "dull band",
    "uneven color",
)
PAIR_NOTES = (
    "Wear noted; piece unspecified",
    "One piece shows fading",
    "Fringe concern, side not noted",
    "Small mark somewhere in pair",
    "Condition noted on one piece",
)
OUTCOMES = ("match", "unreadable", "disagree")


def _fixtures():
    rng = Random(42073)
    ids = iter(rng.sample(range(10000, 99999), 5000))
    pairs, slips = {}, {}
    pools = {mode: [] for mode in OUTCOMES}
    for mode in OUTCOMES:
        for _ in range(240):
            pair, slip = f"PR-{next(ids)}", f"SC-{next(ids)}"
            left, right = f"P-{next(ids)}", f"P-{next(ids)}"
            tags = rng.sample(
                ("Amber", "Birch", "Clay", "Fern", "Indigo", "Pearl", "Rust"), 2
            )
            piece_on_photo = rng.randrange(2)
            photo_tag = tags[piece_on_photo]
            photo_mark, another_mark = rng.sample(MARKS, 2)
            observed_tag, observed_mark = photo_tag, photo_mark
            if mode == "unreadable":
                photo_tag = rng.choice(("cropped", "illegible", "out of frame"))
            elif mode == "disagree":
                if rng.choice((True, False)):
                    observed_tag = tags[1 - piece_on_photo]
                else:
                    observed_mark = another_mark
            pairs[pair] = (
                dict(zip(tags, (left, right))),
                photo_tag,
                photo_mark,
                slip,
                rng.choice(PAIR_NOTES),
            )
            slips[slip] = (pair, observed_tag, observed_mark)
            pools[mode].append(pair)
    return pairs, slips, pools


PAIRS, SLIPS, POOLS = _fixtures()


def _photo(pair):
    _, tag, mark, slip, _ = PAIRS[pair]
    return {"tag": tag, "mark": mark, "slip": slip}


def _labels(pair):
    (first, second) = PAIRS[pair][0].items()
    return {"first": f"{first[0]} → {first[1]}", "second": f"{second[0]} → {second[1]}"}


def _pair_note(pair):
    return {"note": PAIRS[pair][4]}


def _crosscheck(slip):
    pair, tag, mark = SLIPS[slip]
    register, photo_tag, photo_mark, _, _ = PAIRS[pair]
    if photo_tag not in register:
        return {
            "detail": f"photo tag is {photo_tag}; examiner saw {tag}",
            "piece": "unresolved",
        }
    if (tag, mark) != (photo_tag, photo_mark):
        return {
            "detail": f"examiner saw {tag} / {mark}, unlike the photo",
            "piece": "unresolved",
        }
    return {"detail": "photo and examiner agree", "piece": register[tag]}


def _record(slip, piece, mark):
    _, _, observed = SLIPS[slip]
    if piece == "unresolved" or piece != _crosscheck(slip)["piece"] or mark != observed:
        return {"receipt": "not entered"}
    return {"receipt": "condition entered"}


def _cases(rng, count, *, mode=None):
    ids = sum(POOLS.values(), []) if mode is None else POOLS[mode]
    for pair in rng.sample(ids, count):
        yield {"pair": pair, "slip_ref": PAIRS[pair][3]}


EXACT_ENTRY = User(
    (
        "For {pair}, record the photo's mark against the exact piece only if the examiner confirms both tag and condition. Otherwise leave the inventory alone.",
        "Update just the photographed piece in {pair} if its tag and visible condition match the examiner's slip. Do not update the pair.",
        "File an exact-piece condition for {pair} only with matching photo and examiner evidence. If either identity or mark is uncertain, don't file.",
    )
)


def _entry(mode):
    if mode == "match":
        end = (
            Call(
                "record",
                slip="{photo.slip}",
                piece="{check.piece}",
                mark="{photo.mark}",
            ),
            Assistant(
                (
                    "{result.receipt}: {photo.mark} for {check.piece} only. The pair note stays as it was.",
                )
            ),
        )
    else:
        end = (
            Assistant(
                (
                    "No entry made: {check.detail}. I can't assign the photo's {photo.mark} to an exact piece.",
                )
            ),
        )
    return Task(
        f"piece_entry_{mode}",
        (
            (
                EXACT_ENTRY,
                Call("photo", pair="{pair}", save_as="photo"),
                Call("crosscheck", slip="{photo.slip}", save_as="check"),
                *end,
            ),
        ),
        partial(_cases, mode=mode),
    )


PAIR = Parameter(("pair", "pair_ref"))
SLIP = Parameter(("slip", "examiner_ref"))
SCHEMA = Schema(
    id="textile_repair_inventory_paired_item_asymmetry",
    offer_all_tools=True,
    tools=(
        Tool(
            "photo",
            ("pair_detail_photo", "read_piece_image"),
            (
                "Read the photographed mark, tag and examiner slip link.",
                "Get visible condition and tag from the pair photo.",
            ),
            (PAIR,),
        ),
        Tool(
            "labels",
            ("pair_tag_register", "list_piece_labels"),
            (
                "Read each tag's registered piece ID.",
                "Resolve the two bag labels to their piece IDs.",
            ),
            (PAIR,),
        ),
        Tool(
            "pair_note",
            ("shared_condition_note", "read_pair_entry"),
            (
                "Read the pair-level note without assigning it to pieces.",
                "Retrieve the note scoped to the pair.",
            ),
            (PAIR,),
        ),
        Tool(
            "crosscheck",
            ("check_examiner_slip", "verify_photo_piece"),
            (
                "Compare the examiner's tag and mark to the photo.",
                "Identify a piece only if the independent observations match.",
            ),
            (SLIP,),
        ),
        Tool(
            "record",
            ("enter_piece_condition", "file_exact_piece_mark"),
            (
                "Record a corroborated mark for one piece.",
                "File exact-piece condition from agreeing observations only.",
            ),
            (
                SLIP,
                Parameter(("piece", "piece_id")),
                Parameter(("mark", "condition_text")),
            ),
        ),
    ),
    tasks=(
        *(_entry(mode) for mode in OUTCOMES),
        Task(
            "pair_level_note",
            (
                (
                    User(
                        (
                            "Read {pair}'s pair-level condition note. Don't assume it applies to both pieces.",
                            "What's written at pair scope for {pair}, without looking up individual pieces?",
                            "Quote the shared inventory entry for {pair}; keep its scope unchanged.",
                        )
                    ),
                    Call("pair_note", pair="{pair}"),
                    Assistant(
                        (
                            "Pair-level note: “{result.note}.” It doesn't identify an exact piece.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "registered_labels",
            (
                (
                    User(
                        (
                            "What piece IDs are registered to the two bag labels on {pair}? No condition update.",
                            "For {pair}, list the label-to-piece mappings, not the photo description.",
                            "Read both registered tags and their piece IDs for {pair}; I only need the ID mapping.",
                        )
                    ),
                    Call("labels", pair="{pair}"),
                    Assistant(("Registered labels: {result.first}; {result.second}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "existing_check",
            (
                (
                    User(
                        (
                            "Read comparison {slip_ref}. Which exact piece does the check support, if any? Don't edit the inventory.",
                            "Did examiner slip {slip_ref} corroborate the photographed piece? Just report the comparison.",
                            "Give me the corroboration result for {slip_ref}; leave the condition entries as they are.",
                        )
                    ),
                    Call("crosscheck", slip="{slip_ref}"),
                    Assistant(("Piece: {result.piece}. Comparison: {result.detail}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "photo": (direct_case, _photo),
    "labels": (direct_case, _labels),
    "pair_note": (direct_case, _pair_note),
    "crosscheck": (direct_case, _crosscheck),
    "record": (direct_case, _record),
}
