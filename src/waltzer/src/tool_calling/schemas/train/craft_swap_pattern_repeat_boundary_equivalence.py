"""Offline repeat-strip equivalence under documented orientation rules."""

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


def _rotate(strip, offset):
    return strip[offset:] + strip[:offset]


def _fit(left, right, turn, offset):
    if len(left) != len(right):
        return "different"
    strip = left[::-1] if turn == "reverse" else left
    aligned = _rotate(strip, offset)
    if "?" not in aligned + right and aligned == right:
        return "equal"
    if all(a == b or "?" in (a, b) for a, b in zip(aligned, right)):
        return "unresolved"
    return "different"


def _offsets(left, start):
    return range(len(left)) if start == "cyclic" else (0,)


def _equivalence(left, right, start, flip):
    def classify(turn):
        states = {_fit(left, right, turn, n) for n in _offsets(left, start)}
        return next(s for s in ("equal", "unresolved", "different") if s in states)

    forward = classify("forward")
    reverse = classify("reverse") if flip == "allow" else "barred"
    status = next(
        s for s in ("equal", "unresolved", "different") if s in (forward, reverse)
    )
    return {"status": status, "forward": forward, "reverse": reverse}


def _alignment(left, right, turn, offset):
    return {"status": _fit(left, right, turn, int(offset))}


def _symmetry(strip, turn):
    # A self-alignment constrains whole position cycles, not just adjacent pairs.
    exact, possible = [], []
    length = len(strip)
    for offset in range(length):
        unseen = set(range(length))
        uncertain = False
        while unseen:
            first = index = unseen.pop()
            orbit = [strip[index]]
            while True:
                index = (
                    -1 - index - offset if turn == "reverse" else index + offset
                ) % length
                if index == first:
                    break
                unseen.remove(index)
                orbit.append(strip[index])
            if len(set(orbit) - {"?"}) > 1:
                break
            uncertain |= len(orbit) > 1 and "?" in orbit
        else:
            (possible if uncertain else exact).append(str(offset))
    return {"exact": ",".join(exact) or "-", "possible": ",".join(possible) or "-"}


def _policy(start, flip):
    return {
        "orientations": "forward and reverse" if flip == "allow" else "forward only",
        "offsets": "every starting cell" if start == "cyclic" else "offset zero only",
    }


def _review(calculated, hand_note):
    return {"review": "agree" if calculated == hand_note else "disagree"}


def _cases(rng, count):
    for _ in range(count):
        a, b, c = rng.sample("xomvnk", 3)
        left = rng.choice(
            (
                a + b + a + b,
                a + b + b + a,
                a + b + c + a,
                a + a + b + c + b,
                a + b + c + b + c,
            )
        )
        offset = rng.randrange(len(left))
        right = rng.choice(
            (
                left,
                _rotate(left, offset),
                _rotate(left[::-1], offset),
                left[:-1] + c,
                left[:-1],
            )
        )
        if rng.randrange(3) == 0:
            i = rng.randrange(len(right))
            right = right[:i] + "?" + right[i + 1 :]
        for i in rng.sample(
            range(len(left)), rng.choices((0, 1, 2), weights=(6, 2, 1))[0]
        ):
            left = left[:i] + "?" + left[i + 1 :]
        yield {
            "left": left,
            "right": right,
            "start": rng.choice(("cyclic", "fixed")),
            "flip": rng.choice(("allow", "bar")),
            "turn": rng.choice(("forward", "reverse")),
            "offset": str(offset),
            "hand_note": rng.choice(("equal", "different", "unresolved")),
        }


PAIR = "Strips {left} and {right}; ? is an unread cell."
RULE = "Rule card: start={start}, flip={flip}."
EQUIVALENCE = Call(
    "equivalence", left="{left}", right="{right}", start="{start}", flip="{flip}"
)


def _task(id, variants, calls, reply):
    return Task(id, ((User(variants), *calls, Assistant((reply,))),), _cases)


SCHEMA = Schema(
    "craft_swap_pattern_repeat_boundary_equivalence",
    (
        Tool(
            "equivalence",
            ("compare_repeat_strips", "find_allowed_matches"),
            (
                "Compare strips for cyclic or fixed starts and allowed or barred flips.",
                "Find proven or possible equality under documented start and reflection rules.",
            ),
            (
                Parameter(("left", "first")),
                Parameter(("right", "second")),
                Parameter(("start", "start_rule")),
                Parameter(("flip", "mirror_rule")),
            ),
        ),
        Tool(
            "alignment",
            ("check_one_alignment", "fit_at_boundary"),
            (
                "Compare a single alignment: choose forward or reverse, then shift left by the offset.",
                "Test one specified turn and left shift, without searching other alignments.",
            ),
            (
                Parameter(("left", "first")),
                Parameter(("right", "second")),
                Parameter(("turn", "orientation")),
                Parameter(("offset", "shift")),
            ),
        ),
        Tool(
            "symmetry",
            ("list_repeat_symmetries", "self_align_strip"),
            (
                "List exact and possible self-alignments for one turn by left-shift offset.",
                "Find which rotations or reflected rotations preserve this one strip.",
            ),
            (Parameter(("strip", "repeat")), Parameter(("turn", "orientation"))),
        ),
        Tool(
            "policy",
            ("read_boundary_policy", "expand_orientation_rule"),
            (
                "Explain which turns and starts a rule card permits.",
                "Read start and flip rules without comparing strips.",
            ),
            (Parameter(("start", "start_rule")), Parameter(("flip", "mirror_rule"))),
        ),
        Tool(
            "review",
            ("compare_hand_verdict", "audit_repeat_verdict"),
            (
                "Check the computed equivalence verdict against an independent hand note.",
                "Flag agreement or disagreement between formal and observed verdicts.",
            ),
            (
                Parameter(("calculated", "computed")),
                Parameter(("hand_note", "observer")),
            ),
        ),
    ),
    (
        _task(
            "allowed_equivalence",
            (
                PAIR + " " + RULE + " Are they equivalent under those rules?",
                RULE
                + " Can I label these repeats interchangeable based on certain evidence? "
                + PAIR,
                PAIR
                + " "
                + RULE
                + " Check every permitted boundary; separate certainty from possible matches.",
            ),
            (EQUIVALENCE,),
            "Overall: {result.status}. Forward: {result.forward}; reverse: {result.reverse}. No labels changed.",
        ),
        _task(
            "single_alignment",
            (
                PAIR
                + " Test turn={turn}, then left-shift the first strip by {offset}; don't search other alignments.",
                "Try only orientation {turn} and left shift {offset}. Do the cells align? "
                + PAIR,
                PAIR
                + " With the first strip {turn} and shifted left {offset}, check that specific join.",
            ),
            (
                Call(
                    "alignment",
                    left="{left}",
                    right="{right}",
                    turn="{turn}",
                    offset="{offset}",
                ),
            ),
            "That alignment is {result.status}.",
        ),
        _task(
            "self_symmetry",
            (
                "Find self-matching left shifts of {left} with turn={turn}; ? is unread. Separate exact and possible shifts.",
                "For {left}, which offsets preserve the strip when you use {turn} orientation? ? is an unread cell.",
                "Map {left} against itself, using {turn} then each left shift. Give exact and possible symmetries (? is unread).",
            ),
            (Call("symmetry", strip="{left}", turn="{turn}"),),
            "Exact offsets: {result.exact}; possible only: {result.possible}.",
        ),
        _task(
            "policy_only",
            (
                RULE
                + " Explain permitted turns and starts; don't inspect any repeats.",
                "I just need the orientations and boundary positions the swap allows. "
                + RULE,
                RULE + " Interpret the card before I send you any strips.",
            ),
            (Call("policy", start="{start}", flip="{flip}"),),
            "Use {result.orientations}, at {result.offsets}.",
        ),
        _task(
            "hand_review",
            (
                PAIR
                + " "
                + RULE
                + " Our hand verdict was {hand_note}. Check it against the computed verdict.",
                "The separate inspection says {hand_note}; independently compute and compare. "
                + PAIR
                + " "
                + RULE,
                RULE
                + " "
                + PAIR
                + " Audit the hand note ({hand_note}) against a calculation using the rule card.",
            ),
            (
                EQUIVALENCE,
                Call(
                    "review",
                    calculated="{result.status}",
                    hand_note="{hand_note}",
                    save_as="audit",
                ),
            ),
            "Computed: {result.status}; hand note: {hand_note}. They {audit.review}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("equivalence", _equivalence),
        ("alignment", _alignment),
        ("symmetry", _symmetry),
        ("policy", _policy),
        ("review", _review),
    )
}
