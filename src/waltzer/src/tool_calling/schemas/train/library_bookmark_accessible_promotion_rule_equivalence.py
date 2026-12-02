"""Compare fictional accessible-format bookmark rules on a bounded toy suite."""

from dataclasses import dataclass, replace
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


FORMATS = {"A": "audio", "B": "braille", "L": "large print", "P": "standard print"}
CHANNELS = {"H": "home", "D": "desk"}


@dataclass(frozen=True)
class Rule:
    formats: tuple[str, ...]
    channels: tuple[str, ...]
    same_event: bool

    def accepts(self, bundle):
        if self.same_event:
            return any(
                code in self.formats and channel in self.channels and done
                for code, channel, done in bundle
            )
        return any(code in self.formats for code, _, _ in bundle) and any(
            channel in self.channels and done for _, channel, done in bundle
        )

    def describe(self):
        formats = "/".join(FORMATS[key] for key in self.formats)
        channels = "/".join(CHANNELS[key] for key in self.channels)
        if self.same_event:
            return f"one completed {formats} activity via {channels}"
        return f"a {formats} activity plus a completed activity via {channels}; may be different"


def _labels(left, right, bundle):
    return "/".join("yes" if rule.accepts(bundle) else "no" for rule in (left, right))


def _records():
    rng = Random(94723)
    for ref in rng.sample(range(10000, 99000), 440):
        a, b, c = rng.sample("ABL", 3)
        channel, other = rng.sample(tuple(CHANNELS), 2)
        left = Rule((a, b), (channel,), rng.choice((True, False)))
        right = rng.choice(
            (
                replace(left, formats=(b, a)),
                replace(left, same_event=not left.same_event),
                replace(left, formats=(b,)),
                replace(left, formats=(a, c)),
                replace(left, formats=(a, b, c)),
                replace(left, channels=(other,)),
            )
        )
        if rng.random() < 0.5:
            left, right = right, left
        eligible_events = tuple(
            (fmt, where, done)
            for fmt in FORMATS
            for where in CHANNELS
            for done in (False, True)
        )
        bundles = {
            key: tuple(rng.sample(eligible_events, rng.randint(1, 3)))
            for key in rng.sample("JKLMNPQRSTUV", 5)
        }
        # The archived preview came from a separate reader, which sometimes
        # lost the join mode or interpreted channel selection as unrestricted.
        reader = rng.choice(("exact", "exact", "single", "any channel"))
        preview_left, preview_right = left, right
        if reader == "single":
            preview_left, preview_right = (
                replace(rule, same_event=True) for rule in (left, right)
            )
        elif reader == "any channel":
            preview_left, preview_right = (
                replace(rule, channels=tuple(CHANNELS)) for rule in (left, right)
            )
        archived = {
            key: _labels(preview_left, preview_right, bundle)
            for key, bundle in bundles.items()
        }
        yield str(ref), (left, right, bundles, archived)


RECORDS = dict(_records())


def rules(pair):
    left, right, _, _ = RECORDS[pair]
    return {"left": left.describe(), "right": right.describe()}


def suite(pair):
    _, _, bundles, _ = RECORDS[pair]
    return {
        key: " ".join(
            f"{fmt}{where}{'+' if done else '-'}" for fmt, where, done in bundle
        )
        for key, bundle in sorted(bundles.items())
    }


def compare(pair):
    left, right, bundles, _ = RECORDS[pair]
    differing = [
        key
        for key, bundle in sorted(bundles.items())
        if left.accepts(bundle) != right.accepts(bundle)
    ]
    return {
        "checked": len(bundles),
        "different": len(differing),
        "witness": differing[0] if differing else "none",
    }


def evaluate(pair, bundle):
    left, right, bundles, _ = RECORDS[pair]
    events = bundles[bundle]
    members = "; ".join(
        f"{FORMATS[fmt]} at {CHANNELS[where]} ({'complete' if done else 'unfinished'})"
        for fmt, where, done in events
    )
    return {"events": members, "left/right": _labels(left, right, events)}


def verify(pair, bundle):
    left, right, bundles, archived = RECORDS[pair]
    observed = archived[bundle]
    expected = _labels(left, right, bundles[bundle])
    return {
        "archived": observed,
        "evaluated": expected,
        "finding": "agree" if expected == observed else "differ",
    }


def cases(rng, count, *, separates=None):
    refs = [
        ref
        for ref in RECORDS
        if separates is None or bool(compare(ref)["different"]) == separates
    ]
    for ref in rng.choices(refs, k=count):
        yield {"pair": ref, "bundle": rng.choice(tuple(RECORDS[ref][2]))}


PAIR = Parameter(("pair", "rule_packet"))
BUNDLE = Parameter(("bundle", "activity_set"))
COMPARE = Call("compare", pair="{pair}", save_as="comparison")
EVALUATE = Call("evaluate", pair="{pair}", bundle="{bundle}")
CONTRAST = User(
    (
        "Do the left and right rules on {pair} agree on its toy suite? If not, show a concrete distinguishing bundle.",
        "Compare {pair} over its named activity sets. If they differ, show what happened in one set and who qualifies.",
        "Check {pair} for equivalence on the suite only; give a real counterexample if you find one. Don't publish changes.",
    )
)

SCHEMA = Schema(
    id="library_bookmark_accessible_promotion_rule_equivalence",
    tools=(
        Tool(
            "rules",
            ("read_accessible_rules", "bookmark_predicate_pair"),
            (
                "Read the explicit left and right eligibility predicates.",
                "Show the two rules without running the suite.",
            ),
            (PAIR,),
        ),
        Tool(
            "suite",
            ("list_toy_bundles", "bookmark_activity_suite"),
            (
                "List finite test bundles and their coded events.",
                "Read the candidate activity sets, without scoring them.",
            ),
            (PAIR,),
        ),
        Tool(
            "compare",
            ("compare_bookmark_rules", "check_suite_equivalence"),
            (
                "Compare rules on every toy bundle; give a separating bundle ID if any.",
                "Count differing bundle decisions on the bounded suite and identify one witness.",
            ),
            (PAIR,),
        ),
        Tool(
            "evaluate",
            ("score_activity_bundle", "inspect_rule_witness"),
            (
                "Show one bundle's actual events and both eligibility decisions.",
                "Evaluate left and right on a specified toy bundle.",
            ),
            (PAIR, BUNDLE),
        ),
        Tool(
            "verify",
            ("audit_access_preview", "verify_saved_bookmark_labels"),
            (
                "Compare archived preview labels with direct predicate evaluation.",
                "Reconcile saved and recomputed decisions for one bundle.",
            ),
            (PAIR, BUNDLE),
        ),
    ),
    tasks=(
        Task(
            "read_rules",
            (
                (
                    User(
                        (
                            "Read out both accessible-format rules in {pair} without running examples.",
                            "What does the left rule require versus the right on {pair}? Just show their definitions.",
                            "Open the wording of {pair}; I need both predicates, not test outcomes.",
                        )
                    ),
                    Call("rules", pair="{pair}"),
                    Assistant(("Left: {result.left}. Right: {result.right}.",)),
                ),
            ),
            cases,
        ),
        Task(
            "read_suite",
            (
                (
                    User(
                        (
                            "Which toy bundles and activity codes belong to {pair}? Skip eligibility.",
                            "Show the finite activity sets under test on {pair}, untouched and unscored.",
                            "List the candidate bundles for {pair} and explain the activity codes.",
                        )
                    ),
                    Call("suite", pair="{pair}"),
                    Assistant(
                        (
                            "{result}. A audio, B braille, L large print, P standard print; H home, D desk; + complete, - unfinished.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "evaluate_one",
            (
                (
                    User(
                        (
                            "Show the events in bundle {bundle} on {pair} and whether each rule accepts it.",
                            "On {pair}, score only {bundle} under both predicates. Include its activities.",
                            "Does {bundle} qualify under the two rules on {pair}? Spell out the sample activities.",
                        )
                    ),
                    EVALUATE,
                    Assistant(
                        (
                            "{bundle}: {result.events}. Left/right eligible: {result.left/right}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
        Task(
            "find_difference",
            (
                (
                    CONTRAST,
                    COMPARE,
                    Call("evaluate", pair="{pair}", bundle="{comparison.witness}"),
                    Assistant(
                        (
                            "They differ on {comparison.different}/{comparison.checked} sets. {comparison.witness}: {result.events}. Left/right eligible: {result.left/right}.",
                        )
                    ),
                ),
            ),
            partial(cases, separates=True),
        ),
        Task(
            "report_agreement",
            (
                (
                    CONTRAST,
                    COMPARE,
                    Assistant(
                        (
                            "Same decision on all {comparison.checked} toy sets; this doesn't establish equivalence outside the suite.",
                        )
                    ),
                ),
            ),
            partial(cases, separates=False),
        ),
        Task(
            "audit_preview",
            (
                (
                    User(
                        (
                            "For {pair} bundle {bundle}, verify that the archived labels match the actual rules.",
                            "Audit the saved left/right preview on {pair}, set {bundle}, against direct scoring.",
                            "Did the reader store correct decisions for {bundle} in {pair}? Compare archived and evaluated labels.",
                        )
                    ),
                    Call("verify", pair="{pair}", bundle="{bundle}"),
                    Assistant(
                        (
                            "Left/right labels {result.finding}: archive {result.archived}, direct evaluation {result.evaluated}.",
                        )
                    ),
                ),
            ),
            cases,
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    "rules": (direct_case, rules),
    "suite": (direct_case, suite),
    "compare": (direct_case, compare),
    "evaluate": (direct_case, evaluate),
    "verify": (direct_case, verify),
}
