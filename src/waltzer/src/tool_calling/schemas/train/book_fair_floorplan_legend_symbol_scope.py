"""Apply a revision- and region-scoped amendment without rewriting the base key."""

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


_GLYPHS = ("dot", "ring", "square", "star", "bar", "triangle")
_REGIONS = ("Loft", "Court", "Arcade", "Annex")
_MEANINGS = (
    "zines",
    "used books",
    "new books",
    "book arts",
    "small press",
    "comics",
    "maps",
    "poetry",
)


def _eligible(revision, region, glyph, amendment):
    return (
        revision >= amendment["from_rev"]
        and region == amendment["region"]
        and glyph == amendment["glyph"]
    )


def _interpret(plan, base, amendment):
    return {
        mark: amendment["meaning"]
        if _eligible(plan["revision"], region, glyph, amendment)
        else base[glyph]
        for mark, region, glyph in plan["marks"]
    }


def _fixtures():
    rng = Random("scoped fair plan legend")
    refs = iter(rng.sample(range(0x10000, 0x100000), 5 * 384))
    plans, keys, amendments, proofs, swatches = {}, {}, {}, {}, {}
    for _ in range(384):
        plan_ref, key, change, proof, swatch = (f"{next(refs):05X}" for _ in range(5))
        glyphs = rng.sample(_GLYPHS, 3)
        meanings = rng.sample(_MEANINGS, 4)
        base = dict(zip(glyphs, meanings))
        glyph, other = rng.sample(glyphs, 2)
        region = rng.choice(_REGIONS)
        left, right = rng.sample(_REGIONS, 2)
        effective = rng.randint(3, 8)
        revision = effective + rng.choice((-2, -1, 0, 1, 3))
        entries = [(left, glyph), (right, glyph), (rng.choice((left, right)), other)]
        rng.shuffle(entries)
        plan = {
            "revision": revision,
            "marks": [(f"{i}", *entry) for i, entry in enumerate(entries, 1)],
            "key": key,
            "change": change,
            "proof": proof,
        }
        amendment = {
            "region": region,
            "from_rev": effective,
            "glyph": glyph,
            "meaning": meanings[3],
        }
        # Print imposition can use the intended revision, omit the scope mask, or retain the old key.
        print_mode = rng.choice(
            ("scoped", "scoped", "scoped", "old key", "all regions")
        )
        labels = {}
        for mark, area, symbol in plan["marks"]:
            printed_override = (
                symbol == glyph
                and revision >= effective
                and (
                    print_mode == "all regions"
                    or (print_mode == "scoped" and area == region)
                )
            )
            labels[mark] = meanings[3] if printed_override else base[symbol]
        if rng.randrange(8) == 0:
            labels[rng.choice(list(labels))] = None
        plans[plan_ref], keys[key], amendments[change], proofs[proof] = (
            plan,
            base,
            amendment,
            labels,
        )
        swatches[swatch] = {
            "glyph": rng.choice(glyphs),
            "ink": rng.choice(("umber", "plum", "navy", "ochre")),
        }
    return plans, keys, amendments, proofs, swatches


_PLANS, _KEYS, _AMENDMENTS, _PROOFS, _SWATCHES = _fixtures()


def _plan(plan):
    return _PLANS[plan]


def _key(key):
    return _KEYS[key]


def _change(change):
    return _AMENDMENTS[change]


def _proof(proof):
    return _PROOFS[proof]


def _swatch(swatch):
    return _SWATCHES[swatch]


def _cases(rng, count):
    for plan, swatch in rng.sample(list(zip(_PLANS, _SWATCHES)), count):
        row = _plan(plan)
        base, amendment = _key(row["key"]), _change(row["change"])
        interpretation = _interpret(row, base, amendment)
        observed = _proof(row["proof"])
        differences = [
            f"{mark}: proof {observed[mark] or 'blank'}, expected {meaning}"
            for mark, meaning in interpretation.items()
            if observed[mark] != meaning
        ]
        audit = (
            "; ".join(differences) + "."
            if differences
            else "All proof captions match the scoped meanings."
        )
        if row["revision"] < amendment["from_rev"]:
            scope = f"The change starts at rev {amendment['from_rev']}; rev {row['revision']} uses the base key."
        else:
            affected = [
                mark
                for mark, region, glyph in row["marks"]
                if _eligible(row["revision"], region, glyph, amendment)
            ]
            scope = (
                f"Only mark {affected[0]} receives the amendment."
                if affected
                else f"No marks take the amendment: this plan has no {amendment['region']} {amendment['glyph']}."
            )
        yield {
            "plan": plan,
            "key": row["key"],
            "change": row["change"],
            "swatch": swatch,
            "base_rules": "; ".join(
                f"{glyph} = {meaning}" for glyph, meaning in sorted(base.items())
            ),
            "labels": "; ".join(
                f"{mark} = {meaning}" for mark, meaning in interpretation.items()
            ),
            "scope": scope,
            "audit": audit,
        }


_PLAN = Call("plan", save_as="layout", plan="{plan}")
_KEY = Call("key", save_as="base", key="{layout.key}")
_CHANGE = Call("change", save_as="patch", change="{layout.change}")

SCHEMA = Schema(
    id="book_fair_floorplan_legend_symbol_scope",
    offer_all_tools=True,
    tools=(
        Tool(
            "plan",
            ("read_marked_plan", "lookup_plan_symbols"),
            (
                "Read revision and mark/region/glyph rows with their key, amendment and proof refs.",
                "Get the symbols and where they occur, plus the plan's revision and evidence refs.",
            ),
            (Parameter(("plan", "plan_ref")),),
        ),
        Tool(
            "key",
            ("read_base_legend", "lookup_default_key"),
            (
                "Read the original glyph-to-meaning rules before amendments.",
                "Get base meanings without any scoped exceptions.",
            ),
            (Parameter(("key", "legend_ref")),),
        ),
        Tool(
            "change",
            ("read_legend_amendment", "lookup_symbol_exception"),
            (
                "Read one glyph override, region and first effective revision (inclusive).",
                "Find the revised meaning and where and from when it applies.",
            ),
            (Parameter(("change", "amendment_ref")),),
        ),
        Tool(
            "proof",
            ("read_caption_proof", "inspect_exported_labels"),
            (
                "Read independently transcribed proof captions by mark.",
                "Get the captions appearing in the proof, not the intended rules.",
            ),
            (Parameter(("proof", "proof_ref")),),
        ),
        Tool(
            "swatch",
            ("read_ink_swatch", "lookup_symbol_ink"),
            (
                "Read the glyph and ink from a physical swatch record.",
                "Get the swatch's shape and colour, not its meaning.",
            ),
            (Parameter(("swatch", "sample_ref")),),
        ),
    ),
    tasks=(
        Task(
            "apply_in_preview",
            (
                (
                    User(
                        (
                            "For plan {plan}, interpret each mark with the scoped amendment. Keep unrelated key rules and don't edit the plan.",
                            "Preview the labels on {plan} using its base key and amendment. Which marks take the change?",
                            "Read {plan} as amended, without rewriting it. Give each mark's meaning and where the change applied.",
                        )
                    ),
                    _PLAN,
                    _KEY,
                    _CHANGE,
                    Assistant(("{labels}. {scope}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "base_only",
            (
                (
                    User(
                        (
                            "What does unamended legend {key} say each glyph means?",
                            "Transcribe the base rules from key {key}; don't apply exceptions.",
                            "Show the default glyph meanings from {key}, before any amendment.",
                        )
                    ),
                    Call("key", key="{key}"),
                    Assistant(("Base key: {base_rules}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "amendment_only",
            (
                (
                    User(
                        (
                            "What symbol does amendment {change} change, where, and from which revision?",
                            "Read the scope and meaning in legend amendment {change} without applying it.",
                            "For {change}, give the revised symbol meaning, region and first revision.",
                        )
                    ),
                    Call("change", change="{change}"),
                    Assistant(
                        (
                            "{result.glyph} means {result.meaning} in {result.region} from rev {result.from_rev} onward.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "audit_proof",
            (
                (
                    User(
                        (
                            "For {plan}, do the proof captions agree with the base legend after its scoped amendment? Flag differences.",
                            "Compare each proof caption on {plan} with the meaning expected after applying the amendment.",
                            "Audit the proof for {plan} against its revision-aware legend. Don't change either record.",
                        )
                    ),
                    _PLAN,
                    _KEY,
                    _CHANGE,
                    Call("proof", proof="{layout.proof}"),
                    Assistant(("{audit}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "ink_reference",
            (
                (
                    User(
                        (
                            "What glyph and ink do swatch {swatch} record?",
                            "Read the shape and colour on sample {swatch}.",
                            "I need swatch {swatch}'s print appearance, not the legend meaning. What is it?",
                        )
                    ),
                    Call("swatch", swatch="{swatch}"),
                    Assistant(("A {result.glyph} in {result.ink} ink.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    "plan": (direct_case, _plan),
    "key": (direct_case, _key),
    "change": (direct_case, _change),
    "proof": (direct_case, _proof),
    "swatch": (direct_case, _swatch),
}
