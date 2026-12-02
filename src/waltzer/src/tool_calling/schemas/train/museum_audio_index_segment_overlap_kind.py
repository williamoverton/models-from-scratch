"""Classify positive-duration claims using the named mix policy, not time alone."""

from functools import partial
from itertools import combinations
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


POLICIES = {
    "floor": frozenset({frozenset(("voice", "bed"))}),
    "immersive": frozenset(
        {frozenset(("voice", "bed")), frozenset(("voice", "effect"))}
    ),
    "dry": frozenset(),
}
TOPOLOGIES = (
    ((0, 8), (2, 5), (5, 10)),
    ((0, 5), (5, 10), (10, 14)),
    ((0, 8), (3, 10), (13, 16)),
    ((0, 12), (2, 8), (4, 10)),
    ((0, 5), (7, 13), (10, 17)),
)


def _kinds(claims, policy):
    overlaps = {}
    for (a, left, start, end), (b, right, lo, hi) in combinations(claims, 2):
        if max(start, lo) < min(end, hi):
            overlaps[f"{a}/{b}"] = (
                "allowed"
                if frozenset((left, right)) in POLICIES[policy]
                else "conflict"
            )
    return overlaps


def _summary(overlaps):
    return (
        ", ".join(f"{pair} {kind}" for pair, kind in overlaps.items())
        or "no positive overlaps"
    )


def _fixtures():
    rng = Random(14952)
    records = {}
    for number in rng.sample(range(10000, 99999), 1024):
        ids = [f"C{n}" for n in rng.sample(range(10, 99), 3)]
        layers = rng.choice(
            (
                ("voice", "bed", "effect"),
                ("bed", "voice", "voice"),
                ("effect", "voice", "bed"),
                ("voice", "effect", "effect"),
            )
        )
        policy = rng.choice(tuple(POLICIES))
        other = rng.choice(tuple(p for p in POLICIES if p != policy))
        origin = rng.randint(0, 65)
        windows = rng.choice(TOPOLOGIES)
        claims = [
            (clip, layer, origin + a, origin + b)
            for clip, layer, (a, b) in zip(ids, layers, windows)
        ]
        scopes = rng.sample(("atrium", "vault", "mezzanine", "annex"), 2)
        # Playback capture has its own measured windows; a cue can start early or late.
        shifts = [0] * len(ids)
        if rng.random() < 0.58:
            i = rng.randrange(len(shifts))
            shifts[i] = rng.choice((-7, -4, 4, 7))
        capture = [
            (clip, layer, max(0, origin + a + shift), max(1, origin + b + shift))
            for clip, layer, (a, b), shift in zip(ids, layers, windows, shifts)
        ]
        records[f"MX{number}"] = {
            "scope": scopes[0],
            "policies": dict(zip(scopes, (policy, other))),
            "claims": claims,
            "capture": capture,
            "capture_id": f"V{rng.randint(100, 999)}",
        }
    return records


RECORDS = _fixtures()


def _claims(ref, scope):
    row = RECORDS[ref]
    if scope != row["scope"]:
        return {"clips": "not indexed", "capture_id": "unrecorded"}
    return {
        "clips": "; ".join(
            f"{clip} {layer} [{a},{b})" for clip, layer, a, b in row["claims"]
        ),
        "capture_id": row["capture_id"],
    }


def _policy(ref, scope):
    code = RECORDS[ref]["policies"].get(scope)
    rules = {
        "floor": "voice+bed",
        "immersive": "voice+bed, voice+effect",
        "dry": "none",
    }
    return {
        "code": code or "unassigned",
        "permitted": rules.get(code, "not documented"),
    }


def _qc(ref, capture_id):
    row = RECORDS[ref]
    if capture_id != row["capture_id"]:
        return {"finding": "no sheet"}
    return {"finding": _summary(_kinds(row["capture"], row["policies"][row["scope"]]))}


def _waveform(ref, clip):
    capture = RECORDS[ref]["capture"]
    return {
        "bounds": next(
            (f"[{a},{b}) s" for key, _, a, b in capture if key == clip), "not captured"
        )
    }


def _scope_map(ref):
    return {
        "mixes": ", ".join(f"{s}: {p}" for s, p in RECORDS[ref]["policies"].items())
    }


def _cases(rng, count, *, disagree=None):
    def classification(row, source):
        return _kinds(row[source], row["policies"][row["scope"]])

    pool = [
        ref
        for ref, row in RECORDS.items()
        if disagree is None
        or (classification(row, "claims") != classification(row, "capture")) == disagree
    ]
    for ref in rng.sample(pool, count):
        row = RECORDS[ref]
        yield {
            "ref": ref,
            "scope": row["scope"],
            "clip": rng.choice(row["claims"])[0],
            "capture_id": row["capture_id"],
            "classified": _summary(classification(row, "claims")),
        }


AUDIT = User(
    (
        "In {ref} classify positive overlap pairs for {scope} under its own mix policy and compare to playback QC. Leave claims as is.",
        "For {ref}/{scope}, are simultaneous indexed claims permitted or conflicting by layer? Corroborate against the QC sheet without editing.",
        "Reconcile the indexed claim overlaps in {ref}, {scope}, with playback QC; use that scope's rules and don't count touching endpoints.",
    )
)


def _audit(task_id, disagree, answer):
    return Task(
        task_id,
        (
            (
                AUDIT,
                Call("claims", ref="{ref}", scope="{scope}", save_as="index"),
                Call("policy", ref="{ref}", scope="{scope}", save_as="rule"),
                Call(
                    "qc", ref="{ref}", capture_id="{index.capture_id}", save_as="sheet"
                ),
                Assistant(
                    (f"Under {{rule.code}}, the index shows {{classified}}. {answer}",)
                ),
            ),
        ),
        partial(_cases, disagree=disagree),
    )


def _read(task_id, call, variants, answer):
    return Task(task_id, ((User(variants), call, Assistant((answer,))),), _cases)


REF = Parameter(("ref", "mix_ref"))
SCOPE = Parameter(("scope", "zone"))
CLIP = Parameter(("clip", "claim_id"))
CAPTURE = Parameter(("capture_id", "playback_record"))

SCHEMA = Schema(
    "museum_audio_index_segment_overlap_kind",
    (
        Tool(
            "claims",
            ("read_mix_claims", "list_index_windows"),
            (
                "Read clip layers, half-open second ranges, and linked playback capture ID.",
                "List scoped segment claims with layers, time bounds and QC capture ID.",
            ),
            (REF, SCOPE),
        ),
        Tool(
            "policy",
            ("read_overlap_policy", "get_layer_rules"),
            (
                "Read the scope's permitted concurrent layer pairs; others conflict.",
                "Get the zone's mix rules for positive overlap; unlisted pairs conflict.",
            ),
            (REF, SCOPE),
        ),
        Tool(
            "qc",
            ("read_playback_qc", "get_mix_checksheet"),
            (
                "Read overlap findings by independent playback capture ID.",
                "Look up signed QC classifications by playback record.",
            ),
            (REF, CAPTURE),
        ),
        Tool(
            "waveform",
            ("read_capture_window", "get_waveform_bounds"),
            (
                "Get one clip's measured playback window.",
                "Read the captured time bounds for an individual claim.",
            ),
            (REF, CLIP),
        ),
        Tool(
            "scope_map",
            ("list_mix_scopes", "read_policy_assignments"),
            (
                "List the mix policy assignment for each scope.",
                "Read the project map of zones and their mix profiles.",
            ),
            (REF,),
        ),
    ),
    (
        _audit("qc_agreement", False, "Playback QC agrees."),
        _audit(
            "qc_disagreement",
            True,
            "Playback QC shows {sheet.finding}; the sources disagree.",
        ),
        _read(
            "published_claims",
            Call("claims", ref="{ref}", scope="{scope}"),
            (
                "Give me the indexed claims for {ref}/{scope}, with layers and ranges.",
                "Show the {scope} index windows in {ref}, not the captured timing.",
                "List clip layers and in/out times from the index for {ref} {scope}.",
            ),
            "Indexed windows in seconds: {result.clips}.",
        ),
        _read(
            "policy_scope",
            Call("policy", ref="{ref}", scope="{scope}"),
            (
                "Which simultaneous layer pairs are allowed in {ref}'s {scope} mix?",
                "I'm considering changing the overlap policy for {ref}/{scope}. Read the current rules; no replacement is approved.",
                "Read the scoped layer-pair rules for {scope} in {ref}; do not change them.",
            ),
            "The {result.code} policy permits: {result.permitted}. I made no changes.",
        ),
        _read(
            "qc_only",
            Call("qc", ref="{ref}", capture_id="{capture_id}"),
            (
                "What did playback capture {capture_id} conclude about overlap in {ref}?",
                "Give me signed QC findings for {ref} capture {capture_id}, not the index.",
                "Read the playback checksheet for capture {capture_id} in {ref}.",
            ),
            "Playback QC: {result.finding}.",
        ),
        _read(
            "capture_bounds",
            Call("waveform", ref="{ref}", clip="{clip}"),
            (
                "When did {clip} actually play in the {ref} capture?",
                "Give the measured playback bounds for {ref} clip {clip}.",
                "Read the waveform timing of {clip} from {ref}, not its planned range.",
            ),
            "Measured window: {result.bounds}.",
        ),
        _read(
            "scope_assignments",
            Call("scope_map", ref="{ref}"),
            (
                "Which mix profile applies to each zone in {ref}?",
                "List the scope-to-policy assignments for {ref}.",
                "Show the policy scope map for {ref}, without diving into layer rules.",
            ),
            "Scope assignments: {result.mixes}.",
        ),
    ),
    offer_all_tools=True,
)

SIMULATIONS = {
    name: (direct_case, resolve)
    for name, resolve in (
        ("claims", _claims),
        ("policy", _policy),
        ("qc", _qc),
        ("waveform", _waveform),
        ("scope_map", _scope_map),
    )
}
