"""Plan local spoiler layers against wording, phase and revision-specific owner scope."""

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


_PHASES = {
    "before curtain": ("setup",),
    "at intermission": ("setup", "turn"),
    "after curtain call": ("setup", "turn", "ending"),
}


def _policy(phase):
    allowed = _PHASES[phase]
    return {
        "ready": ", ".join(allowed),
        "hold": ", ".join(
            tag for tag in ("setup", "turn", "ending") if tag not in allowed
        )
        or "none",
    }


def _text(revision):
    return {
        "excerpts": "; ".join(
            f"{key} [{tag}] {words}" for key, tag, words in _TEXTS[revision]
        )
    }


def _owner(revision):
    scope, phase, decision = _OWNERS[revision]
    return {"revision": scope, "phase": phase, "decision": decision}


def _partition(revision, phase):
    ready, hold = [], []
    for key, tag, _ in _TEXTS[revision]:
        (ready if tag in _PHASES[phase] else hold).append(key)
    return "/".join(sorted(ready)) or "-", "/".join(sorted(hold)) or "-"


def _stage(revision, phase, ready, hold):
    if _OWNERS[revision] != (revision, phase, "cleared") or _partition(
        revision, phase
    ) != (ready, hold):
        return {"package": "none"}
    return {"package": _PACKAGES[revision, phase]}


def _verify(package, revision, phase, ready, hold):
    expected = (revision, phase, ready, hold)
    observed = _INDEX[package]
    differences = [
        f"{key}: expected {want}, read {found}"
        for key, want, found in zip(
            ("revision", "phase", "ready", "hold"), expected, observed
        )
        if want != found
    ]
    return {
        "finding": "; ".join(differences)
        if differences
        else "Revision, phase and both local layers match"
    }


_TEXTS, _OWNERS, _PACKAGES, _INDEX = {}, {}, {}, {}
_ROWS = {"cleared": [], "hold": []}
_HYPOTHETICALS = []
_SCENES = (
    (
        "Two cousins reopen an inn.",
        "Ask why a room stays locked.",
        "The caretaker opens the locked room.",
        "The cousins give the inn away.",
    ),
    (
        "A choir meets at the harbor.",
        "Listen for a missing note.",
        "The conductor loses the score.",
        "The choir sings from the pier.",
    ),
    (
        "A printer takes a night shift.",
        "Watch for the evening edition.",
        "The press breaks just before deadline.",
        "The town prints the news by hand.",
    ),
    (
        "A clockmaker takes a new apprentice.",
        "Notice the tall clock.",
        "The apprentice makes the clock run backward.",
        "The shop becomes a museum.",
    ),
)
_rng = Random(28498)
_keys = iter(_rng.sample(range(0x10000, 0x100000), 3 * 1300))
for _ in range(1300):
    _old, _new, _package = (f"{next(_keys):x}" for _ in range(3))
    _premise, _pivot, _final = _rng.sample("ABCDEFGHJKLMNPQRSTVWXYZ", 3)
    _setup_words, _teaser, _reveal, _final_words = _rng.choice(_SCENES)
    _old_pivot, _new_pivot = (
        (("setup", _teaser), ("turn", _reveal))
        if _rng.random() < 0.5
        else (("turn", _reveal), ("setup", _teaser))
    )
    _order = [_premise, _pivot, _final]
    _rng.shuffle(_order)
    for _revision, _entry in ((_old, _old_pivot), (_new, _new_pivot)):
        _rows = {
            _premise: ("setup", _setup_words),
            _pivot: _entry,
            _final: ("ending", _final_words),
        }
        _TEXTS[_revision] = tuple((key, *_rows[key]) for key in _order)
    _target, _other = (_old, _new) if _rng.random() < 0.5 else (_new, _old)
    _phase, _other_phase = _rng.sample(tuple(_PHASES), 2)
    _scope = _rng.choice(
        (
            "cleared",
            "cleared",
            "cleared",
            "other revision",
            "other phase",
            "not cleared",
        )
    )
    _OWNERS[_target] = (
        _other if _scope == "other revision" else _target,
        _other_phase if _scope == "other phase" else _phase,
        "pending" if _scope == "not cleared" else "cleared",
    )
    _row = {"revision": _target, "phase": _phase}
    _ready, _hold = _partition(_target, _phase)
    if _scope == "cleared":
        _PACKAGES[_target, _phase] = _package
        # Independent package inventory: a local export can use stale phase/revision or bins.
        _INDEX[_package] = _rng.choice(
            ((_target, _phase, _ready, _hold),) * 6
            + (
                (_other, _phase, *_partition(_other, _phase)),
                (_target, _other_phase, *_partition(_target, _other_phase)),
                (_target, _phase, _hold, _ready),
            )
        )
        _ROWS["cleared"].append(
            {**_row, "ready": _ready, "hold": _hold, "package": _package}
        )
    else:
        _ROWS["hold"].append({**_row, "ready": _ready, "hold": _hold})
    _HYPOTHETICALS.append(
        {
            "old": _old,
            "new": _new,
            "phase": _phase,
            "excerpt": _pivot,
            "old_layer": "ready" if _old_pivot[0] in _PHASES[_phase] else "held",
            "new_layer": "ready" if _new_pivot[0] in _PHASES[_phase] else "held",
        }
    )


def _cases(rng, count, *, scope=None):
    pool = (
        [row for rows in _ROWS.values() for row in rows]
        if scope is None
        else _ROWS[scope]
    )
    yield from rng.sample(pool, count)


def _hypotheses(rng, count):
    yield from rng.sample(_HYPOTHETICALS, count)


_LAYER = User(
    (
        "For revision {revision} {phase}, split excerpts into ready and held. Save and verify locally only if the owner cleared that exact revision and phase. Never publish.",
        "Check policy, wording and owner scope for {revision} {phase}. Tell me what can go in each layer; only with exact clearance, stage and check the local split.",
        "Sort guide {revision} for readers {phase}. Do not publish. Make and verify a local package only if clearance covers both this revision and this phase.",
    )
)
_REV = Parameter(("revision", "wording_ref"))
_PHASE = Parameter(("phase", "audience_window"))
_READY = Parameter(("ready", "ready_excerpt_ids"))
_HOLD = Parameter(("hold", "held_excerpt_ids"))
_PACKAGE = Parameter(("package", "local_manifest"))
_POLICY = Call("policy", save_as="policy", phase="{phase}")
_TEXT = Call("text", save_as="wording", revision="{revision}")
_OWNER = Call("owner", save_as="owner", revision="{revision}")
_SUMMARY = "For {revision} {phase}: ready {ready}; hold {hold}. "

SIMULATIONS = {
    name: (direct_case, fn)
    for name, fn in (
        ("policy", _policy),
        ("text", _text),
        ("owner", _owner),
        ("stage", _stage),
        ("verify", _verify),
    )
}

SCHEMA = Schema(
    "theater_audience_guide_spoiler_layer_release",
    (
        Tool(
            "policy",
            ("read_spoiler_policy", "read_phase_rules"),
            (
                "Read allowed and held tags for one audience phase.",
                "Get spoiler rules for a given reading window.",
            ),
            (_PHASE,),
        ),
        Tool(
            "text",
            ("read_guide_excerpts", "open_reviewed_wording"),
            (
                "Read exact revision excerpts and reviewed spoiler tags.",
                "Fetch excerpt IDs, wording and spoiler tiers.",
            ),
            (_REV,),
        ),
        Tool(
            "owner",
            ("read_layer_owner_scope", "lookup_spoiler_clearance"),
            (
                "Read the actual revision, phase and decision named by the owner.",
                "Find owner clearance and its exact scope.",
            ),
            (_REV,),
        ),
        Tool(
            "stage",
            ("stage_local_guide_layers", "save_offline_spoiler_partition"),
            (
                "Save a local split by revision, phase and sorted IDs. Use / between IDs, - for empty.",
                "Stage ready and held excerpt IDs locally, sorted and /-joined or - if empty.",
            ),
            (_REV, _PHASE, _READY, _HOLD),
        ),
        Tool(
            "verify",
            ("check_local_spoiler_layers", "verify_guide_layer_manifest"),
            (
                "Compare saved revision, phase and both bins against expected values.",
                "Read back the local package against the expected split and scope.",
            ),
            (_PACKAGE, _REV, _PHASE, _READY, _HOLD),
        ),
    ),
    (
        Task(
            "policy_only",
            (
                (
                    User(
                        (
                            "Which spoiler tags are allowed {phase}? Policy only.",
                            "What does the spoiler policy allow readers to see {phase}?",
                            "Show the phase rules {phase}, not a particular guide’s wording.",
                        )
                    ),
                    _POLICY,
                    Assistant(("Allowed: {policy.ready}. Held: {policy.hold}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "exact_wording",
            (
                (
                    User(
                        (
                            "Read the exact guide excerpt wording and spoiler tags for {revision}.",
                            "What excerpts were reviewed in revision {revision}? Do not stage anything.",
                            "Show the IDs, text and tiers in {revision}, without substituting another revision.",
                        )
                    ),
                    _TEXT,
                    Assistant(("{wording.excerpts}",)),
                ),
            ),
            _cases,
        ),
        Task(
            "owner_scope",
            (
                (
                    User(
                        (
                            "Look up owner clearance filed under {revision}. What does it actually cover?",
                            "Read the owner decision and exact wording/phase scope for {revision}.",
                            "Which revision and audience phase does the owner record filed under {revision} name?",
                        )
                    ),
                    _OWNER,
                    Assistant(
                        (
                            "Owner record: {owner.decision} for {owner.revision} {owner.phase}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "counterfactual_wording",
            (
                (
                    User(
                        (
                            "If we used excerpt {excerpt} from {new} instead of {old}, would it move layers {phase}? Read only.",
                            "Compare excerpt {excerpt} in {old} and {new} for readers {phase}. Would the replacement change its eligibility? Don’t stage it.",
                            "Under the {phase} rules, where would {excerpt} fall with {new} wording rather than {old}? This is hypothetical, not a release.",
                        )
                    ),
                    _POLICY,
                    Call("text", save_as="before", revision="{old}"),
                    Call("text", save_as="after", revision="{new}"),
                    Assistant(
                        (
                            "Excerpt {excerpt}: {old_layer} in {old}, {new_layer} in {new}. Allowed tags {phase}: {policy.ready}. No clearance transferred or package changed.",
                        )
                    ),
                ),
            ),
            _hypotheses,
        ),
        Task(
            "stage_partition",
            (
                (
                    _LAYER,
                    _POLICY,
                    _TEXT,
                    _OWNER,
                    Call(
                        "stage",
                        save_as="saved",
                        revision="{revision}",
                        phase="{phase}",
                        ready="{ready}",
                        hold="{hold}",
                    ),
                    Call(
                        "verify",
                        package="{saved.package}",
                        revision="{revision}",
                        phase="{phase}",
                        ready="{ready}",
                        hold="{hold}",
                    ),
                    Assistant(
                        (
                            _SUMMARY
                            + "Local package {saved.package}: {result.finding}. Nothing published.",
                        )
                    ),
                ),
            ),
            partial(_cases, scope="cleared"),
        ),
        Task(
            "hold_package",
            (
                (
                    _LAYER,
                    _POLICY,
                    _TEXT,
                    _OWNER,
                    Assistant(
                        (
                            _SUMMARY
                            + "No package saved: owner record is {owner.decision} for {owner.revision} {owner.phase}, not exact clearance for this request.",
                        )
                    ),
                ),
            ),
            partial(_cases, scope="hold"),
        ),
        Task(
            "verify_local",
            (
                (
                    User(
                        (
                            "Verify {package}: revision {revision}, {phase}; ready {ready}, held {hold}. No changes.",
                            "Does {package} match {revision} {phase}, with ready IDs {ready} and held IDs {hold}?",
                            "Read back local package {package} against {revision} {phase} and bins ready {ready}, hold {hold}.",
                        )
                    ),
                    Call(
                        "verify",
                        package="{package}",
                        revision="{revision}",
                        phase="{phase}",
                        ready="{ready}",
                        hold="{hold}",
                    ),
                    Assistant(("{result.finding}. No changes made.",)),
                ),
            ),
            partial(_cases, scope="cleared"),
        ),
    ),
    offer_all_tools=True,
)
