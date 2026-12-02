"""Preview sequential score-field patches with versioned delete semantics."""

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

FIELDS = ("title", "note", "series")
RULES = {
    "v1": ("keep", "-"),
    "v2": ("drop", "~"),
    "v3": ("keep", "!"),
    "v4": ("drop", "-"),
}
VALUES = {
    "title": ("Reverie", "Marche", "Vesper", "Nocturne"),
    "note": ("proof", "clean", "desk", "annotated"),
    "series": ("Aster", "Iris", "Larch", "Orchid"),
}


def _apply(local, protected, feed, rules):
    target = local.copy()
    for version, record in feed:
        omission, tombstone = rules[version]
        for field in FIELDS:
            if field in protected:
                continue
            if field not in record:
                if omission == "drop":
                    target.pop(field, None)
            elif record[field] == tombstone:
                target.pop(field, None)
            else:
                target[field] = record[field]
    return target


def _records():
    rng = Random(88537)
    pairs = (("v1", "v2"), ("v2", "v3"), ("v3", "v4"))
    for i, serial in enumerate(rng.sample(range(10000, 99999), 672)):
        versions = pairs[i % len(pairs)]
        local = {
            field: rng.choice(VALUES[field]) for field in FIELDS if rng.randrange(5)
        }
        protected = tuple(
            sorted(rng.sample(tuple(local), rng.randrange(min(len(local), 2) + 1)))
        )
        feed = []
        for version in versions:
            marker, value = rng.sample(FIELDS, 2)
            tombstone = RULES[version][1]
            text = rng.choice(
                (*VALUES[value], *(mark for mark in "-~!" if mark != tombstone))
            )
            feed.append((version, {marker: tombstone, value: text}))
        available = {version: RULES[version] for version in versions}
        if (i // len(pairs)) % 2:
            del available[rng.choice(versions)]
        audit_field = rng.choice(FIELDS)
        historical = [local.get(audit_field, "absent")]
        historical.extend(
            record[audit_field]
            for version, record in feed
            if audit_field in record and record[audit_field] != RULES[version][1]
        )
        filed = rng.choice((*historical, "absent"))
        yield (
            f"T{serial}",
            (
                tuple(feed),
                available,
                local,
                protected,
                f"p{rng.randrange(2, 60)}",
                f"l{rng.randrange(2, 60)}",
                audit_field,
                filed,
            ),
        )


RECORDS = dict(_records())


def _pairs(values):
    return (
        ",".join(f"{field}={value}" for field, value in sorted(values.items()))
        or "empty"
    )


def _feed(score):
    feed, _, _, _, _, _, _, _ = RECORDS[score]
    return {
        "versions": "/".join(version for version, _ in feed),
        "records": "; ".join(f"{version} {_pairs(record)}" for version, record in feed),
    }


def _policy(score, versions):
    _, rules, _, _, revision, _, _, _ = RECORDS[score]
    requested = versions.split("/")
    missing = [version for version in requested if version not in rules]
    text = "; ".join(
        f"{version} omit:{rules[version][0]} delete:{rules[version][1]}"
        for version in requested
        if version in rules
    )
    return {
        "policy": revision,
        "rules": text or "none",
        "missing": "/".join(missing) or "none",
    }


def _local(score):
    _, _, local, locked, _, rev, _, _ = RECORDS[score]
    return {
        "snapshot": rev,
        "fields": _pairs(local),
        "protected": "/".join(locked) or "none",
    }


def _preview(score, policy, snapshot):
    feed, rules, local, locked, policy_rev, local_rev, _, _ = RECORDS[score]
    if (
        policy != policy_rev
        or snapshot != local_rev
        or any(version not in rules for version, _ in feed)
    ):
        return {"patch": "No preview: missing or stale evidence"}
    target = _apply(local, locked, feed, rules)
    changes = [
        f"set {field}={target[field]}"
        for field in FIELDS
        if field in target and target[field] != local.get(field)
    ]
    changes.extend(
        f"delete {field}" for field in FIELDS if field in local and field not in target
    )
    return {"patch": "; ".join(changes) or "No changes"}


def _audit(score, field, observed):
    _, _, _, _, _, _, audit_field, filed = RECORDS[score]
    if audit_field != field:
        return {"finding": "No separate observation for that field"}
    status = "agrees" if filed == observed else f"differs from {observed}"
    return {"finding": f"Filed {field}={filed} {status}"}


def _cases(rng, count, covered=None):
    rows = [
        score
        for score, (_, rules, *_rest) in RECORDS.items()
        if covered is None or (len(rules) == 2) == covered
    ]
    for score in rng.sample(rows, count):
        feed, _, local, protected, _, _, field, _ = RECORDS[score]
        prior = _apply(local, protected, feed, RULES)
        yield {
            "score": score,
            "versions": "/".join(version for version, _ in feed),
            "field": field,
            "observed": prior.get(field, "absent"),
        }


def _covered(rng, count):
    return _cases(rng, count, True)


def _missing(rng, count):
    return _cases(rng, count, False)


SCORE = Parameter(("score", "staged_score"))
VERSIONS = Parameter(("versions", "feed_versions"))
FEED = Call("feed", score="{score}", save_as="incoming")
POLICY = Call(
    "policy", score="{score}", versions="{incoming.versions}", save_as="rules"
)
LOCAL = Call("local", score="{score}", save_as="current")
PREVIEW = User(
    (
        "Preview the net patch for {score} across both feed records if both policies are available. Respect local protections.",
        "Dry-run {score}'s two deliveries in order with their own delete rules and local locks. Skip the preview if a rule is missing.",
        "For {score}, show the final patch only if both versions have policy. Keep protected fields intact.",
    )
)

SCHEMA = Schema(
    id="sheet_music_import_deleted_field_tombstone",
    offer_all_tools=True,
    tools=(
        Tool(
            "feed",
            ("read_ordered_feed", "staged_score_updates"),
            (
                "Read the two source records in delivery order.",
                "Show successive values and format versions.",
            ),
            (SCORE,),
        ),
        Tool(
            "policy",
            ("get_field_delete_rules", "read_feed_policy"),
            (
                "Read omission and delete-marker rules for slash-separated versions.",
                "Get version-specific patch rules and coverage.",
            ),
            (SCORE, VERSIONS),
        ),
        Tool(
            "local",
            ("read_local_score", "field_lock_snapshot"),
            (
                "Read local values, protected fields, and snapshot.",
                "Show which score fields are locally locked.",
            ),
            (SCORE,),
        ),
        Tool(
            "preview",
            ("preview_field_patch", "dry_run_score_patch"),
            (
                "Preview the net patch against policy and snapshot revisions.",
                "Dry-run both updates against a local snapshot; do not apply.",
            ),
            (
                SCORE,
                Parameter(("policy", "policy_revision")),
                Parameter(("snapshot", "local_revision")),
            ),
        ),
        Tool(
            "audit",
            ("compare_filed_value", "verify_score_field"),
            (
                "Compare a field value with a separate review snapshot.",
                "Verify an observed value against the filed view; use absent for no value.",
            ),
            (
                SCORE,
                Parameter(("field", "field_name")),
                Parameter(("observed", "seen_value")),
            ),
        ),
    ),
    tasks=(
        Task(
            "preview_patch",
            (
                (
                    PREVIEW,
                    FEED,
                    POLICY,
                    LOCAL,
                    Call(
                        "preview",
                        score="{score}",
                        policy="{rules.policy}",
                        snapshot="{current.snapshot}",
                    ),
                    Assistant(("Net preview: {result.patch}.",)),
                ),
            ),
            _covered,
        ),
        Task(
            "withhold_patch",
            (
                (
                    PREVIEW,
                    FEED,
                    POLICY,
                    Assistant(
                        (
                            "No patch preview: the delete policy for {rules.missing} is missing.",
                        )
                    ),
                ),
            ),
            _missing,
        ),
        Task(
            "read_deliveries",
            (
                (
                    User(
                        (
                            "Show the two staged deliveries for {score} in order.",
                            "Which original field values arrived for {score}, and in which versions?",
                            "Read {score}'s two source records as sent.",
                        )
                    ),
                    FEED,
                    Assistant(("Delivery order: {incoming.records}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_rules",
            (
                (
                    User(
                        (
                            "For {score}, what are the omission and marker rules for {versions}?",
                            "Read {score}'s patch policy for versions {versions}.",
                            "Which delete signals apply to {versions} on {score}, and is either policy missing?",
                        )
                    ),
                    Call(
                        "policy",
                        score="{score}",
                        versions="{versions}",
                        save_as="rules",
                    ),
                    Assistant(("Rules: {rules.rules}. Missing: {rules.missing}.",)),
                ),
            ),
            _cases,
        ),
        Task(
            "read_protection",
            (
                (
                    User(
                        (
                            "Which fields are protected on local score {score}?",
                            "Read {score}'s local values and field locks.",
                            "Show the protected fields in the current local snapshot of {score}.",
                        )
                    ),
                    LOCAL,
                    Assistant(
                        (
                            "Snapshot {current.snapshot}: {current.fields}. Protected: {current.protected}.",
                        )
                    ),
                ),
            ),
            _cases,
        ),
        Task(
            "verify_observation",
            (
                (
                    User(
                        (
                            "I saw {field}={observed} on {score}. Does the filed review agree?",
                            "Compare the separate snapshot for {score} with my observation {field}={observed}.",
                            "Verify {score}'s observed {field} value, {observed}, against the filed copy.",
                        )
                    ),
                    Call(
                        "audit", score="{score}", field="{field}", observed="{observed}"
                    ),
                    Assistant(("{result.finding}.",)),
                ),
            ),
            _cases,
        ),
    ),
)

SIMULATIONS = {
    key: (direct_case, resolve)
    for key, resolve in (
        ("feed", _feed),
        ("policy", _policy),
        ("local", _local),
        ("preview", _preview),
        ("audit", _audit),
    )
}
